# Closed-loop rollouts

Evaluation, trajectory collection and RL run RoboCasa and native LIBERO episodes through one loop, `run_policy_episode`
(`halo/robotics/rollouts/episode_runner.py`). Each decision:

1. The policy prepares the exact input from a `DecisionContext`, which carries the action that ran last: with
   `executed_steps` shorter than the chunk, that is not the chunk's last action, and a chat policy's robot tools
   expand under the gripper command it holds. It also carries the observation each earlier decision was made on, and
   the decision records the earlier one whose command span the input carries (`command_from`).
2. An inference worker answers it.
3. The policy interprets the answer.
4. The first `executed_steps` actions of the chunk run on the simulator, or a
   [step controller](#step-controllers) chooses each action.
5. The steps are recorded.

The episode ends at native success, at the horizon, or at an output the policy cannot turn into actions. A feedback
hook, asked before each decision, adds its event to the trajectory. Each decision's context holds, and its record
lists, the latest corrections its policy shows; the runner refuses a hook for a policy that does not
[read feedback](feedback.md#policies-that-read-feedback).

## What a rollout records

A rollout is a `policy_rollout` [trajectory](README.md):

- every step's observation before the action, and the action executed, clipped into the action space;
- every decision's input digest, its prompt token ids (from the policy's own render, else the engine's), and the
  output exactly as sampled, unclipped, with the policy version that produced it and the sampling settings;
- the feedback events shown, the initial-state digest the simulator reported, the realized scene, the
  identity of the simulator the episode ran on, and the policy's `embodiment_adapter`: for GEM-4, its adapter
  (`robocasa` or `libero`), domain row and cameras, and for the LIBERO adapter its frame turns; for a chat policy,
  its [prompt version](chat-policies.md#prompt-format) from version 2 on;
- under a worker that keys its draws, `draws`: the derivation's `version`, the `seed` and the `rollout_index`
  ([Decision draws](#decision-draws)). A rollout without `draws` names no key for its draws.

An undecodable output is recorded with its reason and no actions, and the episode ends as `invalid_action`.
`RolloutSettings.max_policy_lag` raises `StalePolicyError` when a worker answers from weights older than the newest
version minus the lag.

`collect_teacher_trajectories` runs specs as `collect_rollouts` does and writes each episode that succeeded into a
store as it finishes, the trajectories a teacher's actions train from. It returns a `TeacherCollection` of every
episode with its `success_rate`.

## Step controllers

A policy whose `build_step_controller` returns a `StepControllerBase` for a decision runs it one step at a time: the
runner sends each action the controller chooses from the observation before it, one step per request, until the
controller ends or the episode does. `interpret` then reads those actions from the answer's
`CONTROLLED_ACTIONS` entry into the decision's output, so the output's chunk is exactly what ran, and the rollout's
`step_controller_outcomes` records each controller's `outcome`, null when the episode ended first. The runner refuses
`executed_steps` for a policy class that overrides `build_step_controller` before any decision, and a controller that
chooses no action or a controlled decision read as invalid as they happen.
The [LIBERO tool executor](vlm-conditioning.md#executing-commands) is one: it runs a robot tool call to completion.

## Inference workers

`halo/robotics/rollouts/policy_workers.py` holds one model per worker. Concurrent episodes each submit a
decision, and the worker runs what arrives within `batch_window_s`, up to `max_batch` decisions of one `batch_key`, as
one batch. The key is the sampling settings unless a worker adds to it, and a decision of another key waits for a
batch of its own. An episode cancelled while its decision waits drops only its own answer.

- `ChatModelWorker` samples with transformers `generate` and records the sampled token ids, their
  log-probabilities under the distribution they were drawn from (after temperature and top-p), and the prompt ids
  it rendered. It turns top-k off, which `generate` otherwise takes from the checkpoint or sets to 50. At
  `top_p=1` a sampled step must score as the logits over the temperature, or it raises: a logits processor the
  checkpoint's `generation_config` switches on (`repetition_penalty`, `min_p`, ...) would leave the trainer
  rescoring another distribution.
- `Gem4ModelWorker` runs GEM-4-VLA's forward over the batch: the mean chunk at temperature 0, a draw from its
  Gaussian with per-element log-densities at 1, and a refusal at any other temperature
  ([RL → Exploration](rl.md#exploration)). A sampling forward always holds `max_batch` rows
  (`collect_rollouts.py --gem4-batch-size`, 8 by default), its padding repeating the last decision, because the
  batch shape rounds the bf16 mean and an update rescores each sample at one shape. A `seed` in the sampling
  settings keys each decision's draw ([Decision draws](#decision-draws)); without one, the draws come from torch's
  default generator, and `collect_rollouts.py` passes none. The worker's `numerics` (dtype, each tower's attention
  kernel, batch size, `fp32_action_decoder`, exploration standard deviation) go into every rollout's provenance as
  `inference`, and each sampled output names the policy's `PolicyFingerprints`
  ([RL → The policy update](rl.md#the-policy-update)).
- `FlowModelWorker` runs a [flow policy](flow-expert.md#the-flowpolicy-interface): it encodes the batch once, denoises
  one path per row under the Flow-SDE schedule its sampling settings name, `{"flow_schedule": {kind, scale,
  num_steps}}` (`build_flow_sampling`), and decodes the final states. Settings that hold anything else, a temperature
  among them, raise. Each decision draws its initial noise and then its transition noise from a generator of its own
  ([Decision draws](#decision-draws)), so the members of a group sharing a start draw independently. A recorded path
  replays and rescores bit for bit at its recorded numerics. Each answer holds the path, its grid and, under a
  stochastic schedule, each transition's log-density. Every forward holds
  `max_batch` rows, its padding repeating the last decision, and its `numerics` come from the policy's
  `describe_numerics(batch_size=max_batch)`, which every rollout records as `inference`. `forward_numerics`
  (`halo/robotics/policies/inference_numerics.py`) gives the dtype, attention kernels and batch size both workers'
  numerics share, and `fp32_rounding_numerics` the fp32 matmul precision and cuDNN TF32 setting an fp32 path rounds
  under; `flow_expert_numerics` adds a flow expert's dtype and both to its backbone's.
- `CommandFlowModelWorker` runs a [command flow expert](vlm-conditioning.md#command-decisions-on-native-libero) under
  `{"flow_schedule": {...}, "command": {"temperature", "max_tokens"}}` (`build_command_flow_sampling`);
  `resolve_command_flow_sampling` refuses any other key, a stray `temperature` and a `top_k` or `top_p` among them. A
  planning decision, whose payload's `span_ids` is None, draws a span with `sample_span` at that temperature and bound,
  reads it back with `find_tool_command` and denoises its path on the decision with its span; a motor decision
  re-encodes the span its payload carries on its own observation, through the decoder up to one layer above the read
  layer, and denoises, drawing no token. Its `batch_key` adds whether a decision plans, so each forward of
  `max_batch` rows (`load_libero_command_flow_expert` gives 4) fills from the queue with one kind, and only the rows
  the window leaves empty repeat the last decision. A padding row draws no token. Each decision has separate generators
  for its span and flow noise ([Decision draws](#decision-draws)). A planning answer holds the span's ids, fp32 log-probabilities, text and parsed
  command, read through the adapter's processor; a span that parsed to none gets no path. The binding renders each
  decision's prompt ids.

`halo/robotics/rollouts/policy_loading.py` builds the policy and worker for each model, from a Hub id at `--revision`
or a checkpoint. GEM-4's release is grown by RoboCasa's domain row on load and takes its q01/q99 bounds from a split
of ingested demonstrations (`--bounds-store` and `--bounds-manifest`) or a bounds file (`--gem4-bounds`); a
[fine-tuned checkpoint](robocasa-sft.md#gem-4-vla) carries the bounds it was trained with. The bounds in use are
written beside the rollouts (`robocasa_bounds.json`), where the [RL checks](rl.md) read them. A store that holds
other bounds is refused, and so is one holding rollouts recorded through another embodiment adapter. The grown parts
start from `growth_seed`: unseeded, two processes built different policies from the same release and acted
differently on the same cohort. Each policy loads in bf16 as it trains: a chat policy's parameters take the run-dtype
cast, and a GEM-4 fine-tune loads through `load_saved_policy`, at the RoPE frequencies it trained with
([GEM-4-VLA → Loading the release](README.md#loading-the-release)).

`load_gem4_libero_policy` loads the release ungrown instead, on its own LIBERO-Object domain row and statistics, and
writes those as the store's bounds ([GEM-4-VLA → LIBERO adapter](README.md#libero-adapter)).

`load_gem4_native_libero_policy` loads a LIBERO release of any suite, or a policy saved from one, the same way and
binds it to native LIBERO
([GEM-4-VLA → On native LIBERO](README.md#on-native-libero)). Its `Gem4ModelWorker` builds the forward's inputs from
the shared LIBERO payload with `build_gem4_libero_batch`, the worker's `build_batch`.

`load_smolvla_libero_policy` loads SmolVLA at its stored dtypes and binds it to native LIBERO
([SmolVLA → On native LIBERO](smolvla.md#on-native-libero)); its decisions record their paths in the store's tensors.

`load_libero_command_flow_expert` loads a saved expert of a family whose decisions write a command span first
(`is_command_flow_family`), binds it and builds its `CommandFlowModelWorker` over the family's observations, reading
spans in the family's tool-call syntax. `load_libero_flow_expert` refuses such an expert, and the command loader any
other.

Two runs of one cohort start from identical simulator states. NVIDIA EGL on two A100 nodes rendered a few pixels
of some frames one intensity level apart (about 0.01% of a 256×256 frame), so a policy can see slightly different
inputs across machines.

## Decision draws

`run_policy_episode` sends each decision to the worker under a `DecisionKey`: the episode id, the rollout index and
the decision index. `collect_rollouts` gives the `k`-th spec of an episode id rollout index `k`, counted in spec
order, so a group's members are told apart and a rerun of the same specs keys every decision alike.
`build_decision_generators` (`halo/robotics/rollouts/decision_draws.py`) seeds one generator per decision and stream.
Its seed is the leading 63 bits of the sha256 over `DECISION_DRAWS_VERSION`, the run seed, the key and the stream:

| Stream | Draws | Worker |
|---|---|---|
| `flow_noise` | the initial noise, then each transition's noise | `FlowModelWorker`, `CommandFlowModelWorker` |
| `span_tokens` | each sampled span token | `CommandFlowModelWorker`, or `CommandSpanModelWorker` at a positive temperature |
| `action_noise` | the Gaussian's noise | `Gem4ModelWorker` under a sampling `seed` |

A decision's draws therefore depend on nothing but the seed and its key. The batch it shares, its row, the arrival
order and the length of the other spans in its forward leave them unchanged. A padding row repeats the last decision's
key for its flow noise and keeps an empty command span. The flow samplers take one generator per row
(`halo/robotics/policies/distributions/row_draws.py`). A worker that keys its draws refuses a batch without keys, and
`resolve_draw_seed` names the seed each rollout records as `draws`. A session the pool restarts redraws the same
values. The update scores the recorded states and tokens and reads no key, so a rollout rescores alike with or without
`draws`.

For evaluation, a seed fixes every decision's draw. Two runs of one policy on one cohort under one seed repeat each
other, given the same frames and batch shape. Two policies, or two rounds' updates, run under one seed draw the same
noise at every decision of one key. Their comparison is paired: at a shared start, their first decisions differ by the
weights alone. A comparison across seeds measures the noise as well as the policies.

## Running it

`scripts/robocasa/collect_rollouts.py` (`halo run robocasa/collect-rollouts`) launches simulator servers with
`--sim-python`, or connects to running ones with `--sim-endpoints`. It runs seeded episodes, writes them to
`--store`, and prints one JSON line per episode and a summary with success rate and throughput:

```bash
python scripts/robocasa/collect_rollouts.py --policy gem4 --model <release or checkpoint> \
    --bounds-store <store> --bounds-manifest <manifests>/train.json \
    --sim-endpoints http://127.0.0.1:<port> --task CloseFridge --scene-split target \
    --episodes 2 --horizon 48 --executed-steps 8 --store <rollouts>
```

`--gem4-scene-camera` picks the scene camera a GEM-4 policy reads (`robot0_agentview_left` by default), and is
refused with a chat policy. `--gem4-adapter libero` runs the release through the
[LIBERO adapter](README.md#libero-adapter), whose section lists what the script refuses before loading it:

```bash
python scripts/robocasa/collect_rollouts.py --policy gem4 --gem4-adapter libero --model <release> \
    --cohort <cohort.json> --sim-endpoints <urls> --store <rollouts>
```

A run acts in the simulator whose server a `--cohort`'s identity names, else in the one serving `--scene-split`
(RoboCasa's splits or LIBERO's suites), and the policy acts through its binding there: chat on RoboCasa, SmolVLA and
saved flow experts on [halo-libero](libero-simulator.md), and GEM-4 on either, a
LIBERO release natively on LIBERO ([On native LIBERO](README.md#on-native-libero)) and through `--gem4-adapter` on
RoboCasa. A policy with no binding to the simulator, `--gem4-adapter` on LIBERO, and the binding's refusals stop the
run before the model loads:

```bash
python scripts/robocasa/collect_rollouts.py --policy gem4 --model <libero release dir> \
    --cohort <libero cohort.json> --sim-endpoints <urls> --store <rollouts>
```

`--policy flow_expert` runs a saved expert of any [LIBERO flow family](flow-expert.md#on-native-libero), named by
the directory it was saved to; its record names the family and the backbone, so `--revision` is refused. `--policy
smolvla` and `--policy flow_expert` need a sampler and a replanning period,
from its cohort or from `--flow-schedule` (`zero`, the native Euler
sampler, `sqrt_tau` or `sqrt_odds`, with `--flow-scale` and `--flow-steps`) and `--executed-steps`; the release
replans after every action. Without `--flow-steps` the schedule takes the checkpoint's own step count. `--seed`, which
it requires, seeds each decision's noise, so two collections of one cohort under one seed repeat each other
([Decision draws](#decision-draws)). A
temperature, GEM-4's bounds, a cohort frozen with a temperature or one of another simulator's episodes stop it before
the model loads:

```bash
python scripts/robocasa/collect_rollouts.py --policy smolvla --model HuggingFaceVLA/smolvla_libero \
    --cohort <libero cohort.json> --group-size 8 --seed 1 --sim-endpoints <urls> --store <rollouts>
```

`--policy command_flow_expert` runs a saved command flow expert the same way, its spans drawn at
`--command-temperature` (1.0 by default) and bounded by `--command-max-tokens` (by default the span bound its record
holds), recorded beside the schedule in each decision's sampling settings. A cohort that freezes no span settings takes
the flags'; one that freezes them refuses flags that differ. `--temperature`, a span bound past the record's, and the
`--command-*` flags on a policy that draws no command span stop the run before the model loads, as does an expert of the other kind under
either flow policy. The summary adds `command_valid_rate`, the share of sampled spans that parsed to a command,
`commands_per_episode`, the parsed ones, `chunks_per_command`, the decisions each parsed command ran, its own
included, and `replan_reasons`, how often each reason ended a command:

```bash
python scripts/robocasa/collect_rollouts.py --policy command_flow_expert --model <expert> \
    --cohort <libero cohort.json> --seed 1 --command-temperature 1.0 --sim-endpoints <urls> --store <rollouts>
```

`--policy command_teacher` loads the Phase-1 command expert's VLM and processor. Each decision renders the
checkpoint's scene and wrist frames, state and instruction. The VLM generates a command, and the
[LIBERO executor](vlm-conditioning.md#executing-commands) chooses the actions until the command completes, reaches
the checkpoint's step cap, or the episode ends. Leave `--executed-steps` unset for this policy.

```bash
python scripts/robocasa/collect_rollouts.py --policy command_teacher --model <phase-1 expert> \
    --task pick_up_the_alphabet_soup --scene-split libero_object --episodes 4 --seed 11 \
    --horizon 300 --sim-endpoints <urls> --store <teacher-store>
```

The teacher decodes greedily by default. A positive `--command-temperature` draws spans with the run's
`--seed`. Each decision records the unpadded prompt, command tokens, their sampling log-probabilities and the
executed actions. The summary counts every attempted episode. Successful trajectories reach the store as they finish,
and `manifests/train.json` pins this collection's successes for command flow SFT. Each collection takes a store
without a published training manifest.

On a GPU node, MuJoCo renders through NVIDIA EGL when the server runs with `MUJOCO_GL=egl`, on the GPU CUDA shows
it ([Render device](robocasa-simulator.md#render-device)).
