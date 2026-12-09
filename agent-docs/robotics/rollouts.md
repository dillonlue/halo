# Closed-loop rollouts

Evaluation, trajectory collection and RL run RoboCasa episodes through one loop, `run_policy_episode`
(`halo/robotics/rollouts/episode_runner.py`). Each decision:

1. The policy prepares the exact input from a `DecisionContext`, which carries the action that ran last: with
   `executed_steps` shorter than the chunk, that is not the chunk's last action, and a chat policy's robot tools
   expand under the gripper command it holds.
2. An inference worker answers it.
3. The policy interprets the answer.
4. The first `executed_steps` actions of the chunk run on the simulator.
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
  its [prompt version](chat-policies.md#prompt-format) from version 2 on.

An undecodable output is recorded with its reason and no actions, and the episode ends as `invalid_action`.
`RolloutSettings.max_policy_lag` raises `StalePolicyError` when a worker answers from weights older than the newest
version minus the lag.

## Inference workers

`halo/robotics/rollouts/policy_workers.py` holds one model per worker. Concurrent episodes each submit a
decision, and the worker runs what arrives within `batch_window_s`, up to `max_batch`, as one batch with one
sampling setting. An episode cancelled while its decision waits drops only its own answer.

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
  batch shape rounds the bf16 mean and an update rescores each sample at one shape. The worker's `numerics` (dtype,
  each tower's attention kernel, batch size, `fp32_action_decoder`, exploration standard deviation) go into every
  rollout's provenance as
  `inference`, and each sampled output names the policy's `PolicyFingerprints`
  ([RL → The policy update](rl.md#the-policy-update)).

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

Two runs of one cohort start from identical simulator states. NVIDIA EGL on two A100 nodes rendered a few pixels
of some frames one intensity level apart (about 0.01% of a 256×256 frame), so a policy can see slightly different
inputs across machines.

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

On a GPU node, MuJoCo renders through NVIDIA EGL when the server runs with `MUJOCO_GL=egl`, on the GPU CUDA shows
it ([Render device](robocasa-simulator.md#render-device)).
