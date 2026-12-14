# Robotics

Halo's robot post-training stores every episode as one versioned record, whatever produced it: a RoboCasa365
demonstration, a policy rollout, or a rollout with corrective feedback. SFT, RL and evaluation read the same
record, so a trajectory collected for evaluation can train a policy without conversion. The simulator runs in
its own environment behind an HTTP server: [RoboCasa simulator server](robocasa-simulator.md), and native LIBERO
behind the same server: [LIBERO simulator server](libero-simulator.md). Demonstrations
arrive through an export and an ingestion step: [RoboCasa demonstrations](demonstrations.md). Qwen3.5 and Ministral 3
act as [chat policies](chat-policies.md). They train with Halo's SFT path: [RoboCasa SFT](robocasa-sft.md). Every
policy acts on the simulator through one loop: [Closed-loop rollouts](rollouts.md). Corrections reach a policy as
[feedback](feedback.md). Policies are compared over matched [evaluation](evaluation.md) cohorts. Rollouts feed
[RL](rl.md). A flow policy's noisy denoising steps and their densities are the
[Flow-SDE action distributions](flow-sde.md), and SmolVLA is their reference [flow policy](smolvla.md). Backbones
with no flow head of their own share one [flow-matching action expert](flow-expert.md), which Ministral 3 and Neso-4B
drive through one [VLM conditioning adapter](vlm-conditioning.md). The RL combinations that train are registered as
[RL bindings](rl.md#rl-bindings) and tabled in [Robot-policy RL](../../human-docs/robot-rl.md#what-you-choose); a command
flow expert's tool-call tokens and flow transitions train together under
[joint token-and-flow GRPO](rl.md#joint-token-and-flow-grpo).

## Episode records

`halo/robotics/schema.py` defines the records as frozen dataclasses.

| Record | Holds |
|---|---|
| `EpisodeSpec` | task, scene split, seed, horizon, cameras and frame size; `scene` holds RoboCasa's `ep_meta` when an exact scene is rebuilt instead of drawn from the seed, and a recorded demonstration has a scene and no seed; `expected_scene` pins the entries a start must resolve to, such as a frozen cohort's layout and style, and `expected_initial_state_digest` the start digest it must reach |
| `RobotObservation` | the frames (as `ImageRef`s), the named state vectors in the simulator's own frames and order, and the instruction shown before step `step_index` |
| `ActionSpec` | the action vector the simulator executes: named components that tile it, bounds, control frequency |
| `PolicyOutput` | one policy call: the predicted action chunk, sampling settings, the trace of what it sampled ([Sampling traces](#sampling-traces)), the tool call a sampled command span parsed to, and whether it decoded to a valid action |
| `PolicyDecision` | a call made before a step: the digest of its exact input, the rendered prompt ids, the feedback it was shown, how many actions of its chunk ran, `command_from`, the earlier decision whose command span it carries, and `replan_reason`, why a decision sampling a new span ended the command before it |
| `FeedbackEvent` | a corrective instruction with its mode (`rule`, `vlm`, `self`, `oracle`), trigger, source, the steps it read and whether it used privileged simulator state |
| `RobotTransition` | one executed step: observation before it, executed action, native success after it, reward terms, and the decision and chunk offset that produced it |
| `RobotTrajectory` | the episode: source, spec, action spec, steps, decisions, feedback, final observation, termination, success, start digest and provenance |

Each record checks its invariants on construction, so a trajectory that loads is consistent:

- Steps are numbered from 0 in order and stay within the horizon, and every executed action is inside the `ActionSpec` bounds.
- `success` equals the native success the last step reported. A `demonstration` or `recovery_demonstration` must succeed; record a failed episode as a `policy_rollout`. A `primitive`, one scripted command run from a restored state ([Primitive commands](demonstrations.md#primitive-commands)), records no decision and need not succeed at the task.
- In a rollout, every step names a decision, and a decision's executed offsets 0 to `executed_steps - 1` run on consecutive steps starting at its own `step_index`.
- A decision conditions only on feedback issued at or before its step. `oracle` feedback is always `privileged`.
- A decision that carries a command names in `command_from` the latest earlier decision that sampled one and samples no
  token itself; every decision between that span and the next carries it. A span sampled while a command is in force
  names why it ended it in `replan_reason`, and no other decision names one.
- Reward terms live on the steps and feedback lives in its own list; feedback never writes a reward.
- A trajectory whose spec pins a start digest recorded that digest.

`initial_state_digest` is the start digest the simulator server reports: on RoboCasa, the sha256 of the
little-endian float64 `[time, qpos, qvel]` vector robosuite's `sim.get_state().flatten()` returns at the start. A
[snapshot](robocasa-simulator.md#reproducibility) carries another digest, over MuJoCo's integration state
(`mjSTATE_INTEGRATION`), a different vector, so the two digests of one state differ. Only the start digest pins an
episode or a group.

### Sampling traces

An output records the trace of the one distribution it sampled from, and a record holding fields of two traces
raises on construction and on read. The one pair it holds is a command span's tokens beside the flow path sampled
under it, with `command`, the tool call the span parsed to (`{"reasoning", "name", "arguments"}`), which only that
pair holds. `PolicyOutput.trace_kind` names the likelihood an output carries:

| `trace_kind` | Fields | Recorded by |
|---|---|---|
| `categorical` | `token_ids`, `token_logprobs` (and the decision's `prompt_token_ids`), with a command's `flow_trace` under the `zero` schedule | chat policies, and a command span that parsed to no command or sampled its path under the `zero` schedule |
| `gaussian` | `policy_actions`, the chunk as sampled in the policy's normalized space, and `action_log_probs`, the log-density of each element | GEM-4 at a temperature above 0 |
| `flow_sde` | `flow_trace`, a `FlowSdeTraceRecord` | a flow-matching policy under a stochastic schedule, and a decision carrying a command |
| `command_flow` | `token_ids`, `token_logprobs`, `text`, `command` and `flow_trace` | a [command flow expert](vlm-conditioning.md#command-decisions-on-native-libero)'s planning decision under a stochastic schedule |
| `deterministic` | none, or `policy_actions` alone, or a `flow_trace` under the `zero` schedule, which records no densities | a mean or noise-free decode |

A `FlowSdeTraceRecord` stores one row `b` of an in-memory [`FlowSdeTrace`](flow-sde.md#traces), one decision, and
names each float32 tensor in the store by `TensorRef` (digest, dtype, shape) rather than inlining it:

| Field | Shape | From the in-memory trace |
|---|---|---|
| `states` | `[K + 1, chunk, width]`, x_0 the initial noise, x_K the normalized chunk | `states[b]` of `[B, K + 1, chunk, width]` |
| `times` | `[K + 1]`, tau from noise (1) to action (0) | `times` |
| `diffusion` | `[K]`, each transition's g_k | `diffusion` |
| `log_densities` | `[K]`, each transition's behavior log-density summed over the latent; none under `zero` | `log_densities[b]` of `[B, K]` |

`schedule_kind` (`FlowSdeKind`) and `schedule_fingerprint`, the `FlowSdeSchedule`'s, name the schedule, and the first
`action_dim` entries of the latent's last axis are the policy's action, the rest padding. The record checks the
shapes agree with K and that only the `zero` schedule leaves out densities.
`PolicyOutput.fingerprints`, a `PolicyFingerprints`, holds the sha256 of the checkpoint, the processor and the
normalization statistics an output was sampled with. Any output may carry it, and every flow output does. The sampling
settings stay in `sampling`.

## JSON envelope and versions

`to_json_dict` wraps a record as `{"schema_version": "1.5", "type": "<Record>", "data": {...}}`, and
`from_json_dict` reads it back. A reader accepts its own major version at an equal or older minor, and raises on
a newer one, an unknown or missing field, or a value of the wrong type. `to_json_dict` makes the same checks
against each field's annotation, so a record holding a value the reader would refuse (a float in an `int` field, an
integer in a `bool` field, a string outside a `Literal`) raises on write instead of leaving the immutable store a
file it cannot read. Version 1.1 added `PolicyOutput.policy_actions`: a denormalization is not invertible on a
dimension the demonstrations hold constant, so a continuous policy's sample is kept in its own action space for the
trainer to rescore. Version 1.2 added `EpisodeSpec.expected_scene`, the scene a
[frozen cohort](evaluation.md#cohorts)'s episode must resolve. Version 1.3 added `TensorRef`, `FlowSdeTraceRecord` and
`PolicyFingerprints`, `PolicyOutput.flow_trace` and `.fingerprints`, and `EpisodeSpec.expected_initial_state_digest`.
Version 1.4 added `PolicyOutput.command`, `PolicyDecision.command_from` and `PolicyDecision.replan_reason`: an output holding a command span beside its
flow path always holds `command`, so its record is written at 1.4 and a 1.3 reader asks for a newer Halo instead of
refusing the pair of traces. Version 1.5 added the trajectory source `primitive`: a value a later version adds to a
field's `Literal` names its version as a field does, so a primitive's record is written at 1.5 and a 1.4 reader asks for
a newer Halo. Numbers round-trip bit for bit, including float32 values widened to float64. NaN and infinity are refused on write.
A `float` field holding an integer is written as a float, so a record read back writes the same bytes whether its
producer passed `20` or `20.0`.

Every field up to 1.2 is written whatever it holds. A field added from 1.3 on is left out while it holds its default,
and the envelope names the oldest version that declares every field written, 1.2 at the least. A record that sets no
1.3 field therefore writes the bytes 1.2 wrote: a frozen cohort's digest, which covers the re-encoded record, still
matches, a stored trajectory rewritten under its id is no change, and a 1.2 reader reads it. A reader refuses a
record holding a field or record type newer than its envelope's version, which no writer produces.

## Stores and manifests

`halo/robotics/artifacts.py` stores episodes by content:

- `ImageStore` names a frame by the sha256 of its shape and uint8 pixels and keeps it as lossless PNG. Reading
  re-hashes the decoded pixels, so a changed or swapped file raises instead of feeding a policy the wrong frame.
  A frame file another writer stored first stays, whatever its PNG bytes, since the name covers the pixels.
- `TensorStore` keeps each tensor of a sampling trace as a one-tensor safetensors file, named by the sha256 of its
  dtype, shape and little-endian bytes. It stores float32 and float64 tensors of finite values, and equal tensors
  give equal files. Reading re-hashes the tensor and checks the dtype and shape the `TensorRef` states, so a changed
  or swapped file raises.
- `TrajectoryStore` writes one canonical JSON file per trajectory beside its `images/` and `tensors/` stores. It
  refuses a trajectory whose frames or tensors are not stored, and rewriting an id with different content raises.
  A record is published with a hard link, which never replaces a file, so of two writers racing on a new id the second
  compares against the first.
- A trajectory's `trajectory_identity` (`artifacts.py`) is the sha256 of its canonical record without its id: the
  episode spec and start digest, each decision's input digest, policy version, fingerprints, sampling settings and
  sample (a flow decision's initial noise among it), and every step. A copy under another id shares it, while two
  draws from one start differ in their samples. Two token draws can match token for token, and the record keeps no
  noise that tells them apart, so a trajectory holding a `categorical` decision keeps its id in its identity. Each
  write claims the identity under `identities/` (a file naming the trajectory id), and writing a rollout the store
  already holds under another id raises. A write that fails releases its claim. A trajectory written before the
  claims existed is not compared.
- `ArtifactManifest` lists files by path, size and sha256; its `digest` names the whole list. `verify_manifest`
  raises when a listed file is missing or changed, so a split manifest recorded in a config pins every byte the
  run reads. An entry keeps the path it was given, so a symbolic link is pinned by the bytes it names, and a path
  that leaves the root, by `..` or a link, is refused.

## GEM-4-VLA policy

`halo/robotics/policies/gem4/` ports GEM-4-VLA (`takaki-maeda-99/GEM-4-VLA@d933f9d4`) onto Halo's transformers
and loads its LIBERO-Object release, `takaki99/GEM-4-FT-libero-object@2514a287`, a raw `model.pt` of 5.85B bf16
parameters with unmerged LoRA. `Gem4Policy` is a `PreTrainedModel`; its shard units are `Gem4HeadBlock`,
`Gemma4TextDecoderLayer` and `SiglipEncoderLayer`.

The forward reads both cameras through SigLIP-so400m and builds one 631-token Gemma-4-E2B sequence:

```text
[BOS | soft prompt x32 | scene x256 | prompt x20 | wrist x256 | proprio x1 | action queries x64 | EOS]
```

Each block except the prompt holds projected embeddings in place of `<unused>` placeholder ids, and the per-layer
embeddings still read those ids. The prompt is `What action should the robot take to {instruction}?`, right-padded
to 20 tokens with no special tokens (`processing.py`). A prompt that renders longer keeps its first 20 tokens, every
one attended, as upstream's tokenizer truncates it in training and evaluation, and the first cut of each instruction
logs a warning with both lengths. RoboCasa's "Pick the bell pepper from the counter and place it in the sink."
renders to 21 Gemma tokens and loses its closing `.?`. Gemma attends causally over the whole sequence, padded prompt
positions included, as upstream trained it. The action head runs 18 MLP-ResNet blocks, block `i` reading Gemma hidden state `2i + 1`. Each
block attends jointly over the action positions, Gemma's states at the action queries, the task tokens (scene,
wrist, proprio, prompt, with prompt padding masked) and the soft prompt. A per-domain decoder then maps the head's
output to an 8x7 chunk of normalized actions.

### Loading the release

`load_release` builds the config from `meta.json` and refuses any upstream setting other than the ported
architecture. It maps `model.pt` key by key, memory-mapped, and raises with the key lists when a release tensor
goes unconsumed or a port tensor stays unfilled. Only `action_distribution.*` and `extra_action_decoder.*` keep
their initialization.

- SigLIP is transformers' `SiglipVisionModel` with timm's keys remapped: the packed `qkv` split into three, the
  attention pool into the MAP head. It runs exact GELU, timm's activation, not the hub config's tanh form, and
  hands the projectors hidden state `-2`, the output of timm's second-to-last block. The last block and the head
  load and go unused, as upstream's do.
- LoRA (`r=64`, `alpha=128`) merges on load as `W + 2 B A` in fp32, rounded once to the policy's dtype.
- Upstream casts its whole policy to bf16, buffers included, to train and to serve. Its weights learned Gemma's
  RoPE at bf16-rounded frequencies and a head RoPE whose positions past 256 round in bf16. `load_release` casts the
  same way, and the head builds its tables in the compute dtype. Those frequencies are non-persistent buffers: no
  checkpoint holds them and every load rebuilds them in fp32. `load_saved_policy` reloads a `save_pretrained`
  directory with the same cast; a bare `Gem4Policy.from_pretrained` leaves them in fp32.

### Parity with upstream

`tests/gpu/models/test_gem4_upstream_parity.py` holds the port to upstream's own forward on two LIBERO samples
(`domain_id` 11). The batch and upstream's outputs come from `tests/gpu/models/gem4_upstream_reference.py`, run in
upstream's pinned environment (Python 3.10, torch 2.7.1, transformers 5.8.1, timm 1.0.27, peft 0.19.1), and the
`HALO_TEST_GEM4_REFERENCE` knob names that file. Prompt tokens, frame transform and normalization match upstream
exactly, and so do the SigLIP features in fp32.

On one H200, the 2x8x7 normalized actions agree to 8.7e-6 in fp32 and the masked L1 loss to 1e-7. In bf16
they agree to 0.020, inside the 0.043 that merging LoRA into bf16 weights moves upstream's own actions. The bf16
check holds the port to that spread, read from the same reference file.

### RoboCasa domain

`robocasa.py` holds PandaOmron's layout. `resize_domains(14)` appends RoboCasa's row (`ROBOCASA_DOMAIN_ID` 13) to
the scene, wrist and proprio projectors, the arm decoder and the soft prompts. It keeps the release's 13 rows bit
for bit and starts the new one as upstream starts a domain. It replaces the tables, so run it before sharding or
building the optimizer.

- Action: the head's input width fixes the arm decoder at 7 dimensions. `extra_action_dim=5` adds a GELU MLP from
  the head's output for base motion, torso and control mode. The two decoders concatenate in RoboCasa's env order,
  `[eef_pos 0:3, eef_axis_angle 3:6, gripper 6, base 7:10, torso 10, mode 11]`. BOUNDS_Q99 normalizes all but the
  gripper and mode commands (`PANDA_OMRON_ACTION_NORMALIZED`).
- Proprio: `panda_omron_proprio` cuts the 16-D state to LIBERO's 8-D layout, `[eef_pos_rel, axis-angle of
  eef_quat_rel, gripper_qpos]`, the proprio projector's input width. RoboCasa's projector row starts random like the
  other new rows, so it learns this mapping from RoboCasa data. The base pose is left out.
- Normalization: `compute_bounds_q99` takes each dimension's 1st and 99th percentile over the dataset;
  `normalize` maps that range onto [-1, 1] and clips, `denormalize` inverts it. These two live in
  `halo/robotics/policies/normalization.py`, which the [VLM conditioning adapter](vlm-conditioning.md) shares.

### LIBERO adapter

`libero.py` runs the release as LIBERO-Object trained it, on PandaOmron held as a fixed arm, with no training
(`collect_rollouts.py --gem4-adapter libero`). `Gem4LiberoPolicy` subclasses `Gem4RobotPolicy` and overrides only the
proprio, the instruction, the frame conversion, the action mapping and what an output keeps of its sample.
`load_gem4_libero_policy` loads the release ungrown, with 13 domain rows and no extra decoder, on the domain row (11)
and BOUNDS_Q99 statistics its `meta.json` names, which `LiberoRelease` (`release.py`) reads with the suite the
release was fine-tuned on. Before any weight loads, it refuses a directory that does not hold `meta.json` beside
`model.pt`, and `Gem4LiberoPolicy` refuses a release of another suite than LIBERO-Object, whose arena places the base
elsewhere. Each convention comes from upstream's LIBERO evaluation, LIBERO on robosuite 1.4 and RoboCasa 1.0.1 on
robosuite 1.5.2:

| Convention | LIBERO-Object | PandaOmron in RoboCasa | Adapter |
|---|---|---|---|
| Arm deltas | OSC_POSE, 0.05 m and 0.5 rad per unit, in the world frame of a base at (-0.6, 0, 0) with no rotation | Same scales, in the arm's base frame (`input_ref_frame: base`) | Copied: a LIBERO delta is a base-frame delta whatever the base's yaw in the kitchen |
| Gripper | The release outputs 1 open, 0 closed; command -1 opens, +1 closes | Same command | -1 above 0.5, else +1, as upstream |
| Base, torso, mode | None | Dimensions 7 to 11 | `PANDA_OMRON_HOLD_BASE`: zero base velocity, zero torso delta, arm mode -1 |
| Proprio | eef position in the world, axis-angle of the eef body quaternion, two finger joints | eef pose relative to the base centre, quaternion with w >= 0 | Position plus (-0.6, 0, 0); quaternion signed to x >= 0, LIBERO's sign for a downward gripper |
| Frames | MuJoCo's bottom-up render rotated 180 degrees, resized to 224 before SigLIP's transform | Stored top-down | Wrist mirrored left to right; scene turned to `--gem4-scene-orientation`; both resized to 224 first |
| Prompt | No trailing period | Ends in a period | One trailing period removed |

The scene orientation's default, `mirror`, reproduces upstream's pixels. LIBERO's agent view faces the robot, while
every PandaOmron camera looks forward from behind the arm, so mirrored scene frames reverse both image axes against
the robot's frame. `none` keeps the stored frame, which agrees left to right. `raw` restores the bottom-up rows,
which agree on both axes but show the kitchen upside down. Each rollout's `embodiment_adapter` provenance records the
orientation, cameras and domain row.

The adapter decodes the mean chunk only and records no `policy_actions`: a sampled chunk's densities are over LIBERO's
7-D action, which no RoboCasa update rescores. Before the model loads, `collect_rollouts.py` refuses the adapter
beside a bounds flag (`--gem4-bounds`, `--bounds-store`, `--bounds-manifest`), on a directory other than the
release, with a `--revision`, above temperature 0, and with a GEM-4 camera some episode does not render.

Gaps the adapter leaves open:

- The release never saw a kitchen, PandaOmron's cameras or its tasks.
- PandaOmron starts with the gripper 0.24 m ahead of its base and 0.59 m above it (the diagnostic cohort's
  CloseCabinet start), outside LIBERO-Object's 1st to 99th percentiles (0.45 to 0.69 m ahead, 0.01 to 0.34 m above),
  so the proprio's x and z clip to -1 and +1 there.
- robosuite 1.5 moves the gripper command 0.2 per step, where LIBERO's robosuite 1.4 moved it 0.01 per 2 ms
  substep, 0.25 per step.

`scripts/robocasa/check_libero_adapter.py` checks the arm, base and gripper motion on a live simulator.

### On native LIBERO

A LIBERO release runs on [native LIBERO](libero-simulator.md), the robot it was fine-tuned on, with no adapter:
`collect_rollouts.py --policy gem4` on a LIBERO cohort or `--scene-split`. `Gem4NativeLiberoPolicy`
(`native_libero.py`) is a `LiberoPolicyBase`, so its payload is the shared LIBERO decision
([Policies on native LIBERO](libero-simulator.md#policies-on-native-libero)), and adds GEM-4's preprocessing and
decoding, as upstream's evaluation (`LIBEROSimRobot` and `XVLAAdapterPolicy`) does:

- Frames: the scene input reads `agentview` and the wrist input `robot0_eye_in_hand`, each mirrored from the stored
  frame, resized to 224 (`LIBERO_FRAME_SIZE`, the release's RLDS training frames) and through SigLIP's transform.
- State: `lerobot_libero_state`, the served world-frame eef position with no offset, then BOUNDS_Q99 with the release's
  proprio statistics.
- Instruction: the benchmark's language as the server reports it.
- Action: the release's 8-step chunk denormalized with its action statistics, the gripper turned into LIBERO's
  command by `libero_gripper_command`. Upstream runs each chunk whole before it decides again, as a cohort frozen with
  `--executed-steps 8`, the release's `action_chunk_len`, or none does.
- Sampling: temperature is a mode, as on RoboCasa's row ([RL → Exploration](rl.md#exploration)): 0 decodes the mean
  chunk, as upstream's evaluation does, and 1 draws from the Gaussian at the exploration standard deviation
  `--gem4-action-std` sets, every sampling forward at `--gem4-batch-size` rows. A draw keeps `policy_actions`, their
  per-element log-densities and the release's `gem4_fingerprints`, and every rollout the worker's `gem4_numerics`.
  `gem4_update_rows` rebuilds a decision's LIBERO payload, and `Gem4UpdateCollator` with `build_batch` set to the
  binding's `build_gem4_libero_batch` collates it as the worker built it, so `Gem4GaussianEvaluator` scores a draw at
  log-ratio 0 against the behavior densities. The LIBERO adapter on RoboCasa still decodes the mean chunk only.

`LiberoRelease` reads any LIBERO suite's release and refuses one whose `meta.json` names another data layout than one
suite's `libero_rlds` set (its two cameras, 8-D state and 7-D action). `load_gem4_native_libero_policy` loads the
release as released, behind a `Gem4ModelWorker` whose batch builder is `build_gem4_libero_batch`, on the domain row
its `meta.json` names: 11 for LIBERO-Object, 12 for LIBERO-Spatial. Loading gives the release's config
`Gem4Config.libero_release`, its suite, row and statistics blocks, so a policy saved after an update carries them,
and the loader reloads it on the same row and statistics (`load_native_libero_gem4` in `checkpoints.py`). A saved
policy whose config carries none is refused by name, and a directory that is neither a release nor a saved policy,
before any weight loads. A release run on another suite's scenes is a
transfer test: the `embodiment_adapter` every rollout records names the release's suite (`release_suite`) beside the
scene the server reports, and the [report](evaluation.md#cohorts) labels the run.

`tests/gpu/models/gem4_libero_upstream_reference.py` runs upstream's evaluation (`LIBEROSimRobot._wrap_obs` and
`XVLAAdapterPolicy`, a stub forward answering a fixed normalized chunk) in its pinned environment on states native
LIBERO served, or the release's own forward with `--forward`. With `--synthetic` it wrote the fixture
`tests/common/gem4_libero_upstream_reference.json`, which `tests/cpu/robotics/test_gem4_native_libero.py` holds the
binding to: the state to an fp32 ulp, the normalized state, the instruction passed unchanged, the domain row, each
frame's pixels pooled over a 4x4 grid, and the decoded chunk bit for bit. On LIBERO-Object's release, at four
LIBERO-Spatial starts and one LIBERO-Object start with their recorded frames, the binding matches upstream's
evaluation:

| Input or output | Binding against upstream |
|---|---|
| Prompt ids and mask (Gemma-4's tokenizer), domain row | equal |
| State | equal, but for one fp32 ulp (2.4e-7) on 3 of 40 values: lerobot's axis-angle rounds in another order than the robosuite formula upstream copies |
| Normalized state | within 9.5e-7 |
| SigLIP pixels of both frames, every value | within 4.8e-7 |
| A normalized chunk decoded to LIBERO actions | bit for bit |

Upstream's GEM-4 evaluation configs stop an episode at 210 steps on LIBERO-Object, LIBERO-Spatial and LIBERO-Goal (520
on LIBERO-10). Halo's LIBERO cohorts take the native horizons (280, 220, 300, 520), so a success rate at them is not
upstream's protocol; `--horizons` freezes 210.

At those starts, native LIBERO's first observation matches the nearest LeRobot demonstration of the same task: the
stored agent-view frames differ by 5.1 to 5.2 intensity levels on average, against 40 to 51 for one mirrored and 55 to
74 for the other turns, and the eef pose agrees to 10 mm and 0.005 rad, with the gripper open after the server's settle
steps. The nearest demonstration is picked by its first frame, and the datasets record no init state.

### Stochastic head

`StateIndependentGaussian` holds one log standard deviation per action dimension (`action_std_init`, 0.1 in
normalized units), which RL holds at a configured exploration standard deviation (`Gem4Policy.set_action_std`,
[RL → Exploration](rl.md#exploration)). The forward returns the regressed mean by default. With `sample=True` it also returns a draw,
detached, and its per-element log-densities, whose gradient reaches the mean and the log standard deviation. With `actions`, it returns their log-densities beside the masked L1 loss.
Densities are computed in fp32 whatever the policy's dtype (`gaussian_log_density`). Every output also carries
`action_log_std`, the fp32 log standard deviation computed in the forward, so a trainer scores a recorded sample
against `mean_actions` outside a sharded forward. `Gem4Config.fp32_action_decoder` runs the action decoders on fp32
inputs and fp32 copies of their weights, which leaves the mean without bf16 rounding; it is off by default, as the
release ran.

### Flow-matching expert

A LIBERO release also drives the shared [flow-matching expert](flow-expert.md), beside its regression head and
Gaussian, which stay unchanged. `Gem4Policy.encode_sequence` runs the towers, projectors and Gemma once, and
`action_head_states` runs the head over that sequence, so the regression forward and the expert read one encoding.
`Gem4ConditioningAdapter` (`flow_expert.py`) hands the expert:

- Gemma's hidden state `feature_layer` (0 is the embedding output) at the soft prompt, scene, prompt, wrist, proprio
  and action-query positions, prompt padding masked, then, with `action_head_features`, the head's output, one token
  per chunk step. Each token is scaled to unit RMS in fp32: the release's per-token RMS spans five orders of
  magnitude at the embedding output.
- The state twice. The backbone reads it under the release's statistics on the release's own domain row, as it was
  fine-tuned (`proprio`). The expert reads it under the bounds of its training demonstrations (`expert_proprio`),
  and denoises actions under them too. A LIBERO-Spatial state clips under LIBERO-Object's statistics, and the
  expert's bounds cover both suites.

The conditioning is the same whether or not the backbone trains: the head reads contiguous copies of Gemma's states
and draws no input noise. `build_gem4_flow_observations` builds the tensors from LIBERO's shared payload, for a
training row and a rollout decision alike.

`Gem4LiberoFlowFamily` (`flow_libero.py`) is the `gem4` [LIBERO flow family](flow-expert.md#on-native-libero):

- `build_policy` loads the release `model_name_or_path` names, a release directory or a Hub repo at
  `model_revision`, frozen at the run dtype under `attn_implementation`. The expert reads the hidden state after the
  last layer that computes its own keys and values (`num_hidden_layers - num_kv_shared_layers`, 15 of Gemma-4-E2B's
  35) joined by the head's output, and normalizes with the train splits' `libero_demonstration_bounds`. On 800 steps
  of LIBERO-Object windows that reading reached a held-out flow-matching loss of 0.139, against 0.19 to 0.21 for
  layer 15 alone, layer 3 or layer 35. Every row runs on the release's domain row, 11 for LIBERO-Object's, the
  LIBERO-Spatial demonstrations included.
- `save_gem4_flow_expert` records the release (name, revision, sha256 of `model.pt`), its suite, domain row and
  statistics, the read layer, whether the head's output joins, the sha256 of the tokenizer's state, the expert's
  bounds, and the dtype and per-tower attention the release loaded with. It refuses a policy whose backbone trains.
  `load_gem4_flow_expert` refuses, naming the keys, a release, tokenizer, dtype or attention the record does not
  name. The family's `load` reloads the release the record names at its dtype and attention.
- `Gem4FlowLiberoPolicy` binds the expert to native LIBERO on `LiberoFlowPolicyBase`. Its embodiment adds the action
  path, the release's suite and domain row and the frame size to the shared conversion. `gem4_flow_libero_fingerprints`
  hash the expert's files beside the release's identity, the inputs (tokenizer, read layer, head output, domain row,
  embodiment) and both sets of statistics, and `gem4_flow_numerics` is the two towers' `flow_expert_numerics`.

`examples/sft/libero/gem4-object-libero-flow.yaml` trains it over LIBERO-Object's release with `flow_family: gem4`.
`tests/cpu/robotics/test_gem4_flow_expert.py` holds the adapter, the save and the refusals. `test_gem4_flow_libero.py`
covers the binding, a stochastic decision rescored to ratio 1 through the update rows, and the script's SFT run on two
suites, its resume and the rollout loader's reload.
