# SmolVLA policy

`halo/robotics/policies/smolvla/` ports SmolVLA from lerobot v0.6.0 (`30da8e68`) onto Halo's transformers. It loads
the LIBERO release, `HuggingFaceVLA/smolvla_libero@6721902b`: 605M parameters, a SmolVLM2-500M prefix and a flow
expert that predicts a 50-step chunk of 7-D actions, padded to 32. It is the reference policy of the
[Flow-SDE action distributions](flow-sde.md): its velocity drives the Flow-SDE sampler unchanged. It acts on
[native LIBERO](libero-simulator.md) through Halo's [rollout loop](rollouts.md) ([On native LIBERO](#on-native-libero)).

## Velocity interface

`SmolVLAPolicy` exposes the three calls of the [`FlowPolicy` interface](flow-expert.md#the-flowpolicy-interface),
and the critic's call beside them:

| Call | Takes | Returns |
|---|---|---|
| `encode_observation(observations)` | the observation tensors `build_smolvla_inputs` returns | `SmolVLAConditioning`: the prefix's pad mask `[B, P]`, each of the 32 text layers' keys, after RoPE, and values `[B, P, 5, 64]`, and the last text layer's hidden states `[B, P, 960]` |
| `state_values(conditioning)` | a conditioning | the value head's fp32 values `[B]` |
| `velocity(noisy_actions, timesteps, conditioning)` | `[B, 50, 32]` states and fp32 times `[B]` | the fp32 velocity `[B, 50, 32]` |
| `decode_actions(normalized_actions)` | a denoised chunk `[B, T, 32]` | the robot's fp32 actions `[B, T, 7]` |

SmolVLA's time convention is Halo's: τ=1 is noise, τ=0 the action, `x_τ = τ·ε + (1-τ)·a` and `v = ε - a`, so the
adapter converts nothing. The native sampler, 10 deterministic Euler steps, is `config.native_schedule`, the `zero`
schedule over `num_steps`.

```python
policy = load_release(device="cuda")
inputs = build_smolvla_inputs(load_smolvla_tokenizer(), policy.config, [agentview, wrist], states, instructions)
with torch.no_grad():
    conditioning = policy.encode_observation(inputs)
    trace = sample_flow_trace(lambda x, tau: policy.velocity(x, tau, conditioning), schedule, noise, generator)
actions = policy.decode_actions(trace.states[:, -1])
```

Both model calls run as calls of the module (`self(...)`), so FSDP2's hooks unshard and reshard around each one. The
forward also takes an observation and noisy actions in one call.

`velocity` takes fp32 noisy actions and times and raises on any other dtype: bf16 rounds τ=0.7 to 0.6992, which turns
the time embedding's fastest feature by 1.2 rad. Halo's FSDP2 wrap casts every forward input to its compute dtype
unless a layer class declares an fp32 input. The first layer of each stack takes an fp32 hidden state, so
`SmolVLADecoderLayer` declares `_fp32_interlayer_residual`, and the wrap leaves its cast off for the whole policy.

A decision encodes its prefix once, and each of its velocity calls reads the same conditioning without changing it.
The state enters the prefix through `state_proj`, which lerobot trains (`train_state_proj`), so the keys and values
depend on trainable weights. A grad-enabled velocity call therefore refuses a conditioning encoded without grad while
any prefix parameter trains: rescoring after an update encodes again under grad. The conditioning records the grad
mode its prefix ran in (`encoded_with_grad`), and that mode decides, since no key reads the last text layer beyond
its input norm and key projection: a run training only the rest of that layer encodes keys that need no grad. With the
whole prefix frozen, a sampling-time conditioning stays valid for rescoring.

The release has no value head. `attach_value_head()` adds the [shared critic](flow-expert.md#state-values), 1.64M
parameters over the mean of the last text layer's hidden states, in fp32 beside the release's fp32 action head; its
config fields are `value_head`, `value_head_widths` and `detach_critic_input`. The expert never reads those hidden
states, so neither the head nor the extra conditioning field moves a velocity.

## Model

The prefix embeds each camera through SmolVLM2's vision tower (SDPA) and its pixel-shuffle connector: 64 tokens per
frame, scaled by √960 in their own dtype. The instruction's embeddings follow, scaled by √960 in Python float, then one
state token. Image and instruction tokens attend among themselves; the state token attends to them all and nothing
attends to it. On LIBERO the prefix holds 141 tokens: two frames, a 12-token instruction and the state.

The expert has 32 Llama layers of width 480, one per text layer. Even layers attend to the prefix's keys and values
followed by their own; odd layers cross-attend to the prefix alone, through their own key and value projections.
Chunk tokens attend causally among themselves and sit at the positions after the prefix's tokens. They read the time
through a sine-cosine embedding (periods 0.004 to 4.0, in float64) that a two-layer MLP mixes with the action.
RoPE uses lerobot's wavelength 10,000, not the text config's `rope_theta`.

The release stores the trunk and expert in bf16 and the state, action and time projections and the cross-attention
key and value projections in fp32. Attention scores and softmax run in fp32, and the velocity leaves `action_out_proj`
in fp32.

## Inputs

`processing.py` prepares inputs as lerobot does:

- Frames: uint8 `[B, H, W, 3]` to fp32 `[B, 3, H, W]` in [0, 1], resized bilinearly to 512 with top-left zero padding,
  then mapped to [-1, 1]. LIBERO's 256-pixel frames need no padding. The 180-degree turn lerobot's LIBERO environment
  applies belongs to the [LIBERO binding](#on-native-libero).
- Instruction: a trailing newline, then SmolVLM2's tokenizer at the pinned `4cde9d20`, up to 48 tokens, right-padded
  to the longest.
- State: the 8-D LIBERO state, `(x - mean)/(std + 1e-8)`, zero-padded to 32. Actions unnormalize as `x·std + mean`.

The statistics come from the release's normalizer state file into `SmolVLAConfig.state_stats` and `action_stats`.

## Loading the release

`load_release` builds the config from the release's `config.json`, its two processor pipelines and the normalizer's
statistics. It refuses any setting naming another architecture or processing: image special tokens, prefix padding,
empty cameras, ALOHA adapters, AMP, PEFT, real-time chunking, `torch.compile`, other tokenizer settings, a processor
float cast, unequal normalizer and unnormalizer statistics. A field lerobot writes when it saves a policy again passes
at the value the port implements, and a missing field raises with its name.

It reads the VLM's config and tokenizer at `4cde9d20` and never its 2.03 GB of weights, since the release's 788 tensors
replace every one of them. Each tensor lands under its port name at its stored dtype unless `dtype` casts them all. The
language-model head and the text model's final norm, which lerobot loads and never reads, stay out. A key left over on
either side raises with the key lists. Each tensor is copied into its own allocation: safetensors returns CPU tensors
as unaligned views of the file, on which MKL rounds differently than on lerobot's copies. The load pins fp32
matmuls to full precision.

`load_saved_policy` reloads a `save_pretrained` directory at the dtypes it was saved in, its value head included;
`from_pretrained` would load the whole policy at one dtype.

## On native LIBERO

`SmolVLALiberoPolicy` (`libero.py`) runs the policy on the [native LIBERO server](libero-simulator.md) through the
[shared LIBERO conversion](libero-simulator.md#policies-on-native-libero), as lerobot v0.6.0's LIBERO environment feeds
it: the frames turned 180 degrees from MuJoCo's render, lerobot's 8-D state and the benchmark's instruction. What it
adds is SmolVLA's own:

- Cameras: `image` reads the scene camera (`agentview`) and `image2` the wrist camera (`robot0_eye_in_hand`).
- Inputs: the frames, state and instruction go through SmolVLA's processing, the instruction padded to a fixed
  length (below).
- Action: the whole decoded chunk of 50 LIBERO actions, recorded unclipped; the rollout clips what it executes.

 From the raw observations of the three
[parity references](#parity-with-lerobot), the binding rebuilds lerobot's tokens, frames in [0, 1] and
normalized state bit for bit on an H200 node. On an AMD EPYC 9654 host the axis-angle after 10 and 50 actions is one
fp32 ulp off, and lerobot's own function computes the same there.

`FlowModelWorker` ([Inference workers](rollouts.md#inference-workers)) samples a batch of decisions with one prefix
and one velocity call per denoising step. Every forward holds the worker's `max_batch` rows, and the binding pads
every instruction to `tokenizer_max_length` (48), lerobot's `pad_language_to: max_length`, so a decision's prefix
does not depend on the other rows of its batch. A padded token is masked out of every attention. Each rollout records
`smolvla_numerics` as its `inference` provenance: `dtype`, `attn_implementation` (`vision`), `batch_size`,
`instruction_length`, `parameter_dtypes` (the parameter count of each dtype, which tells the release's bf16 trunk and
fp32 projections from a policy cast whole), `float32_matmul_precision` and `cudnn_allow_tf32`. Each decision records its path in the trajectory store's `TensorStore` as a
`FlowSdeTraceRecord` with `PolicyFingerprints`. Under the `zero` schedule the path holds no densities and the
decision's `trace_kind` is `deterministic`; under `sqrt_tau` or `sqrt_odds` every transition's behavior log-density is
recorded and `flow_update_rows` reads the decision back. `build_libero_fingerprints` hashes the checkpoint's
`model.safetensors` and `config.json`, how the binding builds its inputs (the pinned tokenizer, the processing fields of
the config and the embodiment, its cameras in order) and the MEAN_STD statistics. A trainer that loads the same checkpoint computes the same three, and `evaluate_flow_rows`
refuses a decision sampled with others.

`load_smolvla_checkpoint` loads the release by its Hub id at the pinned revision, a release directory, or a
`save_pretrained` directory, and returns the directory it read; another Hub id is refused as one.
`get_native_num_steps` reads the step count of a checkpoint's native sampler from its `config.json` before any weight
loads. `load_smolvla_libero_policy` pairs the policy with
its worker, which waits up to 0.1 s to fill a batch.

### Closed loop on LIBERO-Object

The 50 episodes of lerobot's own evaluation of this release (10 tasks at init states 0 to 4), the
[frozen cohort](evaluation.md#libero-cohorts) `libero-object-smolvla-ode-10x5`, ran through Halo with the `zero` schedule over 10 steps, one action per decision and a 280-step horizon. The release
solved 45 of 50, 90.0% (Wilson 95% [78.6, 95.7]). lerobot v0.6.0 solved 47 of the same episodes, 94.0% ([83.8,
97.9]), and each rate lies inside the other's interval:

| Episodes | Count |
|---|---|
| Both solve | 43 |
| Only lerobot solves | 4: bbq sauce 0, butter 2, milk 1, tomato sauce 2 |
| Only Halo solves | 2: milk 2, salad dressing 4 |
| Neither solves | 1: cream cheese 1 |

The exact McNemar test on the 6 split episodes gives p = 0.69. Every failure runs out the horizon, and the episodes
both solve take 151.7 steps on average in Halo and 153.5 in lerobot.

The two runs see the same first observation. For task 0 at init state 0, Halo's eef pose, fingers and both 256-pixel
frames at step 0 equal lerobot's raw observation bit for bit, and from the raw observation the binding builds
lerobot's batch. Where the runs part:

- Each decision draws its own initial noise, which the deterministic sampler still takes, from another stream.
- lerobot's run kept TF32 on, and Halo pins full fp32 precision.
- Halo batches 2 to 8 decisions, where lerobot ran 1.

An episode's outcome moves with that noise. Bbq sauce at init state 0 failed in the 50-episode run, and 7 of 8 more
zero-schedule rollouts from its pinned start solve it.

### Grouped Flow-SDE rollouts

On tasks 0 to 4 at init state 0, eight rollouts per episode from its pinned start, `sqrt_tau` at scale 0.4 over 10
steps solved 39 of 40, 97.5% ([87.1, 99.6]), and the `zero` schedule 38 of 40, 95.0% ([83.5, 98.6]).

These rollouts were recorded before the worker held one shape: each forward ran the 1 to 8 decisions that had
arrived, and padded their instructions to the batch's longest. A fresh process rescored the 5,804 Flow-SDE decisions
through `flow_update_rows`, `FlowUpdateCollator` and `evaluate_flow_rows` on the same H200:

| Batches | Transitions at log-ratio 0 | Mean, p99 and max of \|log-ratio\| | Max path \|log-ratio\| |
|---|---|---|---|
| The worker's own: the rows each forward held, in order | 58,040 of 58,040 | 0, 0, 0 | 0 |
| 8 in store order | 886 of 58,040 | 0.26, 1.32, 3.17 | 5.79 |

The gap is bf16 rounding at other shapes. Four of these decisions, each scored at its recorded states on CPU:

| Scored again at | Mean relative \|Δv\| | Max \|Δv\| | Mean and max \|Δ log-density\| |
|---|---|---|---|
| The instruction padded to 48 tokens, 1 row | 3.0e-3 | 0.025 | 0.15, 0.65 |
| 8 rows, padded to 48 tokens either way | 1.7e-3 | 0.047 | 0.07, 1.15 |
| Both | 3.9e-3 | 0.048 | 0.20, 1.45 |
| The same shape again | 0 | 0 | 0, 0 |
| Each of the three above, the policy cast to fp32 | 3e-7 | 5e-6 | under 2.5e-4 |
| fp32 against the release's dtypes, one shape | 7.3e-3 | 0.062 | 0.28, 1.43 |

In fp32 a change of shape leaves only fp32 rounding, so the masks hide every padded token. The differences grow toward
the last transition, whose std is the smallest, 0.04. The worker therefore holds every forward at its `max_batch`
rows and every instruction at 48 tokens, and records both in `inference`, so an update scoring at the recorded
numerics reproduces the recorded densities. That fixed shape moves the executed first action of the deterministic
evaluation's first decisions by 2.0e-4 on average and 0.0017 at most (10 tasks at init state 0, replayed on CPU from
their recorded observations and noise), against 0.036 at most between fp32 and the release's dtypes. Under
`old_log_prob_source: behavior`, the default, an update's ratio denominator is the worker's recorded density, and the
trainer's own score feeds the parity gate ([RL → The policy update](rl.md#the-policy-update)). `robot_policy_rl.py`
trains on these rollouts under `policy: smolvla` ([RL → SmolVLA on LIBERO](rl.md#smolvla-on-libero)).

## Parity with lerobot

`tests/gpu/models/test_smolvla_upstream_parity.py` holds the port to lerobot on three LIBERO-Object observations
(task 0, init state 0, after 0, 10 and 50 actions). `tests/gpu/models/smolvla_upstream_reference.py` writes the
references in lerobot v0.6.0's own environment: the preprocessed batch, the noise, and every state and velocity at
three precisions. The `HALO_TEST_SMOLVLA_REFERENCE` knob names that directory. Tokens, normalized state and resized
frames match exactly.

On an H200 the port reproduces those references bit for bit in fp32 and at the release's dtypes with TF32 off, the
precision Halo pins at load. At all three observations that covers the prefix embeddings, the velocity at each of
lerobot's states, the sampler's 10 velocities and 11 states, and the chunk. With TF32 on, the prefix matches bit for
bit and a velocity at lerobot's own state differs by 0.026 to 0.032. At no observation is that more than lerobot's
bf16 and fp32 velocities part at the first state they share (0.031 to 0.059).

The test holds fp32 to fixed tolerances and the release's dtypes to lerobot's own bf16 noise at each observation: how
far its bf16 run sits from its fp32 one. A velocity at lerobot's state is held to twice that gap at the first state,
since two bf16 calls each that far from the fp32 one may sit twice as far apart. The sampler's states are held to the
gap between lerobot's bf16 and fp32 trajectories, which grows about seventyfold over the 10 steps after 10 actions.

`tests/cpu/robotics/test_smolvla_policy.py` checks one decoder layer and its RoPE against transformers' eager Llama
layer at `rope_theta` 10,000.

A stochastic `sqrt_tau` trace (scale 0.4, 10 steps) rescored under the weights that sampled it, with a fresh
conditioning, reproduces its log-densities bit for bit, without grad and with lerobot's trainable set under grad.

## Limits

- No flow-matching loss: lerobot's joint training forward is not ported. `flow_matching_loss`
  ([Supervised objective](flow-expert.md#supervised-objective)) computes one on `velocity`.
- Real-time chunking, gradient checkpointing and every lerobot setting the loader refuses are not ported.
- Halo's FSDP2 wrap shards per decoder layer only through a list named `layers`, `h` or `layer`, so it shards the
  policy's `text_layers` and `expert_layers` as one group with the root. Its mixed-precision policy computes every
  parameter at one dtype, so a bf16 wrap computes the release's fp32 projections in bf16.
- One decision, the prefix and 10 expert calls without grad in eager mode, takes 263 ms at batch 1 and 276 ms at batch
  8 on an H200 (2.2 GiB peak): launch-bound, so rollouts should batch environments. With eight LIBERO servers, episodes
  fall out of step and the worker's batches hold 4.3 decisions on average, at 0.30 s each: about 10 decisions a
  second.
