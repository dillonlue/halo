# SmolVLA policy

`halo/robotics/policies/smolvla/` ports SmolVLA from lerobot v0.6.0 (`30da8e68`) onto Halo's transformers. It loads
the LIBERO release, `HuggingFaceVLA/smolvla_libero@6721902b`: 605M parameters, a SmolVLM2-500M prefix and a flow
expert that predicts a 50-step chunk of 7-D actions, padded to 32. It is the reference policy of the
[Flow-SDE action distributions](flow-sde.md): its velocity drives the Flow-SDE sampler unchanged. No rollout worker
loads it yet.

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
  applies belongs to the environment adapter.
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

- No rollout worker or simulator adapter loads the policy yet.
- No flow-matching loss: lerobot's joint training forward is not ported. `flow_matching_loss`
  ([Supervised objective](flow-expert.md#supervised-objective)) computes one on `velocity`.
- Real-time chunking, gradient checkpointing and every lerobot setting the loader refuses are not ported.
- Halo's FSDP2 wrap shards per decoder layer only through a list named `layers`, `h` or `layer`, so it shards the
  policy's `text_layers` and `expert_layers` as one group with the root. Its mixed-precision policy computes every
  parameter at one dtype, so a bf16 wrap computes the release's fp32 projections in bf16.
- One decision, the prefix and 10 expert calls without grad in eager mode, takes 263 ms at batch 1 and 276 ms at batch
  8 on an H200 (2.2 GiB peak): launch-bound, so rollouts should batch environments.
