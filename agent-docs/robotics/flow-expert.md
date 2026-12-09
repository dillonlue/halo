# Flow-matching action expert

GEM-4-VLA, Ministral 3 3B and Neso-4B have no flow-matching action head. `halo/robotics/policies/flow_expert/` gives
each the same configurable conditional flow-matching expert, trained separately per backbone, behind the velocity
interface [SmolVLA](smolvla.md) exposes. A conditioning adapter per backbone is the only model-specific part.
Ministral 3 3B and Neso-4B share the [VLM conditioning adapter](vlm-conditioning.md); GEM-4 has none yet, and the
tests below run a tiny backbone.

## The FlowPolicy interface

`FlowPolicy` (`halo/robotics/policies/flow_policy.py`) states the calls a flow policy exposes. The
[RL evaluator](rl.md#flow-sde-decisions) runs them on the policy's module, and the
[Flow-SDE sampler](flow-sde.md#traces) takes `velocity` as a callable under one decision's conditioning.
`SmolVLAPolicy` and `FlowExpertPolicy` both satisfy it:

- `encode_observation(observations)` encodes one decision per row, once.
- `velocity(noisy_actions, timesteps, conditioning)` takes fp32 noisy actions `[B, chunk, width]` and fp32 times
  `[B]`, and returns their fp32 velocity. It raises on inputs in any other dtype.
- `decode_actions(normalized_actions)` maps a denoised chunk to the robot's fp32 actions.

Time runs from noise at τ=1 to the action at τ=0, with `x_τ = (1-τ)a + τε` and velocity `ε - a`. The first two calls
each run as one call of the policy's module, so FSDP2's hooks unshard and reshard around them. The conditioning is the
policy's own type, handed back unchanged to every velocity call of the decision that encoded it.

## State values

Flow-SDE PPO values the state before an action is sampled, V(o). `StateValueHead`
(`halo/robotics/policies/value_head.py`) is the critic both flow policies carry. It reads only the conditioning a
decision encodes once, before any velocity call, so no sampled action, noise or denoising state reaches it:

- Each token is RMS-normalized in fp32 without a learned scale, and the tokens the mask keeps are mean-pooled. A
  padded position adds nothing and receives no gradient, whatever it holds. A conditioning need not hold normalized
  states (SmolVLA's prefix skips the text model's final norm), so the head normalizes them as that norm would.
- The proprioception follows the pool when the policy hands one over. ReLU layers of `value_head_widths` then give one
  output, computed in the head's dtype and returned as fp32 `[B]`.
- The widths and init follow RLinf's π0.5 critic over the pooled prefix: (1024, 512, 256), Kaiming normal fanned out
  on the hidden layers, a normal of std 0.02 on the output, zero biases.
- `detach_critic_input`, on by default as in RLinf's OpenPI recipes, detaches the head's input, so a value loss
  trains the head alone. Set it false to let the value loss reach the trunk.

SmolVLA's head pools the last text layer's hidden states over the prefix's pad mask, the state token included. The
expert policy's pools the adapter's `features` over `feature_mask` and appends `proprio`.

`state_values(conditioning)` runs as one call of the module, `self(conditioning=..., with_values=True)`, the call
[`evaluate_flow_rows`](rl.md#flow-sde-decisions) makes under `with_values`. Like a velocity call, a grad-enabled value
call refuses a conditioning encoded without grad while the trunk trains, detached or not: its features predate the
last update.

`value_head: true` in the policy's config builds the head with the policy. `attach_value_head()` adds a fresh one to a
policy loaded without it, such as SmolVLA's release, at the dtype and device of the velocity's output projection, and
sets `value_head`, so a saved policy reloads with its head. Attach before sharding or building an optimizer. The head's
parameters are exactly those named under `value_head.`, the attribute and prefix GEM-4's value head carries too.

## The expert

`FlowActionExpert` (`model.py`) is a pre-norm transformer over three kinds of token:

- the proprioception, projected to the expert's width;
- `num_action_queries` learned query tokens;
- one token per chunk step: its projected noisy action and the time's sine-cosine embedding, mixed by a two-layer
  MLP as in SmolVLA, plus a learned action-position embedding.

The proprioception and query tokens follow GR00T N1's state and future tokens. Each layer runs self-attention among
the tokens, cross-attention to the backbone's features, then a GELU MLP. The chunk's tokens give the velocity. A
linear projection takes the features from the width the adapter declares to the expert's, so no backbone width is
hard-coded. `FlowExpertConfig` holds the chunk size, the latent action width, the expert's width, depth, heads, MLP
width and query count, and the time embedding's periods. At its defaults (8 steps of 7 actions, width 512, 6 layers),
the expert holds 26.0M parameters plus `512 × (feature width + 1)` in the feature projection.

The residual stream stays in fp32 whatever the weights' dtype, and the velocity leaves in fp32. `FlowExpertLayer`
therefore declares `_fp32_interlayer_residual`, so Halo's FSDP2 wrap leaves its forward-input cast off and the
policy's fp32 noisy actions and times reach the expert unrounded.

## Conditioning adapters

A backbone's adapter subclasses `ConditioningAdapterBase` (`conditioning.py`). It declares `feature_dim` and
`proprio_dim`, the widths of what it hands over, and holds no parameter:

- `encode(backbone, observations)` runs the backbone on one decision per row and returns a `FlowConditioning`: the
  hidden states `features [B, S, feature_dim]`, their bool `feature_mask [B, S]` and the normalized
  `proprio [B, proprio_dim]`. A row whose mask keeps no feature raises, since its attention would be NaN. The
  conditioning records the grad mode it was built in as `encoded_with_grad`, so `encode` builds it in the mode the
  policy calls it in.
- `decode_actions(normalized_actions)` undoes the normalization the targets were trained in.

`FlowExpertPolicy(config, backbone, adapter)` holds the backbone under `backbone.`, the expert under `expert.` and
the [value head](#state-values) under `value_head.`.
Its forward takes the adapter's observation tensors by keyword. While no backbone parameter trains, the backbone
runs without grad, and a conditioning encoded at sampling time stays valid for rescoring. While the backbone trains,
a grad-enabled call refuses a conditioning whose `encoded_with_grad` is false. The recorded mode decides, not whether
the features require grad: a backbone can train only parameters its adapter never reads, such as an action head's,
and a conditioning encoded under grad then holds features that need none. The policy's `post_init` draws no weight,
so a backbone that is a plain module keeps the weights it arrived with.

## Supervised objective

`flow_matching_loss` (`objective.py`) uses the [Flow-SDE convention](flow-sde.md#convention): the path point
`x_τ = (1-τ)a + τε` and the target `ε - a`. Each row's τ is `0.001 + 0.999u` with `u ~ Beta(1.5, 1)`, as SmolVLA
trains, drawn as `U^(2/3)` so a generator can seed it. The loss is the fp32 squared error averaged over every element
of the steps `target_mask [B, T]` keeps. A dropped step, such as one past an episode's end, enters the path as a zero
action and neither counts nor scales the mean, and a batch whose mask keeps no step raises. This target mask is the
supervised one; which transitions an RL update counts is `PolicyEvaluation.unit_mask`.

## Training through the SFT path

Given `actions` and `target_mask`, the forward returns the loss, so `DistributedSFTTrainer` trains the policy with no
trainer of its own. The tests build that trainer directly; no entry script runs it yet. The SFT path's own knobs
select the mode:

| Mode | Settings | What trains |
|---|---|---|
| Frozen backbone | `freeze_layers_patterns: ["backbone.*"]` | the expert |
| LoRA backbone | `use_peft: true`, `lora_target_modules` a regex over `backbone\.` paths, `lora_modules_to_save: [expert]`, `lora_task_type: null` | the adapters and the expert |
| Full fine-tune | neither | everything |

`configure_adapter_training` applies them, with `expected_task_type=None` for LoRA: PEFT's causal-LM wrapper needs a
generating model, and its plain `PeftModel` passes the forward's arguments through. The trainer needs
`use_liger_kernel: false`, `gradient_checkpointing: false`, `remove_unused_columns: false`, `skip_prepare_dataset`
and `label_names: [actions]`. Under Liger it adds boolean flags to every forward's inputs, and the forward refuses any
observation entry that is not a tensor. The trainer counts attended tokens from the batch's `attention_mask` or
`input_ids`, so the batch must carry one of them.

On the tiny backbone, 40 frozen-backbone steps at batch 16 and learning rate 1e-2 lower the loss at a fixed noise
draw from 1.61 to 1.02, and LoRA and the full fine-tune land within 0.01 of that
(`tests/cpu/robotics/test_flow_expert_training.py`). A frozen run's saved `model.safetensors` loads into a freshly
built policy and scores the same loss.

On a bimodal toy in the same file, each of two instructions demonstrates a 2-step, 2-D chunk at one of two opposite
modes, one instruction putting 75% of its mass on the positive mode. After 800 frozen-backbone steps, the `zero`
schedule puts 96% of that instruction's samples within 0.25 of a mode at every step, 78% of them on the positive one.
An MSE regression head trained on the same features puts none there: it predicts the conditional mean.

## Limits

- No GEM-4 adapter, and no rows, collator, loader or entry script, exists yet. The entry-script path
  (`parse_script_args`, the script's seeding, the trainer's FSDP2 wrap under `torchrun`) lands with the first
  consumer that has LIBERO data; the tests cover the trainer alone.
- Noise and τ come from the global RNG, which every rank seeds alike, so data-parallel ranks draw the same noise
  and times for the same row index of their different batches, as lerobot does.
- Activation checkpointing is not supported: the trainer raises under `gradient_checkpointing: true`.
- `from_pretrained` cannot rebuild the policy, which needs its backbone and adapter: build it, then load the saved
  state dict. Halo's checkpoint disk-space check cannot size it either, and logs a warning instead.
- Halo's FSDP2 wrap finds no decoder-layer list under `backbone` or `expert`, so it shards the policy as one group.
- No trainer runs a value loss on a flow policy yet, and LoRA's `lora_modules_to_save` must name `value_head` for its
  weights to train beside the adapters.
- LoRA has been checked through SFT only, not under FSDP2 or the RL evaluator.
