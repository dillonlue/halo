# Flow-matching action expert

GEM-4-VLA, Ministral 3 3B and Neso-4B have no flow-matching action head. `halo/robotics/policies/flow_expert/` gives
each the same configurable conditional flow-matching expert, trained separately per backbone, behind the velocity
interface [SmolVLA](smolvla.md) exposes. A conditioning adapter per backbone is the only model-specific part.
Ministral 3 3B and Neso-4B share the [VLM conditioning adapter](vlm-conditioning.md), and GEM-4's LIBERO releases
have [their own](README.md#flow-matching-expert); the tests below run a tiny backbone.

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

Over an adapter that hands command features (`command_feature_dim` above 0), the expert also holds `command_proj`, a
two-layer SiLU MLP from that width to its own. Its output is added to the time embedding before the embedding mixes
with each chunk step's action, so every chunk token reads the command at every denoising step without attending to it
among the backbone's features, and no token or attention shape changes.

- Its output layer starts at zero, so a warm-started expert's velocity is unchanged until training moves it.
- It is built after every other layer, which then draws its weights as an expert without it does.
- It reads the features zero-padded to a multiple of 16 values, whole 64-byte fp32 rows. MKL's GEMM over two rows of
  29 values rounds the second, which starts mid-line, otherwise than the first, so unpadded a decision would project
  differently in each batch slot and its recorded densities would not replay.

## Conditioning adapters

A backbone's adapter subclasses `ConditioningAdapterBase` (`conditioning.py`). It declares `feature_dim`,
`proprio_dim` and `command_feature_dim` (0 unless it hands command features), the widths of what it hands over, and
holds no parameter:

- `encode(backbone, observations)` runs the backbone on one decision per row and returns a `FlowConditioning`: the
  hidden states `features [B, S, feature_dim]`, their bool `feature_mask [B, S]`, the normalized
  `proprio [B, proprio_dim]` and, from an adapter that hands them, the fp32 `command_features [B,
  command_feature_dim]` its observations carry under `command_features`. A row whose mask keeps no feature raises,
  since its attention would be NaN. The conditioning records the grad mode it was built in as `encoded_with_grad`, so
  `encode` builds it in the mode the policy calls it in. The expert refuses a conditioning without the command features
  it reads, or with features it reads none of.
- `decode_actions(normalized_actions)` undoes the normalization the targets were trained in.

`FlowExpertPolicy(config, backbone, adapter)` holds the backbone under `backbone.`, the expert under `expert.` and
the [value head](#state-values) under `value_head.`. An adapter holds no parameter, so the expert, its feature and
state projections included, is every parameter flow-matching SFT trains over the frozen backbone.
`ACTION_EXPERT_MODULES` names it, `("expert",)`, as the modules an RL update's action-expert scope trains; the value
head trains apart.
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

## Command spans

A backbone can also write a span after each prompt, such as a chat model's reasoning, tool call and turn terminator,
for the expert to act on. Its adapter subclasses `CommandConditioningAdapterBase` (`conditioning.py`), which declares
`max_span_tokens`, the terminator `span_terminator_id`, the bool `span_vocabulary [V]` of ids a span may hold,
`encode_frames` and `with_spans`. Its `encode` returns a `CommandFlowConditioning`, whose features cover prompt and
span, with `span_ids`, `span_mask`, `span_sampled [B]` and, unless encoded with `span_logits=False`, the fp32
`span_logits [B, M, V]` predicting each slot from the same forward, -inf outside the span vocabulary.
`tempered_log_probs(T)` is `tempered_log_softmax(span_logits, T)`, `log_softmax(span_logits / T)`, and
`span_log_probs(T)` each span token's entry. The base also declares the cached decode a sampler drafts spans with:
`prefill_span_draft` starts it and `step_span_draft` moves it one position on, each returning a `SpanDraft` whose fp32
`logits [B, V]` predict span slot `slots[b]` of row `b`, negative while the row's prompt goes on. The
[VLM command adapter](vlm-conditioning.md#command-spans) implements it for Ministral 3 and Neso-4B.

`CommandFlowExpertPolicy` (`command_policy.py`) is the policy over such an adapter, with a `CommandFlowExpertConfig`,
whose `max_command_steps` bounds the steps a rollout carries one sampled command for. Its default, 88 steps, is at
least the 90th percentile of the demonstrations' reach and carry segments over the LIBERO-Object and LIBERO-Spatial
train splits, cut where each command completes: 58 and 74 steps. Under `command_features` (false by default) the
expert also reads the command as numbers through its `command_proj`; the policy refuses an adapter that hands command
features unless its config reads them, and the reverse. The [VLM command
adapter](vlm-conditioning.md#command-features) hands them for a LIBERO tool command.

- Given target actions, the forward returns `span_cross_entropy` plus `flow_loss_weight` times the flow-matching
  loss, both from one encode (`supervised_terms`, summed by `supervised_loss`); while training, the output also holds
  each term detached as `loss_terms`. The cross-entropy is the mean negative log-likelihood at T=1 over
  every token of every sampled span, the reasoning, call and terminator alike. A prompt, feedback, pad or a span
  carried from an earlier decision adds nothing. Its softmax runs over the counted slots alone, so a batch of carried
  spans computes none and gives 0.
- The flow-matching loss reaches the expert, the input embeddings (tied to the head), the projector, the vision tower
  and the decoder layers below the read. It sends exactly zero to the layers at and above the read and to the final
  norm, which only the cross-entropy reaches. The flow-matching loss also trains the command projection.
  Its input is computed from the recorded command and states and carries no gradient.
- `sample_span(observations, temperature=T, generator=..., max_tokens=None, greedy=False, drawn_rows=None)` draws a
  span for each of the first `drawn_rows` rows, every row unless given, from the softmax over the span vocabulary at
  T, until the row draws the terminator or `max_tokens` tokens, the adapter's `max_span_tokens` unless given. The
  rows past `drawn_rows` pad the batch, keep their empty spans and draw nothing. It samples speculatively:
  - the cached decode drafts every span, and one encode of the whole batch at its shape verifies the drafts;
  - a drafted token stands with probability `min(1, p/q)`, `p` the encode's probability of it and `q` the draft's.
    A row's first token that does not stand is redrawn from `max(0, p - q)`, normalized, and the row is drafted on from
    there and the batch encoded again. Acceptance and residual read fp64 distributions each normalized to 1, so a
    rejection leaves the residual mass unless `p` and `q` agree to fp64 rounding;
  - every token is thus drawn from the encode's `tempered_log_probs(T)`, however far the draft rounds or errs, and the
    last encode, over the finished spans, records each token's log-probability, bit for bit what an update's encode
    of the spans at that batch shape gives, and the conditioning for the denoising chain;
  - under `greedy` a drafted token stands when it is the encode's argmax, which replaces the first that is not, so a
    greedy span is the encode's slot-by-slot argmax.

  A generator sequence gives each row its own stream for drafts, acceptance draws and replacement tokens.
  It encodes the frames once. A batch takes one draft and one encode when every drafted token stands. Each round with
  a rejection adds an encode, and a draft unless every redrawn row ended at its redrawn token. It holds the encode's
  fp32 span logits, 59 MB per row on Ministral 3 and 111 MB on Qwen3.5 at the 112-token bound, and their log-softmax
  and the draft's log-probabilities as much again each. It calls the backbone outside the policy's own call, and how
  many forwards it runs depends on the rows, so it runs on an unsharded policy.
- `SampledSpans` holds the observations with their spans, each token's log-probability, whether each row reached its
  terminator, and the conditioning for the denoising chain, which carries no span logits.

`tests/cpu/robotics/test_command_span_sampler.py` samples over a tiny `TinyCommandAdapter` whose draft favors one id
by e^2 and the terminator by e^-1. At T 0.7 and 1, 5,970 spans pass a chi-square test against the span law of the
encode's softmax, as directly sampled spans do, and fail it against the draft's at p below 1e-12. Padding rows take no
draw from the generator, and a greedy span is the encode's argmax however the draft errs.

## Training through the SFT path

Given `actions` and `target_mask`, the forward returns the loss, so `DistributedSFTTrainer` trains the policy with no
trainer of its own. On LIBERO demonstrations the [entry script](#on-native-libero) runs it over a frozen backbone; the
tests below build the trainer directly. The SFT path's own knobs select the mode:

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

## On native LIBERO

One SFT path trains, and one rollout path samples, every flow-expert family on [native LIBERO](libero-simulator.md).
A family is a `LiberoFlowFamilyBase` (`halo/robotics/policies/libero_flow_family.py`) in `LIBERO_FLOW_FAMILIES`
(`libero_flow_families.py`), and supplies what differs between backbones:

- `name`, which a training run selects, and `record_format`, the `format` of the `conditioning.json` every saved
  expert of the family carries, by which `resolve_libero_flow_family` finds the family of a saved expert;
- `binding_class`, the `LiberoFlowPolicyBase` its rollouts bind to and its demonstration windows are cut for, and
  `expert_config_class`;
- `build_policy`, a fresh expert over the named backbone, frozen, with its normalization;
- `observations(policy, device=...)`, the one builder of the forward's observation tensors from LIBERO payload rows,
  and `action_normalizer`, which map training rows and rollout decisions alike;
- `processing_class`, `window_rows`, the training row of each demonstration window, which a command family labels,
  and `save_expert` for training; `load_warm_start_expert`, which a family that starts its expert fresh refuses;
  `load(model, device=..., dtype=None)`, at the saved dtypes unless `dtype` casts every weight,
  `binding(model, policy, checkpoint_dir, images, tensors)` and `numerics(policy, batch_size=...)` for rollouts and
  the Flow-SDE update;
- `backbone_source(checkpoint_dir)`, the name and revision the saved expert's backbone loads from;
- `save_updated_expert(policy, directory, parent=..., backbone_trained=...)`, which saves an RL update of the expert
  in `parent` so the next round loads it through `load`. The base saves it through `save_expert` over the backbone
  `parent` names and raises when the backbone trained; `saves_trained_backbone` says whether a family saves one
  instead, as the [VLM family](vlm-conditioning.md#saving-and-loading) does.

The base's `resolve(model)` gives the saved expert's directory without a load, refusing another family's record.
`LIBERO_FLOW_FAMILIES` holds the [VLM family](vlm-conditioning.md#native-libero) (`vlm`: Ministral 3, Neso-4B), its
[command family](vlm-conditioning.md#command-decisions-on-native-libero) (`vlm_command`), and
[GEM-4's](README.md#flow-matching-expert) (`gem4`: its LIBERO releases). `is_command_flow_family` tells a family
whose decisions write a command span first.

`scripts/training/libero_flow_sft.py` (`halo launch libero-flow-sft`) trains the family `flow_family` names on LIBERO
demonstrations ([LIBERO demonstrations](demonstrations.md#libero-demonstrations)):

- `dataset` names a train split manifest per suite and `eval_manifests` the validation manifest of each, in the same
  order ([LiberoFlowSFTScriptArguments](../reference/configuration-reference.md#liberoflowsftscriptarguments)).
  `build_split_windows` cuts every step's window of each suite's pair, checked for isolation
  ([Action windows](demonstrations.md#action-windows)). The train rows keep every `decision_stride`-th step and the
  held-out rows every `eval_decision_stride`-th.
- A row is the family's `window_rows` at the stride: `build_libero_window_rows`' payload of the window's decision, the
  payload a rollout prepares, plus its recorded actions and `target_mask`; a command family adds each segment's first
  step and its label ([VLM conditioning → Training](vlm-conditioning.md#training)). The family's `collator` is a
  `LiberoFlowWindowCollator` over its `observations` and `action_normalizer`.
- `flow_expert` sets the expert config's int sizes; `build_libero_flow_expert_config` refuses any other key, and a
  setting such as `flow_loss_weight` that the config lacks. The action width is LIBERO's 7.
- `trainable_scope` picks what trains: the expert over the frozen backbone, or the whole policy in fp32, warm-started
  from `init_expert` through the family's `load_warm_start_expert`.
- `command_features` sets a command family's expert config field. `expert_learning_rate` steps the expert,
  `ACTION_EXPERT_MODULES` with any command projection, at a rate of its own beside the rest at `learning_rate`,
  through `PrefixLearningRates` ([Trainer Architecture → Optimizer
  construction](../reference/trainer-architecture.md#optimizer-construction)); a schedule's floor holds per group.
- The held-out loss is HF's evaluation loss over the validation rows, the family's supervised loss at fresh noise and
  times per batch: the flow-matching loss, or for `vlm_command` the span's cross-entropy plus `flow_loss_weight` times
  it.
- At the end the family saves the expert into `output_dir`, recording the backbone named by `model_name_or_path` and a
  `model_revision` off its default. A full-scope run saves the backbone with it, through `save_updated_expert`, as an
  update of `init_expert`.
- With `expert_save_steps` set, the family also saves it every that many optimizer steps into
  `output_dir/expert-<step>` (`FlowExpertSnapshotCallback`, on every rank), which loads as the final save does.

The script refuses PEFT, layer freezing patterns, the text-SFT data knobs, gradient checkpointing (the policy
recomputes no layer), and any expert, context, tensor or pipeline parallel size. A trainer checkpoint holds
the whole policy, frozen backbone included; a run that saves them resumes from one through `resume_from_checkpoint`
with the expert, optimizer and log as saved.

Every family saves its expert one way (`halo/robotics/policies/flow_expert/checkpoints.py`):

- `save_flow_expert(policy, directory, build_record)`, collective under an FSDP2 wrap, reshards, gathers every weight
  outside the backbone (the expert's and any value head's) to whole tensors and calls `build_record` on every rank,
  so the record may fingerprint the sharded backbone. The save rank writes `flow_heads.safetensors` at the weights'
  one dtype (`flow_heads_dtype` refuses a mix), the expert's config and the record as `conditioning.json`. It saves
  no backbone weight; a family that saves a trained backbone writes it beside.
- `read_flow_expert_record(directory, record_format)` refuses a record of another format before anything loads.
- `differing_record_keys(saved, rebuilt, nested=...)` names each key where the record differs from the one the
  backbone at hand would write; a family refuses the load naming them.
- `load_flow_heads(policy, directory, dtype)` refuses saved weights that are not exactly the rebuilt policy's outside
  the backbone, in either direction, and loads them on the backbone's device at the recorded dtype.

`collect_rollouts.py --policy flow_expert --model <expert>` runs a saved expert of any family that writes no command:
`load_libero_flow_expert` (`halo/robotics/rollouts/policy_loading.py`) resolves the family from the record, loads the
policy, binds it and builds its `FlowModelWorker` over the family's `observations`. `--policy command_flow_expert`
runs a command family's expert through `load_libero_command_flow_expert`
([Closed-loop rollouts](rollouts.md#running-it)).

`tests/cpu/robotics/test_libero_flow_family.py` holds the roster and the record lookup; the SFT and rollout tests run
on the VLM family ([VLM conditioning → Training](vlm-conditioning.md#training)).

## Limits

- Noise and τ come from the global RNG, which every rank seeds alike, so data-parallel ranks draw the same noise
  and times for the same row index of their different batches, as lerobot does.
- Activation checkpointing is not supported: the trainer raises under `gradient_checkpointing: true`.
- `from_pretrained` cannot rebuild the policy, which needs its backbone and adapter: build it, then load the saved
  state dict. Halo's checkpoint disk-space check cannot size it either, and logs a warning instead.
- Halo's FSDP2 wrap finds no decoder-layer list under `backbone` or `expert`, so it shards the policy as one group.
- No trainer runs a value loss on a flow policy yet, and LoRA's `lora_modules_to_save` must name `value_head` for its
  weights to train beside the adapters.
- LoRA has been checked through SFT only, not under FSDP2 or the RL evaluator.
