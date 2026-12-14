# VLM conditioning adapter

Ministral 3 3B and Neso-4B drive the shared [flow-matching action expert](flow-expert.md) through one conditioning
adapter, `VlmConditioningAdapter` (`halo/robotics/policies/vlm_conditioning/`). It writes a decision as one chat turn,
renders it through the model's own processor and chat template, runs the backbone's own forward and gives the expert
one layer's hidden states over every image and text token, with the normalized state as its proprioception. The
language-model head stays as loaded, and the policy never generates text before it acts.

## Families

`VLM_CONDITIONING_FAMILIES` (`families.py`) is a read-only mapping from the composite config's `model_type`, as Halo
keys model families, to that family's settings; ruff refuses a key written twice. `require_vlm_conditioning_family`
picks the entry from the backbone's config and raises for any other type.

| `model_type` | Release | Hidden state read | Frame side | Tokens per frame | Template keywords |
|---|---|---|---|---|---|
| `mistral3` | `mistralai/Ministral-3-3B-Instruct-2512-BF16@ef287ce8` | 13 of 26 | 280 px | 110: 10 x 10 `[IMG]`, a break or end token per row | none |
| `qwen3_5` | `molinx-ai/Neso-4B@76f75446` (the Qwen3.5-4B architecture) | 16 of 32 | 256 px | 66: 8 x 8 `<\|image_pad\|>` between start and end tokens | `enable_thinking=False` |

- Depth: each entry reads the text tower at a fraction of its depth, 0.5 for both. GR00T N1 reads a middle layer of
  its language model and SmolVLA keeps the first half of its VLM's layers. `hidden_states[k]` is decoder layer
  `k - 1`'s output, and the last entry has passed the final norm, so `resolve_feature_layer` refuses a read there.
  Qwen3.5 attends fully on every fourth layer, so Neso-4B's read at 16 is the output of a full-attention layer.
- Frame side: a side the processor maps onto itself, so a frame of that side reaches the vision tower unresampled.
  Pixtral rounds each side up to a multiple of 28 px (14-px patches merged 2 x 2). At 280 px vLLM's Pixtral pixels
  also equal transformers', where at LIBERO's 256 px they differ. Qwen3.5 takes multiples of 32 px from 256 x 256
  pixels up, so LIBERO's frames pass as they are. The adapter resizes any other square frame to the side with PIL's
  bicubic filter, so the processor's own resize never runs, and refuses a frame that is not square. Pixtral's resize
  of a 256-px frame differs from PIL's by up to 0.029 in normalized pixels.
- `model_inputs` lists the tensors the processor returns. The adapter raises when the processor returns others, and
  when `encode` receives others.

## Rendering a decision

A `FlowChatPrompt` (`adapter.py`) writes a decision as one chat turn: its system prompt, then the task, a labelled frame
per camera and the state vectors to four decimals. Each text part ends at a frame, so neither family's template joins
two text parts, and the turn holds no step index, which a LeRobot demonstration (no-op steps dropped) and a rollout
count differently. `build_observations(instructions, states, frames)` renders a batch through the processor with the
generation prompt appended, right-padded to `max_length` when the adapter has one, and raises when a row renders past
it. It returns the processor's tensors and `proprio`, the state mapped onto [-1, 1] by BOUNDS_Q99
(`halo/robotics/policies/normalization.py`, which GEM-4 shares). `normalize_actions` maps demonstrated actions to the
expert's targets under the action bounds, and `decode_actions` maps a chunk back.

On LIBERO (`libero.py`), `LIBERO_FLOW_PROMPT` labels the two cameras "Scene camera" and "Wrist camera" and writes the
8-D state of `LEROBOT_LIBERO_STATE_LAYOUT`. `build_libero_flow_observations(adapter, rows)` reads each row's
[shared LIBERO payload](libero-simulator.md): both frames turned as LIBERO's datasets turned MuJoCo's render, the state
`lerobot_libero_state` built and the instruction. Training rows and rollouts build their tensors this one way.
`LIBERO_FLOW_TOKEN_BUDGETS` pads every decision to 384 tokens for Ministral 3 and 320 for Qwen3.5: the longest
LIBERO-Object or LIBERO-Spatial instruction at a state of -12.3456 in every value renders to 370 and 293.

Neso-4B's prompt for LIBERO-Spatial task 0 at step 40, each frame's 66 tokens shown as `<frame>`:

```text
<|im_start|>system
You control a robot arm. Read the task, the camera images and the arm's state.<|im_end|>
<|im_start|>user
Task: pick up the black bowl between the plate and the ramekin and place it on the plate
Scene camera:<frame>
Wrist camera:<frame>
State: robot0_eef_pos=[-0.0462, 0.1538, 0.9161]; robot0_eef_axis_angle=[3.1231, -0.0139, 0.0600]; robot0_gripper_qpos=[0.0298, -0.0299]<|im_end|>
<|im_start|>assistant
<think>

</think>

```

Ministral 3 renders the same user turn between `<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]` and `[/INST]`. Its
template adds a dated default system prompt to a conversation that has none, so the flow prompt always carries its
own. `tests/cpu/robotics/test_vlm_conditioning.py` pins both prompts.

## Encoding

`encode(backbone, observations)` calls the backbone's forward with `output_hidden_states=True`, `use_cache=False` and
`logits_to_keep=1`, so the head projects one position per row. The features are the read layer's states
`[B, S, hidden]`, and `feature_mask` is the attention mask: every frame, template and text token, and no padding.
Right padding keeps a row's states independent of its batch: causal attention and Qwen3.5's linear-attention layers
read every real token before any pad. A row encodes the same alone and batched (eager attention on CPU, within 1e-6).
At one batch shape a row encodes bit for bit alike in every slot, whatever the other rows hold, which a rollout's
recorded densities need when an update rescores the row beside other decisions ([The policy
update](rl.md#the-policy-update)). Pixtral would break that: it packs every frame of a call into one attention sequence
under a block mask, so a frame's features round by its offset there. `encode` therefore runs a Pixtral backbone's
`get_image_features` once per frame and hands the features to the forward as `mm_encoder_outputs`. Qwen3.5's tower
already encodes each frame alone.

```python
adapter = VlmConditioningAdapter(
    backbone.config,
    processor,
    LIBERO_FLOW_PROMPT,
    proprio_bounds=state_bounds,
    action_bounds=action_bounds,
    max_length=LIBERO_FLOW_TOKEN_BUDGETS[backbone.config.model_type],
)
policy = FlowExpertPolicy(FlowExpertConfig(chunk_size=8, action_dim=7), backbone, adapter)
observations = build_libero_flow_observations(adapter, payloads, device="cuda")
with torch.no_grad():
    conditioning = policy.encode_observation(observations)
    trace = sample_flow_trace(lambda x, tau: policy.velocity(x, tau, conditioning), schedule, noise, generator)
actions = policy.decode_actions(trace.states[:, -1])
```

Under Halo's bf16 FSDP2 wrap the expert's layers keep the forward-input cast off for the whole policy
([The expert](flow-expert.md#the-expert)). The backbone then receives fp32 pixel values, which both vision towers
cast to their weights' dtype, and computes in bf16, while the expert receives fp32 noisy actions and times.
`tests/cpu/robotics/test_flow_expert.py` runs the shared Flow-SDE contract over both families beside the tiny
backbone: the `zero` schedule's Euler replay, a stochastic trace rescored to ratio 1 directly and through
`evaluate_flow_rows`, and this wrap.

## Command spans

`CommandConditioningAdapter` (`commands.py`) conditions the expert on a span the backbone writes after each prompt:
the reasoning, the tool call and the end of the turn, in the family's own format. Ministral 3 writes its reasoning as
plain content before `[TOOL_CALLS]`, and Neso-4B before `<tool_call>`, since the family keeps `enable_thinking=False`.

- Prompt: `tools` is the tool schema the family's chat template lists, such as `ROBOT_TOOLS`. Under `show_feedback`
  the user turn ends with `Feedback: <text>`, or `Feedback: none.` for a decision shown no correction. Without either,
  a decision renders bit for bit as `VlmConditioningAdapter` renders it.
- Budget: `COMMAND_FLOW_TOKEN_BUDGETS` pads every row to 912 tokens for Ministral 3 and 1024 for Qwen3.5, room for
  the longest LIBERO-Object or LIBERO-Spatial prompt with `ROBOT_TOOLS` and the longest rule feedback, then a span of
  `LIBERO_TOOL_COMMAND_MAX_TOKENS` (112), the default `max_span_tokens` ([Commands](#commands)). `build_observations`
  raises when a prompt leaves fewer than `max_span_tokens` positions.
- Terminator: a span ends at the tokenizer's `eos_token`, `</s>` for Ministral 3 and `<|im_end|>` for Qwen3.5, the
  token each template writes after an assistant turn. The adapter refuses a processor whose template ends the turn
  otherwise, such as a Qwen3.5 tokenizer whose eos is `<|endoftext|>`.
- Span vocabulary: `span_vocabulary` admits every id the tokenizer has but the config's image and video
  placeholders, which the forward would read as frames, so a sampled one would fail the next encode. Qwen3.5's head
  also has 243 ids past its tokenizer, which no span holds. The span logits are -inf outside the span vocabulary, so
  drawing and scoring share one softmax, and `with_spans` refuses a span holding such an id.

`build_observations` gives each row an empty span, and `with_spans(observations, span_ids, span_lengths,
sampled=...)` sets one. `encode` writes each row's span at its first pad, attended, and runs the backbone's forward
once. That forward gives the expert `feature_layer`'s states over prompt and span. Its head also projects the logits
predicting each span slot, at the position before the slot, through `logits_to_keep` as per-row positions `[B, M]`.
The head thus runs inside the backbone's forward, where an FSDP2 wrap's hooks cover it, and its logits are cast to
fp32. Causal attention keeps every prompt position blind to the span, so the expert reads the span only through the
span's own positions.

`encode_frames` encodes the frames as the forward takes them in `mm_encoder_outputs`, a Pixtral tower's one per call,
and `encode` takes them as `frames` or encodes them itself, so a sampler encodes a decision's frames once.
`span_logits=False` projects no span logits, for the conditioning a motor decision's denoising chain reads. It stops
the decoder one layer above the read layer, whose input is the read state; the last hidden state has passed the final
norm. The features are those of the whole forward bit for bit.

The cached decode a sampler drafts spans with ([Flow-matching action expert](flow-expert.md#command-spans)) runs the
backbone's own forward with its cache:

- `prefill_span_draft` runs it over each row's prompt and span, as `encode` writes them, up to the shortest row's, so
  no pad enters it.
- `step_span_draft` then reads each row's next prompt token, then its span tokens, with no attention mask or positions.
  The backbone places each token after its cache as an unpadded decode would. Qwen3.5's M-RoPE takes the rope deltas
  its prefill computed, and its linear-attention layers run from states no pad reached.
- The draft's logits equal the encode's within float rounding, 5e-7 on the tiny towers on CPU, and the sampler records
  none of them.
- The prefill refuses a frame placeholder past the shortest row, where no step could read the frame. That takes one
  prompt's text before its frames to outrun another's text after them.

On one H200 at fp32 `highest` (job 19369520), the phase-1 Ministral 3 command expert sampled twelve planning decisions
of a joint GRPO store in batches of four:

- a `sample_span` call took 1.5 to 2.3 s, spans up to 82 tokens long;
- none of the 1,817 drafted tokens was rejected, and every recorded log-probability equals the update's re-score bit for
  bit, in grad mode too;
- a motor decision's encode of four rows took 0.41 s, against 0.65 s through every layer.

`sampled` marks the rows whose decision sampled their span. A decision that keeps an earlier span re-encodes it on its
own observation and holds no token of its own. As with prompts alone, a row's features and span logits encode alike
alone and batched, and bit for bit alike in every slot of one batch shape.

Given `command_feature_scales`, the [command features'](#command-features) scales, the adapter hands the expert each
decision's command as numbers: its `command_feature_dim` is their width, its observations carry them under
`command_features`, and `encode` passes them into the conditioning as given. Without it the adapter takes no such
entry.

`to_json_dict` adds the tools, `show_feedback`, `max_span_tokens`, the terminator and, with command features, their
layout version and scales to the record, and its rendered probe includes the tools and the feedback line. The tools are
JSON text: Ministral 3's template writes the schema with `tojson`, in its keys' own order, which a record stored with
sorted keys would lose. The policy over this adapter, its loss and its span sampler are in [Flow-matching action
expert](flow-expert.md#command-spans).

## Saving and loading

`save_vlm_flow_expert(policy, directory, backbone_name=..., backbone_revision=...)` (`checkpoints.py`) saves the
expert, and the [value head](flow-expert.md#state-values) when the policy has one, as every
[LIBERO flow family](flow-expert.md#on-native-libero) does. The record holds:

- the adapter's `to_json_dict`: the model type, the family's settings, the read layer and width, the prompt and both
  bounds, with sha256s of the processor (its settings, chat template and tokenizer state) and of the text a fixed
  probe decision renders to;
- the backbone's name and revision as given, a fingerprint of its weights, the dtype they hold and each tower's
  attention kernel;
- the dtype of the weights outside the backbone.

The weights fingerprint is the one GEM-4's rollouts record (`halo/robotics/policies/fingerprints.py`): every state-dict
entry rounded to bf16, so the dtype the backbone loads in does not count. It cannot tell apart two fp32 backbones that
differ by less than a bf16 rounding step, as one RL update at a small learning rate leaves them.

A backbone that trained is saved with the expert. Given `derived_from`, the save first gathers the backbone's weights
whole across FSDP2 ranks, at the dtype they hold (fp32 under a full-scope update). It writes them with the config and
the processor into `<expert>/backbone` as `save_pretrained` lays them out: the release's tensor names, a tied parameter
once. The directory loads as a model by itself. The record then holds:

- `backbone.name` as the relative path `backbone` and `revision` null, beside the trained weights' fingerprint;
- `processor`, the name and revision of the release the backbone derives from, since the processor never trains;
- `derived_from`, from `build_derived_from`: the parent expert's backbone name, revision and weights fingerprint, and
  the parent's checkpoint fingerprint, the one its rollouts record;
- `backbone_file_sha256`, the sha256 of `backbone/model.safetensors`, since the weights fingerprint misses an fp32 step
  below a bf16 rounding step. The family's load calls `verify_saved_backbone_file` before it reads the backbone, which
  refuses a file that no longer hashes to it, naming the file, and a record that holds none; the checkpoint
  fingerprint includes it.

An expert over a frozen backbone writes no `backbone/` and none of these entries.

The record's `format` is its adapter's `record_format`: `halo-vlm-flow-expert/3` for `VlmConditioningAdapter`, and
`halo-vlm-command-flow/1` for a `CommandConditioningAdapter`, whose `to_json_dict` adds the command interface. A
command record holds `command_features` only when its expert reads them; one without the entry, as every record
written before the entry existed, loads an adapter that hands none and an expert without a command projection, and one
of another layout version is refused.

`load_vlm_flow_expert(directory, backbone, processor, adapter_class=..., policy_class=...)` rebuilds the adapter from
the record with the adapter class's `from_record`, and the expert and value head at their saved dtype in a
`policy_class` of the saved config. It refuses, naming the keys, a backbone or processor that would
condition the expert otherwise: other weights, dtype or attention, another model type, family setting, read layer or
width, another processor or another rendering of a decision. Two releases of one architecture, such as Neso-4B and
Qwen3.5-4B, differ only in the weights fingerprint. It refuses a record of another format than the adapter class's:
a `/2` record holds a chat prompt format, which this adapter no longer writes. A record holding `derived_from` names a
backbone inside its own directory; `resolve_backbone_source` joins the path to the directory, so deleting the parent
leaves nothing dangling, and `resolve_processor_source` reads the processor from the release.

## Native LIBERO

`VlmLiberoFlowFamily` (`libero.py`) is the VLM family of the [LIBERO flow families](flow-expert.md#on-native-libero).
`VlmFlowLiberoPolicy` binds a saved expert to the [native LIBERO server](libero-simulator.md) on
`LiberoFlowPolicyBase`, as SmolVLA's binding is. A `FlowModelWorker` builds every forward's tensors with
`build_libero_flow_observations` at its `max_batch` rows and the family's token budget. It samples the chunk under the
cohort's Flow-SDE schedule, and the binding records the path in the tensor store. `vlm_flow_libero_fingerprints` names
the expert's weights and config beside the backbone's identity, the inputs (processor, prompt and its rendering,
family, read layer, embodiment) and the bounds. `vlm_flow_numerics` records the `flow_expert_numerics` of both towers'
attention as every rollout's `inference` provenance.

Loading a saved expert reads the backbone and processor its record names, at its dtype and attention, then the expert
over them. `collect_rollouts.py --policy flow_expert --model <expert>` runs it on a frozen LIBERO cohort or seeded
tasks, with `--seed` and a Flow-SDE schedule as for SmolVLA.

`save_updated_expert(policy, directory, parent=..., backbone_trained=...)` saves an RL update of the expert in
`parent`. It saves the backbone with the expert when the backbone trained, or when `parent` holds its own backbone,
since `rl_rounds.py` deletes older rounds; otherwise it saves the expert alone over the backbone `parent` names.
`tests/cpu/robotics/test_vlm_backbone_export.py` trains a tiny backbone one step, and the reload gives every weight
and a decision's transition log-densities bit for bit. It also saves the update from two gloo ranks under a bf16 FSDP2
wrap and reloads it unsharded, and shows that a flipped sign bit in `backbone/model.safetensors` is refused; a change
below a bf16 rounding step would load, but for a command expert's.

## Command decisions on native LIBERO

`VlmCommandLiberoFlowFamily` (`command_libero.py`, `vlm_command`) is the family of experts that write a
[command](#commands) before they act. It takes the `vlm` family's prompt, bounds and saves, adds `LIBERO_ROBOT_TOOLS`
and the feedback line, and pads every decision to the family's `COMMAND_FLOW_TOKEN_BUDGETS` entry:

- `build_policy` loads the backbone in fp32, the dtype an update trains it in, refusing any other, and freezes it as
  every family's SFT policy is.
- `load_warm_start_expert(policy, init_expert)` loads every weight outside the backbone from a `vlm` or `vlm_command`
  expert. It refuses, naming the keys, an expert over other backbone weights, another model type, read layer or width,
  other state or action bounds, or other expert sizes. A policy that reads command features keeps its command
  projection as built, at zero output, when the expert read none, and otherwise needs the expert's feature scales; a
  policy that reads none refuses an expert that did.
- `resolve_command_feature_scales(config)` gives the adapter's command features from the expert config: none unless
  it sets `command_features`, else the elapsed steps over its `max_command_steps` at the default scales.
- `save_expert` and `save_updated_expert` save as the `vlm` family does, the backbone with the expert once it trained,
  into the command record. `save_updated_expert` also takes as its parent the `vlm` expert the policy warm-started
  from, when the backbone trained: a full-scope SFT saves an update of that expert ([Training](#training)).

`VlmCommandFlowLiberoPolicy` binds an expert to native LIBERO with `feedback_shown = 1`, holding its adapter, which
holds no weight, to render each decision's prompt ids, which the decision records. Each decision either plans or
carries the command in force:

- A planning decision's payload carries no span. The [`CommandFlowModelWorker`](rollouts.md#inference-workers) draws
  one, reads it back with `find_tool_command` and samples the path on the decision with its span. The output holds the
  span's ids, fp32 log-probabilities and text, the parsed `command` and the path (`command_flow`); a span that parses
  to none is recorded as an invalid output with its tokens and no path, and ends the episode `invalid_action`.
- A motor decision's payload carries the planning decision's span ids, which the worker re-encodes on the current
  observation, drawing no token; the decision records that planning decision as `command_from`.
- A planning decision that ends a command records why in `replan_reason`.
- The payload adds the latest correction's text, shown as `Feedback: <text>`, and where the command in force was
  issued: `command_state`, the 8-D state of the decision that samples or sampled it, and `command_steps`, the steps
  executed since, 0 for a planning decision. The digest covers the text, the span, `command_from`, the reason and,
  for an expert that reads command features, the command's state and steps, so `prepare_recorded` rebuilds both
  kinds.
- For an expert that reads [command features](#command-features), the worker rebuilds a planning decision's features
  once it has drawn the span, from the payload with that span, through the family's `command_feature_rows`, as an
  update rebuilds them; its sampler encoded the decision under the features of no command.

An episode's first decision plans. A later one plans again when `CommandReplanRule.resolve_replan` gives a reason, in
this order: a correction issued since the span, `max_steps` steps executed under it (the expert config's
`max_command_steps`, counted from the observations' step indices, so `executed_steps` does not change it),
completion, then a stall. It reads three native LIBERO states, the planning decision's, the last decision's and the
current one, through LIBERO's `read_end_effector_pose` and `read_gripper_gap` (`halo/robotics/libero.py`), and the
gripper commands the last chunk executed, read from the last output's chunk:

| Command | Completed | Stalled |
|---|---|---|
| `move_by` | the [executor](#executing-commands)'s `is_pose_reached` at `resolve_move_by_target` of the planning decision's pose: within 5 mm, and 0.05 rad when it turns | the last chunk brought it less than 0.5 mm closer and turned it less than 0.005 rad closer, a tenth of each tolerance |
| `set_gripper` | every gripper command of the last chunk went the command's way, and `is_gripper_settled` over the chunk's two ends: moved less than 1 mm, at least 0.07 m apart for `open` | the gap moved less than 0.5 mm the commanded way |
| `move_to` | never: LIBERO records no base position to place its base-frame target | the end effector moved less than 0.5 mm |

A gap already steady before a chunk says nothing of a close or open the policy never ran, so the policy's rule also
asks for the commands; the executor runs its own commands and checks the gap alone. The step cap is a re-plan, not an
end: the policy then plans the rest of the move.

`vlm_command_libero_fingerprints` adds the command interface to the processor fingerprint: the tool schema's sha256,
the span bound and terminator, the budget, the feedback line, `feedback_shown`, the record's `command_features` where
it has them, the rule's settings and the executor's completion tolerances.

`tests/cpu/robotics/test_vlm_command_flow_libero.py` collects two members of an episode on the fake LIBERO server on
each tiny tower, their spans forced to one `move_to`, and re-encodes every planning and motor decision beside another
at the worker's two rows. That re-encode gives the recorded token log-probabilities and transition log-densities bit
for bit. It also pins the decisions a chunk cap of 3 and one correction give, the re-plan conditions the binding reads
off synthetic states, each rule condition at its threshold, an invalid span's record and the save, reload and warm
start.

## Commands

`libero_tool_commands.py` (`halo/robotics/policies/`) defines the command a policy writes on native LIBERO as text:
one reasoning sentence and one call to `LIBERO_ROBOT_TOOLS`, the [robot tools](chat-policies.md#action-formats)
without `move_base`. A `ToolCommand` holds exactly the arguments its tool declares, and the
[demonstration labels](demonstrations.md#subgoal-labels) are commands.

- `render_tool_command_ids(processor, command, chat_template_kwargs=...)` renders the command as an assistant turn
  with `tool_calls` through the family's own chat template and returns the ids after the generation prompt, through
  the turn's end, the tokenizer's `eos_token`. The span is the same after any prompt, with a tools block or without.
- `find_tool_command(processor, span_ids, syntax)` reads a span back, or returns None unless it ends at its first turn
  end and holds a reasoning sentence, then exactly one call with the declared arguments, and nothing after the call.
  A tool named with Neso-18K's `mcp__robot.` prefix is the same tool.

The reach of the milk task, as each family writes it after its generation prompt:

```text
Ministral 3:  The milk is the target; reaching it first.[TOOL_CALLS]move_by[ARGS]{"eef_position_delta": [0.1234, -0.0567, -0.2]}</s>
Neso-4B:      The milk is the target; reaching it first.

              <tool_call>
              <function=move_by>
              <parameter=eef_position_delta>
              [0.1234, -0.0567, -0.2]
              </parameter>
              </function>
              </tool_call><|im_end|>
```

`LIBERO_TOOL_COMMAND_MAX_TOKENS` bounds a span at 112 tokens. The longest label any LIBERO-Object or LIBERO-Spatial
task can get, the top-drawer bowl's reach turning on all three axes, renders to 110 tokens under Neso-4B, whose
tokenizer writes each digit as its own token, and 87 under Ministral 3. The demonstrations' own labels reach 106 and 83,
with medians of 42 to 48 and 29 to 35 tokens. A Neso-18K SFT checkpoint of Ministral 3 writes the same spans as
Ministral 3.

### Executing commands

`ToolCommandExecution` (`libero_tool_executor.py`) runs one command on native LIBERO, closed loop. Each action is the
OSC_POSE delta from the pose measured before its step (`robot0_eef_pos`, `robot0_eef_quat`) to the step's reference
pose, clipped per component to the controller's full scale, 0.05 m and 0.5 rad, beside the gripper command.

- `move_by` follows Neso's executor at LIBERO's pace. Its references run a rest-to-rest quintic,
  `10u³ - 15u⁴ + 6u⁵`, from the entry pose to the entry pose plus `eef_position_delta` turned by
  `eef_rotation_delta_deg`, in the shortest time within `LIBERO_MOVE_LIMITS`, then hold the target. The turn is read
  as Neso's tools read it: fixed-axis XYZ Euler degrees, composed in the world frame before the entry orientation
  (`resolve_tool_turn`), the form the [labels](demonstrations.md#subgoal-labels) write
  (`resolve_tool_turn_degrees`). The gripper keeps the command in force.
- `set_gripper` holds the wrist at the entry pose while the fingers settle.
- `move_to` is refused: it names a position in the robot base frame, and LIBERO records no robot base.

`LIBERO_MOVE_LIMITS` are 0.29 m/s, 2.4 m/s², 0.48 rad/s and 3.3 rad/s², about the 90th percentile of the
demonstrators' per-segment peaks over the 1,450 reach and carry segments of the clean one-grasp LIBERO-Object and
LIBERO-Spatial train demonstrations. At Neso's own 0.1 m/s, 0.2 m/s², 0.5 rad/s and 1 rad/s², a demonstration's
labels take a median of at least 271 steps on LIBERO-Spatial, past its 220-step horizon, and 346 on LIBERO-Object,
past 280; 7% and 6% fit. At LIBERO's limits the lower bound is a median of 134 and 157 steps, and every
demonstration fits (each `move_by` at its quintic and hold, each `set_gripper` at the 22 steps the real server
takes).

A command ends at the first observation where it completed, or at its step cap:

| Command | Completed when |
|---|---|
| `move_by` | the quintic and 5 held steps ran, and the end effector is within 5 mm of the target, and within 0.05 rad when the command turns |
| `set_gripper` | the finger gap, `robot0_gripper_qpos[0] - [1]`, moved less than 1 mm over the last chunk and, opening, stands at least 0.07 m. A Phase-1 teacher also finishes its lift on an open-to-close command |

The [Phase-1 teacher](rollouts.md#running-it) lifts 10 cm along world z after the fingers settle on a new close.
It uses the same quintic and position tolerance as a move. Opening or repeating a close holds the wrist in place.
The trajectory records the lift in metres under `tool_executor.grasp_lift_m`.

`LiberoToolCommandPolicy` (`libero_tool_policy.py`) binds a tool-call policy to native LIBERO. Its worker answers the
shared LIBERO payload with `span_ids`, the span through its turn end, and `token_logprobs`. The binding reads the
span with `find_tool_command`, and the rollout runs the command as one decision under a
[step controller](rollouts.md#step-controllers), a `move_by` keeping the gripper command the last step ran (open
before the first). The decision's output holds the span's text, ids and log-probabilities and every action the
execution sent, and the steps hold each observation, so replaying the execution on them gives the recorded actions.
A span that writes no command LIBERO executes ends the episode `invalid_action`, its tokens recorded. Each
execution's outcome, `completed` or `step_cap`, goes into the rollout's `step_controller_outcomes`, and its
`embodiment_adapter` adds `tool_executor`: the rule (`LIBERO_TOOL_EXECUTOR`), the chunk and the step cap. The binding
refuses a step cap of one chunk or less, as a `set_gripper` needs a chunk of steady gap to complete.

`tests/cpu/robotics/test_libero_tool_executor.py` holds the controller to a kinematic Panda, and
`test_libero_tool_rollouts.py` runs a real LIBERO-Spatial demonstration's four labels through the runner on the fake
server.

### Command features

`build_libero_command_features(command, issued_state, current_state, elapsed_steps=..., state_bounds=...,
scales=...)` (`libero_command_features.py`) writes a command as an fp32 vector of `LIBERO_COMMAND_FEATURE_DIM` (29)
numbers, a pure function of the parsed command and two 8-D payload states in lerobot's layout: the one the command was
issued at and the current one. `LIBERO_COMMAND_FEATURE_PARTS` names where each part lies:

| Part | Width | Value |
|---|---|---|
| `tool` | 3 | one-hot over `LIBERO_ROBOT_TOOLS` |
| `issued_position`, `issued_orientation` | 3, 6 | the issuing pose |
| `target_position`, `target_orientation` | 3, 6 | a `move_by`'s `resolve_move_by_target` from the issuing pose, the turn read by `resolve_tool_turn` |
| `remaining_translation` | 3 | the target's position less the current one, in the world frame |
| `remaining_rotation` | 3 | the world-frame turn from the current orientation to the target's, as a rotation vector |
| `gripper` | 1 | +1 for `set_gripper` close, -1 for open, 0 otherwise |
| `elapsed_steps` | 1 | executed steps since the issue |

- An orientation is its rotation matrix's first two columns, which stay continuous where the axis-angle of LIBERO's
  downward gripper wraps past pi.
- Only a `move_by` resolves a target: for `set_gripper` and `move_to`, whose base-frame target LIBERO cannot place, the
  target and remaining parts are 0. A decision with no command, as one yet to draw its span, gets 0 in every part.
- `LiberoCommandFeatureScales` holds the normalization: positions map through the state bounds' eef-position
  dimensions, unclipped; the remaining translation is divided by `translation_m` (0.1), the remaining rotation by
  `rotation_rad` (0.5) and the elapsed steps by `max_steps`, the expert's `max_command_steps`, so a command at its step
  cap reads 1. The record keeps the scales beside the layout: `LIBERO_COMMAND_FEATURES_VERSION`, the parts and the
  tool order the one-hot follows. A record of another layout is refused.
- The vector is computed in fp64 and rounded once, so equal inputs give equal bits. A command whose numbers pass
  fp32's range raises, as its features would turn every density into NaN.

`build_libero_command_feature_rows(adapter, rows)` (`command_libero.py`) gives the features of payload rows: each
row's command is its `span_ids` read back in the family's tool-call syntax, issued at its `command_state`
`command_steps` executed steps before its `state`, under the adapter's scales and state bounds. A row without a span,
or whose span parses to no command, gets the features of no command, and a row whose span parses without its
`command_state` and `command_steps` raises. `build_libero_command_observations` adds them for an adapter with command
features, so training rows, rollout decisions and an update's rows all build them through it.

`tests/cpu/robotics/test_libero_command_features.py` pins each part on hand-made states: a `move_by`'s target and what
remains at its issue and at its target, a reversed `move_by`'s flipped translation, each `set_gripper`, a `move_to`, no
command, and the orientation across the axis-angle's wrap. `test_vlm_command_flow_libero.py` collects episodes of an
expert that reads them: every decision's rebuilt payload names its command's issuing state and steps, every rebuilt
feature row is bit for bit one the worker's expert read, and every decision re-encodes to its recorded log-densities.

On the real halo-libero server (CPU job 19323219, from LIBERO-Spatial starts), `move_by` commands of 5 to 24 cm, two
of them turning 20 degrees, completed in 12 to 40 steps, within 4.9 mm of their targets and, turning, 0.009 rad, at a
peak of 0.09 to 0.29 m/s; one step of one command reached full scale. `set_gripper` closed and opened in 22 steps
each, the arm drifting under 0.5 mm, and the open fingers stood 0.078 m apart. The fixture demonstration's reach label
ended within 1.6 cm of the height where its demonstrator closed, from five init states (CPU job 19321576).

Limits:

- The fixture's 0.30 m reach took 50 and 62 steps on the real server, past a 6-chunk cap of 48 steps.
- Phase-1 carry commands assume a raised grasp. In 50 LIBERO-Spatial episodes from the recovery-75 command policy,
  all 16 sampled carries immediately following a close asked for a downward move. The eight pairs in successful
  episodes began their carries a median 10.6 cm above the issuing grasp pose. The teacher's lift accounts for this
  vertical motion. It cannot reproduce the lateral motion of a particular demonstration.
- RoboCasa's `RobotToolCodec` reads `eef_rotation_delta_deg` as a rotation vector in degrees, so past small turns one
  call turns the arm differently on RoboCasa and on LIBERO.

## Training

The [LIBERO flow SFT path](flow-expert.md#on-native-libero) trains the VLM family with `flow_family: vlm`.
`examples/sft/libero/` holds a recipe per backbone, each over LIBERO-Object and LIBERO-Spatial together:

```bash
halo launch libero-flow-sft <copy of examples/sft/libero/neso-4b-libero-flow.yaml>
```

- The bounds are `libero_demonstration_bounds` over every step of the train splits together: one suite alone gives its
  manifest's q01 and q99.
- The backbone loads at the run's dtype (bf16 by default, the releases' own) and stays frozen. The expert keeps fp32
  weights and AdamW state; on one GPU it also computes in fp32, the arithmetic the rollout worker samples with, at a
  cost the backbone's encode dwarfs. Under torchrun's FSDP2 wrap it computes in bf16 over fp32 shards.
- The recipes save no trainer checkpoint: each would hold the frozen backbone too, 7 to 9 GB.

`tests/cpu/robotics/test_libero_flow_sft.py` ingests two synthetic LeRobot sets, one per suite. A demonstration's
step-0 row shows the expert the set's own frames, state and actions, and the collator builds the tensors the worker's
builder builds from the payload. The script trains on both suites, logs the held-out loss, resumes from its checkpoint
and saves an expert that loads back over its backbone through the fingerprint check. The `libero-flow-sft`
entry-script row (`tests/gpu/trainers/other/test_entry_scripts.py`) runs the same on two ranks under FSDP2 with
`vlm_flow_export_checks`: the checkpoint holds the backbone as loaded and an expert moved since step one, and the
expert saved at the end is the last checkpoint's. On tiny towers, 30 frozen-backbone steps at batch 8 take the loss at a
fixed noise draw from 1.87 to 0.86 (Ministral 3) and 0.87 (Neso-4B).

The `vlm_command` family trains its commands on the same demonstrations
(`examples/sft/libero/ministral3-3b-command-flow.yaml`, recovery-75 in fp32):

- `window_rows` takes each demonstration's `decision_stride`-th steps and the first step of each of its
  [subgoal segments](demonstrations.md#subgoal-labels) at the expert's `chunk_size`. Each row carries its segment's
  phase and command span, as `render_tool_command_ids` writes it through the family's template. The segment's first
  step is its one planning row, which samples the span, so a `move_by` label runs from the step that plans it. The
  segment's other rows carry the span. Validation rows are cut the same way at `eval_decision_stride`.
- Each window masks and zero-pads actions from the next command onward. A reach window ends before the first
  gripper close, which becomes the first target of the grasp window.
- The loss is the span's cross-entropy over planning rows alone, plus `flow_loss_weight` times flow matching over every
  row under its span ([Command spans](flow-expert.md#command-spans)). A carried span adds no cross-entropy: mid-segment,
  the right command would be the rest of the move, not the label.
- Each row carries its segment's planning row's 8-D state as `command_state` and the steps since as
  `command_steps`, as a rollout's payload carries them, so its [command features](#command-features) come from the
  states the demonstration recorded. A `move_by` row's remaining translation is what the arm still travels to the
  segment's end.
- The weighting is per micro-batch. Its cross-entropy is the mean over its planning rows' span tokens, 0 when it holds
  none, and its flow matching the mean over every row's targets. About 12% of the rows plan at stride 4, so at batch 4
  about 60% of micro-batches hold no planning row and add flow matching alone. Training logs each micro-batch term,
  `span_cross_entropy` and `flow_matching`, averaged since the last log, beside `loss`.
- `trainable_scope: full` trains the whole policy in fp32. It needs `init_expert`, a `vlm` or `vlm_command` expert of
  the same backbone and bounds that starts the expert, and saves the backbone with the expert as an update of that
  expert. The saved `backbone/` holds the processor too, so a later run loads it as `model_name_or_path` beside that
  expert as `init_expert`. `action_expert` trains the expert over the frozen backbone and saves it as the `vlm` family
  does.
- `exclude_flagged` leaves out every train and validation demonstration that `subgoal_report` flags, the
  [label checker's](demonstrations.md#checking-the-labels) `report.json`. The report must hold each manifest the run
  reads, found by its digest, labeled at the expert's `chunk_size`. With that filter, `train_grasp_recoveries`
  can add [successful retries after an empty grasp](demonstrations.md#checking-the-labels) to training.
- `primitive_store` and `primitive_manifests` add the train rows of [primitives](demonstrations.md#primitive-commands)
  at `decision_stride`, after the demonstrations'. A primitive's rows carry its command from its first step and none
  samples it: the command was given, not chosen from the observation, so they add flow matching alone. The bounds stay
  the demonstrations'.
- `teacher_store` and `teacher_manifest` add flow-matching targets from [command-teacher episodes](demonstrations.md#command-teacher-episodes).
- `instruction_dropout` shows `Task: follow the command` in place of the instruction on that share of the rows that
  carry their span, drawn from the run's seed. Frames, state and span stay, and a planning row keeps its instruction,
  since its cross-entropy asks the backbone to write the command from the task.
- With `eval_manifests`, each evaluation, and one at the run's last step, also logs the
  [command metrics](evaluation.md#command-following) of the validation rows beside `eval_loss`. Their greedy spans
  decode outside the policy's call, so the script refuses them across FSDP2 ranks.
- The recipe sets `command_features: true`: its expert reads the command features beside the span, its projection
  starting at zero output, as the `vlm` expert it warm-starts from has none. It steps the backbone at
  `learning_rate` 1e-5 and the expert with its projection at `expert_learning_rate` 1e-4, each decaying under
  `cosine_with_min_lr` to a tenth of its own rate (`min_lr` 1e-6 over `learning_rate`).
- The recipe saves the policy every 300 steps into `expert-<step>`, about 15.5 GB each, and its run sets
  `HALO_FP32_MATMUL_PRECISION=high`, TF32 for the SFT's matmuls; rollouts and the RL update keep `highest`. The bars
  its command check holds the result to are beside it, `ministral3-3b-command-flow.bars.json`.
- `ministral3-3b-command-flow-retries-primitives.yaml` trains the same policy and schedule with
  `train_grasp_recoveries` and the balanced primitive train manifests, and saves only at the end.

The fields are in [LiberoFlowSFTScriptArguments](../reference/configuration-reference.md#liberoflowsftscriptarguments).
`tests/cpu/robotics/test_libero_command_flow_sft.py` runs the family on a tiny Ministral 3. A full-scope run lowers
the held-out span cross-entropy and flow-matching loss, and saves a backbone `vlm_command` reloads bit for bit and a
second run trains from. Every segment of one-grasp demonstrations plans once, its `move_by` from that step, at strides
4 and 16, and every row's command features are bit for bit the feature function's at the states the store records. An
`action_expert` run writes the files of the family's plain save.

## Measured on LIBERO

The recipes (`examples/sft/libero/`) train each expert on one H200, the backbone in bf16 under SDPA and frozen, the
expert at its defaults in fp32 (8 x 7 chunks, width 512, 6 layers; 27.6M parameters over Ministral 3, 27.3M over
Neso-4B). A run is three passes over the 108,137 train windows of LIBERO-Object and LIBERO-Spatial, 10,140 steps at
batch 32, scored every 500 steps on every 8th step of both validation splits (1,514 windows).

| | Ministral 3 3B (job 19230919) | Neso-4B (job 19230920) |
|---|---|---|
| Step time, and the whole run | 0.56 s, 1 h 48 m | 0.33 s, 1 h 07 m |
| Held-out loss at steps 500, 5,000 and 10,000 | 0.284, 0.168, 0.142 | 0.270, 0.162, 0.141 |
| LIBERO-Object successes | 44/50 | 46/50 |
| LIBERO-Spatial successes | 33/50 | 45/50 |

The closed-loop runs (jobs 19234789 and 19234788) play the cohorts `libero-object-smolvla-ode-10x5` and
`libero-spatial-smolvla-ode-10x5` (10 tasks x init states 0 to 4) under the `zero` schedule, 10 Euler steps and one
action per decision. On those cohorts SmolVLA's release through Halo succeeds in 45/50 and 39/50. The episodes are
in-distribution: the demonstrations come from the same tasks and the same init-state distribution.

The two experts reach the same held-out loss, and Ministral 3's still fails 17 Spatial episodes to Neso-4B's 5. Most
of those pick the named bowl and hold it over the plate's edge without releasing it. On LIBERO-Object both experts fail
mostly by missing the grasp and running the rest of the motion; Ministral 3 then closes on the basket and lifts it.
What the features carry: shuffling them among nearby held-out windows costs Ministral 3 0.002 in held-out loss and
Neso-4B 0.061 (experts trained 600 steps on LIBERO-Spatial), so Neso-4B's features tell nearby windows apart and
Ministral 3's barely do.

## Limits

- A trainer checkpoint holds the whole policy, frozen backbone included, and no conditioning record; the expert a run
  serves is the one the script saves at the end.
- Ministral 3's tower runs two calls per decision, one per frame, in SFT as in rollouts and updates.
- The backbone runs every decoder layer, the half above the read included, but for a command adapter's encode without
  span logits.
- Halo's FSDP2 wrap finds no decoder-layer list under `backbone`, so it shards the policy as one group, all-gathered
  for the whole forward.
- LoRA and full fine-tuning of these backbones have not run on the real checkpoints.
- Under `trainable_scope: full`, each `expert_save_steps` snapshot also writes the backbone, 15.5 GB for Ministral 3
  in fp32.
- A span sampler's batch fails at the draft's prefill when one decision's text before its frames outruns another's text
  after them: 92 tokens on Ministral 3 and 100 on Qwen3.5 with no feedback. The longest and shortest LIBERO-Object or
  LIBERO-Spatial instructions differ by 9.
