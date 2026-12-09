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

## Saving and loading

`save_vlm_flow_expert(policy, directory, backbone_name=..., backbone_revision=...)` (`checkpoints.py`) writes every
weight outside the backbone at its dtype (`flow_heads.safetensors`: the expert's and, when the policy has one, the
[value head](flow-expert.md#state-values)'s), the `FlowExpertConfig` and `conditioning.json`. The record holds:

- the adapter's `to_json_dict`: the model type, the family's settings, the read layer and width, the prompt and both
  bounds, with sha256s of the processor (its settings, chat template and tokenizer state) and of the text a fixed
  probe decision renders to;
- the backbone's name and revision as given, a fingerprint of its weights, the dtype they hold and each tower's
  attention kernel;
- the dtype of the weights outside the backbone.

The weights fingerprint is the one GEM-4's rollouts record (`halo/robotics/policies/fingerprints.py`): every state-dict
entry rounded to bf16, so the dtype the backbone loads in does not count. Under an FSDP2 wrap every rank calls the save:
it reshards, gathers the expert and value head to whole tensors and fingerprints the sharded backbone, and the save
rank writes. The checkpoint holds no backbone weights. A backbone that trained, a merged LoRA included, is
fingerprinted as it is at the save, so it is saved on its own and loaded back as the backbone.

`load_vlm_flow_expert(directory, backbone, processor)` rebuilds the adapter from the saved bounds and prompt and loads
the expert and value head at their saved dtype. It refuses, naming the keys, a backbone or processor that would
condition the expert otherwise: other weights, dtype or attention, another model type, family setting, read layer or
width, another processor or another rendering of a decision. Two releases of one architecture, such as Neso-4B and
Qwen3.5-4B, differ only in the weights fingerprint. Loading also refuses saved weights that are not exactly the rebuilt
policy's outside the backbone, in either direction, and a record whose format is not `halo-vlm-flow-expert/3`: a
`/2` record holds a chat prompt format, which this adapter no longer writes.

## Native LIBERO

`VlmLiberoFlowFamily` (`libero.py`) is the VLM family of the [LIBERO flow families](flow-expert.md#on-native-libero).
`VlmFlowLiberoPolicy` binds a saved expert to the [native LIBERO server](libero-simulator.md) on
`LiberoFlowPolicyBase`, as SmolVLA's binding is. A `FlowModelWorker` builds every forward's tensors with
`build_libero_flow_observations` at its `max_batch` rows and the family's token budget. It samples the chunk under the
cohort's Flow-SDE schedule, and the binding records the path in the tensor store. `vlm_flow_libero_fingerprints` names
the expert's weights and config beside the backbone's identity, the inputs (processor, prompt and its rendering,
family, read layer, embodiment) and the bounds. `vlm_flow_numerics` records the backbone's dtype and attention, the
batch shape, the expert's dtype and the fp32 matmul settings as every rollout's `inference` provenance.

Loading a saved expert reads the backbone and processor its record names, at its dtype and attention, then the expert
over them. `collect_rollouts.py --policy flow_expert --model <expert>` runs it on a frozen LIBERO cohort or seeded
tasks, with `--seed` and a Flow-SDE schedule as for SmolVLA.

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

## Measured on LIBERO-Spatial

These runs wrote each decision with the chat policies' `decision_messages` under prompt version 1 and read the
stored frames unturned; the adapter now writes `LIBERO_FLOW_PROMPT` from the shared LIBERO payload, so these experts
predate it.

Each release ran on one H200 with the backbone in bf16 under SDPA and frozen. The expert ran at its defaults: 8 x 7
chunks, width 512, 6 layers, 27.6M and 27.3M parameters with the feature projection. It trained in fp32 in a loop of
its own (`jobs/ij1-vlm-flow/vlm_flow_job.py`, outside the repository), not through `DistributedSFTTrainer` under the
bf16 FSDP2 wrap. The run took 600 steps at batch 32 on the train split's 47,678 windows, with AdamW at 3e-4, 25 warmup
steps and a cosine decay to 3e-5. The held-out loss averages 512 windows of the 42 validation episodes, each batch at
one fixed noise and time draw.

| | Ministral 3 3B | Neso-4B |
|---|---|---|
| Tokens per observation (the two frames' share) | 369 to 378 (220) | 290 to 299 (132) |
| Encode at batch 1 and 32 | 26 and 526 ms | 54 and 294 ms |
| Backbone weights, and the encode's peak on top at batch 32 | 7.2 GiB, 2.7 GiB | 8.6 GiB, 3.3 GiB |
| Held-out loss at steps 0, 100 and 600 | 1.58, 0.45, 0.25 | 1.65, 0.43, 0.24 |

The encode bounds a training step: 0.57 s for Ministral 3 and 0.34 s for Neso-4B, at a peak of 11.5 and 13.1 GiB.

What the backbone adds, on the same 512 windows and draws with the trained experts: the features zeroed, or each row
given another row's features and mask with its own proprioception kept. A batch holds 32 consecutive held-out windows,
so the shuffled features come from other steps of the same two to four episodes, of one or two tasks.

| Held-out loss | Ministral 3 3B | Neso-4B |
|---|---|---|
| Features as encoded | 0.252 | 0.241 |
| Features zeroed | 0.339 | 0.281 |
| Features shuffled | 0.254 | 0.302 |
| Proprioception shuffled, features kept | 0.728 | 0.581 |

Shuffling the proprioception costs 0.476 for Ministral 3 and 0.340 for Neso-4B, far more than any change to the
features. Shuffling features among those nearby windows costs Neso-4B 0.061 and Ministral 3 0.002: Neso-4B's features
tell the windows apart, and Ministral 3's barely do. Zeroing them costs 0.087 and 0.039.

## Limits

- A trainer checkpoint holds the whole policy, frozen backbone included, and no conditioning record; the expert a run
  serves is the one the script saves at the end.
- Pixtral encodes a batch's frames as one sequence, so a frame's offset in it, which the other decisions of its batch
  set, rounds Ministral 3's features: a decision rescored beside other decisions than it was sampled with sits within
  1e-5 of its recorded log-density on CPU. Qwen3.5 encodes each frame alone and rescores exactly.
- The backbone runs every decoder layer, the half above the read included.
- Halo's FSDP2 wrap finds no decoder-layer list under `backbone`, so it shards the policy as one group, all-gathered
  for the whole forward.
- LoRA and full fine-tuning of these backbones have not run on the real checkpoints.
