# RoboCasa SFT

Qwen3.5-4B and Ministral 3 3B train on RoboCasa demonstrations through Halo's own SFT path, `scripts/training/sft.py`
on `DistributedSFTTrainer` and FSDP2, and GEM-4-VLA through the same trainer from its own entry point
([GEM-4-VLA](#gem-4-vla)). No robot-specific trainer is involved. The dataset holds one row per
demonstrated decision, built from the same prompt the [chat policy](chat-policies.md) renders at that decision.
Cross-entropy covers the assistant tokens only.

## Commands

```bash
python scripts/before_training/build_robocasa_chat_sft.py --store <store> \
    --manifest <manifests>/train.json --out <data>/train --action-format action_tokens
# copy examples/sft/robocasa/<model>-robocasa-action-tokens.yaml and set `dataset: <data>/train`
torchrun --nproc_per_node=<gpus> scripts/training/sft.py <the copy>
# the one-update check: save after the first step, with no warm-up and a constant learning rate
torchrun --nproc_per_node=<gpus> scripts/training/sft.py <the copy> --output_dir=<check> \
    --max_steps=1 --save_steps=1 --warmup_steps=0 --lr_scheduler_type=constant
python scripts/after_training/verify_robocasa_update.py <check>/checkpoint-1 \
    --base <model> --base-revision <revision> --step 1
```

The builder verifies the split manifest before it reads any trajectory, and reads each frame back through the image
store's digest check before writing it into the dataset: a frame changed after ingestion stops the build, and
training reads the verified pixels, never the store. It writes `robocasa_prompt.json` beside the dataset, recording
the prompt format and the manifest digest. Both are built in a staging directory beside `--out` and renamed into
place together, so `--out` never exists without its record. Copy the record into the SFT run's `output_dir`: the
policy loaders read a checkpoint's [prompt version](chat-policies.md#prompt-format) from it, and refuse a local
checkpoint that records none unless the version is named. `dataset` is a list field, so it takes no CLI override: set
it in the copy of the recipe.

## Recipes

`examples/sft/robocasa/` pins each model at the revision the chat policy was checked against
([Prompt and training parity](chat-policies.md#prompt-and-training-parity)). Halo's VLM row map fills the
conversation's placeholders from the dataset's `images` column.

| Model | Assistant marker | Notes |
|---|---|---|
| `Qwen/Qwen3.5-4B@851bf6e8` | `<\|im_start\|>assistant\n` | `eos_token: <\|im_end\|>`, `pad_token: <\|endoftext\|>` |
| `mistralai/Ministral-3-3B-Instruct-2512-BF16@ef287ce8` | `[/INST]` | `use_liger_kernel: false` |

## GEM-4-VLA

GEM-4-VLA is no causal LM, so `scripts/training/robocasa_gem4_sft.py` (`halo launch robocasa-gem4-sft`) builds its
rows and hands them to `DistributedSFTTrainer`, whose loss is then the policy's own masked L1 over the next
`action_chunk_len` actions:

```bash
halo launch robocasa-gem4-sft <copy of examples/sft/robocasa/gem4-robocasa.yaml>
```

- `gem4_training_rows` (`halo/robotics/policies/gem4/demonstration_chunks.py`) yields a row every `decision_stride`
  steps. A row holds the payload `Gem4RobotPolicy.prepare` builds for the rollout worker and the demonstrated chunk,
  normalized with the policy's bounds and clipped to [-1, 1] as the release was trained. A chunk cut short by the
  episode's end is zero-padded and masked out of the loss.
- The payload names each frame's file, which the collator opens when it trains. `prepare` first reads the frame back
  through the image store's digest check, so a frame changed after ingestion stops the build.
- `Gem4ChunkCollator` stacks rows through `build_gem4_batch`, the builder the inference worker uses, so training and
  inference read the same tensors.
- Starting from the release, the train split's q01/q99 bounds go into `Gem4Config.robocasa_bounds`, so every
  checkpoint carries them. A fine-tuned checkpoint keeps its own, and a resume reads them from the checkpoint it
  resumes. `load_gem4_policy` normalizes with the carried bounds and raises when bounds passed beside them differ.
- `dataset` names the train split manifest and `demonstration_store` the store it was written over
  ([Gem4SFTScriptArguments](../reference/configuration-reference.md#gem4sftscriptarguments)). The script refuses the
  text-SFT knobs it has no stage for, PEFT included. It clears the toolkit's Liger default, since there is no token
  loss to fuse, and names `actions` as the evaluation label.

`halo/robotics/policies/gem4/checkpoints.py` loads either kind of checkpoint, and on native LIBERO a release or a
policy saved from one ([On native LIBERO](README.md#on-native-libero)). A fine-tune saves its tokenizer
beside its weights, and `load_gem4_tokenizer` reads it; the release ships none and reads Gemma-4's. A `model_revision`
off its default pins a Hub fine-tune and its tokenizer to that commit. A local directory, the release's included,
refuses one, which it would load past, and a resume that loads its checkpoint takes none.
`attn_implementation` reaches both towers; unset, transformers' default stays. The trainer's attended-token count
reads the prompt mask, so for GEM-4 it counts the instruction's tokens alone.

Under FSDP2 the 35 Gemma decoder layers are the shard units, and the rest of the policy (3.9B of its 5.8B
parameters, the per-layer embeddings, action head and vision tower) is one root group. The `robocasa-gem4-sft`
entry-script row (`tests/gpu/trainers/other/test_entry_scripts.py`) trains a tiny GEM-4 on two ranks under FSDP2,
resumes it and loads its export.

On one A100-SXM4-80GB, from the release grown by the RoboCasa row (seed 0), on the CloseFridge target split (1,152
train and 1,092 validation chunks, three demonstrations each):

| Run | Result |
|---|---|
| One update (batch 8, learning rate 5e-5, constant) | loss 0.728, grad norm 135; 845 of 1,057 tensors changed against the grown release |
| Resume to step 2 | loss 0.688 |
| 110 updates (batch 16, the recipe's schedule) | loss 0.727 to 0.139; validation loss 0.163 at step 55, 0.154 at step 110; 4.6 chunks/s |
| Ten 900-step target episodes from that checkpoint (A100 PCIe 80GB) | 0 of 10 succeeded; 0 invalid outputs; 6.7 steps/s |

A checkpoint with optimizer state takes about 35 GB.

## Update receipts

`verify_update` (`halo/robotics/update_receipts.py`) passes only when all of these hold:

- the checkpoint is at the expected step;
- the step logged a finite loss and a positive gradient norm;
- the optimizer state was saved beside it;
- at least one tensor saved in its base dtype or wider differs from the base model;
- no tensor holds NaN or infinity where the base model is finite.

`verify_robocasa_update.py` takes `--base` as a directory or a Hub id. A Hub id needs `--base-revision`, the
revision the run started from, so the receipt never compares against a later `main`.

A tensor saved wider than the base, such as a bf16 base's fp32 master weights under `fp32_non_ep_params: true`, is
compared against the base promoted, which is exact. A tensor saved narrower than the release (Qwen3.5 keeps 48 in
fp32, saved in bf16) differs by rounding alone, so the receipt counts it apart. A first step under learning-rate
warm-up runs at a learning rate of 0 and changes nothing, and the receipt fails it, hence the check's overrides.

One update, then a resume to step 2, on one A100-SXM4-80GB with SDPA attention, batch 2, learning rate 1e-5 and
no warm-up. The data is 145 decisions from three CloseFridge target demonstrations, 8 actions per decision.

| Model | Step 1 loss, grad norm | Tensors changed at step 1 | Step 2 loss after resume |
|---|---|---|---|
| Qwen3.5-4B | 0.443, 39.25 | 635 of 675 (48 recast, not compared) | 0.535 |
| Ministral 3 3B | 0.602, 85.0 | 455 of 458 | 0.649 |
