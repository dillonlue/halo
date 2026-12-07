# RoboCasa SFT

Qwen3.5-4B and Ministral 3 3B train on RoboCasa demonstrations through Halo's own SFT path, `scripts/training/sft.py`
on `DistributedSFTTrainer` and FSDP2. No robot-specific trainer is involved. The dataset holds one row per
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
place together, so `--out` never exists without its record. `dataset` is a list field, so it takes no CLI override: set it in the copy
of the recipe.

## Recipes

`examples/sft/robocasa/` pins each model at the revision the chat policy was checked against
([Prompt and training parity](chat-policies.md#prompt-and-training-parity)). Halo's VLM row map fills the
conversation's placeholders from the dataset's `images` column.

| Model | Assistant marker | Notes |
|---|---|---|
| `Qwen/Qwen3.5-4B@851bf6e8` | `<\|im_start\|>assistant\n` | `eos_token: <\|im_end\|>`, `pad_token: <\|endoftext\|>` |
| `mistralai/Ministral-3-3B-Instruct-2512-BF16@ef287ce8` | `[/INST]` | `use_liger_kernel: false` |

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
