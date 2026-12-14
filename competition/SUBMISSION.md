# Training Ministral 3B for robot manipulation

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-3B-Instruct-2512-BF16`
- Team lead: @dillonlue
- Public branch and partner tracks: pending team integration

## What changed and why

We fine-tuned Ministral on Neso robot demonstrations. Halo applies the supervised loss to the assistant's reasoning and tool calls while the model sees images and tool results as context. After update 250, we added on-policy distillation to recover general skills. The original instruction model scored the student's own responses to 12 general prompts per update. Each update also used four previously unseen Neso demonstrations. We averaged losses within each group and weighted reverse KL by 0.75 and robotics SFT by 0.25.

## Result

On the same general questions, the original model answered 159/360 correctly, SFT-250 answered 152/360 and [Recovery-75](https://huggingface.co/princeton-halo/ministral_3b_checkpoint_250_recovery_checkpoint_75/tree/27222d0cd7ae7aece552d91ec1099fbf71f7fe10) answered 166/360. We used Recovery-75 to initialize the VLA. The [checkpoint results](neso/retention.json) include the later declines. The team's final robot success rates and evaluation command still need to be integrated.

## How to reproduce

To rebuild both training stages, expose two H100s in the Halo Hopper image for the recorded base commit. Set `HALO_DATA_ROOT` to writable scratch with space for the dataset and checkpoints. The run creates a new directory.

```bash
bash competition/neso/run_neso_recovery.sh "${HALO_DATA_ROOT:?}/neso-recovery"
```

The launcher switches from one GPU to two at SFT update 50. It preserves the original 500-update distillation schedule and stops at update 75. The handoff is `mixed/checkpoint-75` under the run directory.

## What it builds on

We used [Neso's training recipe](https://arxiv.org/html/2612.02557v1#A3.SS4) and [Neso-18K](https://huggingface.co/datasets/molinx-ai/Neso-18K). The [prompt preparation script](neso/prepare_neso_opd_general.py) pins the instruction, knowledge, math and tool-use sources.

## Limits

We compared checkpoints on the same sample, so the general scores describe this run. The [general evaluator](neso/eval_neso_general.py) uses local proxies for SimpleQA and BFCL. The downstream policy needs a separate robotics evaluation.

## Acknowledgment

- Rules read and accepted by: @dillonlue, 2026-12-13
