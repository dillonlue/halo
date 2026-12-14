# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @zjianyi
- Branch of the public fork that holds the final code: submission/ft-mistral

## What changed and why

Ministral 3B Instruct lacks a robot action head. We trained it on Neso-18K for 250 updates, then mixed robotics examples with on-policy distillation for 75 updates. We trained a flow expert on frozen features, then trained the expert and backbone together on 29,222 command windows. We chose the supervised policy because seven further Flow-SDE GRPO updates to its expert yielded no measurable gain.

## Result

| Successful episodes | Command SFT | After GRPO |
|---|---:|---:|
| Spatial | 75/200 | 74/200 |
| Object | 116/200 | 116/200 |
| Spatial, eight later seeds | 61/160 | 59/160 |
| Object, eight later seeds | 89/160 | 88/160 |

The main comparison uses all ten tasks per suite, starts 0 and 1 and ten paired policy seeds. Each decision uses ten denoising steps and executes up to eight actions. The seeds vary action noise across the same starts.

## How to reproduce

From the checkout root, score one seed on both suites with NVIDIA EGL available.

```bash
python scripts/robocasa/evaluate_libero.py --policy command_flow_expert \
  --model princeton-halo/ministral-3-3b-libero-command-flow-sft \
  --revision 7b41c0e866176d0df245a91318ef44ebb39aa79a \
  --seed 23 --sim-env /tmp/libero-sim \
  --out /tmp/libero-score-ministral-23
```

For the GRPO comparison, keep the same model and change the revision to `3b37705defff817145ff71ef191c564554f64d2c`. We used one H200 per checkpoint. We have no separate timing for this model. Use a fresh output directory each time. Read the suite counts under `cohorts` in `score.json`. [Reproduce the full comparison](REPRODUCE.md) or recount the [saved episodes](results/evidence/ten-seed-matrix/episodes.csv) with `python competition/results/registry.py check`.

## What it builds on

[Ministral 3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) · [Neso-18K](https://huggingface.co/datasets/molinx-ai/Neso-18K) · [Neso method](https://arxiv.org/html/2612.02557v1#A3.SS4) · [Object demos](https://huggingface.co/datasets/lerobot/libero_object_image) · [Spatial demos](https://huggingface.co/datasets/lerobot/libero_spatial_image) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Flow-GRPO](https://arxiv.org/abs/2505.05470) · [πRL](https://arxiv.org/abs/2510.25889)

## Limits

The original chat model cannot run this action interface, so its baseline is unmeasured. SFT covered all evaluated tasks. A general benchmark result of 7/360 after joint training has no surviving checkpoint identifier. We cannot attribute it to the submitted weights. Reversed translations reached 20.7% against an 80% target.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @phucta0405, 2026-12-13
- Rules read and accepted by: @dillonlue, 2026-12-13
