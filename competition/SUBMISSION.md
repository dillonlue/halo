# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: HuggingFaceVLA/smolvla_libero
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @zjianyi
- Branch of the public fork that holds the final code: submission/ft-hf

## What changed and why

SmolVLA already controls a robot. We tested whether binary task feedback could improve its action expert while keeping the vision-language backbone frozen. We added a LIBERO simulator and continuous-action policies to Halo. Flow-SDE records each denoising transition so GRPO can compare policies on the same rollout. One round used 72 rollouts from nine Spatial tasks and four updates to the expert and its projections.

## Result

| Successful episodes | Before GRPO | After GRPO |
|---|---:|---:|
| Spatial | 132/200 | 141/200 |
| Object, no RL on this suite | 179/200 | 180/200 |
| Spatial, eight later seeds | 107/160 | 111/160 |
| Spatial, held-out starts 2–4, seed 11 | 22/30 | 23/30 |
| Spatial, held-out starts 2–4, seed 23 | 22/30 | 22/30 |

The main comparison uses all ten tasks per suite, starts 0 and 1 and ten paired policy seeds. Each decision uses ten denoising steps and executes up to eight actions. The seeds vary action noise across the same starts.

## How to reproduce

[Project post on X](https://x.com/usbastats/status/2132381916183888044) · [Public write-up](https://huggingface.co/spaces/princeton-halo/halo-robotics-writeup)

[Read the write-up and compare all three policies](https://huggingface.co/spaces/princeton-halo/halo-robotics-writeup).

From the checkout root, score one seed on both suites with NVIDIA EGL available.

```bash
python scripts/robocasa/evaluate_libero.py --policy smolvla \
  --model princeton-halo/smolvla-libero-spatial-flow-sde-grpo \
  --revision 8fafa6aa3fc1043b733ecdcf051234dd0fe3b5fc \
  --seed 23 --sim-env /tmp/libero-sim \
  --out /tmp/libero-score-smolvla-grpo-23
```

For the baseline, change the model to `princeton-halo/smolvla-libero-rl-start` and the revision to `1de11559516eef660f999ae5f35e72ed4c48dce5`. Each run takes about six minutes on one H200 after simulator setup. Use a fresh output directory each time. Read the suite counts under `cohorts` in `score.json`. [Reproduce the full comparison](REPRODUCE.md) or recount the [saved episodes](results/evidence/ten-seed-matrix/episodes.csv) with `python competition/results/registry.py check`.

## What it builds on

[SmolVLA LIBERO](https://huggingface.co/HuggingFaceVLA/smolvla_libero) · [SmolVLA base](https://huggingface.co/lerobot/smolvla_base) · [LeRobot](https://github.com/huggingface/lerobot) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Flow-GRPO](https://arxiv.org/abs/2505.05470) · [πRL](https://arxiv.org/abs/2510.25889)

[Training rollouts](https://huggingface.co/datasets/princeton-halo/smolvla-libero-spatial-grpo-rollouts) · [Run records](https://huggingface.co/datasets/princeton-halo/halo-robotics-evidence)

## Limits

We selected the checkpoint using seed 11 on the same starts as the main evaluation. With 21 gains and 12 losses on Spatial, an exact sign test gives p = 0.16 even if we treat the pairs as independent. The held-out starts show little change. This release has no chat interface.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @phucta0405, 2026-12-13
- Rules read and accepted by: @dillonlue, 2026-12-13
