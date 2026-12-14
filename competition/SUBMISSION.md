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

Halo trained language models only. It now post-trains robot policies whose actions are continuous: a native LIBERO
simulator server (`packages/halo-libero`), a flow-matching action expert that reads a vision-language backbone's
features, command-conditioned SFT of backbone and expert together, and Flow-SDE GRPO (`halo/robotics/`,
`halo/trainers/continuous_policy/`). Ministral 3B Instruct can only write text. Four supervised stages turned it into
a policy that writes a command and lets a 27.6M-parameter flow expert execute it. The stages were 250 updates on
Neso-18K, then 75 updates mixing on-policy distillation from the base model with robotics SFT, then a flow expert over
the frozen backbone, then 914 full-weight updates on 29,222 command windows.

## Result

The command-flow SFT policy solves 75 of 200 LIBERO-Spatial and 116 of 200 LIBERO-Object episodes. Each suite has 20
starts (init states 0 and 1 of the ten tasks), and each start ran once under each of ten policy sampling seeds, on
one H200. The base model has no action head, so this protocol gives it no score. Supervised training drives the
result: a fifth stage of seven Flow-SDE GRPO updates of the expert changed Spatial from 75 to 74 and left Object at
116. On the eight seeds added after checkpoint selection it went from 61 to 59 on Spatial and from 89 to 88 on
Object.

## How to reproduce

```bash
python scripts/robocasa/evaluate_libero.py --policy command_flow_expert \
    --model princeton-halo/ministral-3-3b-libero-command-flow-sft --revision 7b41c0e866176d0df245a91318ef44ebb39aa79a \
    --seed 23 --sim-env /tmp/libero-sim --out /tmp/libero-score-ministral-23
```

It runs on one H200 and scores both suites at one sampling seed. The GRPO policy is the same command at
`--revision 3b37705defff817145ff71ef191c564554f64d2c`. The simulator renders through EGL, which the public Halo image does not ship. Under Docker the
container needs the NVIDIA graphics capability (`NVIDIA_DRIVER_CAPABILITIES=all`) and the EGL loader
(`apt-get install -y libegl1`); our runs used Apptainer with the host's EGL. `human-docs/robot-results.md` covers the five training
stages and the full ten-seed evaluation.

## What it builds on

- https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16
- https://huggingface.co/datasets/molinx-ai/Neso-18K
- https://arxiv.org/html/2612.02557v1#A3.SS4
- https://huggingface.co/datasets/lerobot/libero_object_image
- https://huggingface.co/datasets/lerobot/libero_spatial_image
- https://github.com/Lifelong-Robot-Learning/LIBERO
- https://arxiv.org/abs/2505.05470
- https://arxiv.org/abs/2510.25889

## Limits

GRPO did not improve the policy. The team's report gives 7 of 360 on its general holdout for the joint VLA SFT model
against 159 of 360 for the base model. That evaluation left no record and does not name the checkpoint it scored.
Command following for reversed translations reached 20.7% against an 80% bar, and the effect of the grasp-retry
examples was not isolated. The SFT data cover every evaluated task, so generalization to unseen tasks is untested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @phucta0405, 2026-12-13
