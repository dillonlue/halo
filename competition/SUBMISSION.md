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

Halo trained language models only. It now post-trains robot policies whose actions are continuous: a native LIBERO
simulator server (`packages/halo-libero`), a SmolVLA port checked against LeRobot, Flow-SDE sampling that gives every
denoising transition a Gaussian density, and a clipped group-relative update of the action expert
(`halo/robotics/`, `halo/trainers/continuous_policy/`). We trained SmolVLA's LIBERO release for one round: 72
rollouts on nine LIBERO-Spatial tasks, one binary reward each, and four updates of the action expert and its
projections, with the backbone frozen.

## Result

LIBERO-Spatial task success went from 132 to 141 successful episodes out of 200. Each policy ran one closed-loop
episode per start and seed, on 20 starts (init states 0 and 1 of the ten tasks) times ten policy sampling seeds, on
one H200. On the eight seeds added
after checkpoint selection it went from 107 to 111. LIBERO-Object, which received no RL, went from 179 to 180 out of
200. On held-out init states 2 to 4 it went from 22 to 23 out of 30 with seed 11 and stayed at 22 with seed 23.

## How to reproduce

```bash
python scripts/robocasa/evaluate_libero.py --policy smolvla --model princeton-halo/smolvla-libero-spatial-flow-sde-grpo \
    --revision 8fafa6aa3fc1043b733ecdcf051234dd0fe3b5fc --seed 23 \
    --sim-env /tmp/libero-sim --out /tmp/libero-score-smolvla-grpo-23
```

It scores both suites at one sampling seed in about 6 minutes on one H200, and on that GPU it reproduced the
seed-11 counts of both checkpoints exactly. The base model is the same command with `--model
princeton-halo/smolvla-libero-rl-start --revision 1de11559516eef660f999ae5f35e72ed4c48dce5`, the release with its
action expert in FP32. The simulator renders through EGL, which the public Halo image does not ship. Under Docker the
container needs the NVIDIA graphics capability (`NVIDIA_DRIVER_CAPABILITIES=all`) and the EGL loader
(`apt-get install -y libegl1`); our runs used Apptainer with the host's EGL. `human-docs/robot-results.md` covers training and the full ten-seed evaluation.

## What it builds on

- https://huggingface.co/HuggingFaceVLA/smolvla_libero
- https://huggingface.co/lerobot/smolvla_base
- https://github.com/Lifelong-Robot-Learning/LIBERO
- https://arxiv.org/abs/2505.05470
- https://arxiv.org/abs/2510.25889

## Limits

One training run produced the checkpoint, and seed 11 selected it on the same 20 starts the ten seeds reuse, so the
seeds measure sampling noise, not new scenes. Outside selection the change is one episode in 30 and zero in another
30. An exact sign test on the 21 gains and 12 losses, treating pairs as independent, gives p = 0.16. Object received no RL. The checkpoint loads through Halo's loader. SmolVLA has no chat interface, so a
general-capability check does not apply to it.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @phucta0405, 2026-12-13
