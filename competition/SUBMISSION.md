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

Ministral 3B Instruct lacks a robot action head. We trained it on [Neso-18K](https://huggingface.co/datasets/princeton-halo/ministral-neso-opd-training-index) for 250 updates, then mixed robotics examples with on-policy distillation for 75 updates. We trained a flow expert on frozen features, then trained the expert and backbone together on 29,222 command windows. We chose the supervised policy because seven further Flow-SDE GRPO updates to its expert yielded no measurable gain.

## Result

| Successful episodes | Base + tools | Command SFT | After GRPO |
|---|---:|---:|---:|
| Spatial | 0/200 | 75/200 | 74/200 |
| Object | 0/200 | 116/200 | 116/200 |

Each suite uses ten tasks, starts 0 and 1 and ten policy seeds. The [base](results/evidence/ministral-base/episodes.csv) and [trained](results/evidence/ten-seed-matrix/episodes.csv) runs shared every start and initial camera image. The base model ended 399/400 episodes with an invalid tool call. In 398/400 it issued no executable command. The trained policies use ten denoising steps and execute up to eight actions per decision.

## How to reproduce

[Project post on X](https://x.com/usbastats/status/2132381916183888044) · [Public write-up](https://huggingface.co/spaces/princeton-halo/halo-robotics-writeup)

From the checkout root, score one seed on both suites with NVIDIA EGL available.

```bash
python -m scripts.robocasa.evaluate_ministral \
  --model princeton-halo/ministral-3-3b-libero-command-flow-sft \
  --revision 7b41c0e866176d0df245a91318ef44ebb39aa79a \
  --seed 23 --sim-env /tmp/libero-sim \
  --out /tmp/libero-score-ministral-23
```

For the base model use `--model mistralai/Ministral-3-3B-Instruct-2512-BF16 --revision ef287ce8b4b5f858eaf679e9d6402265beb8624f`. For GRPO change the trained revision to `3b37705defff817145ff71ef191c564554f64d2c`. Use fresh output directories and read the suite counts under `cohorts` in `score.json`. See the [full comparison](REPRODUCE.md).

## What it builds on

[Ministral 3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) · [Neso-18K](https://huggingface.co/datasets/molinx-ai/Neso-18K) · [Neso method](https://arxiv.org/html/2612.02557v1#A3.SS4) · [Object demos](https://huggingface.co/datasets/lerobot/libero_object_image) · [Spatial demos](https://huggingface.co/datasets/lerobot/libero_spatial_image) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Flow-GRPO](https://arxiv.org/abs/2505.05470) · [πRL](https://arxiv.org/abs/2510.25889)

[SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) · [NQ-Open](https://huggingface.co/datasets/google-research-datasets/nq_open) · [TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa) · [Tülu math](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-math-grade-filtered) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE)

## Limits

Original Ministral issues text commands through Halo’s robot tools. The trained policy uses a learned action head. This comparison includes both the interface and the training. Simulator state hashes after settling differed across clusters. SFT covered all evaluated tasks. A general benchmark result of 7/360 after joint training has no surviving checkpoint identifier. We cannot attribute it to the submitted weights. Reversed translations reached 20.7% against an 80% target.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @phucta0405, 2026-12-13
- Rules read and accepted by: @dillonlue, 2026-12-13
