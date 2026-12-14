# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: takaki99/GEM-4-FT-libero-object
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @zjianyi
- Branch of the public fork that holds the final code: submission/ft-gemma

## What changed and why

We tested whether task success can improve an action expert trained on robot demonstrations. We kept GEM-4-VLA frozen and trained a flow expert on Spatial and Object. Starting from the 8,000-step supervised expert, we applied Flow-SDE GRPO on Spatial. The [selected round](results/evidence/gem4/selected-training.json) used 14 optimizer updates.

## Result

| Evaluation | Before GRPO | After GRPO |
|---|---:|---:|
| Original Spatial, 64 tokens | 67/400 (16.75%) | 73/400 (18.25%) |
| Shared Spatial, 20 tokens | 53/200 | 46/200 |
| Shared Object, 20 tokens | 166/200 | 160/200 |

The original evaluation paired four starts per task over ten policy seeds, 96510–96519, with eight actions per decision. The change was +1.5 percentage points. Its 95% bootstrap interval across seeds ranged from −2.5 to +5.25 points. The shared evaluation used two starts per task, different seeds and a different sampler. We found no consistent improvement across protocols.

## How to reproduce

[Project post on X](https://x.com/usbastats/status/2132381916183888044) · [Public write-up](https://huggingface.co/spaces/princeton-halo/halo-robotics-writeup)

Check one Spatial seed using current Halo draws on an H100 with NVIDIA EGL, uv and access to both checkpoints.

```bash
python -m competition.results.evaluate_gemma \
  --model princeton-halo/gem4-vla-libero-spatial-grpo --seed 96510 \
  --sim-env /tmp/halo-gem4-original --out /tmp/halo-gem4-grpo-96510
```

On Argo, this check gave 6/40 for SFT and 7/40 for GRPO. The original seed mapping and settled simulator hashes differed. For SFT, use `--model princeton-halo/libero-flow-expert-sft-checkpoints` and a fresh output directory. The [guide](REPRODUCE.md) covers both protocols, the [320 training episode specifications](https://huggingface.co/datasets/princeton-halo/gem4-libero-training-index), the original drawer reset sequence and the [offline recount](results/recount_gemma.py).

## What it builds on

[Upstream GEM-4-VLA](https://huggingface.co/takaki99/GEM-4-FT-libero-object/tree/2514a287c0d46bef65b86c6b3559294b7bdde310) · [SFT expert](https://huggingface.co/princeton-halo/libero-flow-expert-sft-checkpoints/tree/19f57dd9abb18ffbef6038df82c0122c817a8a82/gemma-4-sft/expert-8000) · [GRPO expert](https://huggingface.co/princeton-halo/gem4-vla-libero-spatial-grpo/tree/686dc917b308b3f05794a619580e03ce1a0502f3)

## Limits

The saved experts support evaluation. [Training materials](https://huggingface.co/datasets/princeton-halo/gem4-spatial-grpo-training-artifacts) include the selected round’s parent expert and its 80 original rollouts. The ten seeds reuse the same starts and one trained checkpoint. These evaluations do not establish generalization to new tasks. Since several settings changed together, they cannot isolate the effect of prompt length.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @phucta0405, 2026-12-13
- Rules read and accepted by: @dillonlue, 2026-12-13
