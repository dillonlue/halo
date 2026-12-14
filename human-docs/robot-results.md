# Reproduce the LIBERO results

This page reproduces the robotics results of the team's competition entry: SmolVLA and Ministral 3B before and after
Flow-SDE GRPO on LIBERO-Spatial and LIBERO-Object, and how each Ministral stage was trained. Every number lives in
`competition/results/experiments.json`, with its checkpoint revision, protocol, evidence and verification status.
`python competition/results/registry.py tables` prints the result tables from it, and `check` recounts the paired
evaluation from the committed per-episode records.

## What you need

One node with an NVIDIA GPU for the policy and the simulator servers. Every evaluation, and every training run from
the flow expert on, used one H200; the two Neso stages used H100s, two for the mixed stage. Scoring one checkpoint
on both suites at one seed takes about six minutes on an H200 once the simulator environment exists.
The simulator runs in its own Python 3.11 environment, which `evaluate_libero.py` builds on first use from
halo-libero's lock and LIBERO's pinned commit. Its servers render through EGL, which the Halo image does not ship, so
they need the host's NVIDIA EGL
([Scoring a checkpoint](../agent-docs/robotics/evaluation.md#scoring-a-checkpoint-on-libero)).
The princeton-halo checkpoints are private until the team publishes them.

## Score a checkpoint

`evaluate_libero.py` scores a flow policy on the two frozen cohorts the comparisons used, `libero-spatial-primary.json`
and `libero-object-primary.json` in `examples/rl/libero/cohorts/`: each suite's ten tasks at init states 0 and 1. One
run per sampling seed gives one row of the paired table; the comparisons used seeds 11, 23, 31, 41, 53, 61, 71, 83,
97 and 109.

```bash
# SmolVLA: the release, prepared as the GRPO rounds start from it (expert in fp32), then the GRPO checkpoint
python scripts/robocasa/prepare_flow_rl.py --policy smolvla --model HuggingFaceVLA/smolvla_libero \
    --out /data/smolvla-start
python scripts/robocasa/evaluate_libero.py --policy smolvla --model /data/smolvla-start --seed 23 \
    --sim-env /data/libero-sim --out /data/scores/smolvla-start-23
python scripts/robocasa/evaluate_libero.py --policy smolvla \
    --model princeton-halo/smolvla-libero-spatial-flow-sde-grpo --revision 8fafa6aa3fc1043b733ecdcf051234dd0fe3b5fc \
    --seed 23 --sim-env /data/libero-sim --out /data/scores/smolvla-grpo-23

# Ministral 3B: the command-flow SFT policy, then its GRPO revision
python scripts/robocasa/evaluate_libero.py --policy command_flow_expert \
    --model princeton-halo/ministral-3-3b-libero-command-flow-sft --revision 7b41c0e866176d0df245a91318ef44ebb39aa79a \
    --seed 23 --sim-env /data/libero-sim --out /data/scores/ministral-sft-23
python scripts/robocasa/evaluate_libero.py --policy command_flow_expert \
    --model princeton-halo/ministral-3-3b-libero-command-flow-sft --revision 3b37705defff817145ff71ef191c564554f64d2c \
    --seed 23 --sim-env /data/libero-sim --out /data/scores/ministral-grpo-23
```

`libero-spatial-smoke.json` holds one episode for checking the setup; its rate is not a benchmark.

## Train SmolVLA with Flow-SDE GRPO

Both models trained on `examples/rl/libero/cohorts/libero-spatial-train.json`: init state 5 of the nine Spatial
tasks other than the top-drawer task, eight rollouts each. The SmolVLA round ran the unchanged
`examples/rl/libero/smolvla-grpo.yaml`, collection seed 11
([SmolVLA on native LIBERO](robot-rl.md#smolvla-on-native-libero)):

```bash
python scripts/robocasa/rl_rounds.py --config examples/rl/libero/smolvla-grpo.yaml --model /data/smolvla-start \
    --out /data/rl/smolvla --rounds 1 --cohort examples/rl/libero/cohorts/libero-spatial-train.json \
    --group-size 8 --seed 11 --collect-args "--sim-endpoints <urls>"
```

## Train Ministral 3B

| Stage | Command or recipe |
|---|---|
| Robotics SFT, 250 updates on Neso-18K | `bash competition/neso/run_neso_sft.sh <scratch dir>` (`competition/neso/neso_sft_recipe.yaml`) |
| Mixed on-policy distillation and robotics SFT, 75 updates | `bash competition/neso/run_neso_recovery.sh <scratch dir>` (`competition/neso/neso_opd_recipe.yaml`) |
| Flow expert over the frozen backbone (job 19311855) | `examples/sft/libero/ministral3-3b-libero-flow.yaml`, model set to recovery-75 |
| Command and action SFT (job 19451763) | `examples/sft/libero/ministral3-3b-command-flow-retries-primitives.yaml` |
| Flow-only GRPO (job 19465473) | `competition/recipes/ministral3-3b-command-flow-grpo.yaml` on the training cohort, collection seed 11 |
| General evaluation of stages 1 and 2 | `competition/neso/eval_neso_general.py`, results in `competition/neso/retention.json` |

The command SFT reads the demonstration store, the subgoal report and the primitive store that
[Demonstrations](../agent-docs/robotics/demonstrations.md) builds, and runs with `HALO_FP32_MATMUL_PRECISION=high`.

## Regenerate the tables and figures

```bash
python competition/results/registry.py check
python competition/results/registry.py tables
python competition/results/registry.py figures --out /data/figures
```
