# Reproducing the Ministral 3B results

Use branch `submission/ft-mistral`. Run commands from the checkout root. [SUBMISSION.md](SUBMISSION.md) gives the single-seed command that matches [submission.yaml](submission.yaml).

## Verify the saved results without a GPU

```bash
python competition/results/recount_ministral.py
python competition/results/registry.py check
python competition/results/registry.py tables
```

The [base comparison](results/recount_ministral.py) pairs the [base episodes](results/evidence/ministral-base/episodes.csv) with the [supervised episodes](results/evidence/ten-seed-matrix/episodes.csv) by suite, task, start and seed. In the latter file, the stage named `baseline` is the supervised checkpoint before GRPO. The registry also checks the GRPO and additional-start results.

## Evaluate the base, supervised and GRPO checkpoints

Use the Halo 1.3.0 environment, an H100 for the base or an H200 for the trained policy, NVIDIA EGL, uv and access to the pinned model repositories. The original runs used the host EGL driver through Apptainer. The stock image alone lacks EGL. The first run builds a separate Python 3.11 simulator environment, so allow network access and disk space. Keep the output directory outside the checkout. See [simulator setup](../agent-docs/robotics/evaluation.md#scoring-a-checkpoint-on-libero).

The following Bash block runs each model on the same initial states and policy seeds. It writes a separate directory per model and seed and adds the scores for each suite. The full experiment takes longer than the single-seed check.

```bash
set -euo pipefail
out=$(mktemp -d /tmp/halo-ft-mistral.XXXXXXXX)
echo "$out"
score() {
  python -m scripts.robocasa.evaluate_ministral \
    --model "$2" --revision "$3" --seed "$seed" \
    --sim-env /tmp/libero-sim --out "$out/$1/$seed"
}
for seed in 11 23 31 41 53 61 71 83 97 109; do
  score base mistralai/Ministral-3-3B-Instruct-2512-BF16 ef287ce8b4b5f858eaf679e9d6402265beb8624f
  score sft princeton-halo/ministral-3-3b-libero-command-flow-sft 7b41c0e866176d0df245a91318ef44ebb39aa79a
  score grpo princeton-halo/ministral-3-3b-libero-command-flow-sft 3b37705defff817145ff71ef191c564554f64d2c
done
python - "$out" <<'CHECK'
import json, pathlib, sys
for stage in ('base', 'sft', 'grpo'):
    scores = [json.loads(p.read_text()) for p in (pathlib.Path(sys.argv[1]) / stage).glob("*/score.json")]
    assert len(scores) == 10 and len({r['seed'] for r in scores}) == 10
    for suite in sorted(scores[0]["cohorts"]):
        rows = [r["cohorts"][suite] for r in scores]
        assert all(row["attempts"] == 20 for row in rows)
        print(stage, suite, sum(row["successes"] for row in rows), "of 200")
CHECK
```

The top-level score combines both suites. The task-specific scores in the paper come from the two entries under `cohorts`. The [Spatial](../examples/rl/libero/cohorts/libero-spatial-primary.json) and [Object](../examples/rl/libero/cohorts/libero-object-primary.json) cohorts freeze the task starts, success criteria, horizons and sampling settings. Exact trajectories can vary across systems.

### What the base comparison measures

The [evaluator](../scripts/robocasa/evaluate_ministral.py) loads the original BF16 weights and Halo’s native [LIBERO chat policy](../halo/robotics/policies/libero_chat_policy.py). The processor renders images in tool results. At each decision the model sees the instruction, the last tool call and its result, the robot state and both cameras. The stock prompt describes the tools in prose and does not supply JSON schemas. It requests reasoning and one tool call. Halo parses the text and executes valid commands through its fixed controller. A malformed call ends the episode as a failure.

Both systems use the original episode identifiers, cameras, start digests, tasks, policy seeds and horizons (Spatial 220, Object 280 simulator steps). The base uses temperature 1.0, up to 1,536 tokens per turn and up to 64 simulator steps per command in blocks of eight. Halo seeds each draw by episode and decision. The base has no action head, so the evaluator writes a separate cohort record with chat sampling and execution settings. It leaves all episode definitions unchanged. The trained checkpoints use the existing command-flow evaluator. The comparison measures end-to-end task success across interfaces.

The Argo run kept the base model and six simulator processes per suite in memory across seeds. The original H200 runs used the same stored initial states. Across the 400 pairs, the starting state digests and both initial camera images matched in every case. The post-settling state hashes differed in every pair. [Halo’s simulator notes](../agent-docs/robotics/libero-simulator.md) explain why floating-point results can differ across CPU types. These are matched starts across separate jobs.

The base model ended 399/400 episodes with an invalid tool call. In 398/400 it issued no executable command. This is a measure of a specific control interface. It cannot establish how well the model understands a scene when given a different controller or explicit argument schemas.

An [earlier pilot](results/evidence/ministral-base/tool-pilot.json) provided explicit tool schemas through vLLM. Argo job `13814920` recorded 0/10 on both suites using start 0, seed 42 and a 200-command budget. That pilot is separate from the native comparison. The file includes per-task outcomes and SHA-256 digests of the source logs.

## Train Ministral

1. **Robotics SFT and mixed recovery.** From the checkout root, run `bash competition/neso/run_neso_recovery.sh /data/neso-fresh` with two visible H100s and a new directory outside the checkout. Allow about 1 TiB. This script runs both stages, including the initial 250 updates. The [mixed recipe](neso/neso_opd_recipe.yaml) combines 12 general prompts with four Neso trajectories per update for 75 updates. See [general scores](neso/retention.json).
2. **Initialize the action expert.** Follow the [demonstration guide](../agent-docs/robotics/demonstrations.md). In the [flow recipe](../examples/sft/libero/ministral3-3b-libero-flow.yaml), set `model_name_or_path` to `princeton-halo/ministral_3b_checkpoint_250_recovery_checkpoint_75` and `model_revision` to `27222d0cd7ae7aece552d91ec1099fbf71f7fe10`. Set the store and manifest paths before launching `halo launch libero-flow-sft examples/sft/libero/ministral3-3b-libero-flow.yaml`.
3. **Train the submitted policy.** In the [command recipe](../examples/sft/libero/ministral3-3b-command-flow-retries-primitives.yaml), replace the local paths with the expert from the previous step, demonstration store, train and validation manifests, subgoal report, primitive store and primitive manifests. The derived command windows are not in the public inputs listed here. Rebuilding them is required to retrain this stage. Run the following command.

```bash
HALO_FP32_MATMUL_PRECISION=high halo launch libero-flow-sft examples/sft/libero/ministral3-3b-command-flow-retries-primitives.yaml
```

4. **Compare with reinforcement learning.** Use the [expert-only GRPO recipe](../examples/rl/libero/ministral3-3b-command-flow-grpo.yaml) and [Spatial training cohort](../examples/rl/libero/cohorts/libero-spatial-train.json) with collection seed 11. The two pinned evaluation revisions above avoid retraining for the comparison. See [training notes](../human-docs/robot-results.md) for the original jobs.
