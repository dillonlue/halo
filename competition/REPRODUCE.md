# Reproducing the SmolVLA results

Use branch `submission/ft-hf`. Run commands from the checkout root. [SUBMISSION.md](SUBMISSION.md) gives the single-seed command that matches [submission.yaml](submission.yaml).

## Verify the saved results without a GPU

```bash
python competition/results/registry.py check
python competition/results/registry.py tables
```

The checker recounts the [episode records](results/evidence/ten-seed-matrix/episodes.csv). This checks the reported arithmetic without loading a policy or simulating new episodes.

## Evaluate both checkpoints

Use the Halo 1.3.0 environment, one H200, NVIDIA EGL, uv and access to the pinned model repositories. The original runs used the host EGL driver through Apptainer. The stock image alone lacks EGL. The first run builds a separate Python 3.11 simulator environment, so allow network access and disk space. Keep the output directory outside the checkout. See [simulator setup](../agent-docs/robotics/evaluation.md#scoring-a-checkpoint-on-libero).

The following Bash block runs each model on the same initial states and policy seeds. It writes a separate directory per model and seed and adds the scores for each suite. The full experiment takes longer than the single-seed check.

```bash
set -euo pipefail
out=$(mktemp -d /tmp/halo-ft-hf.XXXXXXXX)
echo "$out"
score() {
  python scripts/robocasa/evaluate_libero.py --policy smolvla \
    --model "$2" --revision "$3" --seed "$seed" \
    --sim-env /tmp/libero-sim --out "$out/$1/$seed"
}
for seed in 11 23 31 41 53 61 71 83 97 109; do
  score baseline princeton-halo/smolvla-libero-rl-start 1de11559516eef660f999ae5f35e72ed4c48dce5
  score grpo princeton-halo/smolvla-libero-spatial-flow-sde-grpo 8fafa6aa3fc1043b733ecdcf051234dd0fe3b5fc
done
python - "$out" <<'CHECK'
import json, pathlib, sys
for stage in ('baseline', 'grpo'):
    scores = [json.loads(p.read_text()) for p in (pathlib.Path(sys.argv[1]) / stage).glob("*/score.json")]
    assert len(scores) == 10 and len({r['seed'] for r in scores}) == 10
    for suite in sorted(scores[0]["cohorts"]):
        rows = [r["cohorts"][suite] for r in scores]
        assert all(row["attempts"] == 20 for row in rows)
        print(stage, suite, sum(row["successes"] for row in rows), "of 200")
CHECK
```

The top-level score combines both suites. The task-specific scores in the paper come from the two entries under `cohorts`. The [Spatial](../examples/rl/libero/cohorts/libero-spatial-primary.json) and [Object](../examples/rl/libero/cohorts/libero-object-primary.json) cohorts freeze the task starts, success criteria, horizons and sampling settings. Exact trajectories can vary across systems.

## Public training data

The [training rollouts](https://huggingface.co/datasets/princeton-halo/smolvla-libero-spatial-grpo-rollouts) contain the 72 attempts used for the update. The [run records](https://huggingface.co/datasets/princeton-halo/halo-robotics-evidence) include the training log and the separate confirmation runs. [Public sources and revisions](results/checkpoints.json) lists the verified model and dataset revisions.

## Train the action expert

First run the single-seed evaluation in [SUBMISSION.md](SUBMISSION.md) to create the simulator environment. From the same checkout, fetch the exact starting checkpoint and run the round. Use fresh directories. This command starts local simulator workers in place of the team's pre-launched servers.

```bash
hf download princeton-halo/smolvla-libero-rl-start --revision 1de11559516eef660f999ae5f35e72ed4c48dce5 --local-dir /tmp/smolvla-start
LIBERO_CONFIG_PATH=/tmp/libero-sim/libero-config MUJOCO_GL=egl python scripts/robocasa/rl_rounds.py --config examples/rl/libero/smolvla-grpo.yaml --model /tmp/smolvla-start --out /tmp/smolvla-round --rounds 1 --cohort examples/rl/libero/cohorts/libero-spatial-train.json --group-size 8 --seed 11 --collect-args "--sim-python /tmp/libero-sim/venv/bin/python --sim-workers 8 --sim-gpus 0"
```

Training used initial state 5 of nine Spatial tasks and eight rollouts per task. The [training cohort](../examples/rl/libero/cohorts/libero-spatial-train.json) excludes the top-drawer task. The [recipe](../examples/rl/libero/smolvla-grpo.yaml) freezes the backbone. The original [rollouts](https://huggingface.co/datasets/princeton-halo/smolvla-libero-spatial-grpo-rollouts) are distinct from the evaluation records.
