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

## Training data and exact sample selection

The [training index](https://huggingface.co/datasets/princeton-halo/ministral-neso-opd-training-index) lists the source row, optimizer update and position for all 17,200 inputs used in the first two stages. Its source records include checksums for the 6,744-prompt pool, the remaining robotics examples and the evaluation selection. The script below verifies these checksums before use. The student generated replies online, so the index identifies prompts rather than saved model outputs.

Load all 191 training shards of [Neso-18K](https://huggingface.co/datasets/molinx-ai/Neso-18K/tree/68c367810eb45a50b61722440dd9f293f9b1e8f2) in filename order. We used a CPU PyTorch permutation of 18,249 rows with seed 42. The first 16,000 rows supplied 250 supervised updates. The next 300 supplied four demonstrations per recovery update. Each recovery update also used three general prompts per skill for a total of 900 prompts over 75 updates.

| General prompts | Training rows |
|---|---:|
| [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/tree/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa) | 225 |
| [NQ-Open](https://huggingface.co/datasets/google-research-datasets/nq_open/tree/5dd9790a83002ad084ddeb7c420dc716852c6f28) | 119 |
| [TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa/tree/0f7faf33a3908546c6fd5b73a660e0f8ff173c2f) | 106 |
| [Tülu math](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-math-grade-filtered/tree/d1d1fc91e23d9a608280f1e31d5d730bd5536608) | 120 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) | 105 |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734) | 225 |

## Rebuild the action training data

The [LIBERO split manifests](https://huggingface.co/datasets/princeton-halo/libero-object-spatial-splits-halo) pin 411 Object and 390 Spatial training demonstrations plus the two validation splits. The [job archive](https://huggingface.co/datasets/princeton-halo/halo-robotics-evidence/blob/main/ministral-recipe-19451763.zip) records the primitive settings, filters and counts. Use the separate stock simulator environment created by the evaluation above. The command training inputs come from demonstrations and generated primitives. The earlier RoboLab recovery pilot is separate.

```bash
set -euo pipefail
data=/data/ministral-actions
sim=/tmp/libero-sim
export LIBERO_CONFIG_PATH="$sim/libero-config" MUJOCO_GL=egl
for suite in libero_object libero_spatial; do
  python scripts/before_training/ingest_libero_demonstrations.py "$suite" \
    --store "$data/store" --manifest-dir "$data/manifests/$suite" \
    --splits train=0.9,validation=0.1 --seed 0 --workers 4
done
python scripts/before_training/check_libero_subgoals.py \
  "$data"/manifests/{libero_object,libero_spatial}/{train,validation}.json \
  --store "$data/store" --out "$data/subgoal-check" \
  --processor mistralai/Ministral-3-3B-Instruct-2512-BF16@ef287ce8b4b5f858eaf679e9d6402265beb8624f
python scripts/before_training/build_libero_primitives.py --store "$data/store" \
  --manifest "$data/manifests/libero_object/train.json" --manifest "$data/manifests/libero_spatial/train.json" \
  --sim-python "$sim/venv/bin/python" --sim-workers 1 --out "$data/primitives" \
  --init-states 10-49 --starts-per-task 3 --reach-states-per-task 3 --carry-states-per-task 6 \
  --chunk-steps 8 --max-command-steps 48 --splits train=0.9,validation=0.1 --seed 0
```

The recorded command training run had 29,222 windows, including 533 retry windows and 2,751 primitive windows. The saved release supports direct evaluation. Retraining also requires rebuilding the warm-start expert, labels and windows. The intermediate expert from the original cluster job is not included. [Public sources and revisions](results/checkpoints.json) lists the model and dataset revisions.

## Train Ministral

1. **Robotics SFT and mixed recovery.** From the checkout root, run `bash competition/neso/run_neso_recovery.sh /data/neso-fresh` with two visible H100s and a new directory outside the checkout. Allow about 1 TiB. This script runs both stages, including the initial 250 updates. The [mixed recipe](neso/neso_opd_recipe.yaml) combines 12 general prompts with four Neso trajectories per update for 75 updates. See [general scores](neso/retention.json).
2. **Initialize the action expert.** Follow the [demonstration guide](../agent-docs/robotics/demonstrations.md). In the [flow recipe](../examples/sft/libero/ministral3-3b-libero-flow.yaml), set `model_name_or_path` to `princeton-halo/ministral_3b_checkpoint_250_recovery_checkpoint_75` and `model_revision` to `27222d0cd7ae7aece552d91ec1099fbf71f7fe10`. Set the store and manifest paths before launching `halo launch libero-flow-sft examples/sft/libero/ministral3-3b-libero-flow.yaml`.
3. **Train the submitted policy.** In the [command recipe](../examples/sft/libero/ministral3-3b-command-flow-retries-primitives.yaml), replace the local paths with the expert from the previous step, demonstration store, train and validation manifests, subgoal report, primitive store and primitive manifests. The derived command windows are not in the public inputs listed here. Rebuilding them is required to retrain this stage. Run the following command.

```bash
HALO_FP32_MATMUL_PRECISION=high halo launch libero-flow-sft examples/sft/libero/ministral3-3b-command-flow-retries-primitives.yaml
```

4. **Compare with reinforcement learning.** Use the [expert-only GRPO recipe](../examples/rl/libero/ministral3-3b-command-flow-grpo.yaml) and [Spatial training cohort](../examples/rl/libero/cohorts/libero-spatial-train.json) with collection seed 11. The two pinned evaluation revisions above avoid retraining for the comparison. See [training notes](../human-docs/robot-results.md) for the original jobs.
