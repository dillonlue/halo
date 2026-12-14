# Reproducing GEM-4-VLA results

Use the `submission/ft-gemma` branch and run commands from the checkout root. The two evaluations compare the same learned action-expert weights under different conditions. Report each separately.

## Verify both sets of recorded outcomes

```bash
python competition/results/recount_gemma.py
```

The checker uses only the Python standard library. It verifies the original Spatial pairs against [saved simulator state digests](results/evidence/gem4/spatial-snapshot-digests.json) and checks that the shared evaluation pairs agree on their starting states and images.

| Protocol | SFT | GRPO | Failure to success | Success to failure |
|---|---:|---:|---:|---:|
| Original Spatial | 67/400 | 73/400 | 27 | 21 |
| Shared Spatial | 53/200 | 46/200 | 14 | 21 |
| Shared Object | 166/200 | 160/200 | 20 | 26 |

## Original Spatial protocol

The [original cohort](results/evidence/gem4/cohort-libero_spatial-02.json) contains 40 starts, indices 2, 7, 12 and 17 for each task. Both experts used a 64-token cap, ten integration steps with zero additional denoising noise and eight actions per decision. The ten policy seeds ranged from 96510 through 96519. The original [episode outcomes](results/evidence/gem4/spatial-rollouts.csv) and [per-seed results](results/evidence/gem4/spatial-evaluation.json) are included.

Run the following from the checkout root in Halo's Python 3.12 environment with an H100, NVIDIA EGL, Git, uv and access to the two checkpoints. The first call downloads LIBERO and installs its locked dependencies in a **separate** Python 3.11 environment. Reuse this directory only for the original protocol. The first seed in the saved records gave 4/40 for SFT and 6/40 for GRPO. The loop requests the original decision seeds.

```bash
set -euo pipefail
out=$(mktemp -d /tmp/halo-gem4-original.XXXXXXXX)
echo "$out"
for seed in {96510..96519}; do
  python -m competition.results.evaluate_gemma \
    --model princeton-halo/libero-flow-expert-sft-checkpoints --seed "$seed" --original-flow-noise \
    --sim-env "$out/sim" --out "$out/sft/$seed"
  python -m competition.results.evaluate_gemma \
    --model princeton-halo/gem4-vla-libero-spatial-grpo --seed "$seed" --original-flow-noise \
    --sim-env "$out/sim" --out "$out/grpo/$seed"
done
python - "$out" <<'CHECK'
import json, pathlib, sys
for arm in ("sft", "grpo"):
    scores = [json.loads((pathlib.Path(sys.argv[1])/arm/str(i)/"score.json").read_text()) for i in range(96510,96520)]
    assert [s["seed"] for s in scores] == list(range(96510,96520))
    assert all(s["attempts"] == 40 for s in scores)
    print(arm, sum(s["successes"] for s in scores), "of 400")
CHECK
```

To check one seed, replace the range with `96510` and skip the aggregation. Each `score.json` gives successes and attempts. Each output directory also contains the underlying rollouts and report.

The original collector hashed a list containing the label `flow-decision/1`, seed, episode ID, replicate and decision number. The optional `--original-flow-noise` flag restores this rule. We checked the mapping on CPU. We have no completed GPU evaluation of that compatibility option on Argo.

**Independent one-seed check.** The command in the manifest omits this flag and uses the current Halo seed mapping. We ran that version on Argo with seed 96510. The [80 episode records](results/evidence/gem4/replay-96510.csv) show 6/40 SFT and 7/40 GRPO. Three failures became successes and two successes became failures. The two experts started with identical camera frames and settled state digests in every Argo pair. All 40 intended initial states passed the frozen checks. The settled state hashes differed from the archive. These 80 episodes are separate from the original results. We cannot attribute the difference in outcomes to a single cause.

We keep the original simulator identity, camera settings, sampling schedule and all 40 pinned initial state digests. In the original simulator, a hard reset appends the drawer property sampler again. The top-drawer task at start 12 matches its archived digest only on the second reset. The [reset sequences](results/evidence/gem4/reset-sequences.json) start a different task to clear the single idle slot before each drawer episode. For start 12, the same worker then resets the drawer at start 2 and closes it without running a policy. Only the requested episode is scored. Halo checks each reset and each scored start against its frozen specification. The original cohort remains unchanged.

The [simulator installer](results/gemma_sim.py) reconstructs the four-suite version of [halo-libero](results/gemma-sim.patch) and the original robosuite logging configuration under `--sim-env`. The helper verifies the exact source hashes for halo-libero (`cde5306e`), halo-simulator-server (`cc224696`) and robosuite (`3745a6e2`). Halo still verifies the simulator and starting states against the unchanged cohort. The simulator's diagnostic fields are never policy inputs.

The [evaluator](results/evaluate_gemma.py) verifies the supervised and GRPO weights against the recorded SHA-256 digests. It uses the GRPO conditioning record for both temporary copies. This sets the prompt cap to 64 while preserving the supervised expert's original parameters. The [pinned download helper](results/prepare_gemma_stock.py) also checks that the architectures match and that the cap is the only metadata difference. The loader retains the release default for older records that omit this field.

## Run the shared protocol on a GPU

Use the Halo 1.3.0 environment, an NVIDIA H100 with EGL, uv and access to both Hub checkpoints and the backbone. The first invocation builds the Python 3.11 simulator environment. The original shared run reused model and simulator processes on Argo. This example uses the same Halo collector and settings through the single-seed CLI.

The [preparation script](results/prepare_gemma_stock.py) verifies both hashes against the [original checkpoint record](results/evidence/gem4/spatial-evaluation.json). It copies the parent's conditioning metadata into both temporary directories so both experts use the release's 20-token limit. It leaves the downloaded weights and source records untouched.

```bash
set -euo pipefail
out=$(mktemp -d /tmp/halo-gemma.XXXXXXXX)
echo "$out"
python competition/results/prepare_gemma_stock.py "$out/models"
for seed in 11 23 31 41 53 61 71 83 97 109; do
  for arm in sft grpo; do
    python scripts/robocasa/evaluate_libero.py --policy flow_expert \
      --model "$out/models/$arm" --seed "$seed" --sim-env /tmp/libero-sim \
      --sim-workers 6 --sim-gpus 0 --out "$out/$arm/$seed"
  done
done
python - "$out" <<'CHECK'
import json, pathlib, sys
for arm in ("sft", "grpo"):
    scores = [json.loads(p.read_text()) for p in (pathlib.Path(sys.argv[1]) / arm).glob("*/score.json")]
    assert len(scores) == len({r["seed"] for r in scores}) == 10
    for suite in sorted(scores[0]["cohorts"]):
        rows = [r["cohorts"][suite] for r in scores]
        assert all(row["attempts"] == 20 for row in rows)
        print(arm, suite, sum(row["successes"] for row in rows), "of 200")
CHECK
```

For a shorter check use just one seed and omit the aggregation. Each `score.json` reports the two suites under `cohorts`. The shared protocol uses initial states 0 and 1, ten denoising steps with the square-root noise schedule and scale 0.4, and up to eight actions per decision. All ten Spatial instructions exceed 20 tokens, while the ten Object instructions fit. The two suites stop at 220 and 280 actions respectively.

## Training inputs

The [LIBERO Object](https://huggingface.co/datasets/lerobot/libero_object_image) and [Spatial](https://huggingface.co/datasets/lerobot/libero_spatial_image) demonstrations supplied supervised training. The [four split manifests](https://huggingface.co/datasets/princeton-halo/libero-object-spatial-splits-halo) pin individual demonstration checksums. Use the [ingestion guide](../agent-docs/robotics/demonstrations.md) to reconstruct the store. [Public sources and revisions](results/checkpoints.json) list all model and dataset revisions.

## How we trained the selected expert

We began with the supervised expert at step 8,000. We used the 64-token prompt cap in all four rounds below. The first two rounds produced the starting point for the search. Search round 2 produced the selected expert. Other search candidates did not contribute weights to this checkpoint.

| Round | Start indices | Sampling seed | Successes | Retained | Optimizer steps |
|---|---|---:|---:|---:|---:|
| Warm-up 1 | 34, 35 | 83101 | 18/80 | 52 | 5 |
| Warm-up 2 | 36, 37 | 83102 | 18/80 | 44 | 4 |
| Search 1 | 24, 25 | 93101 | 8/80 | 28 | 6 |
| Search 2 | 26, 27 | 93102 | 12/80 | 36 | 14 |

Each round sampled four trajectories for each of two starts on each of the ten Spatial tasks. The trainer kept groups with both successes and failures. We reconstructed the [320 episode specifications](https://huggingface.co/datasets/princeton-halo/gem4-libero-training-index/tree/29bd2288b89e9dc9290e0bbdc9d788422744c8a7) from the collection code and run records. The [round settings](results/evidence/gem4/training-rounds.json) include the checksum of the CSV, optimizer overrides and weight hashes where available. The index specifies what to sample. It does not contain the resulting actions, images or training tensors.

### Regenerating episodes from the supervised expert

This is a reconstruction of the four launches using the current Halo collector. Use a new output directory for every attempt. The script reads each new checkpoint as the parent for the next round. The original training workers included software rendering in the search. This example uses EGL. Renderer, batching, simulator reset order and floating point differences can affect which groups qualify for training. The end-to-end training reconstruction has not been rerun. It can produce different weights, counts and scores.

```bash
set -euo pipefail
root=$(mktemp -d /tmp/halo-gem4-training.XXXXXXXX)
echo "$root"
sim="$root/sim"
evidence=competition/results/evidence/gem4
python -m competition.results.gemma_sim "$sim"
export LIBERO_CONFIG_PATH="$sim/libero-config" MUJOCO_GL=egl
python - "$root" "$evidence" <<'CHECK'
import json, pathlib, sys, yaml
from competition.results.prepare_gemma_stock import prepare
root, evidence = map(pathlib.Path, sys.argv[1:])
prepare(root/"experts", original=True)
episodes = json.loads((evidence/"cohort-libero_spatial-02.json").read_text())["cohort"]["data"]["episodes"]
tasks = list(dict.fromkeys(ep["task"] for ep in episodes))
assert len(tasks) == 10
(root/"tasks").write_text(",".join(tasks))
base = yaml.safe_load((evidence/"selected-recipe.yaml").read_text())
rounds = json.loads((evidence/"training-rounds.json").read_text())["rounds"]
with (root/"schedule").open("w") as f:
    for i, r in enumerate(rounds, 1):
        d = root/str(i)
        d.mkdir()
        (d/"recipe.yaml").write_text(yaml.safe_dump({**base, **r["config"]}))
        print(i, r["cohort"], r["starts"][0], r["collection_seed"], r["policy_version"], file=f)
CHECK
parent="$root/experts/sft"
while read -r i name first seed version; do
  d="$root/$i"
  python -m scripts.robocasa.build_cohort --backend libero --scene-split libero_spatial \
    --name "$name" --tasks "$(cat "$root/tasks")" --first-seed "$first" --episodes-per-task 2 \
    --image-size 256 --executed-steps 8 --flow-schedule sqrt_tau --flow-scale 0.4 --flow-steps 10 \
    --sim-python "$sim/venv/bin/python" --sim-workers 6 --sim-gpus 0 --out "$d/cohort.json" </dev/null
  python -m scripts.robocasa.collect_rollouts --policy flow_expert --model "$parent" \
    --cohort "$d/cohort.json" --seed "$seed" --group-size 4 --policy-version "$version" \
    --original-flow-noise --feedback none --sim-python "$sim/venv/bin/python" \
    --sim-workers 6 --sim-gpus 0 --store "$d/rollouts" </dev/null
  torchrun --standalone --nproc_per_node=1 scripts/training/robot_policy_rl.py "$d/recipe.yaml" \
    --model_name_or_path="$parent" --rollout_store="$d/rollouts" --policy_version="$version" \
    --output_dir="$d/policy" </dev/null
  parent=$(python -c 'from transformers.trainer_utils import get_last_checkpoint
import sys
print(get_last_checkpoint(sys.argv[1]))' "$d/policy")
  test -f "$parent/flow_heads.safetensors"
done < "$root/schedule"
echo "$parent"
```

### Selected round in isolation

The [selected round's recipe](results/evidence/gem4/selected-recipe.yaml) and [training record](results/evidence/gem4/selected-training.json) describe round 2. The round collected 80 rollouts with seed 93102, retained 36 and performed 14 optimizer updates at a learning rate of 8 × 10⁻⁷. The [public training artifacts](https://huggingface.co/datasets/princeton-halo/gem4-spatial-grpo-training-artifacts/tree/0ab3c12c68316c1748a6ca798acdc59c46282141) contain the exact parent expert and the original rollout stores from both search rounds. Round 1 had 8 successes and 28 retained episodes. Round 2 had 12 successes. Each archive includes images, tensors and trajectory records for all 80 episodes. We verified the archive checksums and the parent weight hash. The earlier warm-up rounds are described by the schedule above. The training command below assumes a new working directory so it cannot mix two collections.

```bash
set -euo pipefail
python - <<'CHECK'
import hashlib, shutil
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path("/tmp/gem4-round2")
root.mkdir(exist_ok=False)
source = Path(snapshot_download("princeton-halo/gem4-spatial-grpo-training-artifacts", repo_type="dataset", revision="0ab3c12c68316c1748a6ca798acdc59c46282141",
                                allow_patterns=["round-01/policy/checkpoint-6/*", "round-02.tar.gz"]))
parent = root / "parent"
shutil.copytree(source / "round-01/policy/checkpoint-6", parent)
with (parent / "flow_heads.safetensors").open("rb") as weights:
    assert hashlib.file_digest(weights, "sha256").hexdigest() == "e5d9fc0aba977f64e64bef7ac35f2a9806df67c0f483ac9da423d62d04419d49"
import tarfile
archive = source / "round-02.tar.gz"
with archive.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == "0670f62df30bddc5b7fd794b852d676a624e969650076d1df0a45db3794b902d"
with tarfile.open(archive, "r:gz") as tar:
    tar.extractall(root, filter="data")
(root / "round-02" / "rollouts").rename(root / "rollouts")
assert len(list((root / "rollouts" / "trajectories").glob("*.json"))) == 80
CHECK
torchrun --standalone --nproc_per_node=1 scripts/training/robot_policy_rl.py competition/results/evidence/gem4/selected-recipe.yaml --model_name_or_path=/tmp/gem4-round2/parent --rollout_store=/tmp/gem4-round2/rollouts --policy_version=2 --output_dir=/tmp/gem4-round2/policy
```

### Collecting fresh trajectories instead

For an independent collection, use only the parent checkpoint from the preceding block. Start with empty rollout and policy directories.

These commands document how to collect the 80 training episodes and run the update. They require the round 1 parent under `/tmp/gem4-round2/parent` with the SHA-256 in the training record. Each task uses starts 26 and 27, with four samples per start. The paths are portable equivalents of the training paths. A fresh collection can produce different trajectories.

```bash
set -euo pipefail
root=/tmp/gem4-round2
sim=/tmp/halo-gem4-original
test -d "$root/parent"
python -m competition.results.gemma_sim "$sim"
export LIBERO_CONFIG_PATH="$sim/libero-config" MUJOCO_GL=egl
tasks=$(python - <<'CHECK'
import json
with open("competition/results/evidence/gem4/cohort-libero_spatial-02.json") as f:
    episodes = json.load(f)["cohort"]["data"]["episodes"]
print(",".join(dict.fromkeys(ep["task"] for ep in episodes)))
CHECK
)
python -m scripts.robocasa.build_cohort --backend libero --scene-split libero_spatial \
  --name cohort --tasks "$tasks" --first-seed 26 --episodes-per-task 2 \
  --image-size 256 --executed-steps 8 --flow-schedule sqrt_tau --flow-scale 0.4 --flow-steps 10 \
  --sim-python "$sim/venv/bin/python" --sim-workers 6 --sim-gpus 0 --out "$root/cohort.json"
python -m scripts.robocasa.collect_rollouts --policy flow_expert --model "$root/parent" \
  --cohort "$root/cohort.json" --seed 93102 --group-size 4 --policy-version 2 --original-flow-noise --feedback none \
  --sim-python "$sim/venv/bin/python" --sim-workers 6 --sim-gpus 0 --store "$root/rollouts"
torchrun --standalone --nproc_per_node=1 scripts/training/robot_policy_rl.py competition/results/evidence/gem4/selected-recipe.yaml --model_name_or_path=/tmp/gem4-round2/parent --rollout_store=/tmp/gem4-round2/rollouts --policy_version=2 --output_dir=/tmp/gem4-round2/policy
```
