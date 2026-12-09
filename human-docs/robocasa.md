# Robot post-training on RoboCasa365

This guide takes you from RoboCasa365 demonstrations to a trained policy, closed-loop episodes, an evaluation report
and an RL update check. It works for Qwen3.5-4B, Ministral 3 3B and GEM-4-VLA. You switch between them with flags
and configs alone. The reference pages are under [Robotics ↗](../agent-docs/robotics/README.md).

You work in two environments. The simulator runs in its own uv environment, because RoboCasa pins numpy 2.2.5 and
MuJoCo 3.3.1 and Halo's image does not. Everything else runs in Halo's image.

## 1. Install the simulator

Put the environment on a large disk, because the kitchen assets take 23 GB:

```bash
cd packages/halo-robocasa
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/halo-robocasa-env
uv sync --frozen
yes y | uv run --frozen python -m robocasa.scripts.setup_macros
yes y | uv run --frozen python -m robocasa.scripts.download_kitchen_assets
```

Start a server on a GPU node. It renders on the GPU CUDA shows it, so pick that GPU with `CUDA_VISIBLE_DEVICES` and
leave `MUJOCO_EGL_DEVICE_ID` unset. Without a GPU, use Mesa's software EGL (`EGL_PLATFORM=surfaceless`), which is
about ten times slower:

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 uv run --frozen halo-robocasa-server --port 8100 --max-sessions 1
```

The server prints a `ready` line with its port. A compute node without internet needs the assets and datasets
downloaded beforehand.

## 2. Prepare demonstrations

Download a task's demonstrations and export them in the simulator environment. `--replay` checks that each episode's
last recorded state passes RoboCasa's success check:

```bash
uv run --frozen python -m robocasa.scripts.download_datasets --tasks CloseFridge --split target --source human
uv run --frozen halo-robocasa-export-demonstrations <robocasa>/datasets/v1.0/target/atomic/CloseFridge/<date>/lerobot \
    exports/CloseFridge --episodes 0-49 --replay
```

Then, in Halo's image, check them and write the split manifests:

```bash
halo run ingest-robocasa-demonstrations exports/CloseFridge \
    --store store --manifest-dir manifests --scene-split target --splits train=0.9,validation=0.1
```

An export that fails a check is refused and named. Keep the manifest digests: they pin every byte you train on.

## 3. Fine-tune a chat policy

```bash
halo run build-robocasa-chat-sft --store store --manifest manifests/train.json --out data/train
cp examples/sft/robocasa/qwen3.5-4b-robocasa-action-tokens.yaml my-run.yaml   # set dataset: data/train
halo launch sft my-run.yaml --max_steps=1 --save_steps=1 --warmup_steps=0 --output_dir=checks/one-step
halo run verify-robocasa-update checks/one-step/checkpoint-1 \
    --base Qwen/Qwen3.5-4B --base-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --step 1
halo launch sft my-run.yaml
```

The first launch trains and saves a single step, and `verify-robocasa-update` checks that the step changed the
weights. Warm-up is off for that launch: a first step under warm-up runs at a learning rate of 0, and the check fails
it. The second launch is the full run, which saves a checkpoint every 200 steps. For Ministral 3, use its recipe,
and check against the base model and revision that recipe pins.

## 4. Fine-tune GEM-4-VLA

GEM-4 reads the demonstration store directly, with no dataset build. Copy the recipe and set the release directory,
the store and the manifests in it:

```bash
cp examples/sft/robocasa/gem4-robocasa.yaml gem4-run.yaml   # set model_name_or_path, dataset, demonstration_store
halo launch robocasa-gem4-sft gem4-run.yaml
```

Each checkpoint stores the action bounds and the tokenizer it was trained with, so it runs episodes without the
bounds flags of step 5. A checkpoint with optimizer state takes about 35 GB.

## 5. Run episodes

```bash
halo run robocasa/collect-rollouts --policy chat --model <output_dir>/checkpoint-<n> \
    --sim-endpoints http://127.0.0.1:8100 --task CloseFridge --scene-split target \
    --episodes 2 --horizon 48 --executed-steps 8 --store rollouts
```

Instead of `--sim-endpoints`, the script can start its own servers: pass the simulator environment's interpreter
with `--sim-python`, plus `--sim-workers` and `--sim-gpus`. `halo run --list` shows every tool.

For the GEM-4 release, pass `--policy gem4 --model <release dir>` and the demonstrations its action bounds come from:
`--bounds-store store --bounds-manifest manifests/train.json`. A fine-tuned GEM-4 checkpoint needs only `--model`.

With a chat policy, add `--feedback rule` or `--feedback oracle` for corrections, each later prompt showing the
latest one, or `--feedback self`, where it critiques its own frames. GEM-4's only text input is the task instruction,
so the script refuses `--feedback` for it before loading the model. Add `--group-size 4` for GRPO groups that share
their start.

## 6. Evaluate

```bash
halo run robocasa/build-cohort --name eval --tasks CloseFridge --scene-split target \
    --episodes-per-task 50 --executed-steps 8 --temperature 0 --sim-endpoints http://127.0.0.1:8100 --out cohort.json
halo run robocasa/collect-rollouts <policy flags> --cohort cohort.json --store runs/off --sim-endpoints ...
halo run robocasa/collect-rollouts <policy flags> --cohort cohort.json --store runs/on --feedback rule ...
halo run robocasa/report-evaluation --cohort cohort.json --run off=runs/off --run on=runs/on --out report
```

Building the cohort starts each episode once, so it needs a simulator server, like step 5. The cohort file records
the simulator's versions and revisions, RoboCasa's own horizon for each task, the kitchen layout and style each seed
draws, and the executed steps and temperature every run uses. A run on another simulator, a seed that draws
another kitchen, or a `--temperature` or `--executed-steps` other than the cohort's is refused. Every run must
also hold exactly one rollout per cohort episode, or the report refuses it.

## 7. Check RL before training

```bash
halo run robocasa/check-likelihood-parity --policy chat --model <checkpoint> --store rollouts
halo run robocasa/rl-update-check --policy chat --model <checkpoint> --store rollouts \
    --reward valid_outputs=1 --reward task_success=1 --trainable "embed_tokens|lm_head"
```

Both read rollouts sampled at a temperature above 0, exactly 1 for GEM-4, collected with `--group-size`. The first command reports how
far the trainer's log-likelihoods are from the inference worker's. The second takes one GRPO update and fails unless
it moves the policy toward its advantages. For GEM-4, train `--trainable "action_distribution|action_decoder"` with
`--reward action_smoothness=1 --reward task_success=1`.

## 8. Train GEM-4-VLA with GRPO or PPO

```bash
halo run robocasa/rl-rounds --config examples/rl/robocasa/gem4-grpo.yaml --model <gem4-checkpoint> \
    --out rl/closefridge --rounds 4 --task CloseFridge --episodes 8 --group-size 8 --horizon 900 \
    --collect-args "--sim-python <halo-robocasa-env>/bin/python --sim-workers 8 --executed-steps 8"
```

Each round samples 8 rollouts from each of 8 start states with the newest checkpoint, updates it, and starts the next
round from the update. A group whose rollouts all earn the same reward teaches nothing and is skipped. If every
group ties, as when no rollout succeeds, the round stops with an error; add a shaping term such as
`action_smoothness` to `reward_weights`. `gem4-ppo.yaml` trains a value head instead of comparing within groups.
Chat policies have no RL training path yet.

## Known limits

- Every run so far is on one task, CloseFridge, with three training demonstrations. No trained policy has
  succeeded at a task yet.
- Chat policies sample with transformers `generate`. Serving them through vLLM is not wired yet.
- Open-loop replay of RoboCasa's own demonstrations drifts from the recorded states, as RoboCasa's playback does.
  Episodes still start exactly from the recorded scene and state.
- Rendering on NVIDIA EGL can differ by one intensity level on a few pixels between machines. Two runs of one cohort
  start from identical states but can drift apart.
