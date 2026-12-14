# Robot-policy RL

One entry trains every robot policy with GRPO or PPO on its own rollouts: `scripts/training/robot_policy_rl.py`
updates a checkpoint, and `scripts/robocasa/rl_rounds.py` alternates collecting grouped rollouts with updating, one
synchronous round at a time. The reference is [RL on robot rollouts ↗](../agent-docs/robotics/rl.md).

## What you choose

| Choice | Where | Values |
|---|---|---|
| Model | recipe `policy` | `gem4`, `smolvla`, `ministral`, `neso` |
| Action expert | recipe `action_expert` | `native_flow`, `flow_expert`, `command_flow_expert`, `regression_head`; unset takes the model's one |
| Simulator | recipe `environment` | `libero` (native LIBERO), `robocasa` |
| Action distribution | recipe `distribution` | `flow_sde` for a flow expert, per denoising transition; `command_flow_sde` for a command flow expert, per span token and transition; `gaussian` for GEM-4's regression head |
| GRPO or PPO | recipe `advantage_estimator` | `group` (GRPO) or `value` (PPO) |
| Starting checkpoint | `rl_rounds.py --model` | a Hub id or a saved checkpoint; a flow policy's from `prepare-flow-rl` |
| What trains | recipe `trainable_scope` | `action_expert` (unset), `backbone` or `full`, each in fp32; a command flow expert trains `full` unless set |
| What a command flow update scores | recipe `scored_branches` | `[command, flow]` (unset), `[command]` for the tool-call tokens alone, `[flow]` for the flow transitions alone |
| Group size | `rl_rounds.py --group-size` | rollouts per start state |
| Corrections while collecting | recipe `rollout_feedback` | `none` (unset), or `rule` for a policy that reads them, the command flow expert |
| Flow-SDE settings | the cohort you freeze | `--flow-schedule` (`sqrt_tau`, `sqrt_odds`), `--flow-scale`, `--flow-steps` |

These combinations train today:

| Model | Action expert | Simulator | Distribution | Recipe |
|---|---|---|---|---|
| SmolVLA | its own flow head | native LIBERO | Flow-SDE | `examples/rl/libero/smolvla-grpo.yaml`, `smolvla-ppo.yaml` |
| GEM-4-VLA | regression head | RoboCasa | Gaussian | `examples/rl/robocasa/gem4-grpo.yaml`, `gem4-ppo.yaml` |
| GEM-4-VLA | regression head | native LIBERO | Gaussian | `examples/rl/libero/gem4-grpo.yaml` |
| Ministral 3 3B | shared flow expert | native LIBERO | Flow-SDE | `examples/rl/libero/ministral3-3b-flow-grpo.yaml` |
| Neso-4B | shared flow expert | native LIBERO | Flow-SDE | `examples/rl/libero/neso-4b-flow-grpo.yaml` |
| GEM-4-VLA | shared flow expert | native LIBERO | Flow-SDE | `examples/rl/libero/gem4-flow-grpo.yaml` |
| Ministral 3 3B | shared flow expert under a tool-call span | native LIBERO | span tokens and Flow-SDE | `examples/rl/libero/ministral3-3b-joint-grpo.yaml`, and with rule corrections `ministral3-3b-joint-grpo-feedback.yaml` |
| Neso-4B | shared flow expert under a tool-call span | native LIBERO | span tokens and Flow-SDE | none yet; start from the Ministral 3 recipe with `policy: neso` |

Any other combination stops before loading a model, with an error listing these.

## Score a checkpoint on LIBERO

One command builds the simulator environment if it is missing, runs the policy once on each of LIBERO-Spatial's and
LIBERO-Object's ten tasks at init states 0 and 1, and prints successes, attempts and the success rate as one JSON line
([Scoring a checkpoint ↗](../agent-docs/robotics/evaluation.md#scoring-a-checkpoint-on-libero)):

```bash
python scripts/robocasa/evaluate_libero.py --policy smolvla --model <checkpoint> --seed 11 \
    --sim-env /data/libero-sim --out /data/scores/<run>
```

## SmolVLA on native LIBERO

Start LIBERO servers on a GPU node, one per concurrent episode
([LIBERO simulator ↗](../agent-docs/robotics/libero-simulator.md)):

```bash
cd packages/halo-libero
for i in 1 2 3 4 5 6 7 8; do
  MUJOCO_GL=egl LIBERO_CONFIG_PATH=<config> uv run --frozen halo-libero-server --port 0 --max-sessions 1 &
done
```

Each server prints a `ready` line with its port. Freeze the training cohort with the Flow-SDE settings every round
samples under, and a deterministic cohort to evaluate each update on:

```bash
TASKS=pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate,pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate
halo run robocasa/build-cohort --name train --backend libero --scene-split libero_spatial --tasks $TASKS \
    --episodes-per-task 1 --first-seed 1 --image-size 256 --executed-steps 1 \
    --flow-schedule sqrt_tau --flow-scale 0.4 --flow-steps 10 --sim-endpoints <urls> --out train.json
halo run robocasa/build-cohort --name eval --backend libero --scene-split libero_spatial --tasks $TASKS \
    --episodes-per-task 3 --first-seed 0 --image-size 256 --executed-steps 1 \
    --flow-schedule zero --flow-steps 10 --sim-endpoints <urls> --out eval.json
```

Write the starting checkpoint, the release with its action expert stored in fp32. The update trains the expert in
fp32 beside the frozen trunk, and the rounds sample at those numerics:

```bash
halo run robocasa/prepare-flow-rl --policy smolvla --model HuggingFaceVLA/smolvla_libero --out smolvla-rl-start
```

Then run the rounds:

```bash
halo run robocasa/rl-rounds --config examples/rl/libero/smolvla-grpo.yaml --model smolvla-rl-start \
    --out rl/smolvla --rounds 4 --cohort train.json --group-size 8 --seed 11 --eval-cohort eval.json \
    --collect-args "--sim-endpoints <urls>"
```

Each round samples 8 rollouts from each start state of `train.json`, with its own noise seed. It checks that the
update scores them at the numerics the worker recorded, updates the policy, saves it, and evaluates the save on
`eval.json` before the next round collects from it. `rl/smolvla/rounds.jsonl` records every round's checkpoint and
success rates. Pick start states the policy solves sometimes but not always: a group whose rollouts all earn the same
reward teaches nothing and is skipped, and a round where every group ties stops with an error.

`trainable_scope: full` trains the whole policy, from a checkpoint `prepare-flow-rl --trainable-scope full` stored
in fp32. `kl_coef` with `reference_model_name_or_path` adds a KL to a frozen reference, and needs a checkpoint saved
in one dtype. `--nproc` above 1 runs the update data parallel under FSDP2. `smolvla-ppo.yaml` trains a value head
beside the expert instead of comparing within groups, and continues a rollout its horizon cut from the critic's value
where it stopped. Both recipes set `target_kl: 0.15`: an update whose approx KL to the rollouts' policy passes it ends
there and saves, applying nothing past it.

## Flow experts on native LIBERO

Train the expert with `scripts/training/libero_flow_sft.py` ([Flow expert ↗](../agent-docs/robotics/flow-expert.md)),
then freeze a Flow-SDE cohort as for SmolVLA and run the rounds from the saved expert:

```bash
halo run robocasa/rl-rounds --config examples/rl/libero/neso-4b-flow-grpo.yaml --model <saved expert dir> \
    --out rl/neso --rounds 4 --cohort train.json --group-size 8 --seed 11 --eval-cohort eval.json \
    --collect-args "--sim-endpoints <urls>"
```

The update trains the expert in fp32 beside the frozen backbone and saves only the expert, into
`rl/neso/round-<r>/policy/checkpoint-<step>`, which the next round loads. Use `ministral3-3b-flow-grpo.yaml` for a
Ministral 3 expert and `gem4-flow-grpo.yaml` for GEM-4-VLA's; the update refuses an expert on another backbone.

Set `trainable_scope: full` to train the backbone too. Each checkpoint then holds the trained backbone in a `backbone/`
folder beside the expert, so deleting an older round breaks nothing. The backbone has to be in fp32 from the start, so
train the expert with `bf16: false`, which loads the backbone in fp32; an expert trained over a bf16 backbone is
refused. GEM-4-VLA's expert can't train its backbone: its checkpoint has nowhere to keep one, so the update stops before
it loads anything.

## Joint token-and-flow GRPO

A command flow expert writes a short reasoning sentence and a robot tool call, then its flow expert acts under that
command for one or more chunks ([Command decisions ↗](../agent-docs/robotics/vlm-conditioning.md#command-decisions-on-native-libero)).
Its update trains the tool-call tokens and the flow transitions together, backbone and expert in one loss
([Joint token-and-flow GRPO ↗](../agent-docs/robotics/rl.md#joint-token-and-flow-grpo)). Freeze a Flow-SDE cohort as
above and run the rounds from the saved command expert:

```bash
halo run robocasa/rl-rounds --config examples/rl/libero/ministral3-3b-joint-grpo.yaml --model <saved command expert> \
    --out rl/joint --rounds 4 --cohort train.json --group-size 8 --seed 11 --eval-cohort eval.json \
    --collect-args "--sim-endpoints <urls>"
```

The expert must be stored in fp32 with its backbone, as the `vlm_command` family saves it, because the update trains
every weight and steps it with fp32 AdamW: keep `bf16: false` and `bf16_optimizer: false`, or the update stops before
it loads anything. It also stops on PPO, whose critic would read the command it baselines, and on `kl_coef`.
`trainable_scope` and `scored_branches` train one part or score one branch, for the comparisons below.

Before a long run, check where the gradient goes on one batch of a round's rollouts:

```bash
halo run robocasa/check-joint-gradients --model <saved command expert> --store rl/joint/round-0/rollouts
```

It scores a batch of decisions at the shape the worker sampled them, and prints how far each part's log-densities sit
from the recorded ones and the token, flow and joint gradient norms per part of the model. It fails if a score drifts
past the update's tolerance, if the joint gradient is not the sum of the other two, if either part reaches layers it
should not (the flow loss never reaches the layers past the one the expert reads) or misses layers it must reach, and if
a decision carrying a command sends no gradient through that command's tokens.

## Matched comparisons

Each comparison runs the rounds twice or more from one checkpoint, with the same cohorts, group size, rounds and seed,
and changes one setting.

### With and without corrections

`ministral3-3b-joint-grpo.yaml` and `ministral3-3b-joint-grpo-feedback.yaml` differ only in `rollout_feedback` and
`output_dir`. Run both with the same flags but `--out`, then compare them:

```bash
for arm in joint-grpo joint-grpo-feedback; do
  halo run robocasa/rl-rounds --config examples/rl/libero/ministral3-3b-$arm.yaml --model <saved command expert> \
      --out rl/$arm --rounds 10 --cohort train.json --group-size 8 --seed 11 --eval-cohort eval.json \
      --collect-args "--sim-endpoints <urls>"
done
halo run robocasa/compare-feedback-arms --baseline rl/joint-grpo/rounds.jsonl \
    --feedback rl/joint-grpo-feedback/rounds.jsonl
```

The comparison stops and names what differs unless both runs started from the same checkpoint and ran the same rounds
under the same settings. Then it prints each round's success, environment steps and corrections for both. The feedback
run evaluates each update twice, with corrections and without, so you can tell a better policy from one that leans on
the corrections.

### Which part learns

For token-only, flow-only or VLM-only RL, copy `ministral3-3b-joint-grpo.yaml` and set `scored_branches` and
`trainable_scope` as the [Ablations ↗](../agent-docs/robotics/rl.md#ablations) table lists, with an `output_dir` of its
own. Run each copy with the joint run's flags and compare the `evaluation` of each round in their `rounds.jsonl` files.
A run that freezes part of the policy trains on one process. `compare-feedback-arms` reads feedback runs only.

## GEM-4-VLA on native LIBERO

A GEM-4-VLA LIBERO release samples its Gaussian at temperature 1. Freeze the cohort at that temperature, with the
LIBERO servers above, and run the rounds from the release's directory:

```bash
halo run robocasa/build-cohort --name train --backend libero --scene-split libero_spatial --tasks $TASKS \
    --episodes-per-task 1 --first-seed 1 --image-size 256 --executed-steps 8 --temperature 1 \
    --sim-endpoints <urls> --out gem4-train.json
halo run robocasa/rl-rounds --config examples/rl/libero/gem4-grpo.yaml --model <GEM-4-FT-libero-spatial dir> \
    --out rl/gem4 --rounds 4 --cohort gem4-train.json --group-size 8 --collect-args "--sim-endpoints <urls>"
```

Each update saves the policy with the release's LIBERO row and statistics in its config, and the next round reloads
it through the same native loader.

## GEM-4-VLA on RoboCasa

See [Train GEM-4-VLA with GRPO or PPO](robocasa.md#8-train-gem-4-vla-with-grpo-or-ppo).
