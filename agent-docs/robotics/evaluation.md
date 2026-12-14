# RoboCasa evaluation

An evaluation runs one frozen cohort of episodes through the [rollout loop](rollouts.md) for each policy and
feedback setting, then scores the stored rollouts. Native task success, the simulator's own check, is the primary
signal. RoboCasa's benchmark scripts run 50 episodes per task from seed 7. A cohort can also hold native LIBERO
episodes ([LIBERO cohorts](#libero-cohorts)). A command flow expert's commands are also checked offline, on
demonstration windows ([Command following](#command-following)).

## Cohorts

A cohort is frozen against a running [simulator server](robocasa-simulator.md) before any run.
`build_cohort` (`halo/robotics/evaluation/cohorts.py`) starts every seeded episode once and records:

- the simulator's identity from `server_info`: the robocasa, robosuite and MuJoCo versions, each with its revision
  (the commit of a git install, the sha256 of an editable checkout's Python sources), and the sha256s of the
  `halo_robocasa` and `halo_simulator_server` sources the server runs;
- each task's horizon, RoboCasa's own from its registry (`get_task_horizon`, which reads `ATOMIC_TASK_DATASETS`
  and `COMPOSITE_TASK_DATASETS`). An override is recorded as `override` beside the native horizon it replaced, and a
  task the registry lacks needs one;
- the `layout_id` and `style_id` each seed resolves to, as the episode spec's `expected_scene`, and the start
  digest it reaches, as `expected_initial_state_digest` ([which digest](README.md#episode-records));
- the settings every run decides with: executed steps per decision and the sampling settings, a temperature or the
  Flow-SDE schedule a flow policy samples under. The scene split, cameras and frame size are part of each episode
  spec.

The file holds the cohort as a versioned record beside the sha256 of all of it. `read_cohort` raises when the
frozen facts hash to another digest, or when the file holds no frozen cohort. A cohort frozen under schema 1.2 pins no
start digest and still reads with its digest unchanged.

`collect_rollouts.py --cohort` runs the cohort on its own terms, and raises otherwise:

- Every worker, including a replacement, must report the same live identity. A cohort accepts its frozen identity
  or the [compatible LIBERO release](libero-simulator.md#install) for its suites.
- Every start must resolve the layout and style its seed resolved to, and one that resolves others is closed
  before the raise.
- A rollout must start from the state its episode pins, or its trajectory refuses to be recorded. Under a cohort
  frozen under schema 1.2, object placement within the kitchen is not pinned.
- The run takes the cohort's executed steps and sampling settings, and an `--executed-steps`, `--temperature` or
  `--flow-schedule` that differs stops it. A chat policy adds its `--max-new-tokens` to the sampling settings. A flow
  policy runs only a cohort frozen with a Flow-SDE schedule, and no other policy runs one.
- The run takes place on the simulator whose server the cohort's identity names, through the policy's binding to it
  ([Running it](rollouts.md#running-it)).

## Metrics

`cohort_metrics` (`metrics.py`) refuses a run that does not hold exactly one rollout per cohort episode, that ran
any episode under another spec than the cohort's, whose rollouts record another simulator identity or other
settings than the cohort froze, or whose rollouts disagree on the
[embodiment adapter](rollouts.md#what-a-rollout-records) they record. It reports:

- task success rate, and the success rate split by whether the episode received a correction (recovery after
  feedback, and manipulation without it);
- subtask completion, for tasks whose rollouts record `subtasks_completed` in their provenance;
- the share of policy outputs that decoded into actions, and the mean steps to success;
- feedback events per episode, and how many were privileged;
- terminations by reason, environment steps and decisions.

Throughput comes from the collection script's summary line (environment steps and decisions per second).

## Commands

```bash
python scripts/robocasa/build_cohort.py --name target-closefridge --tasks CloseFridge --scene-split target \
    --episodes-per-task 50 --executed-steps 8 --temperature 0 --sim-endpoints <url> --out cohort.json
python scripts/robocasa/collect_rollouts.py <policy flags> --cohort cohort.json --store runs/off --sim-endpoints <url>
python scripts/robocasa/collect_rollouts.py <policy flags> --cohort cohort.json --store runs/on --feedback rule ...
python scripts/robocasa/report_evaluation.py --cohort cohort.json --run feedback-off=runs/off \
    --run feedback-on=runs/on --out report/
```

`build_cohort.py` takes `--sim-python` and `--sim-workers` in place of `--sim-endpoints` to launch its own
servers. `report.md` is titled with the cohort's name and names its digest, simulator, settings and overridden
horizons above the table of runs side by side, whose first row is each run's embodiment adapter. The next row names
the cohort's scene splits and, for a run whose adapter records the suite its release was fine-tuned on
(`release_suite`), that suite, labeled a transfer when the cohort holds other scenes. `report.json` holds
the same cohort facts, each run's policies, live simulator identity, settings and embodiment adapter, and its metrics.
All episodes in a run must use one simulator revision. The table shows that revision when it differs from the cohort pin.
Rollout videos come from
the simulator server's `--video-dir` ([RoboCasa simulator server](robocasa-simulator.md#run)).

### RoboCasa 1.0.1 diagnostic cohort

Ten official atomic tasks, one seed-0 episode each, on target scenes at 256×256, eight executed steps per decision
and temperature 0. The ten tasks are a selection, so its success rate is a diagnostic and not a representative
RoboCasa365 score. The name says so, and the report carries the name.

```bash
python scripts/robocasa/build_cohort.py --name robocasa-1.0.1-selected-diagnostic-10x1 \
    --tasks PickPlaceCounterToCabinet,PickPlaceCounterToSink,PickPlaceCounterToMicrowave,OpenCabinet,CloseCabinet,OpenDrawer,CloseDrawer,TurnOnSinkFaucet,TurnOnStove,StartCoffeeMachine \
    --scene-split target --episodes-per-task 1 --first-seed 0 --image-size 256 \
    --executed-steps 8 --temperature 0 \
    --sim-python <halo-robocasa env>/bin/python --sim-workers 5 --sim-gpus 0 \
    --out robocasa-1.0.1-selected-diagnostic-10x1.json
```

RoboCasa's registry gives these tasks horizons from 300 (StartCoffeeMachine) to 1,050 steps
(PickPlaceCounterToMicrowave, OpenCabinet).

The released GEM-4-FT-libero-object runs on it through the [LIBERO adapter](README.md#libero-adapter) once per scene
orientation, each into its own store, beside its run on a RoboCasa row it never trained:

```bash
for orientation in mirror none raw; do
  python scripts/robocasa/collect_rollouts.py --policy gem4 --gem4-adapter libero --model <release> \
      --gem4-scene-orientation $orientation --cohort robocasa-1.0.1-selected-diagnostic-10x1.json \
      --sim-endpoints <urls> --store runs/libero-$orientation
done
python scripts/robocasa/report_evaluation.py --cohort robocasa-1.0.1-selected-diagnostic-10x1.json \
    --run robocasa-row=runs/robocasa-row --run libero-mirror=runs/libero-mirror \
    --run libero-none=runs/libero-none --run libero-raw=runs/libero-raw --out report/
```

### LIBERO cohorts

The LIBERO-90 mixture's held-out cohort, `libero-90-ood-flow-9x5.json`, covers nine reserved tasks, including every
task in `KITCHEN_SCENE6` and `LIVING_ROOM_SCENE5`. It uses init states 0 through 4 for each task, the zero-noise
schedule with ten Euler steps and one executed action per decision. Freezing all 45 episodes with one worker and
with three workers produced byte-identical files (cohort digest `815835d1047b0948`).

`build_cohort.py --backend libero` freezes native LIBERO episodes against [halo-libero](libero-simulator.md) servers:
LIBERO's cameras and scene ids (`suite`, `task_id`, `init_state_id`), each suite's horizon, and the start digest
each init state reaches before its settle steps. A seed is an init state's index. `--flow-schedule`, `--flow-scale`
and `--flow-steps` freeze a flow policy's sampler in place of `--temperature`, so runs on different samplers are
different cohorts. A run's `--seed` fixes each decision's noise, so two policies run on one cohort under one seed are
compared on paired noise ([Decision draws](rollouts.md#decision-draws)). A flow schedule freezes an explicit
`--flow-steps` and `--executed-steps`, since no policy is loaded to give them, and `build_cohort.py` refuses one on
RoboCasa, where no flow policy acts. Three cohorts hold the episodes of lerobot's own evaluation of SmolVLA's release
and a grouped subset of them:

```bash
TASKS=pick_up_the_alphabet_soup_and_place_it_in_the_basket,...,pick_up_the_orange_juice_and_place_it_in_the_basket
LIBERO="--backend libero --scene-split libero_object --image-size 256 --executed-steps 1 --first-seed 0"
python scripts/robocasa/build_cohort.py --name libero-object-smolvla-ode-10x5 --tasks $TASKS --episodes-per-task 5 \
    --flow-schedule zero --flow-steps 10 $LIBERO --sim-endpoints <urls> --out libero-object-smolvla-ode-10x5.json
python scripts/robocasa/build_cohort.py --name libero-object-smolvla-sde-5x1 --tasks <tasks 0-4> --episodes-per-task 1 \
    --flow-schedule sqrt_tau --flow-scale 0.4 --flow-steps 10 $LIBERO --sim-endpoints <urls> \
    --out libero-object-smolvla-sde-5x1.json
```

`libero-object-smolvla-ode-5x1` holds the same five episodes under the `zero` schedule. Every frozen start digest of a
task and init state is the same in each cohort. SmolVLA's runs on them, beside lerobot's on the same episodes, are on
its page ([Closed loop on LIBERO-Object](smolvla.md#closed-loop-on-libero-object)).

A [GEM-4 LIBERO release](README.md#on-native-libero) decodes its mean chunk, so its cohorts freeze `--temperature 0`
and `--executed-steps 8`, the release's chunk. Frozen over the same tasks and init states, they pin the same starts as
SmolVLA's cohorts, and the same episodes run LIBERO-Object's release on its own suite and, as a transfer, on
LIBERO-Spatial:

```bash
SPATIAL_TASKS=pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate,...
python scripts/robocasa/build_cohort.py --name libero-spatial-gem4-mean-10x5 --backend libero \
    --scene-split libero_spatial --tasks $SPATIAL_TASKS --episodes-per-task 5 --first-seed 0 --image-size 256 \
    --executed-steps 8 --temperature 0 --sim-endpoints <urls> --out libero-spatial-gem4-mean-10x5.json
python scripts/robocasa/collect_rollouts.py --policy gem4 --model <libero-object release dir> \
    --cohort libero-spatial-gem4-mean-10x5.json --sim-endpoints <urls> --store <rollouts>
```

### Scoring a checkpoint on LIBERO

`examples/rl/libero/cohorts/` holds the two cohorts the SmolVLA and Ministral GRPO comparisons were scored on,
byte for byte: `libero-spatial-primary.json` and `libero-object-primary.json`, each suite's ten tasks at init states
0 and 1, 256-pixel frames, eight executed actions per decision and the `sqrt_tau` schedule at scale 0.4 with ten
steps. `libero-spatial-smoke.json` keeps the first Spatial episode alone, for checking the setup; its rate is not a
benchmark.

`evaluate_libero.py` scores a flow policy on them in one command. It builds the simulator environment under
`--sim-env` when its LIBERO config is missing: Python 3.11 from halo-libero's `uv.lock`, LIBERO at its pinned commit
and the robosuite logging change of [Install](libero-simulator.md#install), whose files the cohorts' simulator identity
hashes. It then runs `collect_rollouts.py` on each cohort at `--seed` with group size 1 and no feedback, on one fresh
server per episode (`MUJOCO_GL=egl`) that it stops when the cohort is done, scores each store with
`report_evaluation.py`, and prints one line `{"event": "score", "successes", "attempts", "success_rate", "cohorts"}`,
also written to `<out>/score.json`. A Hub `--model` is downloaded at `--revision`, which it requires.

```bash
# The pretrained SmolVLA, its action expert in fp32 as the GRPO rounds start from it
python scripts/robocasa/prepare_flow_rl.py --policy smolvla --model HuggingFaceVLA/smolvla_libero --out /data/smolvla-start
python scripts/robocasa/evaluate_libero.py --policy smolvla --model /data/smolvla-start --seed 11 \
    --sim-env /data/libero-sim --out /data/scores/smolvla-start-11
# A final checkpoint
python scripts/robocasa/evaluate_libero.py --policy smolvla --model rl/smolvla/round-3/policy/checkpoint-<n> \
    --seed 11 --sim-env /data/libero-sim --out /data/scores/smolvla-grpo-11
# Smoke: one task at one init state
python scripts/robocasa/evaluate_libero.py --policy smolvla --model /data/smolvla-start --seed 11 \
    --cohort examples/rl/libero/cohorts/libero-spatial-smoke.json --sim-env /data/libero-sim --out /data/scores/smoke
```

The servers render through EGL, which the Halo image does not ship: a server there exits at import. They need the
host's NVIDIA EGL (Apptainer's `--nv` with the host's `egl_vendor.d`) or, on a host without a GPU, Mesa's llvmpipe.

## Command following

`halo/robotics/evaluation/command_following.py` measures, offline, how a command flow expert writes and follows
commands on labeled LIBERO demonstration windows, the rows a command family's `window_rows` builds
([VLM conditioning → Training](vlm-conditioning.md#training)).

`command_alignment_metrics` reports, over the windows that sample their command:

- `command_ce`, the label span's mean negative log-likelihood per token, teacher-forced;
- `span_exact_match` and `span_parse_rate`, over all of them and per phase (`span_exact_match_reach`, ...): the shares
  whose greedy span is the label, and whose greedy span reads back as a LIBERO tool command;
- how the greedy commands' arguments miss the labels': over the `move_by` labels answered by a `move_by`, the mean
  position-delta error in metres (`move_by_delta_error_m`), the mean cosine of the two deltas
  (`move_by_delta_cosine`) and the mean angle between the two turns (`move_by_turn_error_deg`); over the
  `set_gripper` labels, the shares answered by `set_gripper` (`set_gripper_tool_match`) and by the same call
  (`set_gripper_argument_match`);
- `flow_matching`, the flow-matching loss over every window at noise and times drawn from one seed.

At one batch shape, a greedy span is its label exactly when each slot's teacher-forced likeliest token is the label's,
so only the other windows decode, through `sample_span(greedy=True)`. `libero_flow_sft.py` logs the metrics of its
validation windows as `eval_<name>` after each evaluation and at its last step.

`check_command_following.py` swaps each window's command for another and denoises the chunk under both, from one noise
draw per window, under the `zero` schedule. Each swap flips what the window's demonstration does:

| Swap | Windows | Swapped command | The chunk follows it when |
|---|---|---|---|
| `close_on_reach` | reach | `set_gripper` close | its first action closes the gripper |
| `open_on_grasp` | grasp | `set_gripper` open | its first action opens the gripper |
| `open_on_carry` | carry | `set_gripper` open | its first action opens the gripper |
| `close_on_place` | place | `set_gripper` close | its first action closes the gripper |
| `reverse_move_by` | reach, carry | the `move_by` with its position delta negated | its summed position deltas point against the true delta |

Each swap reports its `response`, the share of chunks that follow the swapped command, beside its `true_rate`, the
share the true command already gives, its false-trigger rate. The bars, a `min_response` and a `max_true_rate` per
swap, are fixed in a file before the run; `examples/sft/libero/ministral3-3b-command-flow.bars.json` holds the
recipe's, and `--expect-bars-sha256` refuses a file that hashes otherwise:

```bash
python scripts/robocasa/check_command_following.py --model <command expert> --store <store> \
    --manifest <libero_object validation.json> --manifest <libero_spatial validation.json> \
    --subgoal-report <report.json> --bars <bars.json> --expect-bars-sha256 <sha256> --decision-stride 8 --out <dir>
```

The script labels the windows as the SFT does at `--decision-stride`, drops the demonstrations the report flags unless
`--no-exclude-flagged`, and writes `report.json` with the expert's fingerprints, the alignment metrics and each swap's
result against its bars. A swap with no window is left out of the verdict; the script exits 1 when a swap misses its
bars or none has a window. `tests/cpu/robotics/test_libero_command_flow_sft.py` trains a tiny expert whose gripper only
the command tells: each gripper swap is followed at 1.0 against a true rate of 0.0, and with the span positions out of
the expert's features every swap's response equals its true rate.

### Paired command sensitivity

A swap asks whether a chunk follows a command; the paired sensitivity asks where in the policy two commands on one
observation part. `halo/robotics/evaluation/command_sensitivity.py` measures it on held-out
[primitive](demonstrations.md#primitive-commands) states, where one observation appears under several commands, and
`check_command_following.py --primitive-store <store> --primitive-manifest <validation.json>` adds it to `report.json`
as `sensitivity`. Every key the report held before stays as it was, and the sensitivity is reported, not held to a bar.
Both the offline and physical reports count states with fewer than two commands in `unpaired_states` and exclude
them from every mean. A manifest without a command pair raises.

| Level | Per pair of commands on one state | Zero when the expert ignores the command |
|---|---|---|
| feature | distance between the features the expert attends to, averaged over its attended positions | the attended positions hold the prompt alone |
| velocity | distance between the expert's velocities at one noise per state and time 1, where every denoising chain starts | the expert's inputs are equal |
| action | distance between the chunks the `zero` schedule denoises from one noise per state | likewise |
| physical | distance between the end effector's displacements (metres) and turns (degrees) after each command runs closed loop | the simulator receives the same actions |

Each distance is relative to the pair's mean norm, but the physical ones. The action and physical levels also report,
by command kind, how each command's own chunk and run follow it (`own`) beside how the other commands' at its state
follow it on average (`paired`), each command weighed once. A move or a turn is followed by the cosine of the summed
position or rotation deltas, or of the displacement or turn, with its own; the gripper by the share of gripper
actions, or whether the finger gap moved, the command's way.

For an expert with numeric command features, `feature.command_projection_distance` measures the distance between the
learned embeddings it adds to the denoising time. The attended-backbone distance can be zero while this projection
still changes the velocity.

The physical level needs halo-libero servers (`--sim-python` with `--sim-workers`, or `--sim-endpoints`). It starts each
state from its snapshot and runs every command for as many chunks as the state's longest primitive took, each decision
the `zero` schedule's chunk on the current observation under the command's carried span, its rows built by the family's
observation builder, every action executed and clipped to LIBERO's bounds. Numeric command features use the restored
pose as the issuing pose and count executed steps from the restore. All commands at a state denoise from the
same noise draws. `tests/cpu/robotics/test_command_sensitivity.py` shows every level above zero for a tiny expert that
reads both forms of the command. Masking the span and zeroing the numeric projection gives zero distance at every
level and makes `own` equal to `paired`.
