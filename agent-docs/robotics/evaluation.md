# RoboCasa evaluation

An evaluation runs one frozen cohort of episodes through the [rollout loop](rollouts.md) for each policy and
feedback setting, then scores the stored rollouts. Native task success, the simulator's own check, is the primary
signal. RoboCasa's benchmark scripts run 50 episodes per task from seed 7.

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
- the settings every run decides with: executed steps per decision and the sampling settings. The scene split,
  cameras and frame size are part of each episode spec.

The file holds the cohort as a versioned record beside the sha256 of all of it. `read_cohort` raises when the
frozen facts hash to another digest, or when the file holds no frozen cohort. A cohort frozen under schema 1.2 pins no
start digest and still reads with its digest unchanged.

`collect_rollouts.py --cohort` runs the cohort on its own terms, and raises otherwise:

- Every server of the worker pool, a restarted worker included, must report the cohort's identity.
- Every start must resolve the layout and style its seed resolved to, and one that resolves others is closed
  before the raise.
- A rollout must start from the state its episode pins, or its trajectory refuses to be recorded. Under a cohort
  frozen under schema 1.2, object placement within the kitchen is not pinned.
- The run takes the cohort's executed steps and sampling settings, and an `--executed-steps` or `--temperature`
  that differs stops it. A chat policy adds its `--max-new-tokens` to the sampling settings.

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
horizons above the table of runs side by side, whose first row is each run's embodiment adapter. `report.json` holds
the same cohort facts, each run's policies, settings and embodiment adapter, and its metrics. Rollout videos come from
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
    --sim-python <halo-robocasa env>/bin/python --sim-workers 5 --egl-devices 0 \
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
