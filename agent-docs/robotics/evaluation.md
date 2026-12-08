# RoboCasa evaluation

An evaluation runs one fixed cohort of episodes through the [rollout loop](rollouts.md) for each policy and
feedback setting, then scores the stored rollouts. Native task success, the simulator's own check, is the primary
signal. RoboCasa's benchmark scripts run 50 episodes per task from seed 7.

## Cohorts

`halo/robotics/evaluation/cohorts.py` builds a cohort as a list of `EpisodeSpec`s, `episodes_per_task` seeded
episodes of each task at the horizon given for it. The cohort file records the sha256 of its episodes, and
`read_cohort` raises when the episodes no longer hash to it. Every compared run takes the same file, so the
policies start from the same scenes and initial states.

## Metrics

`cohort_metrics` (`metrics.py`) refuses a run that does not hold exactly one rollout per cohort episode, or that
ran any episode under another spec than the cohort's. It reports:

- task success rate, and the success rate split by whether the episode received a correction (recovery after
  feedback, and manipulation without it);
- subtask completion, for tasks whose rollouts record `subtasks_completed` in their provenance;
- the share of policy outputs that decoded into actions, and the mean steps to success;
- feedback events per episode, and how many were privileged;
- terminations by reason, environment steps and decisions.

Throughput comes from the collection script's summary line (environment steps and decisions per second).

## Commands

```bash
python scripts/robocasa/build_cohort.py --name target-closefridge --tasks CloseFridge \
    --horizons '{"CloseFridge": 900}' --scene-split target --episodes-per-task 50 --out cohort.json
python scripts/robocasa/collect_rollouts.py <policy flags> --cohort cohort.json --store runs/off --sim-endpoints <url>
python scripts/robocasa/collect_rollouts.py <policy flags> --cohort cohort.json --store runs/on --feedback rule ...
python scripts/robocasa/report_evaluation.py --cohort cohort.json --run feedback-off=runs/off \
    --run feedback-on=runs/on --out report/
```

`report.json` holds the cohort digest, each run's policies and settings, and its metrics. `report.md` tables the
runs side by side. Rollout videos come from the simulator server's `--video-dir`
([RoboCasa simulator server](robocasa-simulator.md#run)).
