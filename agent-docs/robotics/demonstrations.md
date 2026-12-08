# Demonstrations

RoboCasa365's human demonstrations reach Halo in two steps, because each step needs a different environment. The
simulator environment exports each episode, since decoding the h264 videos and replaying the episode both need what
only it holds (ffmpeg and RoboCasa). The Halo image then checks each export and stores it as a `demonstration`
[episode record](README.md). LeRobot's LIBERO sets need no export: the Halo image reads them from the Hub cache
([LIBERO demonstrations](#libero-demonstrations)). Flow-matching SFT reads either as [action windows](#action-windows).

## Commands

In the simulator environment ([RoboCasa simulator server → Install](robocasa-simulator.md#install)):

```bash
uv run --frozen python -m robocasa.scripts.download_datasets --tasks CloseFridge --split target --source human
uv run --frozen halo-robocasa-export-demonstrations \
    <robocasa>/datasets/v1.0/target/atomic/CloseFridge/<date>/lerobot /path/to/exports/CloseFridge \
    --episodes 0-49 --replay
```

In the Halo image:

```bash
python scripts/before_training/ingest_robocasa_demonstrations.py /path/to/exports/CloseFridge \
    --store /path/to/store --manifest-dir /path/to/manifests --scene-split target \
    --splits train=0.9,validation=0.1 --seed 0
```

## What the export holds

`episode_<index>/episode.json` holds the dataset facts (LeRobot `info.json`, `modality.json`, tasks and RoboCasa's
`env_args`), the parquet columns, the actions in LeRobot and in env order, the 16-D state split into robosuite's
observation names, the recorded scene (`ep_meta`), the initial `[time, qpos, qvel]` state, and the replay report.
`frames/<camera>.npy` holds every decoded frame as uint8 THWC. The dataset path is resolved where the export runs,
and a trajectory id hashes it as written, so ingesting the same export from any directory gives the same ids; an
export that records a relative path is refused. The id also hashes the cameras kept, in order, so ingesting with
another `--cameras` adds trajectories beside the first ones.

The exporter owns the two RoboCasa layouts Halo needs. Actions go from LeRobot order (`base_motion`, `control_mode`,
`end_effector_position`, `end_effector_rotation`, `gripper_close`) to the env order the simulator executes, using
the dataset's own `modality.json`; a dataset that names other components raises. State goes from
`observation.state` to `robot0_base_pos`, `robot0_base_quat`, `robot0_base_to_eef_pos`, `robot0_base_to_eef_quat`
and `robot0_gripper_qpos`.

## Checks on ingestion

`halo/robotics/datasets/robocasa_demonstrations.py` refuses an export, naming the episode, when any of these fail:

- every camera has one frame per action, and the cameras agree on frame size;
- `frame_index` runs 0 to n-1, timestamps sit on the dataset's fps grid, and all rows come from one episode and
  one task;
- `next.done` is set on the last row only, the last reward is positive, and the episode fits the task horizon;
- the export's env action layout matches `PANDA_OMRON_ACTION_SPEC` (`halo/robotics/robocasa.py`), and every
  action lies inside its bounds;
- the replay report exists and RoboCasa's success check passes on the last recorded state. Without `--replay` at
  export time, `--allow-unreplayed` skips this check;
- the recorded scene names its `lang`. That is the instruction the simulator shows, so every observation carries
  it rather than the dataset's `tasks.jsonl` text, which can word the task differently.

A record that fails its own construction check, such as a non-finite state, is refused the same way, and so is an
episode whose trajectory id already holds other content in the store. The ingestion script prints each refusal
and goes on to the next episode.

Open-loop replay drift is recorded in the trajectory's provenance and does not fail ingestion. RoboCasa's own playback
drifts the same way ([Reproducibility](robocasa-simulator.md#reproducibility)). A demonstration has no seed: its
`EpisodeSpec` carries the recorded scene, and its provenance carries the initial state that starts it exactly.

## Splits

`halo/robotics/datasets/splits.py` assigns each trajectory to a split by `sha256(seed:trajectory_id)` against the
cumulative fractions. An id's split depends only on the id, the seed and the fractions, so adding episodes never
moves an existing one. Before it writes a manifest, `verify_split_isolation` raises on a trajectory in two splits.
With `--isolate-scenes heldout`, the ingestion script hashes each trajectory's (task, layout, style) scene instead
of its id, so a scene's episodes land in one split, and the check also raises on a scene that `heldout` shares with
any other split. `assign_stratified_splits` orders each task's episodes by the same hash and gives every split its
share of the task, rounded by largest remainder, so a task of 45 episodes puts 4 or 5 in a 10% validation split.
Adding an episode can move another of its task. Each manifest pins its trajectory files by sha256, and each
trajectory pins its frames by pixel digest.
`read_split` verifies the manifest before it yields anything, so a changed file raises instead of training.

## LIBERO demonstrations

```bash
python scripts/before_training/ingest_libero_demonstrations.py libero_object \
    --store /path/to/store --manifest-dir /path/to/manifests/libero_object \
    --splits train=0.9,validation=0.1 --seed 0 --workers 4 --release-meta <GEM-4 release>/meta.json
```

`halo/robotics/datasets/libero_demonstrations.py` pins one LeRobot v3.0 image set per suite and reads it with
pyarrow and PIL. Every LeRobot LIBERO set is OpenVLA's regeneration of the original HDF5 demonstrations: each demo
replayed from its own first state, no-op actions dropped, and only successful replays kept.

| Suite | Dataset | Episodes | Rows | Per task |
|---|---|---|---|---|
| `libero_object` | `lerobot/libero_object_image@e1e080d7` | 454 | 66,984 | 42 to 50 |
| `libero_spatial` | `lerobot/libero_spatial_image@d86c0b94` | 432 | 52,970 | 35 to 47 |

What a record holds:

- Task: The set numbers its tasks in another order than LIBERO's benchmark (Object's dataset task 0 is
  benchmark task 9, orange juice). Ingestion maps each task by its instruction to the benchmark task whose name
  LIBERO's `grab_language_from_filename` turns into the same words. `EpisodeSpec.task` is that task's name and
  `scene` holds the suite, the benchmark `task_id` and `init_state_id: null`. No row records the initial state an
  episode started from, so a demonstration cannot be restarted in the simulator.
- Frames: The set's frames are MuJoCo's bottom-up render turned 180 degrees, as OpenVLA, openpi, lerobot and
  GEM-4 turn a live render. Halo stores top-down rows of the render, as the LIBERO server does, so ingestion turns
  each frame by GEM-4's `LIBERO_FRAME_ORIENTATION` (`mirror`, left to right), and the same turn restores the set's
  pixels exactly. Against raw
  renders of task 0, the 180-degree turn is the closest of the four flips: mean absolute difference 9.4 against
  40.9 for a vertical flip alone on Spatial, 41.3 against 45.7 on Object, whose object placements differ more.
- State: `robot0_eef_pos` (world frame), `robot0_eef_axis_angle` (robosuite's `quat2axisangle` of the eef
  quaternion) and `robot0_gripper_qpos`. The set's info.json names them x, y, z, rx, ry, rz, rw, gripper, which is
  wrong: the fourth value averages 3.11 on Object, an axis-angle near pi. The LIBERO server's live state carries
  the eef quaternion instead ([LIBERO simulator](libero-simulator.md#action-and-observation-layout)), so a policy
  that reads both converts it with the sign `libero_proprio` fixes ([LIBERO adapter](README.md#libero-adapter)).
- Actions: As recorded, under the server's `LIBERO_ACTION_SPEC`
  ([LIBERO simulator](libero-simulator.md#action-and-observation-layout)), the gripper -1 open and +1 closed.
  GEM-4's 1-open, 0-closed gripper is a conversion on the policy's side.
- Time: The sets label 10 fps, but each row is one 20 Hz control step, with no-op steps removed, so an
  observation carries no `sim_time`. The last step is the success.

No two episodes of either set share a first state or a first frame, so each episode is its own split unit, and the
script stratifies by task.

### Checks

The script refuses a dataset unless:

- its codebase is v3.0, and `observation.state` and `action` are float32 of 8 and 7 values;
- its two image columns share one shape;
- its episode metadata adds up to info.json's totals;
- each of its tasks names one benchmark task of the suite.

It stops when an episode of the metadata has no rows or has rows in several data files. It refuses an episode,
naming it, and goes on unless:

- its rows match its metadata length, and `frame_index` runs 0 to n-1;
- its timestamps sit on the fps grid;
- its rows name one task, the one its metadata names;
- every frame decodes to the declared shape;
- its actions lie within bounds and its states are finite.

### Manifests and statistics

Every split manifest records:

- the dataset repo, revision and suite;
- each benchmark task's name, dataset index, instruction and episodes per split;
- the frame columns, shape and orientation, the state layout and the action spec;
- the split's seed and fractions;
- the train split's mean, std, min, max, q01 and q99 of state and action, with their row count.

The statistics come from the train split alone and cover every dimension, the gripper as recorded (-1 open, +1
closed) and unmasked. GEM-4's release keeps 1 open and 0 closed and leaves its gripper unnormalized. Mean and std
accumulate in float32 in row order, and the percentiles interpolate in float64 (`normalization_statistics`).
Running the script twice writes the same bytes, whatever `--workers`.

`--release-meta` compares the whole suite's statistics with a release's `norm_stats`, the gripper converted as
OpenVLA converts it (`1 - clip(g, 0, 1)`), and raises on another row or trajectory count. The summary line reports
the largest difference per statistic. Over LIBERO-Object's rows in episode order, all twelve agree exactly with
GEM-4's `meta.json`, which covers all 454 trajectories. The release was therefore fine-tuned on every validation
episode, and a run initialized from it reports validation loss on data it trained on.

At `--seed 0` and 0.9/0.1, Object splits into 411 train and 43 validation episodes, Spatial into 390 and 42, with
3 to 5 validation episodes per task. The store of both suites takes 16 GB.

## Action windows

`build_action_windows` (`halo/robotics/policies/demonstrated_decisions.py`) turns a demonstration's decision
points into windows: the context a policy sees before step t and the actions t to t+H-1. GEM-4's SFT rows are built
from it. `halo/robotics/datasets/action_windows.py` cuts each split into windows after the split:

```python
windows = build_split_windows(
    store, {"train": train_json, "validation": validation_json}, policy_class=MyPolicy, chunk_len=50
)
```

- A window that runs past its episode's end keeps zeros in the missing rows and `False` in `target_mask`. The mask
  marks supervised targets only; which actions run, which denoising transitions or latent coordinates a likelihood
  counts, and batch padding are separate masks.
- `build_split_windows` verifies each manifest before it reads a trajectory, then `verify_window_isolation` raises
  when a trajectory is in two splits, a window reads a trajectory outside its split, or a window's observations or
  targets differ from its own trajectory's recorded steps. A window cut from a flat frame index across an
  episode boundary fails the last check.
- Windows are a function of the manifest digests and the arguments; a run records those to rebuild them.
