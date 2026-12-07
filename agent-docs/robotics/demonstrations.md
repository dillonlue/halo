# RoboCasa demonstrations

RoboCasa365's human demonstrations reach Halo in two steps, because each step needs a different environment. The
simulator environment exports each episode, since decoding the h264 videos and replaying the episode both need what
only it holds (ffmpeg and RoboCasa). The Halo image then checks each export and stores it as a `demonstration`
[episode record](README.md).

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
any other split. Each manifest pins its trajectory files by sha256, and each trajectory pins its frames by pixel digest.
`read_split` verifies the manifest before it yields anything, so a changed file raises instead of training.
