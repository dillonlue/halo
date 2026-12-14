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
  each frame by `LIBERO_FRAME_ORIENTATION` (`mirror`, left to right), and the same turn restores the set's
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

## Subgoal labels

`halo/robotics/datasets/libero_subgoals.py` labels every step of a LIBERO-Object or LIBERO-Spatial demonstration
with a phase and gives each phase segment one [robot tool command](vlm-conditioning.md#commands). The labels read
future gripper events; a window's input stays its own step's payload.

A gripper event is a switch of the recorded gripper command: a close to +1 or an open to -1. A segment ends where the
[LIBERO executor](vlm-conditioning.md#executing-commands) would complete its command, so the next command is planned
there:

- reach runs up to a close, and carry from the settled grasp up to an open; before the first event a step is reach
  while open and carry while closed;
- grasp runs from a close until the finger gap (`robot0_gripper_qpos[0] - [1]`) settles over a chunk of the expert's
  `chunk_size` steps, as `is_gripper_settled` reads it, or up to the next event;
- place runs from the final release (the last open, when no close follows it) to the end, the retreat included. Any
  other open places until the gap settles open, then a re-grasp reaches again.

A segment is a maximal run of one phase. Its command holds for every window inside it, and `window_commands` marks
each segment's first decision, the one that samples the command:

- grasp: `set_gripper` close; place: `set_gripper` open;
- reach and carry: `move_by` with the segment's world-frame displacement of `robot0_eef_pos` to the next segment's
  first step, so a reach ends where the demonstrator closed (the last segment runs to the last recorded step). When
  the segment's turn exceeds 5 degrees, `eef_rotation_delta_deg` adds it as fixed-axis XYZ Euler degrees, the form
  Neso's tools read.

A delta needs no origin. Neither the demonstrations nor the LIBERO server record the robot base, but the base is a
fixed, unrotated body, so world axes are base axes. Built environments place it at (-0.6, 0, 0) in every LIBERO-Object
task (floor arena) and at (-0.66, 0, 0.912) in every LIBERO-Spatial task (table arena). Each
command's reasoning is its phase's `SUBGOAL_REASONING` sentence, filled from the instruction: "The black bowl between
the plate and the ramekin is the target; reaching it first."

### Checking the labels

```bash
python scripts/before_training/check_libero_subgoals.py \
    /path/to/manifests/libero_object/train.json /path/to/manifests/libero_spatial/train.json \
    --store /path/to/store --out /path/to/checker \
    --processor mistralai/Ministral-3-3B-Instruct-2512-BF16@ef287ce8b4b5f858eaf679e9d6402265beb8624f \
    --processor molinx-ai/Neso-4B@76f75446e79cadde4990f2fce670cb3d394f69b4
```

The script flags a demonstration when any of these fail:

- the gripper pattern (the first command, then each switch's) is one grasp, `-1 +1 -1`;
- 15 steps after each close the finger gap (`robot0_gripper_qpos[0] - [1]`) exceeds 0.003 m. Fingers closed on
  nothing settle 0.0021 to 0.0026 m apart, and a bowl's rim keeps them 0.003 m apart or more;
- the end effector rises at least 0.02 m from each close to its highest point before the release;
- every grasp's fingers settle before the open (or the recording's end);
- no segment but the final place is shorter than one chunk. A recording stops at native success, often a few steps
  after the final release.

Every command must render through each `--processor` and read back unchanged, or the script stops, and it exits 1
when a span passes `LIBERO_TOOL_COMMAND_MAX_TOKENS`. A command family's SFT leaves out the demonstrations the report
flags, read back by `read_flagged_demonstrations` ([VLM conditioning → Training](vlm-conditioning.md#training)). `report.json` holds the counts, each demonstration's segments,
commands and problems, and the span lengths per processor. `contact_sheets/<suite>/<split>/` holds the scene and
wrist frames at each segment's first step for `--sample` random demonstrations and every flagged one, for a person to
confirm that grasps start at the object and places over the target.

With `train_grasp_recoveries`, the training script checks flagged training demonstrations for one successful retry.
The fingers must meet the [empty-grasp rule](feedback.md) at the first reopening. The second grasp must settle,
hold and lift, with full segments through the carry and a final release. The training rows start at the reopening,
whose command explains the retry. They keep the rule's correction in the prompt through placement. The failed
attempt contributes no targets and the validation filter stays unchanged.

On the seed-0 train splits, a flagged demonstration has another pattern, or one grasp whose fingers never settle before
the open:

| Suite | Demonstrations | One grasp | Flagged | Reach and carry segments turning past 5 degrees |
|---|---|---|---|---|
| LIBERO-Object | 411 | 371 | 42 (36 with two grasps, 3 with three, 1 ending closed, 2 unsettled) | 697 of 834 |
| LIBERO-Spatial | 390 | 359 | 34 (22 with two grasps, 2 with three, 7 ending closed, 3 unsettled) | 702 of 791 |

A reach runs a median of 50 steps on LIBERO-Object (p90 58, longest 81) and 45 on LIBERO-Spatial (p90 54, longest
72). A carry runs 62 (p90 74, longest 104) and 41 (p90 62, longest 106), and a grasp a median of 15 and 21 steps, as
the fingers settle. Reach holds 35% to 36% of the steps, carry 41% and 34%, grasp 12% and 20%, place 12% and 10%.

### Auditing the labels

`halo/robotics/datasets/libero_command_audit.py` holds the labels to what they make the arm do, and
`audit_libero_command_labels.py` runs it on [halo-libero](libero-simulator.md) servers:

```bash
python scripts/before_training/audit_libero_command_labels.py --store /path/to/store \
    --manifest /path/to/manifests/libero_object/train.json --manifest /path/to/manifests/libero_spatial/train.json \
    --sim-python <halo-libero env>/bin/python --sim-workers 12 --out /path/to/audit
```

- Gripper labels (`audit_gripper_labels`), every demonstration: the label's sign, the gripper command recorded at the
  segment's start, the command the executor sends for the label and the finger gap's change over the next 12 steps.
  They agree when all four close (+1, LIBERO's close, and a shrinking gap) or all four open.
- Move labels (`audit_move_label`), `--demonstrations-per-task` clean demonstrations per task (5): a demonstration has
  no simulator state, so the script replays its recorded actions open loop from the init state whose settled scene
  frame differs least from its first (`match_init_states`, over `--init-states`). At each segment's start it
  snapshots the state, runs the label through the [executor](vlm-conditioning.md#executing-commands) from it, restores
  it and replays on. A label agrees when the executed displacement's cosine with the demonstrator's reaches 0.95, its
  length lies within 0.8 to 1.25 of it, and the executed world-frame turn lies within 7.5 degrees of the recorded one.
  Each row also gives where the label's turn lands from the recorded start under Neso's fixed-axis XYZ reading, a
  body-frame composition and intrinsic XYZ Euler angles. Each gripper label also runs from its start, and reports the
  gap's change.

`report.json` gives each check's 5th, 50th and 95th percentiles per suite and phase, the replay's drift from the
recorded start and how the replay itself moved, and every disagreement with its demonstration id.
`tests/cpu/robotics/test_libero_command_audit.py` shows that a flipped gripper channel and an executor composing the
turn in the body frame are both caught.

On the seed-0 train splits (CPU job 19370501, 801 demonstrations, 100 of them replayed from init states whose scene
frames differ from theirs by a median of 4.9 to 5.5 grey levels):

- Every one of the 1,738 grasp and place labels has the sign of the recorded command and of the executor's. The fingers
  move the label's way in all but 18: 17 lie in demonstrations the label checker flags, and the 18th, a LIBERO-Spatial
  final release, opens them less than 0.1 mm in 12 steps. Run from their segment's start, all 156 replayed gripper
  labels move the fingers their way.
- The replay starts a segment a median of 1 cm from the recorded pose (p95 2 to 5 cm) and repeats the recorded
  displacement (cosine 0.987 or more at p5).
- 194 of 200 move labels agree: cosine 0.991 or more at p5, length ratio 0.87 to 1.10 from p5 to p95. Four reaches of
  LIBERO-Spatial's top-drawer bowl hit the 88-step cap with 9 to 16 degrees of turn error. The recorded-frame
  targets for all four are within 0.007 degrees of the demonstration. Two carries end with the episode after moving
  76% and 79% of the demonstrated distance, both with direction cosine above 0.999.
- Over the 173 labels that turn, the executed turn lands a median of 0.25 to 0.62 degrees from the demonstrator's. Read
  as Neso's fixed-axis XYZ the label lands 0.005 degrees from the recorded end at the median (0.007 at p95), its
  rounding; composed in the body frame it would miss by a median of 16 to 27 degrees, and read as intrinsic angles by
  0.5 to 1.3.

## Primitive commands

In a demonstration the frames and the instruction already predict the action, so flow matching can learn to ignore
the command. `halo/robotics/datasets/libero_primitives.py` builds a dataset in which one observation appears under
several commands and their actions, and `build_libero_primitives.py` runs it on halo-libero servers:

```bash
python scripts/before_training/build_libero_primitives.py --store /path/to/store \
    --manifest /path/to/manifests/libero_object/train.json --manifest /path/to/manifests/libero_spatial/train.json \
    --sim-python <halo-libero env>/bin/python --sim-workers 12 --out /path/to/primitives
```

- States: per task, `--starts-per-task` seeded starts (3), and states a clean demonstration's recorded actions reach in
  the middle of its reach (`--reach-states-per-task`, 3) or its carry (`--carry-states-per-task`, 6), replayed as the
  audit replays them. Init states come from `--init-states`, 10 to 49 by default, so none is an evaluation cohort's.
- Commands (`build_primitive_commands`): a `move_by` each way along each world axis, the sizes 2, 4, 6 and 8 cm cycled
  over the states so each falls equally on every axis; a yaw turn each way of 10 or 20 degrees; and the one gripper
  switch that changes the gripper in force. Each reasons as the label of the phase it acts in: a move reaches while
  the gripper is open and carries while it is closed. The phase reads the gripper command, not the fingers, so a
  carry state whose grasp missed still reasons that the object is held, and a close away from the object that the
  gripper is at it.
- Runs: each command runs from the restored state through the executor, capped at `--max-command-steps` (48).
  `resolve_infeasibility` drops a run that did not complete, that left the suite's demonstrated end-effector box (the
  train manifest's lowest and highest `robot0_eef_pos`, so below it is into the table or floor), or that brought a
  joint within 0.1 rad of the Panda's range, the observable stand-in for reach and self-collision.
- The feasible pool keeps opposite moves and turns together at each state. For the class-balanced subset,
  `select_training_primitives` shuffles states within each gripper direction using the build seed. One open state and
  one close state contribute both switches, a translation in both directions at one state and a turn in both directions
  at the other. The translation cycles through x, y and z, with the two states alternating roles when feasible.
  Selection stops when the next translation axis and turn cannot be paired. Each selected state has three commands.
- Records: a `primitive` trajectory ([Episode records](README.md#episode-records)) holds the executor's steps, the
  observation after the last, and in its provenance the kind, command, phase, outcome, executor rule and start: its
  key, how it was reached and its snapshot, a float64 tensor in the store. Every primitive of a state starts from the
  same observation, bit for bit.
- Output: the store under `--out/store`, the feasible paired pool under `--out/manifests/<suite>/`, and its subsets
  with equal counts of translations, turns and gripper switches under `--out/balanced-manifests/<suite>/`. Use the
  latter's `train.json` for SFT. Counts are by primitive, so longer commands can supply more training windows. Each
  state belongs to one split. `report.json` gives counts by suite, start, kind and infeasibility reason.

A server ends a session at task success, so a run that completes the task first, such as an open over the target, is
dropped as `episode_ended`. On the seed-0 train splits (CPU job 19366151, 39 minutes on 12 servers):

- 240 states, 120 per suite (30 starts, 30 reach and 60 carry states), the replays from init states whose scene frames
  differ from the demonstrations' first by a median of 5.2 grey levels; 2,160 runs.
- 112 runs dropped: 39 left the workspace, 27 hit the cap, 27 ended the episode and 19 came near a joint limit. Balance
  dropped 61 more.
- 1,987 kept, 34,885 steps and 5.7 GB with the snapshots: 200 to 233 of each move and turn direction, 120 closes and
  97 opens. 858 of the 955 primitives from carry states start with the object held, the fingers more than 3 mm
  apart. The held-out split holds 22 states (13 on LIBERO-Object, 9 on LIBERO-Spatial) and 192 primitives.
- The balanced train manifests select 492 of these primitives over 164 states, with 164 translations, 164 turns and
  164 gripper switches (82 opens and 82 closes). The balanced validation manifests select 48 primitives over 16 states,
  with 16 of each kind.

A command family trains on them beside the demonstrations ([VLM conditioning → Training](vlm-conditioning.md#training)),
and the command check reports its [paired sensitivity](evaluation.md#paired-command-sensitivity) on the held-out ones.
`tests/cpu/robotics/test_libero_primitives.py` builds them on the fake server.

## Command-teacher episodes

Set `teacher_store` to the LIBERO command teacher's output store and `teacher_manifest` to its
`manifests/train.json` in a [command-flow SFT recipe](vlm-conditioning.md#training). Each training row carries the
span the teacher sampled, its issuing pose and the number of actions executed since then. The training processor
must decode the span to the text the teacher recorded. These rows train the flow expert on executed actions through
the command's last step. The target mask excludes padding and the next command's actions.

The manifest must contain successful tool-executor rollouts with one [recorded outcome](rollouts.md#step-controllers)
per decision. A command that reached its step cap contributes no rows. A command cut short by task success contributes
its observed actions if it ended before the cap. Each eligible decision contributes a row at its first observation
and every `decision_stride` steps thereafter.
