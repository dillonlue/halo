# LIBERO simulator server

Native LIBERO runs as the `halo-libero` package in `packages/halo-libero/`, behind the same server, wire protocol,
client and worker pool as RoboCasa ([RoboCasa simulator server](robocasa-simulator.md) owns those). Its Panda
executes LIBERO's own 7-D actions in LIBERO's scenes. This is a separate backend from the GEM-4
[LIBERO adapter](README.md#libero-adapter), which turns a LIBERO policy's actions into PandaOmron's 12-D ones on
RoboCasa: `--gem4-adapter libero` keeps that meaning.

On Halo's side, `LIBERO_BACKEND` (`halo/robotics/libero.py`) names the server `halo-libero` and its serve module
`halo_libero.serve`, and holds the action spec, cameras, state keys, suites and scene ids below. SmolVLA and GEM-4's
LIBERO releases act on it through their bindings ([SmolVLA](smolvla.md#on-native-libero),
[GEM-4](README.md#on-native-libero)), and `build_cohort.py --backend libero` freezes its episodes
([Evaluation → LIBERO cohorts](evaluation.md#libero-cohorts)).

## Install

The package pins Python 3.11, robosuite 1.4.0 (LIBERO's pin), MuJoCo 3.3.1, numpy 1.26.4 and a CPU-only torch 2.5.1
in its own `uv.lock`. LIBERO's benchmark module imports torch to read its init-state files, which hold numpy 1.x
pickles. MuJoCo 3.4 and later settle libero_spatial task 5's bowl on the ramekin's rim, 37 mm off its center
against 15 mm on 3.3.1 (lerobot issue 4390), and RoboCasa runs 3.3.1 too.

LIBERO itself installs from a checkout at `8f1084e3132a39270c3a13ebe37270a43ece2a01`. Its wheel ships no assets, and
its top-level `libero/` has no `__init__.py`, so the install uses setuptools' compat editable mode. A later
`uv sync` removes it, so sync with `--inexact`.

```bash
cd packages/halo-libero
export UV_PROJECT_ENVIRONMENT=/path/on/a/large/disk/halo-libero
uv sync --frozen --inexact
uv pip install --python $UV_PROJECT_ENVIRONMENT/bin/python --no-deps -C editable_mode=compat -e /path/to/LIBERO
```

robosuite 1.4.0 opens `/tmp/robosuite.log` at import, and on a shared host the first user to create it makes every
other user's import fail. Set `FILE_LOGGING_LEVEL = None` in the environment's `robosuite/macros.py`, writing a new
file rather than editing the installed one, which uv hardlinks to its cache. `import libero.libero` asks on stdin
for its paths when `$LIBERO_CONFIG_PATH/config.yaml` (default `~/.libero`) is missing; write one whose
`bddl_files`, `init_states` and `assets` point into the checkout's `libero/libero/`.

The server's identity names, each by sha256:

- the LIBERO Python sources, since an editable checkout reports no commit;
- the BDDL files, init states and assets the config points at;
- robosuite's installed sources (which carry the logging change) beside its version, and MuJoCo's version;
- the `halo_libero` and `halo_simulator_server` sources.

Cohorts frozen against the four-suite `halo-libero` revision `eef8bfb3` can also run on the five-suite
revision `7c53e56a`. Halo checks both full source hashes and every other identity field. Every worker in a run
must report the same live revision. Each trajectory records that revision and each episode keeps its original start pin.

LIBERO's assets carry no per-asset license, so they stay in the checkout and are not redistributed.

## Run

```bash
MUJOCO_GL=egl LIBERO_CONFIG_PATH=/path/to/config uv run --frozen halo-libero-server --port 0 --max-sessions 1
```

The flags, ready line and shutdown are RoboCasa's ([Run](robocasa-simulator.md#run)). A host without a GPU renders
through Mesa's llvmpipe under `MUJOCO_GL=egl`. Cap its threads with `LP_NUM_THREADS=8`: with all 192 threads of a
Della login node a two-camera step takes 0.56 s, against 0.08 to 0.16 s with eight. On a GPU node the server
renders on the GPU CUDA shows it ([Render device](robocasa-simulator.md#render-device)). Building a task's
environment takes 1 to 5 s and a reset about 1 s.

Each simulator runs on a thread of its own. robosuite 1.4 binds the EGL context to the thread that built the
simulator and does not rebind it per render, so a frame rendered on any other thread, such as the next request's,
comes back wrong without an error. robosuite also frees a context by deleting GL objects in, and then releasing,
whatever context the freeing thread holds. A build can fail after making its context, since robosuite checks a
camera by rendering it, so a failed build is garbage-collected on its own thread before that thread ends: collected
on another simulator's thread, it would leave that simulator's frames wrong. A lock covers each environment build
and each seeded reset, since both draw from numpy's global generator.

`replay` plays a LIBERO demonstration back as the dataset script in LIBERO's checkout (create_dataset.py) does: it
loads the model file the demonstration was recorded in, with its asset paths moved to this environment's robosuite and
LIBERO assets (`localize_model_xml`), sets the first recorded state, steps the recorded actions and compares each
state reached with the next recorded one. The scene, when given, must name the simulator's suite and task. The
demonstrations LIBERO publishes (its `_demo.hdf5` files, CC BY 4.0) start five steps into each recording, which their
processing dropped.

## Episodes

| Spec field | LIBERO meaning |
|---|---|
| `scene_split` | the suite: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` or `libero_90` |
| `task` | the task's name in LIBERO's benchmark (its BDDL file's stem) |
| `seed` | the index of one of the task's 50 recorded init states, 0 to 49 |
| `scene` | null; a scene travels only beside the `initial_state` a snapshot captured, and must name the session's suite and task |

A seeded start seeds numpy's global generator with the seed, resets, sets the recorded init state, then runs ten
settle steps of `[0, 0, 0, 0, 0, 0, -1]` (arm still, gripper opening), as OpenVLA's, lerobot's and GEM-4's LIBERO
evaluations do. Step 0 follows them, and the horizon counts policy steps only. A reset draws every object and
fixture placement from the global generator. OpenVLA's and GEM-4's evaluations seed once per task, so a fixture's
placement there depends on how many episodes ran before it, while Halo's seed makes each episode's scene a function
of its name.
The init state then overwrites every object's pose, but no init state reaches the fixtures (cabinet, stove, wine
rack), which a reset writes into the model's body poses. A reset whose objects robosuite cannot place is retried, at
most ten times in a row, and any other error ends the start; LIBERO's own reset retries forever and swallows every
error.

On LIBERO-90, each hard reset rebuilds the BDDL property samplers from an empty list. Each fixture property then
draws once, so a microwave's placement at a given seed is the same on fresh and reused workers.

The start reports the scene `{suite, task_id, init_state_id, settle_steps, settled_state_digest}`, where `task_id` is
the task's index in LIBERO's benchmark order. `LIBERO_SCENE_IDS` names the first three; the trajectory's provenance
keeps the whole scene. The instruction is the
benchmark's language, built from the task's name, which LIBERO's policies are prompted with. The BDDL file's
`(:language ...)` words some tasks differently. Each task's native horizon is its suite's budget from OpenVLA's
`run_libero_eval.py` for spatial, object, goal and 10 (220, 280, 300 and 520 steps). LIBERO-90 takes LeRobot's
400-step budget. LIBERO records no horizon of its own.

## Action and observation layout

The action is LIBERO's robosuite 1.4 OSC_POSE vector, parts `("OSC_POSE", "PandaGripper")`, at 20 Hz with 25 MuJoCo
substeps per step. Positions 0 to 2 are a position delta and 3 to 5 an axis-angle rotation delta, in the world
frame of an unrotated base, where ±1 maps to ±0.05 m and ±0.5 rad. Position 6 is the gripper: -1 opens and +1
closes. Only its sign counts, ramped by 0.01 per substep. Every value lies in [-1, 1]. The server raises at a start
whose controller is not a delta OSC_POSE with that scaling.

The cameras are `agentview` and `robot0_eye_in_hand`. Frames are MuJoCo's bottom-up render flipped to top-down rows,
the convention RoboCasa's frames follow; a build refuses a robosuite whose `IMAGE_CONVENTION` macro is not `opengl`.
LIBERO's datasets and policies turn the raw render 180 degrees (`[::-1, ::-1]`), which is Halo's frame mirrored left
to right, so a policy trained on them mirrors both frames ([Policies on native LIBERO](#policies-on-native-libero)). The state keys are `robot0_eef_pos` (world frame),
`robot0_eef_quat` (xyzw), `robot0_gripper_qpos` and `robot0_joint_pos`. robosuite samples a step's observation 2 ms
before the step ends, as every LIBERO client sees it.

## Policies on native LIBERO

`halo/robotics/libero.py` holds the conversion every policy trained on LIBERO's datasets reads an observation
through, and each native binding builds on it:

- Cameras: two roles, `LIBERO_SCENE_CAMERA` (`agentview`) and `LIBERO_WRIST_CAMERA` (`robot0_eye_in_hand`), in that
  order as `LIBERO_CAMERAS`. A binding maps its model's camera slots onto the roles.
- Frames: `LIBERO_FRAME_ORIENTATION` (`mirror`), the 180-degree turn of the datasets' frames, applied by
  `read_stored_frame` and `orient_frame` (`halo/robotics/frames.py`), through which GEM-4's LIBERO adapter, the
  LIBERO demonstrations and every native binding read frames.
- State: `LEROBOT_LIBERO_STATE_LAYOUT`, the world-frame eef position, the eef's axis-angle and the two finger joints,
  8 values. `lerobot_libero_state` builds it from an observation's `robot0_eef_pos`, `robot0_eef_quat` and
  `robot0_gripper_qpos`, and names any of them the observation lacks. A LeRobot demonstration records
  `robot0_eef_axis_angle` in the quaternion's place, which it reads as recorded, so a training row and a rollout
  prepare their decisions alike. Its axis-angle, `lerobot_axis_angle`, follows
  lerobot's fp32 arithmetic: `w` clamped to [-1, 1] and an angle of `2·acos(w)`, so a negative `w` reads as an angle
  past π about the flipped axis. GEM-4's robosuite-style `quat_to_axis_angle` rounds differently.
- Pose and gap: `read_end_effector_pose` reads `robot0_eef_pos` and the xyzw `robot0_eef_quat` as an
  `EndEffectorPose`, and `read_gripper_gap` the finger joints' separation, `robot0_gripper_qpos[0] - [1]`.
- Gripper: LIBERO's command opens at -1 and closes at +1, and step 0 starts under -1, the server's settle command
  (`LIBERO_SETTLED_GRIPPER_COMMAND`). OpenVLA's datasets, and the statistics of releases trained on them, hold 1 open
  and 0 closed: `openvla_actions_from_libero` turns LIBERO's actions into that form, and `libero_gripper_command` (with
  `libero_actions_from_openvla` for a whole action) turns an output in it back into a command, opening above 0.5 as
  OpenVLA's and GEM-4's evaluations do.

`LiberoPolicyBase` (`halo/robotics/policies/libero_policy.py`) is the abstract base of a native binding. Its `prepare`
takes `build_libero_payload`: the current frame of each camera by file once the image store re-checks its digest, in
`LIBERO_CAMERAS` order, with the 8-D state and the instruction. It hashes the frames' digests, the state, the
instruction and the policy id into the decision's digest. `build_libero_window_rows` gives a demonstration window the
same payload plus its targets, and `libero_demonstration_bounds` the BOUNDS_Q99 of demonstrations' states and actions,
so a policy trains on what its rollouts prepare. `read_libero_frames` reads a camera's frames back from such payloads, turned.
`build_libero_embodiment` records the shared conversion and the model's camera pairs, in its order, as every
rollout's `embodiment_adapter`. A binding implements `interpret`, decoding its model's output into LIBERO's 7-D
actions: [SmolVLA](smolvla.md#on-native-libero), the [VLM flow experts](vlm-conditioning.md#native-libero),
[GEM-4's LIBERO releases](README.md#on-native-libero) and [tool-call policies](vlm-conditioning.md#executing-commands),
whose commands run closed loop. `LiberoFlowPolicyBase` implements it for a flow-matching binding: the chunk and the
denoising path a `FlowModelWorker` sampled, stored in the tensor store with the policy's fingerprints.

## State and reproducibility

A snapshot (`GET sessions/{id}/state`) is one float64 vector:

1. the suite's index in `LIBERO_SUITES` and the task's index in its suite;
2. a 52-bit digest of the observables' names and shapes;
3. MuJoCo's integration state: time, qpos, qvel, act, the solver's warm start, ctrl, applied forces, mocap and
   plugin state;
4. every body's model position and quaternion, the fixtures among them;
5. the gripper's command, which robosuite keeps outside MuJoCo;
6. the controller's goal orientation, which a step whose rotation delta is exactly zero keeps;
7. each observable's sampling phase (time since its last sample, whether it sampled this period, its delay), which
   decides the substep a step's observation shows;
8. each observable's value: the observation the last step returned, camera frames included.

A step's observation is sampled a substep before the step ends, so the end state alone does not give it back. A
restore refuses a vector that is not float64, one of another suite or task (tasks of one suite can share every body
and observable), and one whose observables differ from this session's (other cameras, another image size, other
objects). It then sets the rest, tells the controller to read the restored pose at the next step, runs LIBERO's goal
check and post-process (which draw a lit burner), and returns the snapshot's observation, the one its step returned.
A session started with the vector as its `initial_state` starts there, with that observation, and its
initial-state digest is the snapshot's; the scene sent beside it must name the same suite and task. Snapshots carry
frames as float64, since a snapshot is one float64 array on the wire, so they grow with the image size and the
cameras: about 4 MB of JSON at two 256-pixel cameras.

A seeded start reports two digests:

- `initial_state_digest`, the one a spec's `expected_initial_state_digest` pins and a group's members compare, is
  taken after the reset and the init state and before any physics runs: items 3 to 7 above, with the phase of every
  observable but the camera frames, then the seed, the settle steps and the settle action. It proves the same scene
  (fixtures included) and the same initial state, whatever cameras and image size the request asks for.
- `settled_state_digest`, in the scene, is a snapshot's digest at step 0, after the settle steps, frames included. The
  settle steps' physics can differ in its last bits between CPU types, and pixels between renderers, so it checks a
  run against itself on one node type only. Two starts of one task and init state on one host report the same settled
  digest, and each start names its host (`simulator_host`, [Client and worker
  pool](robocasa-simulator.md#client-and-worker-pool)).

Neither digest is compared with a tolerance. Start digests match between a login node (AMD EPYC 9654) and an H200
node under one identity, and settled digests differ between them. A seeded start gives the same digest and pixels in
a reused simulator and in a fresh one, but for LIBERO-Spatial's top-drawer task, whose cabinet and stove land
elsewhere on a second start in one process (issue #103): run its episodes on servers that have not started it. Two
sessions served concurrently over HTTP give what one thread gives. A
snapshot restored on another simulator, or started as a new session's `initial_state`, continues bit for bit
(state, proprio and frames), through steps with exactly zero rotation and with a lit burner. LIBERO's own flat state
does not move when a fixture does, while the start digest changes. Pixels are renderer-specific, so frames compare
only within one renderer and driver.
