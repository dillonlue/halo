# RoboCasa simulator server

RoboCasa365 runs outside Halo's image, as the `halo-robocasa` package in `packages/halo-robocasa/`, and the
trainer reaches it over HTTP and JSON. RoboCasa asserts numpy 2.2.5 and MuJoCo 3.3.1 at import, while the
training image pins numpy 2.4.6, so the two never share an interpreter. This is the same split Halo keeps
with vLLM and SGLang.

The HTTP server, its session rules, the wire protocol and the command line live in
`packages/halo-simulator-server/` (`halo_simulator_server`, numpy and Pillow only), which every simulator backend
depends on by path. A backend package supplies the simulator class, its release identity and a `ServerBackend`
(`halo_robocasa.backend`): the name `server_info` reports, the scene splits a request may name, the state vectors
a request without `state_keys` gets, and whether it serves `replay`. The server's own tests run against a fake
simulator in its package's environment, which holds numpy, Pillow and pytest only. This page owns that server, the
protocol and Halo's client and pool; native LIBERO is the other backend: [LIBERO simulator server](libero-simulator.md).

## Install

The package pins Python 3.11, robocasa `8471065f` (1.0.1), robosuite `5ce6643f` (1.5.2), MuJoCo 3.3.1 and
numpy 2.2.5 in its own `uv.lock`. RoboCasa's teleoperation and training extras are dropped (lerobot, tianshou, pygame, pynput,
hidapi), so the environment holds no torch.

```bash
cd packages/halo-robocasa
export UV_PROJECT_ENVIRONMENT=/path/on/a/large/disk/halo-robocasa   # the env plus the assets below
uv sync --frozen
yes y | uv run --frozen python -m robocasa.scripts.setup_macros
yes y | uv run --frozen python -m robocasa.scripts.download_kitchen_assets
```

The assets take 23 GB: objects 20 GB, fixtures 1.4 GB, generative textures 1.2 GB, textures 0.5 GB. They
land inside the installed `robocasa` package, so put the environment on a large volume. Demonstrations come
from `uv run --frozen python -m robocasa.scripts.download_datasets --tasks <Task> --split {pretrain,target}
--source human`.

The server's identity names the `halo_robocasa` and `halo_simulator_server` sources it imports by their sha256, so
a cohort frozen against one checkout's server refuses a server that imports another's. An environment shared between
worktrees imports the checkout its editable installs point at; put that worktree's `packages/halo-robocasa/src` and
`packages/halo-simulator-server/src` first on `PYTHONPATH` to serve another.

## Run

```bash
MUJOCO_GL=egl uv run --frozen halo-robocasa-server --port 0 --max-sessions 1 --video-dir /path/to/videos
```

The server prints one line `{"event": "ready", "host", "port", "pid", "render_device"}` once it accepts
connections, then serves until SIGTERM, which closes every simulator. On a host with no GPU, `MUJOCO_GL=egl` with
`EGL_PLATFORM=surfaceless` renders through Mesa's software rasterizer.

### Render device

Under `MUJOCO_GL=egl` a server renders on the GPU CUDA shows it, the first of `CUDA_VISIBLE_DEVICES`, chosen before
the ready line (`halo_simulator_server.render_device`):

- It reads that GPU's PCI bus ID from the CUDA driver and places each EGL device: on the bus its DRM file leads to
  (`/sys/class/drm/cardN/device`), or for an NVIDIA device without one (no nvidia-drm module) on the bus of the CUDA
  device it names; as the software renderer when it says so (`EGL_MESA_device_software`); or nowhere, as a DRM node
  off PCI (simpledrm) is. It then sets `MUJOCO_EGL_DEVICE_ID` to the first EGL device on CUDA's GPU. EGL's order is
  its own, so a CUDA index read as an EGL index can name another device. On Della's H200 nodes NVIDIA's EGL lists the
  GPUs the job's cgroup allows, first, then Mesa lists a device for every GPU's DRM node, which cannot initialize,
  and its software renderer: a one-GPU job's GPU is EGL device 0, and a two-GPU job's software device lies past the
  ten MuJoCo reaches.
- Without a visible GPU it picks the first software device; it never picks a GPU or an unplaced device then.
- A `MUJOCO_EGL_DEVICE_ID` set beforehand that names another GPU or an unplaced device stops the server with both bus
  IDs and the EGL index of CUDA's GPU; a software device is allowed. Leave it unset: robosuite refuses at import a
  value that is not also in `CUDA_VISIBLE_DEVICES`. A server whose GPU EGL cannot place, or whose device lies past
  the ten MuJoCo's EGL backend enumerates, stops too, naming the remedy.
- Then it renders one fixed scene from a context on one thread, from a second on another thread while the first
  lives, and from the first again, opening and closing each context on its own thread. It stops if a frame is a
  single color, the frames differ, or a GPU's contexts report a CPU rasterizer as `GL_RENDERER` (another vendor's
  EGL device on that card): a renderer that fails this returns wrong frames later without an error.

A GPU can fail the check while CUDA and `nvidia-smi` call it healthy, with no ECC error, pending row remap or
recovery action. On a Della H200 that every server refused, a context rendered the check scene a few pixels off a
healthy H200's frame. Once a second context on that GPU was destroyed, the first returned unrelated memory. Under 50
servers each frame took minutes and came back nearly black, and GL raised no error. Such a GPU refuses every server
until the cluster's admins reset it: report its node, bus ID and UUID, and render on another GPU. Healthy H200s
render the check scene and LIBERO's frames bit for bit alike, so a server moved to one renders the frames it would
have.

The ready line's `render_device` is the bus ID rendered on, `"software"`, or null under another `MUJOCO_GL`, whose
backend picks its device itself. A render that stalls holds the server before its ready line, so a pool's
`startup_timeout_s` stops it.

Measured on a Della login node with Mesa EGL, CloseFridge with three 128×128 cameras: building the
environment takes 37 s, a reset 61 s and a step about 0.2 s. A reset rebuilds the kitchen, so a server keeps
up to one idle simulator per session slot for the next episode of the same task and camera set. Without cameras, a
CPU node replays a 429-step demonstration in about 37 s.

## Protocol

Every route lives under `/v1`. `packages/halo-robocasa/tests/fixtures/wire/` holds a recorded answer for each
route, and Halo's client tests decode those files.

| Method and route | Does |
|---|---|
| `GET health` | session count, capacity, idle simulators, uptime |
| `GET server_info` | name `halo-robocasa`, protocol version, Python, the simulator identity (robocasa, robosuite and MuJoCo versions with their revisions, a git commit or an editable checkout's source sha256, and the sha256s of the `halo_robocasa` and `halo_simulator_server` sources) and every task's native horizon from RoboCasa's registry |
| `POST sessions` | starts an episode under the `session_id` the client names, from task, scene split (`pretrain`, `target`, `all`), seed, horizon, cameras and frame size; a recorded episode gives its scene and `initial_state` with a null seed instead. Returns the first observation, the realized scene (`ep_meta`), the initial-state digest, the action space and, from a server `serve` starts, `simulator_host`: its hostname and CPU model |
| `POST sessions/{id}/step` | executes a chunk of actions in env order (12-D on RoboCasa) and stops at native success or the horizon; returns every step's executed action, success, native reward and observation (`return_observations: last` keeps only the final one) |
| `GET sessions/{id}/state` | MuJoCo's integration state (`mjSTATE_INTEGRATION`) and its digest |
| `POST sessions/{id}/restore` | loads a state from `state` and sets the step index |
| `GET sessions/{id}/privileged` | object poses and fixture references the policy cannot observe, marked `"privileged": true` |
| `DELETE sessions/{id}` | closes the episode and returns its video path, if one was recorded |
| `POST replay` | checks a recorded episode: the final recorded state against native success, then an open-loop replay of its actions from its first recorded state. The report carries a step log (action, end-effector pose, gripper, reward, success, state error) and, from a server started with `--video-dir`, the first camera's video. A backend that serves no replay answers 501 before it builds a simulator |

The server enforces these rules:

- The client names each session with a `session_id` of 1 to 64 letters, digits, `_` or `-`, so it can close a
  session whose creation answer it never received. An id already open gets 409 `session_exists`. A close for
  an id that is not open answers 404 and is remembered for `--idle-timeout`: a create for that id, still
  starting or arriving later, gets 409 `session_closed` and frees its slot instead of holding it.
- A step names a `request_id`. Repeating the last id returns the cached answer without running anything, so a
  client may retry after a timeout. An older id gets 409 `stale_request`. A simulator error partway through a
  chunk closes the session and discards its simulator, so a retry of that request gets 404 instead of running
  the chunk again.
- Actions are checked against the action space before any of them runs. A wrong length, a non-finite value or
  a value outside [-1, 1] gets 422 `invalid_action`.
- A `policy_version` lower than one that already acted in the episode gets 409 `policy_version_regressed`.
- A full server answers 503 `busy` with `Retry-After: 1`. An unknown or closed session gets 404
  `unknown_session`, which is what a client sees after a worker restarts. A request that reached a session as
  it closed gets the same answer, since the session's simulator may already run another episode.
- A session idle past `--idle-timeout` (600 s by default) is closed. A request still running keeps its session
  open however long it takes, and its end counts as activity.
- A null `seed` needs a `scene`, and a session started without a seed needs the scene's `initial_state`: nothing
  else fixes where reset places the objects.
- A session that records video writes `<episode_id>.mp4` under `--video-dir`, so its `episode_id` must be a
  plain file name, and a server started without `--video-dir` refuses it. A close whose video write fails
  answers the error and closes the simulator instead of reusing it.

## Client and worker pool

`halo/robotics/simulation/` is the trainer's side. A `SimulatorBackend` (`simulation/backend.py`) holds what Halo
knows about a backend before any server answers: the name its server reports, the module its environment serves with
`python -m`, the action spec and controller parts a live server must report, the default cameras, the state keys,
the scene splits and the scene entries that name a started scene. Its `end_effector_position_key` names the state
vector holding the end-effector position, in the frame its position actions move it in. RoboCasa's is `ROBOCASA_BACKEND`
(`halo/robotics/robocasa.py`), and every CLI passes it explicitly: the pool and the client have no default backend.
`SimulatorClient` takes the backend, and its `start` checks every session with `verify_action_space(backend, live)`,
which raises when the server's action size, bounds, part order or control frequency differ from the backend's; the
client closes that session first.

`SimulatorClient` checks a server's name against the backend's and its protocol version before use and refuses a
mismatch, and refuses a server whose identity differs from one the run requires.
A start that resolves another scene than the spec's `expected_scene` is closed and refused. So is one whose
initial-state digest differs from the spec's `expected_initial_state_digest`, which a cohort freezes. The client
stores every frame it receives in an `ImageStore` and returns `RobotObservation` records. A step that times out, loses
its connection or gets an answer cut off mid-body is sent again with the same request id, so the server answers it
from its cache. Error answers raise typed exceptions: `SimulatorBusy` (503), `SessionLost` (404, or no complete
answer within `request_timeout_s`) and `InvalidAction` (422). A `start` or `replay` answered 503 is sent again
after a backoff that doubles from `busy_backoff_s`, up to `busy_attempts` sends, before `SimulatorBusy` reaches the
caller. A demonstration's `EpisodeSpec` has no seed, so it starts from the `initial_state` passed to `start`.

A session keeps the host its server reports as `simulator_host` (`None` from a server that reports none), and the
rollout loop records it in each trajectory's provenance beside the simulator identity. The host stays out of the
release identity, so a cohort frozen on one node serves on another; it tells which rollouts can share a settled
state, since settle-step physics can differ in its last bits between CPU types.

`SimulatorWorkerPool` runs episodes of one backend over servers it launches (`SimulatorLaunch`: the command, the
worker count, sessions per worker, and `gpus`, CUDA device ids spread over the workers) or over endpoints someone else
runs; `build_simulator_pool` launches `<sim-python> -m <serve_module>`. A worker given a GPU sees only that one in
`CUDA_VISIBLE_DEVICES` and inherits no `MUJOCO_EGL_DEVICE_ID`, so its server picks the EGL device on it ([Render
device](#render-device)); the scripts take these ids as `--sim-gpus`. When a worker's server exits before its ready
line, which is how a render check refusal ends, the worker starts on the pool's next GPU with a warning naming the
GPU it left (`resolve_worker_gpus`). Every start asks for the backend's state keys, so no episode depends on a server's
default. When one launched worker fails to start, on every GPU it may use, the pool stops the ones already up before
it raises. Every worker, a restarted one included, must report the identity the first one reported, or the
one the pool was given (`simulator_identity`); `require_server_info()` returns the first report. After a worker's
ready line the pool keeps reading its stdout into the log, so a server that prints never blocks on a full pipe.
`run_episode(spec, play)` holds one session slot for the episode, so episodes beyond the slots wait. Each attempt
names its session before asking for it and closes that id however the attempt ends, so a session whose creation answer
was lost never keeps the slot; closing an id the server does not hold is not an error, and a close that fails is
logged without replacing the attempt's own result or error. When a worker dies mid-episode, the pool restarts it if it
launched it, and the episode runs again from its `EpisodeSpec`. A replacement whose identity check fails, or whose
episode is cancelled during that check, is stopped. A worker still up, a server given as an endpoint included, must
answer again with the pool's identity and close the lost session before its slot is reused; a launched worker that
does not answer in time is stopped and restarted like a dead one. The new start must reach the same initial-state
digest, or the episode closes that session and raises. Only specs, actions and observations cross a process boundary.

## Action and observation layout

The action is RoboCasa's PandaOmron vector in env order: end-effector position delta in the robot base frame
at indices 0 to 2, where ±1 maps to ±0.05 m; axis-angle rotation delta at 3 to 5, where ±1 maps to ±0.5 rad;
gripper at 6, -1 open and +1 close; base velocity forward, side and yaw at 7 to 9; torso at 10; and mode at
11, where a value above 0 moves the base. The control frequency is 20 Hz. RoboCasa's LeRobot datasets store the same components in another order
(`base_motion`, `control_mode`, `end_effector_position`, `end_effector_rotation`, `gripper_close`, per the
dataset's `meta/modality.json`), so a demonstration's actions are reordered before they reach the server.

Frames are flipped from MuJoCo's bottom-up row order and sent as lossless PNG. State vectors are float64. The
trainer asks for the 16-D state RoboCasa's datasets record, which is also the server's default: `robot0_base_pos`,
`robot0_base_quat`, `robot0_base_to_eef_pos`, `robot0_base_to_eef_quat` (quaternions xyzw), `robot0_gripper_qpos`.

## Reproducibility

- A seed reproduces an episode's start exactly, its objects' placement included: the same scene, state digest and
  pixels, in a reused simulator or a fresh one, under any `PYTHONHASHSEED`. RoboCasa 1.0.1 orders a counter's
  candidate reset regions through `set()` over ElementTree elements, which hash by identity, so one seed could put an
  object on either side of a sink in two processes. Every simulator puts them in geom-name order first
  (`patch_counter_region_order`). The start digest hashes `[time, qpos, qvel]` after the reset, the objects' poses
  among them, so a spec's pin refuses a start whose objects landed elsewhere.
- `ep_meta` alone fixes the kitchen and its objects, but not where reset places them. Starting a recorded episode
  exactly also takes its `initial_state`, the `[time, qpos, qvel]` vector RoboCasa's datasets record. The state
  then matches exactly. The eye-in-hand frame came back pixel-identical on CloseFridge, while the two agentview
  frames differed in 0.7% and 0.04% of their pixels.
- A restore reloads MuJoCo's integration state exactly, so a snapshot taken after it equals the one restored.
  robosuite's controllers keep goal state outside MuJoCo, so the steps after a restore drift from the original
  continuation: by 0.0026 in the state vectors over three steps on CloseFridge.
- Open-loop replay of RoboCasa365's recorded demonstrations drifts from the recorded states, as RoboCasa's own
  `playback_dataset.py` does: the datasets record no solver warm start, and their first recorded interval
  is often 0.1 s, two control steps. On three CloseFridge target demonstrations, two replays still succeeded
  and one did not. The final recorded state passing the native success check is the strict test of a
  demonstration.
