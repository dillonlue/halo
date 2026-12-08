"""How a LIBERO session request names its start: a suite's task and a seed that indexes one of the task's recorded
init states, or a state a snapshot captured, carried with the scene it came from."""

from typing import Any

import numpy as np
from halo_simulator_server.protocol import EpisodeRequest, ProtocolError

# LIBERO's evaluations (OpenVLA, lerobot, GEM-4) hold the arm still and open the gripper for ten steps before the
# policy acts, while the objects settle on their supports; the episode's step 0 follows them.
SETTLE_STEPS = 10
SETTLE_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)


def resolve_init_state_id(request: EpisodeRequest, init_state_count: int) -> int | None:
    """The recorded init state a seeded request starts from, or ``None`` for one that starts from its
    ``initial_state``. Raises for a seed outside the task's init states, and for a scene sent without the state it
    was captured with: a seed alone names a LIBERO episode."""
    if request.initial_state is not None:
        return None
    if request.scene is not None:
        raise ProtocolError(
            "session.scene: a LIBERO episode is its task and seed, the index of one of the task's recorded init "
            "states; a scene travels only beside the initial_state a snapshot captured"
        )
    assert request.seed is not None, "the protocol refuses a null seed without a scene"
    if not 0 <= request.seed < init_state_count:
        raise ProtocolError(
            f"session.seed: {request.task} has {init_state_count} recorded init states, so a seed is 0 to "
            f"{init_state_count - 1}"
        )
    return request.seed


def require_snapshot_scene(request: EpisodeRequest, suite: str, task_id: int) -> dict[str, Any]:
    """The scene a start from a snapshot reports: the one sent beside its ``initial_state``, which must name the
    session's own suite and task. A snapshot of another task in the same scene would start this task's goal and
    instruction from that task's episode."""
    scene = request.scene
    assert scene is not None, "the protocol refuses an initial_state without its scene"
    if (scene.get("suite"), scene.get("task_id")) != (suite, task_id):
        raise ProtocolError(
            f"session.scene: the snapshot was captured in {scene.get('suite')} task {scene.get('task_id')}, not this "
            f"session's {suite} task {task_id} ({request.task}); start it in a session of the task it came from"
        )
    return scene


def settle_plan(init_state_id: int) -> np.ndarray:
    """What a seeded start runs after setting its init state, appended to the state its digest covers: the seed and
    the settle steps with their action."""
    return np.array([init_state_id, SETTLE_STEPS, *SETTLE_ACTION], dtype=np.float64)


def episode_scene(suite: str, task_id: int, init_state_id: int, settled_state_digest: str) -> dict[str, Any]:
    """The scene a seeded start reports: the suite, the task's index in LIBERO's benchmark order, the init state, the
    settle steps run before step 0, and the digest of the state they reached (a snapshot's, at step 0). The settled
    digest can differ in its last bits between CPU types; the start's own digest, taken before the settle steps, does
    not."""
    return {
        "suite": suite,
        "task_id": task_id,
        "init_state_id": init_state_id,
        "settle_steps": SETTLE_STEPS,
        "settled_state_digest": settled_state_digest,
    }
