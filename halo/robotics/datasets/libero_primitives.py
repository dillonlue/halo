"""LIBERO's primitive command dataset: from one restored native state, each command of a balanced set (a move each way
along every world axis, a yaw turn each way, the gripper's one meaningful switch) run closed loop by the LIBERO tool
executor, so one observation appears under several commands and their actions; the rule that keeps a feasible one, the
balance of directions, the primitive's trajectory record and the command label every step of it carries."""

import asyncio
import random
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, get_args

import numpy as np

from halo.robotics.artifacts import ImageStore, read_manifest
from halo.robotics.datasets.libero_subgoals import SubgoalPhase, SubgoalSegment, subgoal_reasoning
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_CAMERAS, LIBERO_SCENE_CAMERA
from halo.robotics.policies.libero_tool_commands import ToolCommand
from halo.robotics.policies.libero_tool_executor import (
    LIBERO_TOOL_EXECUTOR,
    ToolCommandExecution,
    ToolCommandOutcome,
)
from halo.robotics.schema import (
    EpisodeSpec,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    TensorRef,
    Termination,
)
from halo.robotics.simulation.client import SimulatorClient, SimulatorSession
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool

# A state's move along an axis cycles through these sizes over the states, the same size both ways.
PRIMITIVE_MOVE_SIZES_M = (0.02, 0.04, 0.06, 0.08)
# A state's yaw turns cycle through these, the same angle both ways.
PRIMITIVE_TURN_SIZES_DEG = (10.0, 20.0)
# robosuite 1.4's Panda joint ranges (robots/panda/robot.xml), in radians.
PANDA_JOINT_LIMITS_RAD = (
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
)
# A feasible primitive keeps every joint this far inside its range: the observable stand-in for reach and for a
# self-collision, which no observation records.
JOINT_LIMIT_MARGIN_RAD = 0.1
# A session's horizon: room for a replayed demonstration and a command's step cap after each restore.
SESSION_HORIZON = 1000

PrimitiveKind = Literal[
    "move_+x", "move_-x", "move_+y", "move_-y", "move_+z", "move_-z", "turn_+z", "turn_-z", "close", "open"
]
# How a primitive state was reached: a seeded start, or a demonstration replayed into its reach or its carry.
PrimitiveStartKind = Literal["start", "reach", "carry"]
# Each move or turn beside the one the other way, which a balanced state keeps with it.
OPPOSITE_KINDS: Mapping[str, str] = MappingProxyType(
    {kind: kind.translate(str.maketrans("+-", "-+")) for kind in get_args(PrimitiveKind) if "_" in kind}
)


@dataclass(frozen=True)
class PrimitiveStart:
    """One restored state the primitives start from: ``key`` names it, ``snapshot`` is the server's state vector in
    the store's tensors and ``scene`` the start's scene, which a session started from the snapshot is sent beside. A
    ``start`` is init state ``init_state_id`` after its settle steps; a ``reach`` or ``carry`` state replays the first
    ``replayed_steps`` recorded actions of ``demonstration`` from it, into that segment. ``gripper_command`` is the one
    in force there."""

    key: str
    kind: PrimitiveStartKind
    suite: str
    task: str
    scene: dict[str, Any]
    init_state_id: int
    snapshot: TensorRef
    gripper_command: float
    demonstration: str | None = None
    replayed_steps: int = 0


@dataclass(frozen=True)
class ExecutedCommand:
    """A command run closed loop from ``observations[0]``: every observation after it, each action sent with the task
    success its step reported, and the executor's ``outcome``, None when the episode ended first."""

    observations: tuple[RobotObservation, ...]
    actions: tuple[tuple[float, ...], ...]
    successes: tuple[bool, ...]
    outcome: ToolCommandOutcome | None


@dataclass(frozen=True)
class Workspace:
    """The box a suite's demonstrators moved the end effector through, per world axis, from its train manifest."""

    low: tuple[float, float, float]
    high: tuple[float, float, float]


def read_demonstrated_workspace(manifest: str | Path) -> Workspace:
    """The lowest and highest ``robot0_eef_pos`` a LIBERO train split manifest's statistics record. Raises on a
    manifest without state statistics."""
    statistics = read_manifest(manifest).metadata.get("normalization", {}).get("state")
    if statistics is None:
        raise ValueError(f"{manifest} records no state statistics; give a LIBERO demonstration train split manifest")
    return Workspace(low=tuple(statistics["min"][:3]), high=tuple(statistics["max"][:3]))


def parse_init_states(text: str) -> list[int]:
    """``"FIRST-LAST"`` as the init states FIRST to LAST."""
    first, last = (int(bound) for bound in text.split("-"))
    return list(range(first, last + 1))


def build_libero_start_spec(episode_id: str, suite: str, task: str, init_state_id: int, *, side: int) -> EpisodeSpec:
    """The seeded start of ``task`` at init state ``init_state_id``, both LIBERO cameras at ``side`` pixels, over
    :data:`SESSION_HORIZON` steps."""
    return EpisodeSpec(episode_id, task, suite, init_state_id, SESSION_HORIZON, LIBERO_CAMERAS, side, side)


async def match_init_states(
    pool: SimulatorWorkerPool, demonstrations: Sequence[RobotTrajectory], images: ImageStore, candidates: Sequence[int]
) -> dict[str, tuple[int, float]]:
    """For each demonstration of one task, by id, the init state among ``candidates`` whose settled scene frame, at the
    demonstrations' frame size, differs least from the demonstration's first (``images`` holds its frames), by mean
    absolute pixel difference, and that difference. Starts each candidate once on ``pool``."""
    episode = demonstrations[0].episode

    def scene_frame(store: ImageStore, observation: RobotObservation) -> np.ndarray:
        return store.get(observation.image(LIBERO_SCENE_CAMERA)).astype(np.float64)

    async def settled(_client, session) -> np.ndarray:
        return scene_frame(pool.images, session.observation)

    specs = [
        build_libero_start_spec(
            f"match-{episode.task}-{i}", episode.scene_split, episode.task, i, side=episode.image_height
        )
        for i in candidates
    ]
    frames = await asyncio.gather(*(pool.run_episode(spec, settled) for spec in specs))
    matches = {}
    for trajectory in demonstrations:
        recorded = scene_frame(images, trajectory.transitions[0].observation)
        distances = [float(np.abs(frame - recorded).mean()) for frame in frames]
        best = int(np.argmin(distances))
        matches[trajectory.trajectory_id] = (candidates[best], distances[best])
    return matches


def resolve_primitive_phase(command: ToolCommand, gripper_command: float) -> SubgoalPhase:
    """The demonstration phase ``command`` acts in under the gripper command in force: a close grasps, an open places,
    and a move reaches while open and carries while closed."""
    if command.name == "set_gripper":
        return "grasp" if command.arguments["gripper"] == "close" else "place"
    return "carry" if gripper_command > 0 else "reach"


def build_primitive_commands(
    instruction: str, *, gripper_command: float, index: int
) -> dict[PrimitiveKind, ToolCommand]:
    """The commands state number ``index`` runs, by kind: a move each way along each world axis, axis ``a`` by the
    ``(index + a)``-th of :data:`PRIMITIVE_MOVE_SIZES_M`, so each size falls equally on every axis; a yaw turn each
    way by the ``index``-th of :data:`PRIMITIVE_TURN_SIZES_DEG`; and the gripper switch that changes
    ``gripper_command``, the one in force: a close while open, an open while closed. Each reasons as the
    demonstration label of the phase it acts in."""
    moving = subgoal_reasoning("carry" if gripper_command > 0 else "reach", instruction)
    commands: dict[PrimitiveKind, ToolCommand] = {}
    for axis, name in enumerate("xyz"):
        size = PRIMITIVE_MOVE_SIZES_M[(index + axis) % len(PRIMITIVE_MOVE_SIZES_M)]
        for sign, signed in (("+", size), ("-", -size)):
            delta = [signed if other == axis else 0.0 for other in range(3)]
            commands[f"move_{sign}{name}"] = ToolCommand(moving, "move_by", {"eef_position_delta": delta})
    turn = PRIMITIVE_TURN_SIZES_DEG[index % len(PRIMITIVE_TURN_SIZES_DEG)]
    for sign, signed in (("+", turn), ("-", -turn)):
        arguments = {"eef_position_delta": [0.0, 0.0, 0.0], "eef_rotation_delta_deg": [0.0, 0.0, signed]}
        commands[f"turn_{sign}z"] = ToolCommand(moving, "move_by", arguments)
    switch = "open" if gripper_command > 0 else "close"
    phase = "place" if switch == "open" else "grasp"
    commands[switch] = ToolCommand(subgoal_reasoning(phase, instruction), "set_gripper", {"gripper": switch})
    return commands


async def execute_tool_command(
    client: SimulatorClient,
    session: SimulatorSession,
    command: ToolCommand,
    observation: RobotObservation,
    *,
    gripper_command: float,
    chunk_steps: int,
    max_steps: int,
) -> ExecutedCommand:
    """Runs ``command`` closed loop through :class:`ToolCommandExecution` in ``session``, from ``observation``, its
    current one, one step per request, until it completes, reaches ``max_steps`` or the episode ends."""
    execution = ToolCommandExecution(
        command, observation.state, gripper_command=gripper_command, chunk_steps=chunk_steps, max_steps=max_steps
    )
    observations, actions, successes = [observation], [], []
    while (action := execution.next_action(observations[-1])) is not None:
        batch = await client.step(session, np.asarray([action]), request_id=uuid.uuid4().hex, policy_version=None)
        (step,) = batch.steps
        observations.append(step.observation)
        actions.append(step.executed_action)
        successes.append(step.success)
        if batch.done:
            break
    return ExecutedCommand(tuple(observations), tuple(actions), tuple(successes), execution.outcome)


def resolve_infeasibility(executed: ExecutedCommand, workspace: Workspace) -> str | None:
    """Why ``executed`` makes no primitive, or None: it did not complete within its step cap (the episode ending first
    included), its end effector left the suite's demonstrated ``workspace`` (below it, into the table or the floor),
    or a joint came within :data:`JOINT_LIMIT_MARGIN_RAD` of the Panda's range."""
    if executed.outcome != "completed":
        return "step_cap" if executed.outcome == "step_cap" else "episode_ended"
    positions = np.asarray([observation.state["robot0_eef_pos"] for observation in executed.observations])
    if (positions < np.asarray(workspace.low)).any() or (positions > np.asarray(workspace.high)).any():
        return "workspace"
    joints = np.asarray([observation.state["robot0_joint_pos"] for observation in executed.observations])
    low, high = np.asarray(PANDA_JOINT_LIMITS_RAD).T
    if (joints < low + JOINT_LIMIT_MARGIN_RAD).any() or (joints > high - JOINT_LIMIT_MARGIN_RAD).any():
        return "joint_limit"
    return None


def select_balanced_primitives(
    feasible: Iterable[tuple[str, PrimitiveKind]],
) -> list[tuple[str, PrimitiveKind]]:
    """The feasible ``(state key, kind)`` pairs a balanced dataset keeps, sorted: a move or turn only beside the one
    the other way from the same state, so every direction of an axis is kept as often as the other; every gripper
    switch."""
    held = set(feasible)
    return sorted(
        (key, kind) for key, kind in held if kind not in OPPOSITE_KINDS or (key, OPPOSITE_KINDS[kind]) in held
    )


def select_training_primitives(
    pairs: Iterable[tuple[str, PrimitiveKind]], *, seed: int
) -> list[tuple[str, PrimitiveKind]]:
    """Select equally many translations, turns and gripper switches from complete commands in one split.

    Each open/close state pair contributes a translation pair, a turn pair and both switches. The translation axis
    cycles and the switch accompanying it alternates, so every selected state retains three counterfactuals.
    """
    by_state = defaultdict(set)
    for state, kind in pairs:
        by_state[state].add(kind)
    switches = {
        switch: [state for state, kinds in sorted(by_state.items()) if switch in kinds] for switch in ("open", "close")
    }
    rng = random.Random(seed)
    for states in switches.values():
        rng.shuffle(states)
    selected = []
    for index in range(min(map(len, switches.values()))):
        axis = "xyz"[index % 3]
        move_kinds = (f"move_+{axis}", f"move_-{axis}")
        turn_kinds = ("turn_+z", "turn_-z")
        roles = (("open", "close"), ("close", "open"))
        for moving, turning in roles if index % 2 else reversed(roles):
            move = next((s for s in switches[moving] if by_state[s].issuperset(move_kinds)), None)
            turn = next((s for s in switches[turning] if by_state[s].issuperset(turn_kinds)), None)
            if move is not None and turn is not None:
                selected.extend((move, k) for k in (moving, *move_kinds))
                selected.extend((turn, k) for k in (turning, *turn_kinds))
                switches[moving].remove(move)
                switches[turning].remove(turn)
                break
        else:
            break
    return sorted(selected)


def build_primitive_trajectory(
    trajectory_id: str,
    start: PrimitiveStart,
    kind: PrimitiveKind,
    command: ToolCommand,
    executed: ExecutedCommand,
    *,
    chunk_steps: int,
    max_steps: int,
) -> RobotTrajectory:
    """``executed``, a completed run of ``command`` from ``start``, as a ``primitive`` trajectory: every step the
    executor ran, the observation after the last as the final one, and its provenance holding the kind, command,
    phase, outcome, the start and the executor's rule."""
    steps = len(executed.actions)
    first = executed.observations[0]
    episode = EpisodeSpec(
        episode_id=trajectory_id,
        task=start.task,
        scene_split=start.suite,
        seed=None,
        horizon=max_steps,
        cameras=tuple(image.camera for image in first.images),
        image_height=first.images[0].height,
        image_width=first.images[0].width,
        scene=start.scene,
    )
    transitions = tuple(
        RobotTransition(
            step_index=t,
            observation=executed.observations[t],
            executed_action=executed.actions[t],
            success=executed.successes[t],
            reward_terms={},
        )
        for t in range(steps)
    )
    start_record = {
        "key": start.key,
        "kind": start.kind,
        "init_state_id": start.init_state_id,
        "demonstration": start.demonstration,
        "replayed_steps": start.replayed_steps,
        "gripper_command": start.gripper_command,
        "snapshot": {
            "digest": start.snapshot.digest,
            "dtype": start.snapshot.dtype,
            "shape": list(start.snapshot.shape),
        },
    }
    return RobotTrajectory(
        trajectory_id=trajectory_id,
        source="primitive",
        episode=episode,
        action_spec=LIBERO_ACTION_SPEC,
        transitions=transitions,
        final_observation=executed.observations[-1],
        termination=Termination(reason="demonstration_end", step_index=steps - 1, detail=executed.outcome),
        success=executed.successes[-1],
        provenance={
            "primitive": {
                "kind": kind,
                "command": {
                    "reasoning": command.reasoning,
                    "name": command.name,
                    "arguments": dict(command.arguments),
                },
                "phase": resolve_primitive_phase(command, start.gripper_command),
                "outcome": executed.outcome,
                "start": start_record,
                "executor": {"rule": LIBERO_TOOL_EXECUTOR, "chunk_steps": chunk_steps, "max_steps": max_steps},
            }
        },
    )


def read_primitive_snapshot(trajectory: RobotTrajectory) -> tuple[str, TensorRef]:
    """The key of the state a primitive started from and its snapshot's tensor reference. Raises for a trajectory
    that is no primitive."""
    if trajectory.source != "primitive":
        raise ValueError(f"trajectory {trajectory.trajectory_id} is a {trajectory.source}, not a primitive")
    start = trajectory.provenance["primitive"]["start"]
    snapshot = start["snapshot"]
    return start["key"], TensorRef(digest=snapshot["digest"], dtype=snapshot["dtype"], shape=tuple(snapshot["shape"]))


def primitive_segment(trajectory: RobotTrajectory) -> SubgoalSegment:
    """The one segment every step of a primitive lies in: the phase and command its record holds. Raises for a
    trajectory that is no primitive."""
    if trajectory.source != "primitive":
        raise ValueError(f"trajectory {trajectory.trajectory_id} is a {trajectory.source}, not a primitive")
    record = trajectory.provenance["primitive"]
    return SubgoalSegment(record["phase"], 0, len(trajectory.transitions), ToolCommand(**record["command"]))


def primitive_states(trajectories: Sequence[RobotTrajectory]) -> dict[str, list[RobotTrajectory]]:
    """``trajectories``, primitives, grouped by the state they started from, each group in kind order."""
    order = get_args(PrimitiveKind)
    groups: dict[str, list[RobotTrajectory]] = {}
    for trajectory in trajectories:
        groups.setdefault(read_primitive_snapshot(trajectory)[0], []).append(trajectory)
    return {
        key: sorted(group, key=lambda t: order.index(t.provenance["primitive"]["kind"]))
        for key, group in sorted(groups.items())
    }
