"""Subgoal labels of LIBERO demonstrations: each step's phase (reach, grasp, carry, place) from the gripper command's
close and open events one chunk ahead, one robot tool command per phase segment, and the checks that the labels
describe the recorded motion (a close holds something, a carry lifts it, no segment is shorter than a chunk). Future
events enter only the labels."""

import itertools
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from halo.robotics.libero import LIBERO_ACTION_SPEC
from halo.robotics.policies.libero_tool_commands import ToolCommand
from halo.robotics.schema import RobotTrajectory

# The gripper pattern of one grasp and one release: open, closed, open again.
SINGLE_GRASP_PATTERN = (-1, 1, -1)
# A close must keep the fingers more than HOLDING_MIN_GAP_M apart HOLDING_DELAY_STEPS steps later: fingers closed on
# nothing settle 0.0021 to 0.0026 m apart, and a bowl's rim, the thinnest thing LIBERO's demonstrations hold, keeps
# them 0.003 m apart or more.
HOLDING_DELAY_STEPS = 15
HOLDING_MIN_GAP_M = 0.003
# The least rise of the end effector, from a close to its highest point before the release, that lifts.
LIFT_MIN_RISE_M = 0.02
# A reach or carry command turns the end effector only when its segment turns it by more than this.
ROTATION_MIN_DEG = 5.0
# The task instructions of LIBERO-Object and LIBERO-Spatial; ``object`` keeps a Spatial bowl's locative.
_PICK_PLACE = re.compile(r"pick up the (?P<object>.+?) and place it (?:in|on) the (?P<target>.+)")
_LOCATIVE = re.compile(r" (?:between|next to|from|on|in) ")
_GRIPPER = LIBERO_ACTION_SPEC.component("gripper_close").start

SubgoalPhase = Literal["reach", "grasp", "carry", "place"]

# Each phase's reasoning sentence, from the instruction's object (with its locative), its head and the target.
SUBGOAL_REASONING: Mapping[SubgoalPhase, str] = MappingProxyType(
    {
        "reach": "The {object} is the target; reaching it first.",
        "grasp": "The gripper is at the {object}; closing it.",
        "carry": "The {head} is held; carrying it to the {target}.",
        "place": "The {head} is over the {target}; opening the gripper.",
    }
)


@dataclass(frozen=True)
class GripperEvents:
    """A demonstration's gripper command per step, +1 closing and -1 opening, and its switches: ``closes`` holds the
    steps commanding +1 after a step commanding -1, ``opens`` the reverse. The first step's command is no event."""

    commands: tuple[int, ...]
    closes: tuple[int, ...]
    opens: tuple[int, ...]

    @property
    def pattern(self) -> tuple[int, ...]:
        """The first command, then each switch's, in order: :data:`SINGLE_GRASP_PATTERN` for one grasp."""
        return (self.commands[0], *(self.commands[step] for step in sorted((*self.closes, *self.opens))))


@dataclass(frozen=True)
class SubgoalSegment:
    """The consecutive steps ``[start, stop)`` of one phase, and the command every decision in them follows."""

    phase: SubgoalPhase
    start: int
    stop: int
    command: ToolCommand


@dataclass(frozen=True)
class GraspCheck:
    """One close: its step, the steps the gripper stays closed from it, the finger gap ``HOLDING_DELAY_STEPS`` later
    (``None`` when the gripper opens or the episode ends first) and the end effector's rise from the close to its
    highest point before the release, in metres."""

    close_step: int
    closed_steps: int
    holding_gap: float | None
    rise: float


@dataclass(frozen=True)
class SubgoalLabelReport:
    """A demonstration's phases, its segments and their commands, and its closes' checks; ``problems`` describes each
    check it fails."""

    trajectory_id: str
    pattern: tuple[int, ...]
    phases: tuple[SubgoalPhase, ...]
    segments: tuple[SubgoalSegment, ...]
    grasps: tuple[GraspCheck, ...]
    problems: tuple[str, ...]


def gripper_events(trajectory: RobotTrajectory) -> GripperEvents:
    """The gripper events of a LIBERO trajectory's executed actions. Raises on another action spec, or on a gripper
    command other than -1 or +1, the two values LIBERO's datasets record."""
    if trajectory.action_spec != LIBERO_ACTION_SPEC:
        raise ValueError(
            f"trajectory {trajectory.trajectory_id} acts under {trajectory.action_spec.name}; gripper_events reads "
            f"the gripper of {LIBERO_ACTION_SPEC.name}"
        )
    commands = [transition.executed_action[_GRIPPER] for transition in trajectory.transitions]
    others = sorted({command for command in commands if command not in (-1.0, 1.0)})
    if others:
        raise ValueError(
            f"trajectory {trajectory.trajectory_id} commands the gripper {others[:5]}; gripper_events takes -1 "
            "(open) and +1 (close) only"
        )
    signs = tuple(int(command) for command in commands)
    switches = [step for step in range(1, len(signs)) if signs[step] != signs[step - 1]]
    return GripperEvents(
        commands=signs,
        closes=tuple(step for step in switches if signs[step] == 1),
        opens=tuple(step for step in switches if signs[step] == -1),
    )


def label_subgoal_phases(events: GripperEvents, *, lookahead: int) -> tuple[SubgoalPhase, ...]:
    """Each step's phase from the gripper events in the chunk of ``lookahead`` steps it starts, the expert's
    ``chunk_size``: ``grasp`` when the chunk's first event is a close and ``place`` when it is an open; with no event
    ahead, ``carry`` while closed, ``place`` after the final release (the last open, when no close follows it) and
    ``reach`` otherwise, so a re-grasp after a mid-episode open reaches again."""
    if lookahead < 1:
        raise ValueError(f"label_subgoal_phases takes a lookahead of at least one step, got {lookahead}")
    event_phases: dict[int, SubgoalPhase] = {
        **dict.fromkeys(events.closes, "grasp"),
        **dict.fromkeys(events.opens, "place"),
    }
    released = bool(events.opens) and (not events.closes or events.opens[-1] > events.closes[-1])
    final_release = events.opens[-1] if released else len(events.commands)
    phases: list[SubgoalPhase] = []
    for step, command in enumerate(events.commands):
        ahead = next((event_phases[s] for s in range(step, step + lookahead) if s in event_phases), None)
        if ahead is not None:
            phases.append(ahead)
        elif command == 1:
            phases.append("carry")
        else:
            phases.append("place" if step > final_release else "reach")
    return tuple(phases)


def subgoal_reasoning(phase: SubgoalPhase, instruction: str) -> str:
    """The reasoning sentence of ``phase``'s label in a LIBERO-Object or LIBERO-Spatial task: its
    :data:`SUBGOAL_REASONING` template filled from the instruction's object, the object's head (cut at its first
    locative, so a Spatial bowl's "black bowl") and the target. Raises on an instruction of another form."""
    match = _PICK_PLACE.fullmatch(instruction)
    if match is None:
        raise ValueError(
            f"instruction {instruction!r} is no 'pick up the <object> and place it in|on the <target>' task, the form "
            "of every LIBERO-Object and LIBERO-Spatial task SUBGOAL_REASONING writes about"
        )
    head = _LOCATIVE.split(match["object"], maxsplit=1)[0]
    return SUBGOAL_REASONING[phase].format(object=match["object"], head=head, target=match["target"])


def _quaternion(axis_angle: np.ndarray) -> np.ndarray:
    """The unit quaternion ``(w, x, y, z)`` of a rotation vector, any angle."""
    angle = float(np.linalg.norm(axis_angle))
    if angle == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) / angle * axis_angle)])


def _rotation_delta_deg(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The world-frame rotation vector, in degrees, that turns the ``start`` orientation into ``end`` (both rotation
    vectors), applied on the left as LIBERO's OSC applies a rotation delta."""
    (w1, *v1), (w2, *v2) = _quaternion(start), _quaternion(end)
    v1, v2 = np.asarray(v1), np.asarray(v2)
    # end times the inverse of start.
    w = w2 * w1 + float(v2 @ v1)
    v = w1 * v2 - w2 * v1 - np.cross(v2, v1)
    if w < 0:
        w, v = -w, -v
    sine = float(np.linalg.norm(v))
    return np.zeros(3) if sine == 0.0 else np.degrees(2 * math.atan2(sine, w) / sine * v)


def _segment_command(
    phase: SubgoalPhase, start: int, end: int, instruction: str, positions: np.ndarray, rotations: np.ndarray
) -> ToolCommand:
    """Grasp closes the gripper and place opens it; reach and carry move the end effector by the segment's world-frame
    displacement from step ``start`` to step ``end``, turning it only past :data:`ROTATION_MIN_DEG`."""
    reasoning = subgoal_reasoning(phase, instruction)
    if phase in ("grasp", "place"):
        return ToolCommand(reasoning, "set_gripper", {"gripper": "close" if phase == "grasp" else "open"})
    # Rounded as RobotToolCodec.encode writes a call: millimetre tenths and hundredths of a degree.
    arguments = {"eef_position_delta": [round(float(v), 4) for v in positions[end] - positions[start]]}
    turn = _rotation_delta_deg(rotations[start], rotations[end])
    if np.linalg.norm(turn) > ROTATION_MIN_DEG:
        arguments["eef_rotation_delta_deg"] = [round(float(v), 2) for v in turn]
    return ToolCommand(reasoning, "move_by", arguments)


def _grasp_problems(grasp: GraspCheck) -> list[str]:
    where = f"the close at step {grasp.close_step}"
    problems = []
    if grasp.holding_gap is None:
        problems.append(
            f"{where} stays closed {grasp.closed_steps} steps, fewer than the {HOLDING_DELAY_STEPS} the holding "
            "check waits"
        )
    elif grasp.holding_gap <= HOLDING_MIN_GAP_M:
        problems.append(
            f"{where} leaves the fingers {grasp.holding_gap:.4f} m apart {HOLDING_DELAY_STEPS} steps later, at most "
            f"{HOLDING_MIN_GAP_M} m: closed on nothing"
        )
    if grasp.rise < LIFT_MIN_RISE_M:
        problems.append(
            f"{where} lifts the end effector {grasp.rise:.4f} m before its release, below {LIFT_MIN_RISE_M} m"
        )
    return problems


def build_subgoal_label_report(trajectory: RobotTrajectory, *, lookahead: int) -> SubgoalLabelReport:
    """``trajectory``'s phases at ``lookahead``, its segments' commands and their checks: a gripper pattern other than
    :data:`SINGLE_GRASP_PATTERN`, a close that holds or lifts nothing, and a segment shorter than ``lookahead`` steps,
    one decision's chunk, are problems. A segment's displacement runs to the next segment's first step; the last one
    runs to the last recorded step, as a demonstration records no observation after its last action. Positions,
    rotations, the finger gap (``robot0_gripper_qpos[0] - [1]``) and the height are the world-frame state's."""
    events = gripper_events(trajectory)
    phases = label_subgoal_phases(events, lookahead=lookahead)
    instruction = trajectory.transitions[0].observation.instruction
    states = [transition.observation.state for transition in trajectory.transitions]
    positions = np.asarray([state["robot0_eef_pos"] for state in states], dtype=np.float64)
    rotations = np.asarray([state["robot0_eef_axis_angle"] for state in states], dtype=np.float64)
    gaps = np.asarray([state["robot0_gripper_qpos"][0] - state["robot0_gripper_qpos"][1] for state in states])
    starts = [step for step in range(len(phases)) if step == 0 or phases[step] != phases[step - 1]]
    segments = tuple(
        SubgoalSegment(
            phase=phases[start],
            start=start,
            stop=stop,
            command=_segment_command(
                phases[start], start, min(stop, len(phases) - 1), instruction, positions, rotations
            ),
        )
        for start, stop in zip(starts, [*starts[1:], len(phases)], strict=True)
    )
    grasps = []
    for close in events.closes:
        release = next((step for step in events.opens if step > close), len(phases))
        held = close + HOLDING_DELAY_STEPS
        grasps.append(
            GraspCheck(
                close_step=close,
                closed_steps=release - close,
                holding_gap=float(gaps[held]) if held < release else None,
                rise=float(positions[close:release, 2].max() - positions[close, 2]),
            )
        )
    problems = [] if events.pattern == SINGLE_GRASP_PATTERN else [f"gripper pattern {events.pattern}"]
    problems += [problem for grasp in grasps for problem in _grasp_problems(grasp)]
    problems += [
        f"the {segment.phase} at steps {segment.start} to {segment.stop - 1} is shorter than one {lookahead}-step chunk"
        for segment in segments
        if segment.stop - segment.start < lookahead
    ]
    return SubgoalLabelReport(
        trajectory_id=trajectory.trajectory_id,
        pattern=events.pattern,
        phases=phases,
        segments=segments,
        grasps=tuple(grasps),
        problems=tuple(problems),
    )


def window_commands(
    segments: Sequence[SubgoalSegment], step_indices: Sequence[int]
) -> tuple[tuple[ToolCommand, bool], ...]:
    """The command of each decision step in ``step_indices`` (increasing), its segment's, and whether it is the first of
    them in that segment: the decision that samples the command, which the segment's later decisions re-encode."""
    if any(later <= earlier for earlier, later in itertools.pairwise(step_indices)):
        raise ValueError(f"window_commands takes increasing decision steps, got {list(step_indices)[:10]}")
    labels, started = [], set()
    for step in step_indices:
        segment = next((s for s in segments if s.start <= step < s.stop), None)
        if segment is None:
            raise ValueError(f"decision step {step} lies in no segment of steps 0 to {segments[-1].stop - 1}")
        labels.append((segment.command, segment.start not in started))
        started.add(segment.start)
    return tuple(labels)
