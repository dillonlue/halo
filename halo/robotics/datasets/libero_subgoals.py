"""Subgoal labels of LIBERO demonstrations: each step's phase (reach, grasp, carry, place), cut where the gripper
command switches and where its fingers settle, one robot tool command per phase segment, and the checks that the
labels describe the recorded motion (a close holds something, a carry lifts it, no segment but the final place is
shorter than a chunk), whose flags a training run reads back from the checker's report. Future events enter only the
labels."""

import itertools
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from halo.robotics.artifacts import read_manifest
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_GRIPPER_INDEX, read_gripper_gap
from halo.robotics.policies.libero_tool_commands import ToolCommand, resolve_tool_turn_degrees
from halo.robotics.policies.libero_tool_executor import is_gripper_settled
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
# A reach or carry command turns the end effector only when its segment turns it by an angle of more than this.
ROTATION_MIN_DEG = 5.0
# The task instructions of LIBERO-Object and LIBERO-Spatial; ``object`` keeps a Spatial bowl's locative.
_PICK_PLACE = re.compile(r"pick up the (?P<object>.+?) and place it (?:in|on) the (?P<target>.+)")
_LOCATIVE = re.compile(r" (?:between|next to|from|on|in) ")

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
    commands = [transition.executed_action[LIBERO_GRIPPER_INDEX] for transition in trajectory.transitions]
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


def _settled_step(gaps: Sequence[float], event: int, stop: int, *, chunk_steps: int, opening: bool) -> int:
    """The first step from ``event + chunk_steps`` on, before ``stop``, at which the gaps over the chunk before it
    settled as :func:`is_gripper_settled` reads them; ``stop`` when none did."""
    return next(
        (
            step
            for step in range(event + chunk_steps, stop)
            if is_gripper_settled(gaps[step - chunk_steps : step + 1], opening=opening)
        ),
        stop,
    )


def label_subgoal_phases(
    events: GripperEvents, gaps: Sequence[float], *, chunk_steps: int
) -> tuple[SubgoalPhase, ...]:
    """Each step's phase from the gripper events and each step's finger gap, cut where a command would complete: before
    the first event, reach while open and carry while closed; from a close, grasp until the gap settles over a chunk of
    ``chunk_steps``, the expert's ``chunk_size``, as the LIBERO executor ends a ``set_gripper``, then carry to the next
    event; from the final release (the last open, when no close follows it), place to the end; from any other open,
    place until the gap settles open, then reach to the next close, so a re-grasp reaches again. A gripper phase whose
    gap has not settled by the next event runs to that event."""
    if chunk_steps < 1:
        raise ValueError(f"label_subgoal_phases takes a chunk of at least one step, got {chunk_steps}")
    if len(gaps) != len(events.commands):
        raise ValueError(f"label_subgoal_phases takes a gap per step: {len(gaps)} for {len(events.commands)} steps")
    steps = len(events.commands)
    switches = sorted((*events.closes, *events.opens))
    phases: list[SubgoalPhase] = ["carry" if events.commands[0] == 1 else "reach"] * steps
    for event, stop in itertools.pairwise([*switches, steps]):
        closing = events.commands[event] == 1
        if not closing and stop == steps:
            # The final release places to the end, the retreat included.
            settled = steps
        else:
            settled = _settled_step(gaps, event, stop, chunk_steps=chunk_steps, opening=not closing)
        phases[event:settled] = ["grasp" if closing else "place"] * (settled - event)
        phases[settled:stop] = ["carry" if closing else "reach"] * (stop - settled)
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


def _segment_command(
    phase: SubgoalPhase, start: int, end: int, instruction: str, positions: np.ndarray, rotations: Rotation
) -> ToolCommand:
    """Grasp closes the gripper and place opens it; reach and carry move the end effector by the segment's world-frame
    displacement from step ``start`` to step ``end``, turning it, in Neso's fixed-axis XYZ Euler degrees, only when the
    turn's angle passes :data:`ROTATION_MIN_DEG`."""
    reasoning = subgoal_reasoning(phase, instruction)
    if phase in ("grasp", "place"):
        return ToolCommand(reasoning, "set_gripper", {"gripper": "close" if phase == "grasp" else "open"})
    # Rounded as RobotToolCodec.encode writes a call: millimetre tenths and hundredths of a degree.
    arguments = {"eef_position_delta": [round(float(v), 4) for v in positions[end] - positions[start]]}
    turn = rotations[end] * rotations[start].inv()
    if np.degrees(turn.magnitude()) > ROTATION_MIN_DEG:
        arguments["eef_rotation_delta_deg"] = [round(value, 2) for value in resolve_tool_turn_degrees(turn)]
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


def build_subgoal_label_report(trajectory: RobotTrajectory, *, chunk_steps: int) -> SubgoalLabelReport:
    """``trajectory``'s phases over chunks of ``chunk_steps``, its segments' commands and their checks. Problems: a
    gripper pattern other than :data:`SINGLE_GRASP_PATTERN`, a close that holds or lifts nothing, a grasp whose fingers
    never settle before the open (or the recording's end), and a segment shorter than one chunk, but for the final
    place, which ends with the recording. A segment's displacement runs to the next segment's first step, so a reach
    ends where the demonstrator closed; the last one runs to the last recorded step, as a demonstration records no
    observation after its last action. Positions, rotations, the finger gap (:func:`read_gripper_gap`) and the height
    are the world-frame state's."""
    events = gripper_events(trajectory)
    states = [transition.observation.state for transition in trajectory.transitions]
    gaps = np.asarray([read_gripper_gap(state) for state in states])
    phases = label_subgoal_phases(events, gaps, chunk_steps=chunk_steps)
    instruction = trajectory.transitions[0].observation.instruction
    positions = np.asarray([state["robot0_eef_pos"] for state in states], dtype=np.float64)
    rotations = Rotation.from_rotvec([state["robot0_eef_axis_angle"] for state in states])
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
        f"the grasp at steps {segment.start} to {segment.stop - 1} never settles before "
        + ("the open" if following is not None else "the recording ends")
        for segment, following in zip(segments, [*segments[1:], None], strict=True)
        if segment.phase == "grasp" and (following is None or following.phase != "carry")
    ]
    # A recording stops at native success, often a few steps after the final release.
    final_place = len(segments) - 1 if segments[-1].phase == "place" else None
    problems += [
        f"the {segment.phase} at steps {segment.start} to {segment.stop - 1} is shorter than one {chunk_steps}-step "
        "chunk"
        for index, segment in enumerate(segments)
        if segment.stop - segment.start < chunk_steps and index != final_place
    ]
    return SubgoalLabelReport(
        trajectory_id=trajectory.trajectory_id,
        pattern=events.pattern,
        phases=phases,
        segments=segments,
        grasps=tuple(grasps),
        problems=tuple(problems),
    )


def find_grasp_retry(report: SubgoalLabelReport, *, chunk_steps: int) -> tuple[SubgoalSegment, ...] | None:
    """The suffix from reopening to placement when a single retry settles, holds and lifts the object."""
    if report.pattern != (-1, 1, -1, 1, -1) or _grasp_problems(report.grasps[-1]):
        return None
    start = next(i for i, segment in enumerate(report.segments) if segment.phase == "place")
    opening, *rest = report.segments[start:]
    if [segment.phase for segment in rest] not in (["grasp", "carry", "place"], ["reach", "grasp", "carry", "place"]):
        return None
    if any(segment.stop - segment.start < chunk_steps for segment in report.segments[start:-1]):
        return None
    retry = replace(opening.command, reasoning="The gripper is empty. I will open it and try again.")
    return (replace(opening, command=retry), *rest)


def read_flagged_demonstrations(
    report: str | Path, manifests: Sequence[str | Path], *, chunk_steps: int
) -> frozenset[str]:
    """The trajectory ids of every demonstration in ``manifests`` that ``report``, the ``report.json``
    check_libero_subgoals.py writes, flags. Raises unless the report labeled over chunks of ``chunk_steps`` and checked
    each manifest, found by its digest, so a flag always describes the labels a run trains on."""
    checked = json.loads(Path(report).read_text())
    entries = checked.get("manifests")
    malformed = "chunk_steps" not in checked or not isinstance(entries, dict)
    if malformed or any(not {"digest", "flagged"} <= entry.keys() for entry in entries.values()):
        raise ValueError(
            f"{report} holds no chunk_steps, or a manifest entry without its digest and flagged demonstrations: it is no "
            "report.json of check_libero_subgoals.py; run the checker over every manifest the run reads"
        )
    if checked["chunk_steps"] != chunk_steps:
        raise ValueError(
            f"{report} labeled the demonstrations over {checked['chunk_steps']}-step chunks, and this run labels them "
            f"over {chunk_steps}, the expert's chunk_size: run check_libero_subgoals.py --chunk-steps {chunk_steps}"
        )
    by_digest = {entry["digest"]: entry["flagged"] for entry in entries.values()}
    flagged = set()
    for manifest in manifests:
        digest = read_manifest(manifest).digest
        if digest not in by_digest:
            raise ValueError(
                f"{report} holds no check of {manifest} (digest {digest}): run check_libero_subgoals.py over every "
                "manifest the run reads"
            )
        flagged.update(by_digest[digest])
    return frozenset(flagged)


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
