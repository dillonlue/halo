"""Feedback workers and their trigger. A worker reads the episode so far and may write one corrective instruction; the
trigger decides when it is asked. Feedback is a :class:`FeedbackEvent` shown to the policy, never a reward and never
an action. ``oracle`` feedback reads the simulator's privileged state and is marked so."""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.chat_policy import chat_content_parts, engine_messages
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC
from halo.robotics.rollouts.episode_runner import FeedbackHook
from halo.robotics.rollouts.policy_workers import PolicyWorkerBase
from halo.robotics.schema import FeedbackEvent, ImageRef, PolicyDecision, RobotObservation
from halo.robotics.simulation.client import SimulatorClient, SimulatorSession

_ON_TRACK = "OK"
_CRITIQUE_REQUEST = (
    "If the robot is failing the task, give one short corrective instruction. If it is on track, answer exactly: "
    f"{_ON_TRACK}"
)
# Turn terminators of the supported chat templates, which a decoded completion keeps.
_END_MARKERS = ("<|im_end|>", "</s>")
_EEF = "robot0_base_to_eef_pos"
_EEF_QUAT = "robot0_base_to_eef_quat"
_GRIPPER_QPOS = "robot0_gripper_qpos"
_GRIPPER = PANDA_OMRON_ACTION_SPEC.component("gripper_close").start


@dataclass(frozen=True)
class Diagnosis:
    """A worker's verdict: the trigger it fired on, the instruction, the steps it read and an optional subtask."""

    trigger: str
    text: str
    observed_steps: tuple[int, ...]
    subtask: str | None = None


def _rotate(quat_xyzw: Sequence[float], vector: np.ndarray) -> np.ndarray:
    """``vector`` rotated by the unit quaternion ``quat_xyzw``."""
    axis, w = np.asarray(quat_xyzw[:3], dtype=np.float64), float(quat_xyzw[3])
    twice_cross = 2.0 * np.cross(axis, vector)
    return vector + w * twice_cross + np.cross(axis, twice_cross)


class FeedbackWorkerBase(ABC):
    mode: Literal["rule", "vlm", "self", "oracle"]
    source: str

    @abstractmethod
    async def diagnose(
        self,
        client: SimulatorClient,
        session: SimulatorSession,
        observations: Sequence[RobotObservation],
        decisions: Sequence[PolicyDecision],
    ) -> Diagnosis | None:
        """The correction to give now, or None when the episode needs none."""


@dataclass(frozen=True)
class FeedbackTrigger:
    """Ask the worker every ``every_decisions`` decisions (0: never on a schedule), and give at most ``max_events``
    corrections per episode, never two within ``min_gap_steps`` steps. The first decision is never corrected."""

    every_decisions: int = 1
    max_events: int = 3
    min_gap_steps: int = 16

    def due(self, decisions: Sequence[PolicyDecision], steps: int, issued: Sequence[int]) -> bool:
        if not decisions or len(issued) >= self.max_events:
            return False
        if issued and steps - issued[-1] < self.min_gap_steps:
            return False
        return self.every_decisions > 0 and len(decisions) % self.every_decisions == 0


def build_feedback_hook(worker: FeedbackWorkerBase, trigger: FeedbackTrigger) -> FeedbackHook:
    """The episode runner's hook: ask ``worker`` when ``trigger`` is due, and wrap its diagnosis as the next event."""
    issued_by_session: dict[str, list[int]] = {}

    async def hook(client, session, observations, decisions, next_index):
        issued = issued_by_session.setdefault(session.session_id, [])
        step = observations[-1].step_index
        if not trigger.due(decisions, step, issued):
            return None
        diagnosis = await worker.diagnose(client, session, observations, decisions)
        if diagnosis is None:
            return None
        issued.append(step)
        return FeedbackEvent(
            feedback_index=next_index,
            mode=worker.mode,
            trigger=diagnosis.trigger,
            text=diagnosis.text,
            source=worker.source,
            issued_at_step=step,
            observed_steps=diagnosis.observed_steps,
            privileged=worker.mode == "oracle",
            subtask=diagnosis.subtask,
        )

    return hook


class RuleFeedbackWorker(FeedbackWorkerBase):
    """Failure detectors on what the policy itself observes: the tracked position (the end effector by default) has
    not moved more than ``progress_m`` over the last ``window`` steps, or the gripper closed fully on nothing."""

    mode = "rule"

    def __init__(
        self, *, window: int = 24, progress_m: float = 0.01, empty_grip_m: float = 0.002, position_key: str = _EEF
    ):
        self.window, self.progress_m, self.empty_grip_m = window, progress_m, empty_grip_m
        self.position_key = position_key
        self.source = f"rule:no_progress({window},{progress_m})+empty_grasp({empty_grip_m})"

    async def diagnose(self, client, session, observations, decisions) -> Diagnosis | None:
        recent = observations[-(self.window + 1) :]
        if len(recent) <= self.window:
            return None
        steps = tuple(o.step_index for o in recent)
        current = recent[-1]
        fingers = current.state.get(_GRIPPER_QPOS)
        # The last action that ran, not the chunk's end: a rollout may execute only a chunk's first steps.
        last = decisions[-1] if decisions else None
        closing = (
            bool(last and last.executed_steps) and last.output.action_chunk[last.executed_steps - 1][_GRIPPER] > 0
        )
        if fingers is not None and closing and abs(fingers[0] - fingers[1]) < self.empty_grip_m:
            return Diagnosis(
                "empty_grasp", "The gripper closed on nothing. Open it and approach the object again.", steps
            )
        if self.position_key not in current.state:
            raise KeyError(
                f"RuleFeedbackWorker tracks {self.position_key!r}; the observations carry {sorted(current.state)}"
            )
        travelled = math.dist(recent[0].state[self.position_key], current.state[self.position_key])
        if travelled < self.progress_m:
            return Diagnosis(
                "no_progress",
                f"The arm has moved {100 * travelled:.1f} cm in the last {self.window} steps. Move toward the target.",
                steps,
            )
        return None


class OracleFeedbackWorker(FeedbackWorkerBase):
    """Diagnostics from the simulator's privileged state: the end effector's offset from the nearest task object or
    fixture, which RoboCasa reports in the gripper frame, rotated into the robot base frame the policy moves in by the
    current ``robot0_base_to_eef_quat``. Marked privileged; for diagnostic runs, not deployment."""

    mode = "oracle"
    source = "oracle:privileged_object_offset"

    def __init__(self, *, near_m: float = 0.03):
        self.near_m = near_m

    async def diagnose(self, client, session, observations, decisions) -> Diagnosis | None:
        current = observations[-1]
        if _EEF_QUAT not in current.state:
            raise KeyError(
                f"OracleFeedbackWorker rotates gripper-frame offsets into the base frame by {_EEF_QUAT!r}; the "
                f"observations carry {sorted(current.state)}"
            )
        privileged = await client.privileged(session)
        offsets = {
            key.removesuffix("_to_robot0_eef_pos"): np.asarray(value)
            for key, value in privileged["objects"].items()
            if key.endswith("_to_robot0_eef_pos")
        }
        if not offsets:
            return None
        name, offset = min(offsets.items(), key=lambda item: float(np.linalg.norm(item[1])))
        distance = float(np.linalg.norm(offset))
        if distance < self.near_m:
            return None
        offset = _rotate(current.state[_EEF_QUAT], offset)
        axis = int(np.argmax(np.abs(offset)))
        direction = (("back", "forward"), ("right", "left"), ("down", "up"))[axis][int(offset[axis] > 0)]
        return Diagnosis(
            "oracle_offset",
            f"The {name.replace('_', ' ')} is {100 * distance:.0f} cm away; move {direction} first.",
            (current.step_index,),
        )


class ModelFeedbackWorker(FeedbackWorkerBase):
    """A chat VLM critiques the latest frames against the task and writes one instruction. ``mode="vlm"`` when the
    worker serves another model than the policy, ``"self"`` when it serves the policy's own weights."""

    def __init__(
        self,
        worker: PolicyWorkerBase,
        model_id: str,
        images: ImageStore,
        *,
        mode: Literal["vlm", "self"],
        cameras: tuple[str, ...],
        sampling: dict[str, Any] | None = None,
    ):
        self.worker = worker
        self.images = images
        self.mode = mode
        self.source = f"{mode}:{model_id}"
        self.cameras = cameras
        self.sampling = sampling or {"temperature": 0.0, "max_new_tokens": 64}

    async def diagnose(self, client, session, observations, decisions) -> Diagnosis | None:
        current = observations[-1]
        items: list[str | ImageRef] = [f"Task: {current.instruction}"]
        for camera in self.cameras:
            items += [f"{camera}:", current.image(camera)]
        items.append(_CRITIQUE_REQUEST)
        # Each text on a line of its own, as a decision's version 2 prompt, so no template glues the task to a label.
        content = chat_content_parts(items, 2)
        frames = [current.image(camera) for camera in self.cameras]
        messages = engine_messages([{"role": "user", "content": content}], frames, self.images)
        raw, _ = await self.worker.act({"messages": messages, "tools": None}, self.sampling)
        text = raw["text"]
        for marker in _END_MARKERS:
            text = text.replace(marker, "")
        text = text.strip()
        if not text or text.rstrip(".!").strip().upper() == _ON_TRACK:
            return None
        return Diagnosis("model_critique", text.splitlines()[0][:300], (current.step_index,))
