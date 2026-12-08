"""The interface every robot policy implements: what it is shown at a decision, the exact input it builds from that,
and how a worker's raw result becomes a :class:`PolicyOutput`. Inference itself runs in workers, so a policy object
holds no model and can live in the rollout scheduler."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from halo.robotics.schema import ActionSpec, FeedbackEvent, PolicyOutput, RobotObservation


@dataclass(frozen=True)
class DecisionContext:
    """What a policy may condition on: the task instruction, the observations it is shown (oldest first, the last one
    current), its own earlier outputs in this episode, the feedback issued so far, and the action executed just before
    the current observation (None at the first step). A rollout may cut a chunk short, so that action need not be the
    last of an earlier output."""

    instruction: str
    observations: tuple[RobotObservation, ...]
    previous_outputs: tuple[PolicyOutput, ...] = ()
    feedback: tuple[FeedbackEvent, ...] = ()
    previous_action: tuple[float, ...] | None = None

    def __post_init__(self):
        if not self.observations:
            raise ValueError("a decision is made on at least the current observation")


@dataclass(frozen=True)
class PreparedDecision:
    """The exact model input for one decision. ``payload`` is what the inference worker receives; ``digest`` hashes
    the input so training can check it re-renders the same; ``prompt_token_ids`` is set for token policies."""

    digest: str
    payload: dict[str, Any]
    prompt_token_ids: tuple[int, ...] | None = None


class RobotPolicyBase(ABC):
    """A policy adapter: ``prepare`` builds the input, a worker runs it, ``interpret`` reads the result.
    ``embodiment_adapter`` records, in every rollout's provenance, how a policy maps the robot onto its inputs and
    outputs (a GEM-4 policy's domain row, cameras and frame turns), so runs that read it differently are told apart;
    None for a policy that records none."""

    policy_id: str
    action_spec: ActionSpec
    embodiment_adapter: dict[str, Any] | None = None

    @abstractmethod
    def prepare(self, context: DecisionContext) -> PreparedDecision: ...

    @abstractmethod
    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput: ...
