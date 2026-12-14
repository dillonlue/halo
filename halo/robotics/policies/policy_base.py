"""The interface every robot policy implements: what it is shown at a decision, the exact input it builds from that,
how a worker's raw result becomes a :class:`PolicyOutput`, and, for a policy that chooses each action from the
observation before it, the step controller that runs a decision. Inference itself runs in workers, so a policy object
holds no model and can live in the rollout scheduler."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from halo.robotics.schema import (
    ActionSpec,
    FeedbackEvent,
    PolicyOutput,
    ReplanReason,
    RobotObservation,
    RobotTrajectory,
)

# The key of a worker's answer under which the rollout hands ``interpret`` the actions a step controller ran.
CONTROLLED_ACTIONS = "controlled_actions"


@dataclass(frozen=True)
class DecisionContext:
    """What a policy may condition on: the task instruction, the observations it is shown (oldest first, the last one
    current), its own earlier outputs in this episode, the corrections it may show (oldest first), and the action
    executed just before the current observation (None at the first step). A rollout may cut a chunk short, so that
    action need not be the last of an earlier output. ``decision_observations`` holds the observation each earlier
    output was decided on, beside ``previous_outputs``, or nothing where the context's builder records none."""

    instruction: str
    observations: tuple[RobotObservation, ...]
    previous_outputs: tuple[PolicyOutput, ...] = ()
    feedback: tuple[FeedbackEvent, ...] = ()
    previous_action: tuple[float, ...] | None = None
    decision_observations: tuple[RobotObservation, ...] = ()

    def __post_init__(self):
        if not self.observations:
            raise ValueError("a decision is made on at least the current observation")
        if self.decision_observations and len(self.decision_observations) != len(self.previous_outputs):
            raise ValueError(
                f"a context holds the observation of each of its {len(self.previous_outputs)} earlier outputs or "
                f"none, got {len(self.decision_observations)}"
            )


@dataclass(frozen=True)
class PreparedDecision:
    """The exact model input for one decision. ``payload`` is what the inference worker receives; ``digest`` hashes
    the input so training can check it re-renders the same; ``prompt_token_ids`` is set for token policies;
    ``command_from`` is the earlier decision whose command span the input carries, and ``replan_reason`` why a
    decision that samples a new span ended the command in force, as the decision records them."""

    digest: str
    payload: dict[str, Any]
    prompt_token_ids: tuple[int, ...] | None = None
    command_from: int | None = None
    replan_reason: ReplanReason | None = None


class StepControllerBase(ABC):
    """Runs one decision one step at a time: each action chosen from the observation before its step, where an output's
    action chunk is predicted before the decision's first step. ``outcome`` names why the controller ended, None until
    it does; the rollout records it beside the decision."""

    outcome: str | None = None

    @abstractmethod
    def next_action(self, observation: RobotObservation) -> Sequence[float] | None:
        """The action to run from ``observation``, the decision's own observation first, or None once the decision has
        no more to run."""


class RobotPolicyBase(ABC):
    """A policy adapter: ``prepare`` builds the input, a worker runs it, ``interpret`` reads the result.
    ``feedback_shown`` is how many of the latest corrections a class's ``prepare`` writes into the model's input, 0 for
    one that reads none. Every context a rollout, an SFT decision or a rescoring builds holds the corrections
    :meth:`resolve_shown_feedback` picks; a rollout lists exactly them in each decision's ``feedback_indices`` and
    refuses a feedback hook for a class that shows none. ``embodiment_adapter`` records, in every rollout's provenance,
    how a policy maps the robot onto its inputs and outputs (a GEM-4 policy's domain row, cameras and frame turns), so
    runs that read it differently are told apart; None for a policy that records none."""

    feedback_shown: ClassVar[int] = 0
    policy_id: str
    action_spec: ActionSpec
    embodiment_adapter: dict[str, Any] | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if type(cls.feedback_shown) is not int or cls.feedback_shown < 0:
            raise TypeError(
                f"{cls.__name__}.feedback_shown is {cls.feedback_shown!r}: declare how many of the latest corrections "
                "its prepare writes into the model's input as an int, 0 or more"
            )

    @classmethod
    def resolve_shown_feedback(
        cls, feedback: Sequence[FeedbackEvent]
    ) -> tuple[tuple[int, ...], tuple[FeedbackEvent, ...]]:
        """The corrections ``prepare`` is shown out of ``feedback``, every one issued so far (oldest first): the latest
        ``feedback_shown``, as their positions in ``feedback`` and as the events."""
        first = max(len(feedback) - cls.feedback_shown, 0)
        return tuple(range(first, len(feedback))), tuple(feedback[first:])

    @abstractmethod
    def prepare(self, context: DecisionContext) -> PreparedDecision: ...

    @abstractmethod
    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput: ...

    def build_step_controller(
        self, prepared: PreparedDecision, raw: dict[str, Any], context: DecisionContext
    ) -> StepControllerBase | None:
        """The controller that runs ``raw``'s decision one step at a time from ``context``'s current observation, or
        None, the base's answer, to run the chunk ``interpret`` decodes. Once a controller ends, ``interpret`` reads the
        actions it ran from ``raw[CONTROLLED_ACTIONS]``."""
        return None

    def verify_recording(self, trajectory: RobotTrajectory) -> None:  # noqa: B027 — optional hook
        """Raises when ``trajectory`` recorded another rendering of its inputs than this policy's, so rescoring would
        rebuild other inputs than the policy was shown; the base records none to compare."""
