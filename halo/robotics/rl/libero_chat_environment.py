"""Native LIBERO as a chat environment: each turn one Neso transcript turn of :class:`LiberoChatPolicy` (the task, the
last robot tool call and its result with the main and wrist frames), answered with a reasoning-and-call span read from
the engine's sampled ids and run closed loop by the LIBERO tool executor. An episode's horizon is its cohort entry's,
which ``build_cohort.py`` reads from the server."""

from collections.abc import Mapping, Sequence
from typing import Any

from transformers import AutoConfig, AutoProcessor

from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, Trajectory
from halo.robotics.artifacts import ImageStore
from halo.robotics.libero import LIBERO_BACKEND, LIBERO_STATE_KEYS, LIBERO_STATE_LAYOUT
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.libero_chat_policy import (
    LIBERO_CHAT_CAMERAS,
    LIBERO_CHAT_SYSTEM_PROMPT,
    LiberoChatPolicy,
)
from halo.robotics.policies.libero_tool_commands import find_tool_command
from halo.robotics.rl.chat_environment import RobotChatEnvironmentBase

LIBERO_CHAT_ENVIRONMENT = "libero_chat"
# A finished LIBERO episode's outcome on its trajectory info.
LIBERO_OUTCOME_KEY = "libero"
# The keys the entry script derives from the checkpoint it trains, which environment_kwargs leaves out.
_CHECKPOINT_KEYS = ("processor_name_or_path", "processor_revision")


class LiberoChatEnvironment(RobotChatEnvironmentBase):
    """Native LIBERO's Panda. A turn's view is the system turn, the task, the last call (Neso's ``mcp__robot.init``
    before the first decision) rebuilt from the sampled ids that wrote it, and that call's result, so a turn carries
    one earlier answer. Each answer's span is read with the checkpoint's own processor (``processor_name_or_path`` at
    ``processor_revision``), in the tool-call syntax its family writes; its command runs until it completes or has run
    ``max_command_steps``, a ``set_gripper`` settling over ``chunk_steps``. A span that writes no command LIBERO runs,
    ``move_to`` among them, ends the episode as ``invalid_action``. Beside the base's, an episode's metrics count its
    decisions and the shares whose span parsed to a LIBERO tool call, that ran, and whose command completed before its
    step cap."""

    backend = LIBERO_BACKEND
    environment_type = LIBERO_CHAT_ENVIRONMENT
    outcome_key = LIBERO_OUTCOME_KEY
    state_layout = LIBERO_STATE_LAYOUT
    carried_answers = 1
    policy: LiberoChatPolicy

    def __init__(
        self,
        simulator_endpoints: Sequence[str] = (),
        image_store: str | None = None,
        simulator_identity: Mapping[str, Any] | None = None,
        processor_name_or_path: str | None = None,
        processor_revision: str | None = None,
        chunk_steps: int = 8,
        max_command_steps: int = 64,
        executed_steps: int | None = None,
        **kwargs,
    ):
        """``processor_name_or_path`` and ``processor_revision``: the checkpoint the engine serves, which the entry
        script sets from ``model_name_or_path``. ``executed_steps`` is refused: each command runs to its own end."""
        if executed_steps is not None:
            raise ValueError(
                f"executed_steps={executed_steps}: a LIBERO chat turn runs its command closed loop until it completes "
                "or reaches max_command_steps, so no chunk is cut. Remove executed_steps from environment_kwargs."
            )
        super().__init__(simulator_endpoints, image_store, simulator_identity, None, **kwargs)
        if processor_name_or_path is None:
            raise ValueError(
                f"{type(self).__name__} reads each answer's span with the served checkpoint's processor: give "
                "processor_name_or_path, which the entry script sets from model_name_or_path"
            )
        model_type = AutoConfig.from_pretrained(processor_name_or_path, revision=processor_revision).model_type
        if model_type not in TOOL_CALL_SYNTAXES:
            raise ValueError(
                f"{processor_name_or_path} is a {model_type} checkpoint; a LIBERO chat policy is one of "
                f"{sorted(TOOL_CALL_SYNTAXES)}, whose tool-call syntax the spans are read in"
            )
        self.tool_call_syntax = TOOL_CALL_SYNTAXES[model_type]
        self.processor = AutoProcessor.from_pretrained(processor_name_or_path, revision=processor_revision)
        self.chunk_steps, self.max_command_steps = chunk_steps, max_command_steps
        self.policy = self.build_policy(self.frames)
        self.system_prompt = LIBERO_CHAT_SYSTEM_PROMPT

    @classmethod
    def resolve_checkpoint_kwargs(
        cls, model_name_or_path: str, revision: str | None, environment_kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The processor of the checkpoint the run trains, which the engine serves. Raises on one ``environment_kwargs``
        names."""
        named = [key for key in _CHECKPOINT_KEYS if key in environment_kwargs]
        if named:
            raise ValueError(
                f"environment_kwargs.{named[0]} is the trained checkpoint's own (model_name_or_path, model_revision): "
                "the spans are read with the processor the engine serves. Remove it from environment_kwargs."
            )
        return {"processor_name_or_path": model_name_or_path, "processor_revision": revision}

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(camera for _, camera in LIBERO_CHAT_CAMERAS)

    @property
    def session_state_keys(self) -> tuple[str, ...]:
        return LIBERO_STATE_KEYS

    @property
    def history(self) -> int:
        return 0

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        outcome = trajectory.info.get(self.outcome_key)
        if outcome is not None:
            decisions, ran = outcome["decisions"], outcome["ran"]
            metrics["episode/decisions"] = float(decisions)
            metrics["episode/parsed_decision_frac"] = outcome["parsed"] / decisions if decisions else 0.0
            metrics["episode/ran_decision_frac"] = ran / decisions if decisions else 0.0
            metrics["episode/completed_command_frac"] = outcome["completed"] / ran if ran else 0.0
        return metrics

    def build_policy(self, images: ImageStore, processor: Any = None) -> LiberoChatPolicy:
        """Over ``images``; ``processor`` stands in for the environment's own, which reads the spans otherwise."""
        return LiberoChatPolicy(
            LIBERO_CHAT_ENVIRONMENT,
            images,
            self.processor if processor is None else processor,
            self.tool_call_syntax,
            chunk_steps=self.chunk_steps,
            max_command_steps=self.max_command_steps,
        )

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """The system turn, the task, the call the latest result answers and that result, the trajectory's last tool
        turn: the decision's prompt as :meth:`LiberoChatPolicy.prepare` writes it."""
        view = super().observation_view(messages)
        result = max(index for index, message in enumerate(view) if message.role == "tool")
        spans = [message.token_ids or () for message in view[:result] if message.role == "assistant"]
        return [view[0], view[1], Message.from_dict(self.policy.last_call_message(spans)), view[result]]

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """The base's grade, its outcome adding the decisions, those whose span parsed to a LIBERO tool call (a
        ``move_to`` among them), those that ran and the commands that completed."""
        grade = super()._grade_episode(trajectory, context)
        live = self._live[trajectory.info["episode_id"]]
        spans = [decision.output.token_ids or () for decision in live.decisions]
        trajectory.info[self.outcome_key].update(
            decisions=len(live.decisions),
            parsed=sum(find_tool_command(self.processor, span, self.tool_call_syntax) is not None for span in spans),
            ran=sum(decision.output.valid for decision in live.decisions),
            completed=sum(outcome["outcome"] == "completed" for outcome in live.controller_outcomes),
        )
        return grade

    def _engine_answer(self, action: str, context: dict[str, Any] | None) -> dict[str, Any]:
        """The sampled span and its log-probabilities. Raises on a turn whose ids, or log-probabilities aligned with
        them, the engine did not return: the span is read from the ids, and a capture failure is no policy's answer."""
        context = context or {}
        span, logprobs = context.get("token_ids"), context.get("token_logprobs")
        if span is None or logprobs is None:
            raise ValueError(
                "the engine returned a turn without its sampled ids or without log-probabilities aligned with them, "
                "from which a LIBERO chat turn reads its span; serve Halo's vLLM image, whose rollout requests return "
                "both (train_on_sampled_tokens: true)"
            )
        return {"span_ids": tuple(span), "token_logprobs": tuple(logprobs)}
