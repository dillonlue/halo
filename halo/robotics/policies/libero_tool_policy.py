"""A policy on native LIBERO that answers each decision with a tool-call span: the shared LIBERO payload in, the span
read back into a :class:`ToolCommand` that :class:`ToolCommandExecution` runs one step at a time, and the decision
recorded with its span and every action the executor sent."""

from collections.abc import Mapping
from typing import Any

from halo.robotics.artifacts import ImageStore
from halo.robotics.libero import LIBERO_GRIPPER_INDEX, LIBERO_SETTLED_GRIPPER_COMMAND
from halo.robotics.policies.chat_policy import ToolCallSyntax
from halo.robotics.policies.libero_policy import LiberoPolicyBase
from halo.robotics.policies.libero_tool_commands import ToolCommand, find_tool_command
from halo.robotics.policies.libero_tool_executor import (
    LIBERO_TOOL_EXECUTOR,
    ToolCommandExecution,
    reject_unexecutable_command,
)
from halo.robotics.policies.policy_base import CONTROLLED_ACTIONS, DecisionContext, PreparedDecision
from halo.robotics.schema import PolicyFingerprints, PolicyOutput


class LiberoToolCommandPolicy(LiberoPolicyBase):
    """A tool-call policy bound to native LIBERO. A worker answers each decision's LIBERO payload with ``span_ids``, the
    span it drew through its turn end, and ``token_logprobs``, each token's log-probability under the distribution it
    was drawn from (0 for a span a script writes). ``processor`` and ``syntax`` read the span back into a command, which
    runs closed loop until it completes or reaches ``max_command_steps``, a gripper command settling over
    ``chunk_steps``; a cap of one chunk or less is refused, as a gripper command needs a chunk of steady gap to
    complete. ``embodiment_adapter`` is how the model reads LIBERO; the record adds the executor's rule and both step
    counts."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        processor: Any,
        syntax: ToolCallSyntax,
        *,
        embodiment_adapter: Mapping[str, Any],
        fingerprints: PolicyFingerprints | None = None,
        chunk_steps: int,
        max_command_steps: int,
        grasp_lift_m: float = 0.0,
    ):
        if max_command_steps <= chunk_steps:
            raise ValueError(
                f"LiberoToolCommandPolicy caps a command at {max_command_steps} steps, within one {chunk_steps}-step "
                "chunk, and a set_gripper needs a chunk of steady gap after the fingers stop to complete; give "
                "max_command_steps above chunk_steps"
            )
        executor = {"rule": LIBERO_TOOL_EXECUTOR, "chunk_steps": chunk_steps, "max_command_steps": max_command_steps}
        if grasp_lift_m:
            executor["grasp_lift_m"] = grasp_lift_m
        super().__init__(policy_id, images, embodiment_adapter={**embodiment_adapter, "tool_executor": executor})
        self.processor, self.syntax = processor, syntax
        self.fingerprints = fingerprints
        self.chunk_steps, self.max_command_steps = chunk_steps, max_command_steps
        self.grasp_lift_m = grasp_lift_m

    def read_command(self, raw: Mapping[str, Any]) -> ToolCommand:
        """The command ``raw``'s span writes. Raises when it writes none native LIBERO executes: no single valid call
        ending at its turn end (:func:`find_tool_command`), or a call :func:`reject_unexecutable_command` refuses."""
        command = find_tool_command(self.processor, raw["span_ids"], self.syntax)
        if command is None:
            raise ValueError(
                f"the span {self._text(raw)!r} writes no reasoning sentence and single LIBERO tool call ending at its "
                "turn end"
            )
        reject_unexecutable_command(command)
        return command

    def build_step_controller(
        self, prepared: PreparedDecision, raw: dict[str, Any], context: DecisionContext
    ) -> ToolCommandExecution | None:
        """The execution of ``raw``'s command from the decision's observation, a ``move_by`` keeping the gripper command
        the last step ran (the settle steps' open before the first); None for a span that writes no command LIBERO
        executes, which ``interpret`` records as invalid."""
        try:
            command = self.read_command(raw)
        except ValueError:
            return None
        previous = context.previous_action
        return ToolCommandExecution(
            command,
            context.observations[-1].state,
            gripper_command=LIBERO_SETTLED_GRIPPER_COMMAND if previous is None else previous[LIBERO_GRIPPER_INDEX],
            chunk_steps=self.chunk_steps,
            max_steps=self.max_command_steps,
            grasp_lift_m=self.grasp_lift_m,
        )

    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput:
        """The span's text, ids and log-probabilities with, for a command LIBERO executes, the actions its execution ran
        (``raw[CONTROLLED_ACTIONS]``); a span that writes no such command is invalid, naming why, and runs nothing."""
        try:
            self.read_command(raw)
            error = None
        except ValueError as refusal:
            error = str(refusal)
        actions = raw.get(CONTROLLED_ACTIONS, ()) if error is None else ()
        return PolicyOutput(
            policy_id=self.policy_id,
            policy_version=policy_version,
            action_chunk=tuple(tuple(float(value) for value in action) for action in actions),
            sampling=sampling,
            valid=error is None,
            error=error,
            text=self._text(raw),
            token_ids=tuple(int(token) for token in raw["span_ids"]),
            token_logprobs=tuple(float(value) for value in raw["token_logprobs"]),
            fingerprints=self.fingerprints,
        )

    def _text(self, raw: Mapping[str, Any]) -> str:
        return self.processor.tokenizer.decode(list(raw["span_ids"]), skip_special_tokens=False)
