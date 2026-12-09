"""One closed-loop RoboCasa episode, the same for evaluation, collection and RL: decide, execute the first actions of
the chunk, record, until native success, the horizon or an output the policy cannot turn into actions. Every decision
keeps the digest of its exact input, its prompt ids, the sampled output with its policy version and sampling
settings, and every step the observation before it and the action executed."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from halo.robotics.policies.policy_base import DecisionContext, RobotPolicyBase
from halo.robotics.rollouts.policy_workers import PolicyWorkerBase
from halo.robotics.schema import (
    ActionSpec,
    EpisodeSpec,
    FeedbackEvent,
    PolicyDecision,
    PolicyOutput,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    Termination,
)
from halo.robotics.simulation.client import SimulatorClient, SimulatorSession, StepBatch
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool

# Asked before each decision with the episode's client and session, the observations so far (the current one last),
# the decisions so far and the index the next feedback event takes; returns the event to show now, or None.
FeedbackHook = Callable[
    [SimulatorClient, SimulatorSession, Sequence[RobotObservation], Sequence[PolicyDecision], int],
    Awaitable[FeedbackEvent | None],
]


@dataclass(frozen=True)
class RolloutSettings:
    """``executed_steps`` of each predicted chunk run before the policy decides again (all of them when None).
    ``max_policy_lag`` refuses an answer from weights older than the newest version minus the lag. An output that
    does not decode into actions ends the episode as ``invalid_action``, recorded with its reason."""

    sampling: dict[str, Any] = field(default_factory=lambda: {"temperature": 1.0})
    executed_steps: int | None = None
    max_policy_lag: int | None = None
    history: int = 0


class StalePolicyError(RuntimeError):
    """The worker answered from weights older than the rollout accepts."""


def _engine_prompt_ids(raw: dict[str, Any]) -> tuple[int, ...] | None:
    ids = raw.get("prompt_token_ids")
    return tuple(ids) if ids is not None else None


def _settings_record(settings: RolloutSettings) -> dict[str, Any]:
    return {
        "sampling": settings.sampling,
        "executed_steps": settings.executed_steps,
        "max_policy_lag": settings.max_policy_lag,
        "history": settings.history,
    }


def reject_unread_feedback(policy_class: type[RobotPolicyBase]) -> None:
    """Raises for a policy class whose ``feedback_shown`` is 0: its input holds no correction, so a feedback hook's
    corrections would reach the trajectory and never the model."""
    if not policy_class.feedback_shown:
        raise ValueError(
            f"{policy_class.__name__} does not read feedback: its feedback_shown is 0, as its prepare writes no "
            "correction into the model's input, so a feedback hook's corrections would be recorded beside rollouts "
            "they never conditioned. Run it without a feedback hook, or with a policy class that declares "
            "feedback_shown, such as ChatPolicy."
        )


async def execute_decision(
    client: SimulatorClient,
    session: SimulatorSession,
    output: PolicyOutput,
    spec: ActionSpec,
    executed_steps: int | None,
    decision_index: int,
    observation: RobotObservation,
) -> tuple[list[RobotTransition], StepBatch]:
    """Run the first ``executed_steps`` actions of a valid output's chunk (all of them when None), clipped to ``spec``,
    from ``observation``: the transitions, each holding the observation before its step, and the simulator's answer."""
    chunk = np.asarray(output.action_chunk, dtype=np.float64)
    planned = len(chunk) if executed_steps is None else min(executed_steps, len(chunk))
    batch = await client.step(
        session,
        np.clip(chunk[:planned], spec.low, spec.high),
        request_id=f"{session.session_id}-{decision_index}",
        policy_version=output.policy_version,
    )
    transitions = []
    for offset, result in enumerate(batch.steps):
        transitions.append(
            RobotTransition(
                step_index=result.step_index,
                observation=observation,
                executed_action=result.executed_action,
                success=result.success,
                reward_terms={"task_success": float(result.success)},
                decision_index=decision_index,
                chunk_offset=offset,
            )
        )
        observation = result.observation
    return transitions, batch


async def run_policy_episode(
    client: SimulatorClient,
    session: SimulatorSession,
    policy: RobotPolicyBase,
    worker: PolicyWorkerBase,
    settings: RolloutSettings,
    *,
    simulator_identity: dict[str, Any],
    newest_policy_version: Callable[[], int] | None = None,
    feedback_hook: FeedbackHook | None = None,
) -> RobotTrajectory:
    """One episode on ``session``; the trajectory's provenance records ``simulator_identity``, the identity of the
    simulator the session runs on, and the worker's ``numerics`` as ``inference`` where it declares them. Each
    decision's context holds, and its ``feedback_indices`` list, the corrections the policy's class shows
    (:meth:`RobotPolicyBase.resolve_shown_feedback`). Raises before the hook's first call for a ``feedback_hook`` the
    policy does not read."""
    if feedback_hook is not None:
        reject_unread_feedback(type(policy))
    spec = policy.action_spec
    observations: list[RobotObservation] = [session.observation]
    transitions: list[RobotTransition] = []
    decisions: list[PolicyDecision] = []
    outputs: list[PolicyOutput] = []
    feedback: list[FeedbackEvent] = []
    termination: Termination | None = None
    instruction = session.observation.instruction

    while termination is None:
        step = len(transitions)
        if feedback_hook is not None and (
            event := await feedback_hook(client, session, observations, decisions, len(feedback))
        ):
            feedback.append(event)
        shown, corrections = type(policy).resolve_shown_feedback(feedback)
        context = DecisionContext(
            instruction=instruction,
            observations=tuple(observations[-(settings.history + 1) :]),
            previous_outputs=tuple(outputs),
            feedback=corrections,
            previous_action=transitions[-1].executed_action if transitions else None,
        )
        prepared = policy.prepare(context)
        raw, version = await worker.act(prepared.payload, settings.sampling)
        if newest_policy_version is not None and settings.max_policy_lag is not None:
            newest = newest_policy_version()
            if version < newest - settings.max_policy_lag:
                raise StalePolicyError(f"decision at step {step} came from version {version}, newest is {newest}")
        output = policy.interpret(prepared, raw, policy_version=version, sampling=settings.sampling)
        outputs.append(output)
        if not output.valid:
            termination = Termination("invalid_action", max(step - 1, 0), output.error)
            decisions.append(
                PolicyDecision(
                    decision_index=len(decisions),
                    step_index=step,
                    conditioning_digest=prepared.digest,
                    output=output,
                    executed_steps=0,
                    feedback_indices=shown,
                    prompt_token_ids=prepared.prompt_token_ids or _engine_prompt_ids(raw),
                )
            )
            break
        executed, batch = await execute_decision(
            client, session, output, spec, settings.executed_steps, len(decisions), observations[-1]
        )
        transitions.extend(executed)
        observations.extend(result.observation for result in batch.steps)
        decisions.append(
            PolicyDecision(
                decision_index=len(decisions),
                step_index=step,
                conditioning_digest=prepared.digest,
                output=output,
                executed_steps=len(batch.steps),
                feedback_indices=shown,
                prompt_token_ids=prepared.prompt_token_ids or _engine_prompt_ids(raw),
            )
        )
        if batch.done:
            termination = batch.termination
    success = bool(transitions and transitions[-1].success)
    return RobotTrajectory(
        trajectory_id=f"{session.episode.episode_id}-{uuid.uuid4().hex[:8]}",
        source="policy_rollout",
        episode=session.episode,
        action_spec=spec,
        transitions=tuple(transitions),
        final_observation=observations[-1],
        termination=termination,
        success=success,
        decisions=tuple(decisions),
        feedback=tuple(feedback),
        initial_state_digest=session.initial_state_digest,
        provenance={
            "policy_id": policy.policy_id,
            "scene": session.scene,
            "settings": _settings_record(settings),
            "simulator": simulator_identity,
            "simulator_host": session.simulator_host,
            "embodiment_adapter": policy.embodiment_adapter,
            **({} if worker.numerics is None else {"inference": worker.numerics}),
        },
    )


async def collect_rollouts(
    pool: SimulatorWorkerPool,
    specs: Sequence[EpisodeSpec],
    policy: RobotPolicyBase,
    worker: PolicyWorkerBase,
    settings: RolloutSettings,
    *,
    max_in_flight: int | None = None,
    **episode_kwargs: Any,
) -> list[RobotTrajectory]:
    """Runs every spec through the started pool, at most ``max_in_flight`` at once (the pool's capacity when None), in
    spec order of the result. Raises before any session opens for a ``feedback_hook`` the policy does not read."""
    if episode_kwargs.get("feedback_hook") is not None:
        reject_unread_feedback(type(policy))
    identity = pool.require_server_info()["identity"]
    limit = asyncio.Semaphore(max_in_flight or pool.capacity)

    async def one(spec: EpisodeSpec) -> RobotTrajectory:
        async with limit:
            return await pool.run_episode(
                spec,
                lambda client, session: run_policy_episode(
                    client, session, policy, worker, settings, simulator_identity=identity, **episode_kwargs
                ),
            )

    return list(await asyncio.gather(*(one(spec) for spec in specs)))
