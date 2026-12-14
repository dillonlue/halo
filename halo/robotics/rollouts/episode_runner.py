"""One closed-loop RoboCasa or native LIBERO episode, the same for evaluation, collection and RL: decide, execute the
first actions of the chunk (or each action a step controller chooses), record, until native success, the horizon or
an output the policy cannot turn into actions; and a teacher's collection, which stores its successful episodes alone.
Every decision keeps the digest of its exact input, its prompt ids, the output with its policy version and sampling
settings, and every step the observation before it and the action executed."""

import asyncio
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.policies.policy_base import CONTROLLED_ACTIONS, DecisionContext, RobotPolicyBase, StepControllerBase
from halo.robotics.rollouts.decision_draws import DECISION_DRAWS_VERSION, DecisionKey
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
from halo.robotics.simulation.client import SimulatorClient, SimulatorSession, SimulatorStep, StepBatch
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


@dataclass(frozen=True)
class TeacherCollection:
    """A teacher's collection: every episode it ran, in spec order, the successful ones written to its store."""

    trajectories: tuple[RobotTrajectory, ...]

    @property
    def success_rate(self) -> float:
        return sum(trajectory.success for trajectory in self.trajectories) / len(self.trajectories)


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


def _draws_record(worker: PolicyWorkerBase, sampling: dict[str, Any], rollout_index: int) -> dict[str, Any]:
    """The provenance entry naming what seeded a rollout's keyed draws, empty where its worker keys none."""
    seed = worker.resolve_draw_seed(sampling)
    if seed is None:
        return {}
    version = "flow-decision/1" if getattr(worker, "original_flow_noise", False) else DECISION_DRAWS_VERSION
    return {"draws": {"version": version, "seed": seed, "rollout_index": rollout_index}}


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


def reject_cut_controlled_decisions(policy_class: type[RobotPolicyBase], settings: RolloutSettings) -> None:
    """Raises for ``executed_steps`` beside a policy class that overrides ``build_step_controller``: its controllers
    choose how many actions a decision runs, which a cut would override."""
    if (
        settings.executed_steps is not None
        and policy_class.build_step_controller is not RobotPolicyBase.build_step_controller
    ):
        raise ValueError(
            f"{policy_class.__name__} runs its decisions under step controllers, which choose how many actions run; "
            f"RolloutSettings.executed_steps {settings.executed_steps} would cut them. Give None"
        )


def _transition(
    result: SimulatorStep, observation: RobotObservation, decision_index: int, offset: int
) -> RobotTransition:
    return RobotTransition(
        step_index=result.step_index,
        observation=observation,
        executed_action=result.executed_action,
        success=result.success,
        reward_terms={"task_success": float(result.success)},
        decision_index=decision_index,
        chunk_offset=offset,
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
        transitions.append(_transition(result, observation, decision_index, offset))
        observation = result.observation
    return transitions, batch


async def execute_controlled_decision(
    client: SimulatorClient,
    session: SimulatorSession,
    controller: StepControllerBase,
    spec: ActionSpec,
    decision_index: int,
    observation: RobotObservation,
    policy_version: int,
) -> tuple[list[RobotTransition], StepBatch]:
    """Run one step at a time from ``observation`` the action ``controller`` chooses from the observation before it,
    clipped to ``spec``, until the controller ends or the episode does: the transitions, at chunk offsets from 0, and
    every step as one batch, done when the episode ended. Raises when the controller chooses no action at all."""
    transitions: list[RobotTransition] = []
    steps: list[SimulatorStep] = []
    batch: StepBatch | None = None
    while (batch is None or not batch.done) and (action := controller.next_action(observation)) is not None:
        batch = await client.step(
            session,
            np.clip(np.asarray(action, dtype=np.float64), spec.low, spec.high)[None],
            request_id=f"{session.session_id}-{decision_index}-{len(steps)}",
            policy_version=policy_version,
        )
        (result,) = batch.steps
        transitions.append(_transition(result, observation, decision_index, len(steps)))
        steps.append(result)
        observation = result.observation
    if batch is None:
        raise ValueError(
            f"{type(controller).__name__} chose no action for decision {decision_index}; a step controller runs at "
            "least one step, or the episode would decide again from the same observation"
        )
    return transitions, replace(batch, steps=tuple(steps))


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
    rollout_index: int = 0,
) -> RobotTrajectory:
    """One episode on ``session``, run as rollout ``rollout_index`` of its episode: each decision reaches the worker
    under the :class:`DecisionKey` of the episode id, that index and its own. The trajectory's provenance records
    ``simulator_identity``, the identity of the simulator the session runs on, the worker's ``numerics`` as
    ``inference`` where it declares them, as ``draws`` the derivation version, seed and rollout index its keyed draws
    came from where the worker keys any, and as ``step_controller_outcomes`` how each controlled decision's controller
    ended (None when the episode ended first). Each decision's context holds, and its ``feedback_indices`` list, the
    corrections the policy's class shows (:meth:`RobotPolicyBase.resolve_shown_feedback`). Raises before the hook's
    first call for a ``feedback_hook`` the policy does not read, and before the first decision for ``executed_steps``
    beside a policy that runs step controllers."""
    if feedback_hook is not None:
        reject_unread_feedback(type(policy))
    reject_cut_controlled_decisions(type(policy), settings)
    spec = policy.action_spec
    observations: list[RobotObservation] = [session.observation]
    transitions: list[RobotTransition] = []
    decisions: list[PolicyDecision] = []
    outputs: list[PolicyOutput] = []
    feedback: list[FeedbackEvent] = []
    controller_outcomes: list[dict[str, Any]] = []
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
            decision_observations=tuple(observations[decision.step_index] for decision in decisions),
        )
        prepared = policy.prepare(context)
        key = DecisionKey(session.episode.episode_id, rollout_index, len(decisions))
        raw, version = await worker.act(prepared.payload, settings.sampling, key)
        if newest_policy_version is not None and settings.max_policy_lag is not None:
            newest = newest_policy_version()
            if version < newest - settings.max_policy_lag:
                raise StalePolicyError(f"decision at step {step} came from version {version}, newest is {newest}")
        controller = policy.build_step_controller(prepared, raw, context)
        if controller is not None:
            executed, batch = await execute_controlled_decision(
                client, session, controller, spec, len(decisions), observations[-1], version
            )
            controller_outcomes.append({"decision_index": len(decisions), "outcome": controller.outcome})
            raw = {**raw, CONTROLLED_ACTIONS: tuple(transition.executed_action for transition in executed)}
        output = policy.interpret(prepared, raw, policy_version=version, sampling=settings.sampling)
        outputs.append(output)
        if not output.valid:
            if controller is not None:
                raise ValueError(
                    f"{type(policy).__name__} ran decision {len(decisions)} under a step controller, then read it as "
                    f"invalid ({output.error}); a policy builds a controller only for a decision it can act on"
                )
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
                    command_from=prepared.command_from,
                    replan_reason=prepared.replan_reason,
                )
            )
            break
        if controller is None:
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
                command_from=prepared.command_from,
                replan_reason=prepared.replan_reason,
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
            **_draws_record(worker, settings.sampling, rollout_index),
            **({"step_controller_outcomes": controller_outcomes} if controller_outcomes else {}),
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
    on_trajectory: Callable[[RobotTrajectory], None] | None = None,
    **episode_kwargs: Any,
) -> list[RobotTrajectory]:
    """Runs every spec through the started pool, at most ``max_in_flight`` at once (the pool's capacity when None), in
    spec order of the result; ``on_trajectory`` sees each episode as it finishes. The ``k``-th spec of an episode id
    runs as that episode's rollout ``k``, which keys its decisions, so a rerun of the same specs keys every decision
    alike whatever order the episodes finish in. Raises before any session opens for a ``feedback_hook`` the policy
    does not read, and for ``executed_steps`` beside a policy that runs step controllers."""
    if episode_kwargs.get("feedback_hook") is not None:
        reject_unread_feedback(type(policy))
    reject_cut_controlled_decisions(type(policy), settings)
    identity = pool.require_server_info()["identity"]
    limit = asyncio.Semaphore(max_in_flight or pool.capacity)
    rollouts_of: Counter[str] = Counter()
    rollout_indices = []
    for spec in specs:
        rollout_indices.append(rollouts_of[spec.episode_id])
        rollouts_of[spec.episode_id] += 1

    async def one(spec: EpisodeSpec, rollout_index: int) -> RobotTrajectory:
        async with limit:
            trajectory = await pool.run_episode(
                spec,
                lambda client, session: run_policy_episode(
                    client,
                    session,
                    policy,
                    worker,
                    settings,
                    simulator_identity=identity,
                    rollout_index=rollout_index,
                    **episode_kwargs,
                ),
            )
        if on_trajectory is not None:
            on_trajectory(trajectory)
        return trajectory

    return list(await asyncio.gather(*(one(spec, index) for spec, index in zip(specs, rollout_indices, strict=True))))


async def collect_teacher_trajectories(
    pool: SimulatorWorkerPool,
    specs: Sequence[EpisodeSpec],
    policy: RobotPolicyBase,
    worker: PolicyWorkerBase,
    settings: RolloutSettings,
    store: TrajectoryStore,
    **collect_kwargs: Any,
) -> TeacherCollection:
    """Runs every spec as :func:`collect_rollouts` does and writes each episode that succeeded into ``store`` as it
    finishes: a teacher's trajectories, whose executed actions SFT trains on. Returns every episode with the success
    rate over the failed ones the store never holds. Raises on no specs."""
    if not specs:
        raise ValueError("collect_teacher_trajectories runs at least one episode spec")

    def store_success(trajectory: RobotTrajectory) -> None:
        if trajectory.success:
            store.write(trajectory)

    trajectories = await collect_rollouts(
        pool, specs, policy, worker, settings, on_trajectory=store_success, **collect_kwargs
    )
    return TeacherCollection(tuple(trajectories))
