"""A simulator as an environmental GRPO environment for a chat VLM policy: one simulator session per episode, each turn
one decision that shows the current frames as ``image_url`` parts, answered as the embodiment's chat policy reads it and
run as that policy runs a decision, and the finished episode scored with :func:`episode_reward`'s terms. RoboCasa's
answers are action tokens or robot tool calls; native LIBERO's live in ``libero_chat_environment.py``."""

import asyncio
import itertools
import json
import logging
import shutil
import tempfile
import time
import uuid
from abc import abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import aiohttp
import numpy as np

from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import EnvStep, Message, StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.robotics.artifacts import ImageStore
from halo.robotics.evaluation.cohorts import EvaluationCohort
from halo.robotics.policies.chat_policy import (
    ActionFormat,
    ChatPolicy,
    ChatPromptFormat,
    ChatPromptVersion,
    ToolCallSyntax,
)
from halo.robotics.policies.policy_base import CONTROLLED_ACTIONS, DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.rl.episode_rewards import EPISODE_REWARD_TERMS, episode_reward
from halo.robotics.robocasa import ROBOCASA_BACKEND, ROBOCASA_CAMERAS, ROBOCASA_STATE_KEYS, ROBOCASA_STATE_LAYOUT
from halo.robotics.rollouts.episode_runner import execute_controlled_decision, execute_decision
from halo.robotics.rollouts.policy_loading import resolve_chat_prompt_version
from halo.robotics.schema import (
    EpisodeSpec,
    ImageRef,
    PolicyDecision,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    Termination,
    from_json_dict,
    to_json_dict,
)
from halo.robotics.simulation.backend import SimulatorBackend
from halo.robotics.simulation.client import SimulatorBusy, SimulatorClient, SimulatorSession

logger = logging.getLogger(__name__)

ROBOCASA_CHAT_ENVIRONMENT = "robocasa_chat"
# The context column holding a row's EpisodeSpec as its JSON envelope (a cohort entry).
EPISODE_CONTEXT_KEY = "episode"
# A finished RoboCasa episode's outcome on its trajectory info; the live record it is read off never leaves the actor.
ROBOCASA_OUTCOME_KEY = "robocasa"
# The task-success term is the grade's objective, priced by the run's ``environment`` reward term.
_OBJECTIVE_TERM = "task_success"
# The engine reports no weight version, so every decision records this one.
_ENGINE_POLICY_VERSION = 0
_OPENED_KEY = "_robot_chat_opened"
# A full server answers busy with Retry-After: 1.
_BUSY_RETRY_S = 1.0


@dataclass
class _LiveEpisode:
    """One episode's open session, the robot record it grows and the stored frames it holds; held by episode id inside
    the actor. ``context`` is the input ``prepared`` was built from."""

    client: SimulatorClient
    session: SimulatorSession
    context: DecisionContext
    prepared: PreparedDecision
    observations: list[RobotObservation]
    frames: set[ImageRef]
    transitions: list[RobotTransition] = field(default_factory=list)
    decisions: list[PolicyDecision] = field(default_factory=list)
    controller_outcomes: list[dict[str, Any]] = field(default_factory=list)
    termination: Termination | None = None


def cohort_prompt_rows(cohort: EvaluationCohort) -> list[dict[str, str]]:
    """One prompt row per episode of ``cohort``: its task as the prompt, its spec as the ``episode`` context column."""
    return [{"prompt": spec.task, EPISODE_CONTEXT_KEY: json.dumps(to_json_dict(spec))} for spec in cohort.episodes]


def engine_answer(action: str, context: dict[str, Any] | None) -> dict[str, Any]:
    """A turn's answer as :meth:`ChatPolicy.interpret` reads it: the text, the calls the server's tool parser returned,
    and the sampled ids with their log-probabilities where the engine returned both."""
    context = context or {}
    answer: dict[str, Any] = {
        "text": action,
        "tool_calls": [call["function"] for call in context.get("tool_calls") or []],
    }
    if context.get("token_ids") is not None and context.get("token_logprobs") is not None:
        answer.update(token_ids=context["token_ids"], token_logprobs=context["token_logprobs"])
    return answer


class RobotChatEnvironmentBase(AsyncEnvironmentBase):
    """The view is Markovian: the engine reads what the latest decision's prompt holds and no earlier frame, so rows are
    per turn. A row's ``episode`` context names the start state, so a generation group shares one scene. A turn runs
    as the closed-loop runner runs a decision: under the step controller the policy builds for it, or as the chunk it
    decodes to. An answer that decodes into no actions ends the episode, as the runner ends it.

    A subclass names its simulator ``backend``, the ``environment_type`` it registers as, the ``outcome_key`` its
    finished trajectories carry their outcome under and the ``state_layout`` its sessions report; it builds its policy,
    reads an engine answer as that policy's ``interpret`` takes it and writes the view. ``carried_answers`` is how many
    earlier answers a turn's view shows."""

    rewrites_history_in_view = True
    SHAPING_COMPONENTS = tuple(name for name in EPISODE_REWARD_TERMS if name != _OBJECTIVE_TERM)
    backend: ClassVar[SimulatorBackend]
    environment_type: ClassVar[str]
    outcome_key: ClassVar[str]
    state_layout: ClassVar[tuple[tuple[str, int], ...]]
    carried_answers: ClassVar[int] = 0
    policy: RobotPolicyBase
    compatible_simulator: Mapping[str, Any] | None = None

    def __init__(
        self,
        simulator_endpoints: Sequence[str] = (),
        image_store: str | None = None,
        simulator_identity: Mapping[str, Any] | None = None,
        executed_steps: int | None = None,
        shaping_weights: Mapping[str, float] | None = None,
        request_timeout_s: float = 300.0,
        session_wait_s: float = 600.0,
        **kwargs,
    ):
        """``simulator_endpoints``: the servers sessions open on; ``image_store``: the directory under which this
        instance keeps its live episodes' frames (``frames``), in a directory of its own; ``simulator_identity``: the
        simulator the cohort was frozen against, which every server must run; ``executed_steps``: actions of each
        chunk run before the next decision (all when None); ``shaping_weights``: :func:`episode_reward` terms beside
        task success, each its own reward component."""
        super().__init__(**kwargs)
        if not simulator_endpoints or image_store is None or not simulator_identity:
            raise ValueError(
                f"{type(self).__name__} needs simulator_endpoints (the {self.backend.server_name} servers), "
                "image_store (a directory for the frames) and simulator_identity (the episode cohort's simulator, "
                "which the entry script sets from episode_cohort) in environment_kwargs"
            )
        self.simulator_identity = dict(simulator_identity)
        self.shaping_weights = dict(shaping_weights or {})
        refused = sorted(set(self.shaping_weights) - set(self.SHAPING_COMPONENTS))
        if refused:
            raise ValueError(
                f"shaping_weights names {refused}; it takes {sorted(self.SHAPING_COMPONENTS)}. Task success is the "
                "grade's objective, weighted by the run's environment reward term."
            )
        # Actors share image_store, and a frame's file is named by its pixels: a directory per instance keeps one
        # actor from deleting a frame another's episode still shows.
        self.frames = ImageStore(Path(image_store) / uuid.uuid4().hex)
        self.executed_steps = executed_steps
        self.request_timeout_s = request_timeout_s
        self.session_wait_s = session_wait_s
        self._endpoints = tuple(simulator_endpoints)
        self._endpoint_turn = itertools.count()
        self._clients: list[SimulatorClient] = []
        self._http: aiohttp.ClientSession | None = None
        self._live: dict[int, _LiveEpisode] = {}
        # How many live episodes hold each stored frame; a group's episodes share their start frames.
        self._frame_holders: Counter[ImageRef] = Counter()

    @classmethod
    def register(cls) -> None:
        """Let ``environment_type`` resolve to this class in this process. Called by the entry script, not at import,
        so a process that merely imports this module keeps the registry's built-in roster."""
        register_environment(cls.environment_type, lambda config: cls(**config))

    @classmethod
    @abstractmethod
    def resolve_checkpoint_kwargs(
        cls, model_name_or_path: str, revision: str | None, environment_kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The ``environment_kwargs`` the entry script derives from the checkpoint it trains before the first build.
        Raises on one that ``environment_kwargs`` sets otherwise."""

    @property
    @abstractmethod
    def cameras(self) -> tuple[str, ...]:
        """The cameras every decision shows, which a cohort episode must render."""

    @property
    @abstractmethod
    def session_state_keys(self) -> tuple[str, ...]:
        """The state vectors a session asks its server for."""

    @property
    @abstractmethod
    def history(self) -> int:
        """Earlier observations a decision shows before the current one."""

    @abstractmethod
    def build_policy(self, images: ImageStore, processor: Any = None) -> RobotPolicyBase:
        """The chat policy this environment decides with, over ``images``; ``processor``, where given, renders its
        prompt ids."""

    def verify_backend(self) -> None:
        """Every simulator server must answer as this backend at this client's protocol version and run the cohort's
        simulator, so no two episodes of a group run under different dynamics."""
        super().verify_backend()

        async def verify() -> None:
            async with aiohttp.ClientSession() as http:
                first, *rest = self._endpoints
                info = await self._client(first, http).verify_identity(
                    self.simulator_identity, compatible_simulator=self.compatible_simulator
                )
                await asyncio.gather(*(self._client(url, http).verify_identity(info["identity"]) for url in rest))
                self.simulator_identity = info["identity"]

        asyncio.run(verify())

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        outcome = trajectory.info.get(self.outcome_key)
        if outcome is not None:
            metrics[SOLVE_RATE_KEY] = float(outcome["success"])
            metrics["episode/robot_steps"] = float(outcome["steps"])
            metrics["episode/invalid_action"] = float(outcome["termination"] == "invalid_action")
        return metrics

    def close(self) -> None:
        live, self._live = list(self._live.values()), {}
        http, self._http = self._http, None
        if http is not None:
            self._run_or_schedule(self._close_all(live, http))
        self._frame_holders.clear()
        if self.frames.root.exists():
            shutil.rmtree(self.frames.root)
        super().close()

    def _reset_single(self, prompt, context=None) -> Trajectory:
        raise TypeError(f"{type(self).__name__} opens simulator sessions on the async path only")

    def _step_single(self, trajectory, action, context=None) -> StepOutcome:
        raise TypeError(f"{type(self).__name__} steps simulator sessions on the async path only")

    async def _reset_single_async(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        spec = self._episode_spec(context)
        client, session = await self._open_session(spec)
        frames: set[ImageRef] = set()
        self._hold_frames(frames, [session.observation])
        try:
            decision, prepared = self._prepare(session.observation.instruction, [session.observation], [], [])
        except BaseException:
            self._release_frames(frames)
            await self._close_session(client, session.session_id)
            raise
        live = _LiveEpisode(client, session, decision, prepared, [session.observation], frames)
        # A trajectory's assistant turns are the sampled ones; a prompt's own the view writes back.
        opening = [message for message in prepared.payload["messages"] if message["role"] != "assistant"]
        return self._init_trajectory(opening, context, extra_info={_OPENED_KEY: live})

    def _register_episode(self, episode_id: int, trajectory: Trajectory, context: dict[str, Any] | None) -> EnvStep:
        self._live[episode_id] = trajectory.info.pop(_OPENED_KEY)
        return super()._register_episode(episode_id, trajectory, context)

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        live = self._live[trajectory.info["episode_id"]]
        raw = self._engine_answer(action, context)
        step = len(live.transitions)
        executed: list[RobotTransition] = []
        controller = self.policy.build_step_controller(live.prepared, raw, live.context)
        if controller is not None:
            executed, batch = await execute_controlled_decision(
                live.client,
                live.session,
                controller,
                self.policy.action_spec,
                len(live.decisions),
                live.observations[-1],
                _ENGINE_POLICY_VERSION,
            )
            live.controller_outcomes.append({"decision_index": len(live.decisions), "outcome": controller.outcome})
            raw = {**raw, CONTROLLED_ACTIONS: tuple(transition.executed_action for transition in executed)}
        output = self.policy.interpret(live.prepared, raw, policy_version=_ENGINE_POLICY_VERSION, sampling={})
        if controller is not None and not output.valid:
            raise ValueError(
                f"{type(self.policy).__name__} ran decision {len(live.decisions)} under a step controller, then read "
                f"it as invalid ({output.error}); a policy builds a controller only for a decision it can act on"
            )
        done = True
        if output.valid:
            if controller is None:
                executed, batch = await execute_decision(
                    live.client,
                    live.session,
                    output,
                    self.policy.action_spec,
                    self.executed_steps,
                    len(live.decisions),
                    live.observations[-1],
                )
            stepped = [result.observation for result in batch.steps]
            self._hold_frames(live.frames, stepped)
            live.transitions.extend(executed)
            live.observations.extend(stepped)
            done, live.termination = batch.done, batch.termination
        else:
            live.termination = Termination("invalid_action", max(step - 1, 0), output.error)
        engine_prompt = tuple((context or {}).get("prompt_token_ids") or ())
        live.decisions.append(
            PolicyDecision(
                decision_index=len(live.decisions),
                step_index=step,
                conditioning_digest=live.prepared.digest,
                output=output,
                executed_steps=len(executed),
                prompt_token_ids=engine_prompt or live.prepared.prompt_token_ids,
            )
        )
        if not done:
            live.context, live.prepared = self._prepare(
                live.session.observation.instruction, live.observations, live.decisions, live.transitions
            )
            trajectory.add_message(Message.from_dict(live.prepared.payload["messages"][-1]))
        return StepOutcome(trajectory, 0.0, done, False, {})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        record = self._robot_trajectory(self._live[trajectory.info["episode_id"]])
        trajectory.info[self.outcome_key] = {
            "success": record.success,
            "steps": len(record.transitions),
            "termination": record.termination.reason,
        }
        shaping = {name: episode_reward(record, {name: weight}) for name, weight in self.shaping_weights.items()}
        return EpisodeGrade(float(record.success), shaping)

    def _release_episode(self, episode_id: int) -> None:
        """Closes the episode's session and deletes the frames no other live episode holds: the engine read them, and
        the trainer reads each turn's frames from its messages."""
        live = self._live.pop(episode_id, None)
        if live is not None:
            self._release_frames(live.frames)
            self._run_or_schedule(self._close_session(live.client, live.session.session_id))

    @abstractmethod
    def _engine_answer(self, action: str, context: dict[str, Any] | None) -> dict[str, Any]:
        """A turn's answer, the engine's text ``action`` and its ``context``, as the policy's ``interpret`` reads it."""

    def _hold_frames(self, held: set[ImageRef], observations: Sequence[RobotObservation]) -> None:
        """Adds the stored frames of ``observations`` to ``held``, an episode's set. Called right after the call that
        stored them returns, so no release in between deletes a frame another episode wrote meanwhile."""
        for observation in observations:
            for ref in observation.images:
                if ref not in held:
                    held.add(ref)
                    self._frame_holders[ref] += 1

    def _release_frames(self, held: set[ImageRef]) -> None:
        """Deletes each frame of ``held`` that no other live episode holds."""
        for ref in held:
            self._frame_holders[ref] -= 1
            if not self._frame_holders[ref]:
                del self._frame_holders[ref]
                self.frames.path(ref).unlink(missing_ok=True)

    def _episode_spec(self, context: dict[str, Any] | None) -> EpisodeSpec:
        envelope = (context or {}).get(EPISODE_CONTEXT_KEY)
        if not isinstance(envelope, str):
            raise ValueError(
                f"{type(self).__name__} reads each row's start state from its {EPISODE_CONTEXT_KEY!r} context column, "
                f"an EpisodeSpec envelope as JSON text (a cohort entry); this row holds {type(envelope).__name__}"
            )
        spec = from_json_dict(EpisodeSpec, json.loads(envelope))
        missing = sorted(set(self.cameras) - set(spec.cameras))
        if missing:
            raise ValueError(
                f"episode {spec.episode_id} renders cameras {list(spec.cameras)}, and the prompt shows {missing} too; "
                "build the cohort with the cameras the policy reads"
            )
        return spec

    def _client(self, url: str, http: aiohttp.ClientSession) -> SimulatorClient:
        # One send per start: _open_session moves past a busy server to the next instead of waiting on it.
        return SimulatorClient(
            url,
            http,
            self.frames,
            backend=self.backend,
            request_timeout_s=self.request_timeout_s,
            busy_attempts=1,
        )

    async def _open_session(self, spec: EpisodeSpec) -> tuple[SimulatorClient, SimulatorSession]:
        """On the next server round-robin with a free slot, waiting out busy servers up to ``session_wait_s``."""
        if self._http is None:
            # One connection per request: a restarted server must never be reached through a pooled socket.
            self._http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True))
            self._clients = [self._client(url, self._http) for url in self._endpoints]
        deadline = time.monotonic() + self.session_wait_s
        while True:
            for _ in self._clients:
                client = self._clients[next(self._endpoint_turn) % len(self._clients)]
                session_id = uuid.uuid4().hex
                try:
                    return client, await client.start(spec, session_id=session_id, state_keys=self.session_state_keys)
                except SimulatorBusy:
                    continue
                except BaseException:
                    # A start whose answer never arrived may hold a slot under this id.
                    await self._close_session(client, session_id)
                    raise
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"every simulator server stayed busy for {self.session_wait_s} s; serve more sessions or run "
                    "fewer concurrent rollouts"
                )
            await asyncio.sleep(_BUSY_RETRY_S)

    @staticmethod
    async def _close_session(client: SimulatorClient, session_id: str) -> None:
        try:
            await client.close(session_id)
        except Exception as error:  # a close runs as a task nobody awaits, so it logs instead of raising
            logger.warning("closing simulator session %s failed: %s", session_id, error)

    async def _close_all(self, live: list[_LiveEpisode], http: aiohttp.ClientSession) -> None:
        """The sessions first: each close is a request over ``http``."""
        try:
            await asyncio.gather(
                *(self._close_session(episode.client, episode.session.session_id) for episode in live)
            )
        finally:
            await http.close()

    def _prepare(
        self,
        instruction: str,
        observations: Sequence[RobotObservation],
        decisions: Sequence[PolicyDecision],
        transitions: Sequence[RobotTransition],
    ) -> tuple[DecisionContext, PreparedDecision]:
        """The next decision's input and the context it is built from, as the closed-loop runner builds it: the
        observations shown, the outputs so far with the observation each was decided on, and the action that ran
        last, under whose gripper command robot tool calls expand."""
        context = DecisionContext(
            instruction,
            tuple(observations[-(self.history + 1) :]),
            previous_outputs=tuple(decision.output for decision in decisions),
            previous_action=transitions[-1].executed_action if transitions else None,
            decision_observations=tuple(observations[decision.step_index] for decision in decisions),
        )
        return context, self.policy.prepare(context)

    def _robot_trajectory(self, live: _LiveEpisode) -> RobotTrajectory:
        """The episode as a ``policy_rollout`` record, its provenance the policy, scene, simulator, embodiment adapter,
        history and, for controlled decisions, how each controller ended; one the turn or token budget cut short ends
        ``aborted``."""
        transitions = tuple(live.transitions)
        return RobotTrajectory(
            trajectory_id=f"{live.session.episode.episode_id}-{live.session.session_id}",
            source="policy_rollout",
            episode=live.session.episode,
            action_spec=self.policy.action_spec,
            transitions=transitions,
            final_observation=live.observations[-1],
            termination=live.termination
            or Termination("aborted", max(len(transitions) - 1, 0), "the turn or token budget ran out"),
            success=bool(transitions and transitions[-1].success),
            decisions=tuple(live.decisions),
            initial_state_digest=live.session.initial_state_digest,
            provenance={
                "policy_id": self.policy.policy_id,
                "scene": live.session.scene,
                "settings": {"executed_steps": self.executed_steps, "history": self.history},
                "simulator": self.simulator_identity,
                "embodiment_adapter": self.policy.embodiment_adapter,
                **({"step_controller_outcomes": live.controller_outcomes} if live.controller_outcomes else {}),
            },
        )


class RoboCasaChatEnvironment(RobotChatEnvironmentBase):
    """RoboCasa's PandaOmron, each decision the system and user turns of
    :func:`~halo.robotics.policies.chat_policy.decision_messages`; the engine reads the system turn and the latest
    user turn. An answer decodes through the chat policy's codecs, action tokens from the text and robot tool calls
    from the server's parsed calls or else the text, and its first ``executed_steps`` actions run."""

    backend = ROBOCASA_BACKEND
    environment_type = ROBOCASA_CHAT_ENVIRONMENT
    outcome_key = ROBOCASA_OUTCOME_KEY
    state_layout = ROBOCASA_STATE_LAYOUT
    policy: ChatPolicy

    def __init__(
        self,
        simulator_endpoints: Sequence[str] = (),
        image_store: str | None = None,
        simulator_identity: Mapping[str, Any] | None = None,
        action_format: ActionFormat = "action_tokens",
        cameras: Sequence[str] = ROBOCASA_CAMERAS,
        state_keys: Sequence[str] = ROBOCASA_STATE_KEYS,
        actions_per_decision: int = 8,
        history: int = 0,
        bins: int = 256,
        prompt_version: ChatPromptVersion = ChatPromptFormat.prompt_version,
        executed_steps: int | None = None,
        tool_call_syntax: ToolCallSyntax = "qwen_xml",
        **kwargs,
    ):
        """``prompt_version``: how the decisions' text parts are separated, the version the checkpoint was fine-tuned
        on; the rest name the :class:`ChatPromptFormat` and tool-call syntax the SFT rows used."""
        super().__init__(simulator_endpoints, image_store, simulator_identity, executed_steps, **kwargs)
        self.prompt_format = ChatPromptFormat(
            action_format,
            tuple(cameras),
            tuple(state_keys),
            actions_per_decision,
            history,
            bins=bins,
            prompt_version=prompt_version,
        )
        self.tool_call_syntax = tool_call_syntax
        self.policy = self.build_policy(self.frames)
        self.system_prompt = self.prompt_format.system_text()

    @classmethod
    def resolve_checkpoint_kwargs(
        cls, model_name_or_path: str, revision: str | None, environment_kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The prompt version the checkpoint was fine-tuned on, which a ``prompt_version`` in ``environment_kwargs``
        must agree with."""
        return {
            "prompt_version": resolve_chat_prompt_version(model_name_or_path, environment_kwargs.get("prompt_version"))
        }

    @property
    def cameras(self) -> tuple[str, ...]:
        return self.prompt_format.cameras

    @property
    def session_state_keys(self) -> tuple[str, ...]:
        return self.policy.observed_state_keys

    @property
    def history(self) -> int:
        return self.prompt_format.history

    def build_policy(self, images: ImageStore, processor: Any = None) -> ChatPolicy:
        return ChatPolicy(
            ROBOCASA_CHAT_ENVIRONMENT,
            self.prompt_format,
            images,
            tool_call_syntax=self.tool_call_syntax,
            processor=processor,
        )

    def get_tools_schema(self) -> list[dict[str, Any]] | None:
        return list(self.policy.tools) if self.policy.tools else None

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        view = super().observation_view(messages)
        system = [m for m in view[:1] if m.role == "system"]
        return system + [next(m for m in reversed(view) if m.role == "user")]

    def _engine_answer(self, action: str, context: dict[str, Any] | None) -> dict[str, Any]:
        return engine_answer(action, context)


def decision_prompt_tokens(environment: RobotChatEnvironmentBase, processor: Any, episode: EpisodeSpec) -> int:
    """The tokens of a first decision's prompt as ``processor`` renders the view the engine reads: the system turn, the
    tools, and every camera at ``episode``'s frame size, with each state value ``-1`` and the task name standing in for
    the instruction. The view is Markovian, so this, with the environment's ``carried_answers``
    earlier answers, bounds a turn's context."""
    with tempfile.TemporaryDirectory() as root:
        frames = ImageStore(root)
        dims = dict(environment.state_layout)
        observation = RobotObservation(
            step_index=0,
            images=tuple(
                frames.put(np.zeros((episode.image_height, episode.image_width, 3), dtype=np.uint8), camera)
                for camera in environment.cameras
            ),
            state={key: (-1.0,) * dims[key] for key in environment.session_state_keys},
            instruction=episode.task,
        )
        policy = environment.build_policy(frames, processor)
        return len(policy.prepare(DecisionContext(episode.task, (observation,))).prompt_token_ids)


# Lets ``environment_type: robocasa_chat`` resolve in this process.
register_robocasa_chat_environment = RoboCasaChatEnvironment.register
