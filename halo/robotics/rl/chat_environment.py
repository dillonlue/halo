"""RoboCasa as an environmental GRPO environment for a chat VLM policy: one simulator session per episode, each turn one
decision that shows the current frames as ``image_url`` parts and is answered with action tokens or robot tool calls,
and the finished episode scored with :func:`episode_reward`'s terms."""

import asyncio
import itertools
import json
import logging
import shutil
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision
from halo.robotics.rl.episode_rewards import EPISODE_REWARD_TERMS, episode_reward
from halo.robotics.robocasa import ROBOCASA_BACKEND, ROBOCASA_CAMERAS, ROBOCASA_STATE_KEYS, ROBOCASA_STATE_LAYOUT
from halo.robotics.rollouts.episode_runner import execute_decision
from halo.robotics.schema import (
    EpisodeSpec,
    ImageRef,
    PolicyDecision,
    PolicyOutput,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    Termination,
    from_json_dict,
    to_json_dict,
)
from halo.robotics.simulation.backend import verify_action_space
from halo.robotics.simulation.client import SimulatorBusy, SimulatorClient, SimulatorSession

logger = logging.getLogger(__name__)

ROBOCASA_CHAT_ENVIRONMENT = "robocasa_chat"
# The context column holding a row's EpisodeSpec as its JSON envelope (a cohort entry).
EPISODE_CONTEXT_KEY = "episode"
# A finished episode's outcome on its trajectory info; the live record it is read off never leaves the actor.
ROBOCASA_OUTCOME_KEY = "robocasa"
# The task-success term is the grade's objective, priced by the run's ``environment`` reward term.
_OBJECTIVE_TERM = "task_success"
# The engine reports no weight version, so every decision records this one.
_ENGINE_POLICY_VERSION = 0
_OPENED_KEY = "_robocasa_opened"
# A full server answers busy with Retry-After: 1.
_BUSY_RETRY_S = 1.0


@dataclass
class _LiveEpisode:
    """One episode's open session, the robot record it grows and the stored frames it holds; held by episode id inside
    the actor."""

    client: SimulatorClient
    session: SimulatorSession
    prepared: PreparedDecision
    observations: list[RobotObservation]
    frames: set[ImageRef]
    transitions: list[RobotTransition] = field(default_factory=list)
    decisions: list[PolicyDecision] = field(default_factory=list)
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


class RoboCasaChatEnvironment(AsyncEnvironmentBase):
    """The view is Markovian: the engine reads the system turn and the latest decision's user turn, never earlier frames
    or answers. A row's ``episode`` context names the start state, so a generation group shares one scene. An answer
    that decodes into no actions ends the episode, as the closed-loop runner ends it."""

    rewrites_history_in_view = True
    SHAPING_COMPONENTS = tuple(name for name in EPISODE_REWARD_TERMS if name != _OBJECTIVE_TERM)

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
        shaping_weights: Mapping[str, float] | None = None,
        request_timeout_s: float = 300.0,
        session_wait_s: float = 600.0,
        **kwargs,
    ):
        """``simulator_endpoints``: the ``halo-robocasa`` servers sessions open on; ``image_store``: the directory under
        which this instance keeps its live episodes' frames, in a directory of its own; ``simulator_identity``: the
        simulator the cohort was frozen against, which every server must run; ``prompt_version``: how the decisions'
        text parts are separated, the version the checkpoint was fine-tuned on; ``executed_steps``: actions of each
        chunk run before the next decision (all when None); ``shaping_weights``: :func:`episode_reward` terms beside
        task success, each its own reward component."""
        super().__init__(**kwargs)
        if not simulator_endpoints or image_store is None or not simulator_identity:
            raise ValueError(
                f"{type(self).__name__} needs simulator_endpoints (the halo-robocasa servers), image_store (a "
                "directory for the frames) and simulator_identity (the episode cohort's simulator, which the entry "
                "script sets from episode_cohort) in environment_kwargs"
            )
        self.simulator_identity = dict(simulator_identity)
        self.shaping_weights = dict(shaping_weights or {})
        refused = sorted(set(self.shaping_weights) - set(self.SHAPING_COMPONENTS))
        if refused:
            raise ValueError(
                f"shaping_weights names {refused}; it takes {sorted(self.SHAPING_COMPONENTS)}. Task success is the "
                "grade's objective, weighted by the run's environment reward term."
            )
        self.prompt_format = ChatPromptFormat(
            action_format,
            tuple(cameras),
            tuple(state_keys),
            actions_per_decision,
            history,
            bins=bins,
            prompt_version=prompt_version,
        )
        # Actors share image_store, and a frame's file is named by its pixels: a directory per instance keeps one
        # actor from deleting a frame another's episode still shows.
        frames = ImageStore(Path(image_store) / uuid.uuid4().hex)
        self.policy = ChatPolicy(
            ROBOCASA_CHAT_ENVIRONMENT, self.prompt_format, frames, tool_call_syntax=tool_call_syntax
        )
        self.system_prompt = self.prompt_format.system_text()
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

    def get_tools_schema(self) -> list[dict[str, Any]] | None:
        return list(self.policy.tools) if self.policy.tools else None

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        view = super().observation_view(messages)
        system = [m for m in view[:1] if m.role == "system"]
        return system + [next(m for m in reversed(view) if m.role == "user")]

    def verify_backend(self) -> None:
        """Every simulator server must answer as ``halo-robocasa`` at this client's protocol version and run the
        cohort's simulator, so no two episodes of a group run under different dynamics."""
        super().verify_backend()

        async def verify() -> None:
            async with aiohttp.ClientSession() as http:
                await asyncio.gather(
                    *(self._client(url, http).verify_identity(self.simulator_identity) for url in self._endpoints)
                )

        asyncio.run(verify())

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        outcome = trajectory.info.get(ROBOCASA_OUTCOME_KEY)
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
        if self.policy.images.root.exists():
            shutil.rmtree(self.policy.images.root)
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
            pinned = spec.expected_initial_state_digest
            if pinned is not None and session.initial_state_digest != pinned:
                raise ValueError(
                    f"episode {spec.episode_id} started from the state {session.initial_state_digest}, not the "
                    f"{pinned} its cohort pins: these servers reset its seed to another state than the cohort was "
                    "frozen from. Freeze the cohort again against them with scripts/robocasa/build_cohort.py"
                )
            verify_action_space(ROBOCASA_BACKEND, session.action_space)
            prepared = self._prepare(session.observation.instruction, [session.observation], [], [])
        except BaseException:
            self._release_frames(frames)
            await self._close_session(client, session.session_id)
            raise
        live = _LiveEpisode(client, session, prepared, [session.observation], frames)
        return self._init_trajectory(prepared.payload["messages"], context, extra_info={_OPENED_KEY: live})

    def _register_episode(self, episode_id: int, trajectory: Trajectory, context: dict[str, Any] | None) -> EnvStep:
        self._live[episode_id] = trajectory.info.pop(_OPENED_KEY)
        return super()._register_episode(episode_id, trajectory, context)

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        live = self._live[trajectory.info["episode_id"]]
        output = self.policy.interpret(
            live.prepared, engine_answer(action, context), policy_version=_ENGINE_POLICY_VERSION, sampling={}
        )
        step = len(live.transitions)
        executed: list[RobotTransition] = []
        done = True
        if output.valid:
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
        live.decisions.append(
            PolicyDecision(
                decision_index=len(live.decisions),
                step_index=step,
                conditioning_digest=live.prepared.digest,
                output=output,
                executed_steps=len(executed),
                prompt_token_ids=tuple((context or {}).get("prompt_token_ids") or ()) or None,
            )
        )
        if not done:
            live.prepared = self._prepare(
                live.session.observation.instruction,
                live.observations,
                [d.output for d in live.decisions],
                live.transitions,
            )
            trajectory.add_message(Message.from_dict(live.prepared.payload["messages"][-1]))
        return StepOutcome(trajectory, 0.0, done, False, {})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        record = self._robot_trajectory(self._live[trajectory.info["episode_id"]])
        trajectory.info[ROBOCASA_OUTCOME_KEY] = {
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
                self.policy.images.path(ref).unlink(missing_ok=True)

    def _episode_spec(self, context: dict[str, Any] | None) -> EpisodeSpec:
        envelope = (context or {}).get(EPISODE_CONTEXT_KEY)
        if not isinstance(envelope, str):
            raise ValueError(
                f"{type(self).__name__} reads each row's start state from its {EPISODE_CONTEXT_KEY!r} context column, "
                f"an EpisodeSpec envelope as JSON text (a cohort entry); this row holds {type(envelope).__name__}"
            )
        spec = from_json_dict(EpisodeSpec, json.loads(envelope))
        missing = sorted(set(self.prompt_format.cameras) - set(spec.cameras))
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
            self.policy.images,
            server_name=ROBOCASA_BACKEND.server_name,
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
                    return client, await client.start(
                        spec, session_id=session_id, state_keys=self.policy.observed_state_keys
                    )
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
        outputs: Sequence[PolicyOutput],
        transitions: Sequence[RobotTransition],
    ) -> PreparedDecision:
        """The next decision's input, from the context the closed-loop runner builds: the observations shown, the
        outputs so far and the action that ran last, under whose gripper command robot tool calls expand."""
        shown = tuple(observations[-(self.prompt_format.history + 1) :])
        context = DecisionContext(
            instruction,
            shown,
            previous_outputs=tuple(outputs),
            previous_action=transitions[-1].executed_action if transitions else None,
        )
        return self.policy.prepare(context)

    def _robot_trajectory(self, live: _LiveEpisode) -> RobotTrajectory:
        """The episode as a ``policy_rollout`` record, its provenance the policy, scene, simulator, prompt version and
        history a rescoring reads; one the turn or token budget cut short ends ``aborted``."""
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
                "settings": {"executed_steps": self.executed_steps, "history": self.prompt_format.history},
                "simulator": self.simulator_identity,
                "embodiment_adapter": self.policy.embodiment_adapter,
            },
        )


def decision_prompt_tokens(environment: RoboCasaChatEnvironment, processor: Any, episode: EpisodeSpec) -> int:
    """The tokens of one decision's prompt as ``processor`` renders the view the engine reads: the system turn, the
    tools, and a user turn showing every camera at ``episode``'s frame size, with each state value at its widest
    (``-1``) and the task name standing in for the instruction. The view is Markovian, so this is a turn's whole
    context."""
    with tempfile.TemporaryDirectory() as root:
        frames = ImageStore(root)
        dims = dict(ROBOCASA_STATE_LAYOUT)
        observation = RobotObservation(
            step_index=0,
            images=tuple(
                frames.put(np.zeros((episode.image_height, episode.image_width, 3), dtype=np.uint8), camera)
                for camera in environment.prompt_format.cameras
            ),
            state={key: (-1.0,) * dims[key] for key in environment.policy.observed_state_keys},
            instruction=episode.task,
        )
        policy = ChatPolicy(
            ROBOCASA_CHAT_ENVIRONMENT,
            environment.prompt_format,
            frames,
            tool_call_syntax=environment.policy.tool_call_syntax,
            processor=processor,
        )
        return len(policy.prepare(DecisionContext(episode.task, (observation,))).prompt_token_ids)


def register_robocasa_chat_environment() -> None:
    """Let ``environment_type: robocasa_chat`` resolve in this process. Called by the entry script, not at import, so
    a process that merely imports this module keeps the registry's built-in roster."""
    register_environment(ROBOCASA_CHAT_ENVIRONMENT, lambda config: RoboCasaChatEnvironment(**config))
