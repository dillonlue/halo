"""The versioned records a robot episode is stored as, from the episode spec to the trajectory, and their JSON codec.

A record serializes inside an envelope that names its type and the oldest schema version declaring every field it
writes; a reader accepts its own major version at an equal or older minor and raises on anything else. Every record
checks its own invariants on construction, so a trajectory that loads is internally consistent."""

import functools
import math
import types
from collections.abc import Sequence
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from typing import Any, ClassVar, Literal, Union, get_args, get_origin, get_type_hints

from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeKind

SCHEMA_VERSION = (1, 5)
# Every field up to this version is written whatever it holds, so a record is never written at an older one. A field a
# later minor adds is written only when it differs from its default, so a record that sets none keeps 1.2's bytes.
_ALWAYS_WRITTEN_VERSION = (1, 2)
# The field metadata key naming the version that added a field to a record older than it; a record type added after
# 1.2 names its own version in the class attribute ``added_in``.
_SINCE = "since"
# The field metadata key mapping each value a later version added to a field's ``Literal`` to that version.
_VALUES_SINCE = "values_since"
SHA256_HEX_LENGTH = 64

# A primitive is one scripted command run from a restored state: it records the executor's actions and no decision, and
# succeeds at its command rather than the task.
TrajectorySource = Literal["demonstration", "recovery_demonstration", "policy_rollout", "primitive"]
# The sources a successful record is required for: a demonstration that failed is not a demonstration.
_DEMONSTRATION_SOURCES = frozenset({"demonstration", "recovery_demonstration"})
FeedbackMode = Literal["rule", "vlm", "self", "oracle"]
TerminationReason = Literal[
    "success", "horizon", "invalid_action", "policy_error", "worker_failure", "aborted", "demonstration_end"
]
TensorDtype = Literal["float32", "float64"]
# The likelihood a policy output carries: token log-probabilities, a Gaussian sample's densities, a flow-matching
# path's transition densities, a command span's tokens with the path it conditioned, or none, as a mean or noise-free
# decode records.
TraceKind = Literal["categorical", "gaussian", "flow_sde", "command_flow", "deterministic"]
# Why a policy stopped carrying its command and sampled another: a correction arrived, the command ran its step cap,
# completed, or stalled.
ReplanReason = Literal["feedback", "step_cap", "completed", "stalled"]


def _require_sha256(owner: str, value: str) -> None:
    if len(value) != SHA256_HEX_LENGTH or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{owner} needs a lowercase sha256 hex digest, got {value!r}")


def _require_finite(owner: str, values: Sequence[float]) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{owner} holds a non-finite value: {list(values)}")


def _added_in(version: tuple[int, int]) -> Any:
    """A field schema ``version`` adds to a record that existed before it: None by default, and written only when
    set."""
    return field(default=None, metadata={_SINCE: version})


@dataclass(frozen=True)
class ImageRef:
    """One camera frame, named by the sha256 of its pixels (see :func:`halo.robotics.artifacts.pixel_digest`)."""

    digest: str
    camera: str
    height: int
    width: int
    channels: int = 3

    def __post_init__(self):
        _require_sha256("ImageRef.digest", self.digest)
        if min(self.height, self.width, self.channels) < 1:
            raise ValueError(f"ImageRef {self.camera!r} has an empty shape {self.height}x{self.width}x{self.channels}")


@dataclass(frozen=True)
class TensorRef:
    """A stored tensor, named by the sha256 of its dtype, shape and little-endian bytes (see
    :func:`halo.robotics.artifacts.tensor_digest`)."""

    added_in: ClassVar[tuple[int, int]] = (1, 3)
    digest: str
    dtype: TensorDtype
    shape: tuple[int, ...]

    def __post_init__(self):
        _require_sha256("TensorRef.digest", self.digest)
        if any(size < 0 for size in self.shape):
            raise ValueError(f"TensorRef {self.digest} has a negative dimension in its shape {list(self.shape)}")


@dataclass(frozen=True)
class RobotObservation:
    """What the policy is shown before step ``step_index``: camera frames, named state vectors in the simulator's own
    frames and order, and the task instruction."""

    step_index: int
    images: tuple[ImageRef, ...]
    state: dict[str, tuple[float, ...]]
    instruction: str
    sim_time: float | None = None

    def __post_init__(self):
        cameras = [image.camera for image in self.images]
        if len(set(cameras)) != len(cameras):
            raise ValueError(f"RobotObservation at step {self.step_index} repeats a camera: {cameras}")
        for name, vector in self.state.items():
            _require_finite(f"RobotObservation.state[{name!r}]", vector)

    def image(self, camera: str) -> ImageRef:
        for image in self.images:
            if image.camera == camera:
                return image
        raise KeyError(f"no {camera!r} frame at step {self.step_index}; cameras: {[i.camera for i in self.images]}")


@dataclass(frozen=True)
class ActionComponent:
    """A contiguous slice ``[start, stop)`` of the action vector and what one unit of it means physically."""

    name: str
    start: int
    stop: int
    frame: str
    scale: float
    unit: str


@dataclass(frozen=True)
class ActionSpec:
    """The action vector a simulator executes: its components cover ``[0, dim)`` in order, and ``low``/``high`` bound
    every element."""

    name: str
    dim: int
    components: tuple[ActionComponent, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]
    control_frequency_hz: float

    def __post_init__(self):
        cursor = 0
        for component in self.components:
            if component.start != cursor or component.stop <= component.start:
                raise ValueError(
                    f"ActionSpec {self.name!r}: component {component.name!r} spans [{component.start}, "
                    f"{component.stop}) where [{cursor}, ...) was expected; components must tile the vector in order"
                )
            cursor = component.stop
        if cursor != self.dim or len(self.low) != self.dim or len(self.high) != self.dim:
            raise ValueError(
                f"ActionSpec {self.name!r}: dim {self.dim}, components end at {cursor}, bounds have "
                f"{len(self.low)}/{len(self.high)} entries; all four must agree"
            )
        if any(lo > hi for lo, hi in zip(self.low, self.high, strict=True)):
            raise ValueError(f"ActionSpec {self.name!r}: a low bound exceeds its high bound")
        if self.control_frequency_hz <= 0:
            raise ValueError(f"ActionSpec {self.name!r}: control_frequency_hz must be positive")

    def component(self, name: str) -> ActionComponent:
        for component in self.components:
            if component.name == name:
                return component
        raise KeyError(f"ActionSpec {self.name!r} has no component {name!r}")

    def validate_action(self, action: Sequence[float]) -> tuple[float, ...]:
        """``action`` as a tuple of floats; raises on a wrong length, a non-finite value or a value out of bounds."""
        values = tuple(float(v) for v in action)
        if len(values) != self.dim:
            raise ValueError(f"{self.name} expects {self.dim} values per action, got {len(values)}")
        _require_finite(f"{self.name} action", values)
        outside = [
            i for i, (v, lo, hi) in enumerate(zip(values, self.low, self.high, strict=True)) if not lo <= v <= hi
        ]
        if outside:
            raise ValueError(f"{self.name} action is out of bounds at indices {outside}: {list(values)}")
        return values


@dataclass(frozen=True)
class EpisodeSpec:
    """Everything a simulator needs to start one episode the same way twice. ``scene`` carries the simulator's own
    scene description (RoboCasa's ``ep_meta``) when an exact scene is to be rebuilt instead of sampled from the seed;
    a recorded demonstration has a scene and no seed. ``expected_scene`` pins entries the start must resolve to
    (RoboCasa's ``layout_id`` and ``style_id``), and a start that resolves another value is refused.
    ``expected_initial_state_digest`` pins the start digest (:attr:`RobotTrajectory.initial_state_digest`) the start
    must reach."""

    episode_id: str
    task: str
    scene_split: str
    seed: int | None
    horizon: int
    cameras: tuple[str, ...]
    image_height: int
    image_width: int
    scene: dict[str, Any] | None = None
    expected_scene: dict[str, Any] | None = None
    expected_initial_state_digest: str | None = _added_in((1, 3))

    def __post_init__(self):
        if self.expected_initial_state_digest is not None:
            _require_sha256(
                f"EpisodeSpec {self.episode_id!r} expected_initial_state_digest", self.expected_initial_state_digest
            )
        if self.horizon < 1:
            raise ValueError(f"EpisodeSpec {self.episode_id!r}: horizon must be at least 1, got {self.horizon}")
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError(f"EpisodeSpec {self.episode_id!r}: cameras must be non-empty and distinct")
        if self.seed is None and self.scene is None:
            raise ValueError(f"EpisodeSpec {self.episode_id!r}: needs a seed to draw a scene, or the scene itself")


@dataclass(frozen=True)
class PolicyFingerprints:
    """What a policy sampled with beyond its version, each named by a sha256: the checkpoint's weights, the processor
    that built its inputs, and the statistics that normalize its actions and state. A trainer that loads other files
    would rescore another policy than the one that sampled."""

    added_in: ClassVar[tuple[int, int]] = (1, 3)
    checkpoint: str
    processor: str
    normalization: str

    def __post_init__(self):
        for spec in fields(self):
            _require_sha256(f"PolicyFingerprints.{spec.name}", getattr(self, spec.name))


@dataclass(frozen=True)
class FlowSdeTraceRecord:
    """The denoising path one flow-matching decision sampled, stored as one row of a
    :class:`halo.robotics.policies.distributions.flow_sde.FlowSdeTrace` for a trainer to rescore. Every tensor is
    float32. ``states`` holds x_0 .. x_K, ``[K + 1, chunk, width]``: x_0 is the initial noise and x_K the normalized
    chunk. ``times`` holds tau at each state, from noise (1) to action (0), and ``diffusion`` the noise scale g_k of
    each of the K transitions. ``log_densities`` holds the behavior policy's log-density of each transition, summed
    over the whole latent; the ``zero`` schedule draws no noise and records none. The first ``action_dim`` entries of
    the latent's last axis are the policy's action and the rest pad it. ``schedule_fingerprint`` is the sampling
    schedule's :attr:`~halo.robotics.policies.distributions.flow_sde_schedule.FlowSdeSchedule.fingerprint`."""

    added_in: ClassVar[tuple[int, int]] = (1, 3)
    schedule_kind: FlowSdeKind
    schedule_fingerprint: str
    states: TensorRef
    times: TensorRef
    diffusion: TensorRef
    log_densities: TensorRef | None
    action_dim: int

    def __post_init__(self):
        _require_sha256("FlowSdeTraceRecord.schedule_fingerprint", self.schedule_fingerprint)
        owner = f"FlowSdeTraceRecord ({self.schedule_kind} schedule {self.schedule_fingerprint})"
        if self.states.dtype != "float32" or len(self.states.shape) != 3 or self.states.shape[0] < 2:
            raise ValueError(
                f"{owner}: states are float32 [K + 1, chunk, width] with K >= 1, got {self.states.dtype} "
                f"{list(self.states.shape)}"
            )
        if (self.log_densities is None) != (self.schedule_kind == "zero"):
            raise ValueError(
                f"{owner}: the zero schedule draws no noise and records no log_densities; every other schedule "
                "records one per transition"
            )
        expected = {"times": (self.num_steps + 1,), "diffusion": (self.num_steps,), "log_densities": (self.num_steps,)}
        wrong = {
            name: list(ref.shape)
            for name, shape in expected.items()
            if (ref := getattr(self, name)) is not None and ref.shape != shape
        }
        if wrong:
            raise ValueError(
                f"{owner}: {self.num_steps} transitions take times [{self.num_steps + 1}] and diffusion and "
                f"log_densities [{self.num_steps}], got {wrong}"
            )
        other_dtypes = {ref.dtype for ref in self.tensor_refs()} - {"float32"}
        if other_dtypes:
            raise ValueError(f"{owner}: every tensor of a trace is float32, got {sorted(other_dtypes)}")
        if not 1 <= self.action_dim <= self.latent_shape[-1]:
            raise ValueError(
                f"{owner}: action_dim {self.action_dim} lies outside the latent width {self.latent_shape[-1]}"
            )

    @property
    def num_steps(self) -> int:
        """K, the number of denoising transitions."""
        return self.states.shape[0] - 1

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """``(chunk, width)``, the shape of one denoising state."""
        return self.states.shape[1:]

    def tensor_refs(self) -> list[TensorRef]:
        return [ref for ref in (self.states, self.times, self.diffusion, self.log_densities) if ref is not None]


@dataclass(frozen=True)
class PolicyOutput:
    """One policy call: the predicted action chunk in :class:`ActionSpec` order, the sampling settings, and what a
    trainer needs to recompute its likelihood. Token policies fill ``token_ids``/``token_logprobs``. Gaussian policies
    fill ``policy_actions``, the chunk as sampled in the policy's own action space (a denormalization need not be
    invertible), and ``action_log_probs``, the log-density of each of its elements. Flow-matching policies fill
    ``flow_trace``. An output holds the fields of one of these traces at most, but for a command span's: its tokens
    beside the flow path sampled under ``command``, the tool call the span parsed to (``{"reasoning", "name",
    "arguments"}``). :attr:`trace_kind` names the likelihood an output carries. ``fingerprints`` names the files the
    policy sampled with: any output may carry it, and a flow-matching one must. ``valid`` is False when the output
    could not be decoded into an action, with the reason in ``error``."""

    policy_id: str
    policy_version: int
    action_chunk: tuple[tuple[float, ...], ...]
    sampling: dict[str, Any]
    valid: bool = True
    error: str | None = None
    text: str | None = None
    token_ids: tuple[int, ...] | None = None
    token_logprobs: tuple[float, ...] | None = None
    action_log_probs: tuple[tuple[float, ...], ...] | None = None
    policy_actions: tuple[tuple[float, ...], ...] | None = None
    flow_trace: FlowSdeTraceRecord | None = _added_in((1, 3))
    fingerprints: PolicyFingerprints | None = _added_in((1, 3))
    command: dict[str, Any] | None = _added_in((1, 4))

    def __post_init__(self):
        if self.valid == bool(self.error):
            raise ValueError("PolicyOutput: an invalid output names its error, and a valid one has none")
        if self.valid and not self.action_chunk:
            raise ValueError("PolicyOutput: a valid output predicts at least one action")
        token_counts = [None if v is None else len(v) for v in (self.token_ids, self.token_logprobs)]
        if token_counts[0] != token_counts[1]:
            raise ValueError(
                f"PolicyOutput: token_ids and token_logprobs are recorded together and match in length, got "
                f"{token_counts[0]} sampled tokens and {token_counts[1]} log-probabilities"
            )
        shape = [len(row) for row in self.action_chunk]
        for name in ("action_log_probs", "policy_actions"):
            value = getattr(self, name)
            if value is not None and [len(row) for row in value] != shape:
                raise ValueError(f"PolicyOutput: {name} must have the shape of action_chunk")
        traces = (("token_ids", "token_logprobs"), ("action_log_probs", "policy_actions"), ("flow_trace",))
        held = [[name for name in trace if getattr(self, name) is not None] for trace in traces]
        tokens, gaussian, flow = map(bool, held)
        if tokens + gaussian + flow > 1 and not (tokens and flow and not gaussian and self.command is not None):
            raise ValueError(
                f"PolicyOutput holds fields of more than one sampling trace, {[names for names in held if names]}; "
                "an output records the trace of the one distribution it sampled from, or a command span's tokens "
                "beside the flow path sampled under the command it parsed to"
            )
        if self.command is not None and not (tokens and flow):
            raise ValueError(
                "PolicyOutput: a command is the tool call a sampled span parsed to, recorded beside the span's tokens "
                "and the flow path sampled under it"
            )
        if self.flow_trace is not None:
            if self.fingerprints is None:
                raise ValueError(
                    "PolicyOutput: a flow-matching output names the checkpoint, processor and normalization it "
                    "sampled with in fingerprints"
                )
            positions = self.flow_trace.latent_shape[0]
            if len(self.action_chunk) > positions:
                raise ValueError(
                    f"PolicyOutput: {len(self.action_chunk)} actions cannot decode from a flow latent of {positions} "
                    "positions"
                )

    @property
    def trace_kind(self) -> TraceKind:
        """The likelihood the output carries for a policy-gradient update. ``deterministic`` carries none: a mean
        decode records none, and neither does a flow path sampled under the ``zero`` schedule, so a command span
        beside such a path carries its tokens' alone, ``categorical``."""
        stochastic_path = self.flow_trace is not None and self.flow_trace.log_densities is not None
        if self.token_logprobs is not None:
            return "command_flow" if stochastic_path else "categorical"
        if self.action_log_probs is not None:
            return "gaussian"
        if stochastic_path:
            return "flow_sde"
        return "deterministic"


@dataclass(frozen=True)
class FeedbackEvent:
    """A corrective instruction shown to the policy, with where it came from. ``privileged`` marks feedback that read
    simulator state the policy cannot observe; ``oracle`` feedback always does. Feedback is never a reward."""

    feedback_index: int
    mode: FeedbackMode
    trigger: str
    text: str
    source: str
    issued_at_step: int
    observed_steps: tuple[int, ...]
    privileged: bool
    subtask: str | None = None

    def __post_init__(self):
        if self.mode == "oracle" and not self.privileged:
            raise ValueError("FeedbackEvent: oracle feedback reads simulator state, so it must be marked privileged")
        if any(step > self.issued_at_step for step in self.observed_steps):
            raise ValueError(
                f"FeedbackEvent {self.feedback_index}: observed steps {list(self.observed_steps)} lie after the step "
                f"it was issued at ({self.issued_at_step})"
            )


@dataclass(frozen=True)
class PolicyDecision:
    """A policy call made before step ``step_index``. ``conditioning_digest`` hashes the exact model input, and
    ``prompt_token_ids`` keeps the rendered prompt of a token policy, so training can check that it re-renders the same
    input. The first ``executed_steps`` actions of the chunk were executed. ``command_from`` names the earlier decision
    whose command span this one re-encodes on its own observation, sampling no token of its own, and
    ``replan_reason`` why a decision that samples a span ended the command in force before it."""

    decision_index: int
    step_index: int
    conditioning_digest: str
    output: PolicyOutput
    executed_steps: int
    feedback_indices: tuple[int, ...] = ()
    prompt_token_ids: tuple[int, ...] | None = None
    command_from: int | None = _added_in((1, 4))
    replan_reason: ReplanReason | None = _added_in((1, 4))

    def __post_init__(self):
        _require_sha256(f"PolicyDecision {self.decision_index} conditioning_digest", self.conditioning_digest)
        limit = len(self.output.action_chunk)
        if not 0 <= self.executed_steps <= limit:
            raise ValueError(
                f"PolicyDecision {self.decision_index}: executed {self.executed_steps} steps of a {limit}-action chunk"
            )
        if self.replan_reason is not None and self.output.token_ids is None:
            raise ValueError(
                f"PolicyDecision {self.decision_index}: replan_reason {self.replan_reason!r} names why a decision "
                "sampled a new command span, and this one sampled none"
            )
        if self.command_from is not None and (
            not 0 <= self.command_from < self.decision_index or self.output.token_ids is not None
        ):
            raise ValueError(
                f"PolicyDecision {self.decision_index}: re-encodes the command of decision {self.command_from}; a "
                "decision carries the command an earlier decision sampled, and samples no token of its own"
            )


@dataclass(frozen=True)
class RobotTransition:
    """Step ``step_index``: the observation before it, the action executed, and what the simulator reported after it.
    A demonstration step has no decision; a policy step names the decision and the offset of its action in the chunk.
    ``reward_terms`` are reward components only; feedback is recorded separately."""

    step_index: int
    observation: RobotObservation
    executed_action: tuple[float, ...]
    success: bool
    reward_terms: dict[str, float]
    decision_index: int | None = None
    chunk_offset: int | None = None

    def __post_init__(self):
        if self.observation.step_index != self.step_index:
            raise ValueError(
                f"RobotTransition {self.step_index} carries the observation of step {self.observation.step_index}"
            )
        if (self.decision_index is None) != (self.chunk_offset is None):
            raise ValueError(f"RobotTransition {self.step_index}: decision_index and chunk_offset are set together")
        _require_finite(f"RobotTransition {self.step_index} reward_terms", list(self.reward_terms.values()))


@dataclass(frozen=True)
class Termination:
    reason: TerminationReason
    step_index: int
    detail: str | None = None


@dataclass(frozen=True)
class RobotTrajectory:
    """One episode. ``success`` is the simulator's own success check after the last step; a demonstration source
    is accepted only when it succeeded. ``initial_state_digest`` is the start digest the simulator server reported for
    the state the episode started from (RoboCasa hashes the float64 ``[time, qpos, qvel]``), not the digest a state
    snapshot reports, which hashes another vector. It must be the one the episode spec pins, if it pins one."""

    trajectory_id: str
    source: TrajectorySource = field(metadata={_VALUES_SINCE: {"primitive": (1, 5)}})
    episode: EpisodeSpec
    action_spec: ActionSpec
    transitions: tuple[RobotTransition, ...]
    final_observation: RobotObservation | None
    termination: Termination
    success: bool
    decisions: tuple[PolicyDecision, ...] = ()
    feedback: tuple[FeedbackEvent, ...] = ()
    initial_state_digest: str | None = None
    provenance: dict[str, Any] | None = None

    def __post_init__(self):
        owner = f"RobotTrajectory {self.trajectory_id!r}"
        if self.initial_state_digest is not None:
            _require_sha256(f"{owner} initial_state_digest", self.initial_state_digest)
        pinned = self.episode.expected_initial_state_digest
        if pinned is not None and self.initial_state_digest != pinned:
            raise ValueError(
                f"{owner}: started from the state {self.initial_state_digest}, not the {pinned} its episode spec pins"
            )
        if [t.step_index for t in self.transitions] != list(range(len(self.transitions))):
            raise ValueError(f"{owner}: transitions must be numbered 0..n-1 in order")
        if len(self.transitions) > self.episode.horizon:
            raise ValueError(f"{owner}: {len(self.transitions)} steps exceed the horizon {self.episode.horizon}")
        for transition in self.transitions:
            self.action_spec.validate_action(transition.executed_action)
        last_success = self.transitions[-1].success if self.transitions else False
        if self.success != last_success:
            raise ValueError(f"{owner}: success={self.success} but the last step reported success={last_success}")
        if self.source in _DEMONSTRATION_SOURCES and not self.success:
            raise ValueError(f"{owner}: a {self.source} must succeed; record a failed episode as a policy_rollout")
        if (self.termination.reason == "success") != self.success and self.source == "policy_rollout":
            raise ValueError(f"{owner}: termination {self.termination.reason!r} disagrees with success={self.success}")
        self._check_decisions(owner)
        self._check_feedback(owner)

    def _check_decisions(self, owner: str) -> None:
        if self.source != "policy_rollout":
            if self.decisions or any(t.decision_index is not None for t in self.transitions):
                raise ValueError(f"{owner}: a {self.source} records no policy decisions")
            return
        if [d.decision_index for d in self.decisions] != list(range(len(self.decisions))):
            raise ValueError(f"{owner}: decisions must be numbered 0..n-1 in order")
        executed: dict[int, list[int]] = {d.decision_index: [] for d in self.decisions}
        for transition in self.transitions:
            if transition.decision_index not in executed or transition.chunk_offset is None:
                raise ValueError(f"{owner}: step {transition.step_index} names no recorded decision")
            decision = self.decisions[transition.decision_index]
            # Offset k runs at step_index + k: a decision dated later than its first action would see later feedback.
            if transition.step_index != decision.step_index + transition.chunk_offset:
                raise ValueError(
                    f"{owner}: step {transition.step_index} runs offset {transition.chunk_offset} of decision "
                    f"{decision.decision_index}, which was made before step {decision.step_index}"
                )
            executed[transition.decision_index].append(transition.chunk_offset)
        for decision in self.decisions:
            offsets = executed[decision.decision_index]
            if offsets != list(range(decision.executed_steps)):
                raise ValueError(
                    f"{owner}: decision {decision.decision_index} executed chunk offsets {offsets}, expected "
                    f"0..{decision.executed_steps - 1}"
                )
        self._check_commands(owner)

    def _check_commands(self, owner: str) -> None:
        """Every decision after a command span and before the next span either samples one, naming why it ended the
        command in force, or re-encodes that command, naming the decision that sampled it in ``command_from``."""
        latest = None
        for decision in self.decisions:
            output, where = decision.output, f"{owner}: decision {decision.decision_index}"
            in_force = "no command is in force" if latest is None else f"decision {latest}'s command is in force"
            if output.token_ids is not None:
                if (decision.replan_reason is None) != (latest is None):
                    raise ValueError(
                        f"{where} samples a span with replan_reason {decision.replan_reason!r} where {in_force}: a "
                        "span sampled while a command is in force names why it ended that command, and no other does"
                    )
                latest = decision.decision_index if output.command is not None else None
            elif decision.command_from is None and latest is not None and output.flow_trace is not None:
                raise ValueError(
                    f"{where} samples a path but no span and names no command in command_from, where {in_force}: "
                    "a decision carrying the command names the decision that sampled it"
                )
            elif decision.command_from is not None and decision.command_from != latest:
                raise ValueError(
                    f"{where} re-encodes the command of decision {decision.command_from}, where {in_force}: a "
                    "decision carries the latest command an earlier decision sampled"
                )

    def _check_feedback(self, owner: str) -> None:
        if [f.feedback_index for f in self.feedback] != list(range(len(self.feedback))):
            raise ValueError(f"{owner}: feedback events must be numbered 0..n-1 in order")
        for decision in self.decisions:
            for index in decision.feedback_indices:
                if not 0 <= index < len(self.feedback) or self.feedback[index].issued_at_step > decision.step_index:
                    raise ValueError(
                        f"{owner}: decision {decision.decision_index} conditions on feedback {index}, which was not "
                        "issued before it"
                    )

    def image_refs(self) -> list[ImageRef]:
        observations = [t.observation for t in self.transitions]
        if self.final_observation is not None:
            observations.append(self.final_observation)
        return [image for observation in observations for image in observation.images]

    def tensor_refs(self) -> list[TensorRef]:
        return [
            ref for d in self.decisions if d.output.flow_trace is not None for ref in d.output.flow_trace.tensor_refs()
        ]


def _version_text(version: tuple[int, int]) -> str:
    return f"{version[0]}.{version[1]}"


@functools.cache
def _field_types(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _optional_item(annotation: Any, path: str) -> Any:
    """The ``X`` of an ``X | None`` annotation; raises on any other union."""
    args = get_args(annotation)
    options = [arg for arg in args if arg is not type(None)]
    if len(options) != 1 or len(options) == len(args):
        raise TypeError(f"{path}: only `X | None` unions are supported, got {annotation}")
    return options[0]


def _item_annotation(annotation: Any, index: int) -> Any:
    """What item ``index`` of a ``tuple`` annotation declares; ``Any`` for any other annotation."""
    if get_origin(annotation) is not tuple:
        return Any
    args = get_args(annotation)
    if args[1:] == (Ellipsis,):
        return args[0]
    return args[index] if index < len(args) else Any


def _validate_scalar(annotation: Any, value: Any, path: str) -> Any:
    """``value`` checked against a ``Literal``, ``bool``, ``int``, ``float`` or ``str`` annotation, the check the writer
    and the reader share; an integer in a ``float`` field is returned as a float. Raises on another type, a value
    outside the ``Literal`` or a non-finite number."""
    if get_origin(annotation) is Literal:
        if value not in get_args(annotation):
            raise ValueError(f"{path}: {value!r} is not one of {list(get_args(annotation))}")
        return value
    if annotation is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{path}: expected a boolean, got {value!r}")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{path}: expected an integer, got {value!r}")
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{path}: expected a number, got {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"{path}: {value} cannot be stored; records hold finite numbers only")
        return float(value)
    if annotation is str:
        if not isinstance(value, str):
            raise TypeError(f"{path}: expected a string, got {value!r}")
        return value
    raise TypeError(f"{path}: unsupported annotation {annotation}")


def _encode(value: Any, path: str, annotation: Any, versions: set[tuple[int, int]]) -> Any:
    """``value`` as JSON builtins, checked against ``annotation`` with the checks :func:`_decode` makes, so whatever is
    written reads back; under ``Any`` any JSON value passes. A ``float`` field holding an integer is written as a
    float, as the reader returns it, so a record read back writes the same bytes whether its producer passed ``20`` or
    ``20.0``. A field added after 1.2 is left out while it holds its default, and ``versions`` gains the version that
    added each field and record type written."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        item = _optional_item(annotation, path)
        return None if value is None else _encode(value, path, item, versions)
    if isinstance(annotation, type) and is_dataclass(annotation):
        if type(value) is not annotation:
            raise TypeError(f"{path}: expected a {annotation.__name__}, got {type(value).__name__}")
        hints = _field_types(annotation)
        versions.add(getattr(annotation, "added_in", _ALWAYS_WRITTEN_VERSION))
        encoded = {}
        for spec in fields(value):
            item = getattr(value, spec.name)
            if _SINCE in spec.metadata:
                if item == spec.default:
                    continue
                versions.add(spec.metadata[_SINCE])
            values_since = spec.metadata.get(_VALUES_SINCE)
            if values_since is not None and item in values_since:
                versions.add(values_since[item])
            encoded[spec.name] = _encode(item, f"{path}.{spec.name}", hints[spec.name], versions)
        return encoded
    if origin is dict or (annotation is Any and isinstance(value, dict)):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected an object, got {type(value).__name__}")
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{path}: JSON object keys must be strings, got {sorted(map(repr, value))}")
        item_type = get_args(annotation)[1] if origin is dict else Any
        return {key: _encode(item, f"{path}[{key!r}]", item_type, versions) for key, item in value.items()}
    if origin is tuple or (annotation is Any and isinstance(value, tuple | list)):
        if not isinstance(value, tuple | list):
            raise TypeError(f"{path}: expected an array, got {type(value).__name__}")
        args = get_args(annotation)
        if origin is tuple and args[1:] != (Ellipsis,) and len(args) != len(value):
            raise ValueError(f"{path}: expected {len(args)} items, got {len(value)}")
        return [
            _encode(item, f"{path}[{i}]", _item_annotation(annotation, i), versions) for i, item in enumerate(value)
        ]
    if annotation is not Any:
        return _validate_scalar(annotation, value, path)
    if isinstance(value, float):
        return _validate_scalar(float, value, path)
    if value is None or isinstance(value, bool | int | str):
        return value
    raise TypeError(f"{path}: {type(value).__name__} is not a schema value; convert it to a builtin first")


def _decode(annotation: Any, value: Any, path: str, version: tuple[int, int]) -> Any:
    """``value`` as an ``annotation``, read from a record whose envelope says schema ``version``; raises on a value of
    the wrong type, and on a field or record type newer than ``version``, which no writer of it would hold."""
    origin = get_origin(annotation)
    if annotation is Any:
        _encode(value, path, Any, set())
        return value
    if origin in (Union, types.UnionType):
        item = _optional_item(annotation, path)
        return None if value is None else _decode(item, value, path, version)
    if origin is tuple:
        if not isinstance(value, list):
            raise TypeError(f"{path}: expected an array, got {type(value).__name__}")
        args = get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(args[0], item, f"{path}[{i}]", version) for i, item in enumerate(value))
        if len(args) != len(value):
            raise ValueError(f"{path}: expected {len(args)} items, got {len(value)}")
        return tuple(
            _decode(arg, item, f"{path}[{i}]", version) for i, (arg, item) in enumerate(zip(args, value, strict=True))
        )
    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected an object, got {type(value).__name__}")
        _, item_type = get_args(annotation)
        return {key: _decode(item_type, item, f"{path}[{key!r}]", version) for key, item in value.items()}
    if isinstance(annotation, type) and is_dataclass(annotation):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected an object for {annotation.__name__}, got {type(value).__name__}")
        declared = {f.name: f for f in fields(annotation)}
        unknown = sorted(set(value) - set(declared))
        if unknown:
            raise ValueError(f"{path}: {annotation.__name__} has no fields {unknown}")
        needed = max(
            [getattr(annotation, "added_in", version)]
            + [spec.metadata[_SINCE] for name, spec in declared.items() if name in value and _SINCE in spec.metadata]
            + [
                spec.metadata[_VALUES_SINCE][value[name]]
                for name, spec in declared.items()
                if isinstance(value.get(name), str) and value[name] in spec.metadata.get(_VALUES_SINCE, {})
            ]
        )
        if needed > version:
            raise ValueError(
                f"{path}: this {annotation.__name__} needs schema {_version_text(needed)}, but its record says "
                f"schema_version {_version_text(version)}, which no writer gives it; the file was edited, so write "
                "the record again with to_json_dict"
            )
        hints = _field_types(annotation)
        kwargs = {}
        for name, spec in declared.items():
            if name in value:
                kwargs[name] = _decode(hints[name], value[name], f"{path}.{name}", version)
            elif spec.default is MISSING and spec.default_factory is MISSING:
                raise ValueError(f"{path}: {annotation.__name__} is missing the required field {name!r}")
        return annotation(**kwargs)
    return _validate_scalar(annotation, value, path)


def to_json_dict(record: Any) -> dict[str, Any]:
    """``record`` in its versioned envelope ``{"schema_version", "type", "data"}``, every value a JSON builtin, at the
    oldest version that declares every field it writes (1.2 at the least), so a record that sets no field a later
    version added keeps the bytes 1.2 wrote and older readers read it. Raises on any value :func:`from_json_dict` would
    refuse, such as a float in an ``int`` field, an integer in a ``bool`` field, a string outside a ``Literal`` or a
    non-finite number."""
    if not is_dataclass(record) or isinstance(record, type):
        raise TypeError(f"to_json_dict takes a schema record, got {type(record).__name__}")
    name = type(record).__name__
    versions = {_ALWAYS_WRITTEN_VERSION}
    data = _encode(record, name, type(record), versions)
    return {"schema_version": _version_text(max(versions)), "type": name, "data": data}


def validate_schema_version(text: Any) -> tuple[int, int]:
    """Raises unless ``text`` is a ``"major.minor"`` this reader understands: its own major at an equal or older
    minor. Returns it as ``(major, minor)``."""
    try:
        major, minor = (int(part) for part in str(text).split("."))
    except ValueError as error:
        raise ValueError(f"schema_version {text!r} is not 'major.minor'") from error
    if major != SCHEMA_VERSION[0] or minor > SCHEMA_VERSION[1]:
        raise ValueError(
            f"schema_version {text} cannot be read by schema {_version_text(SCHEMA_VERSION)}; records are read only "
            "by the same major version at an equal or newer minor. Upgrade Halo to read it."
        )
    return major, minor


def from_json_dict[T](cls: type[T], payload: Any) -> T:
    """The ``cls`` record held in ``payload``'s envelope; raises on another type, an unreadable version, an unknown or
    missing field, a field newer than the envelope's version, or a value of the wrong type."""
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "type", "data"}:
        raise ValueError("a record envelope has exactly the keys 'schema_version', 'type' and 'data'")
    if payload["type"] != cls.__name__:
        raise ValueError(f"the envelope holds a {payload['type']!r}, not a {cls.__name__!r}")
    version = validate_schema_version(payload["schema_version"])
    return _decode(cls, payload["data"], cls.__name__, version)
