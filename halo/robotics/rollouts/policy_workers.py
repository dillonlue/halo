"""Policy inference workers: a model on one device that answers prepared decisions in batches. Concurrent episodes
submit one decision each, named by its key; the worker gathers what arrives within ``batch_window_s`` (up to
``max_batch``) into one forward. Every answer carries the policy version that produced it."""

import asyncio
import base64
import io
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from PIL import Image

from halo.robotics.policies.chat_policy import ToolCallSyntax
from halo.robotics.policies.distributions.flow_sde import sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.distributions.row_draws import draw_normal
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertPolicy, SampledSpans
from halo.robotics.policies.flow_expert.conditioning import SPAN_IDS_INPUT, SPAN_LENGTHS_INPUT
from halo.robotics.policies.gem4.processing import build_gem4_batch
from halo.robotics.policies.gem4.provenance import gem4_numerics
from halo.robotics.policies.libero_tool_commands import find_tool_command
from halo.robotics.rollouts.decision_draws import (
    DecisionKey,
    DrawStream,
    build_decision_generators,
    original_flow_generators,
    require_decision_keys,
)

logger = logging.getLogger(__name__)

# The one sampling setting of a flow-matching decision: its Flow-SDE schedule, as ``FlowSdeSchedule.to_json_dict``.
FLOW_SCHEDULE_SAMPLING = "flow_schedule"
# The sampling setting a command flow decision adds: how its span is drawn, as ``{"temperature", "max_tokens"}``.
COMMAND_SAMPLING = "command"


@dataclass(frozen=True)
class _QueuedDecision:
    payload: dict[str, Any]
    sampling: dict[str, Any]
    batch_key: Any
    decision_key: DecisionKey | None
    future: asyncio.Future


class PolicyWorkerBase(ABC):
    """Batches decisions for :meth:`act_batch`, which subclasses implement; ``policy_version`` names the weights. A
    forward holds decisions of one :meth:`batch_key` alone."""

    def __init__(self, *, policy_version: int, max_batch: int = 8, batch_window_s: float = 0.005):
        self.policy_version = policy_version
        self.max_batch = max_batch
        self.batch_window_s = batch_window_s
        self._queue: asyncio.Queue[_QueuedDecision] | None = None
        self._runner: asyncio.Task | None = None
        self.batches_run = 0
        self.decisions_answered = 0

    @abstractmethod
    def act_batch(
        self, payloads: list[dict[str, Any]], sampling: dict[str, Any], keys: Sequence[DecisionKey] | None = None
    ) -> list[dict[str, Any]]:
        """One forward over ``payloads`` with one sampling setting; a raw result per payload, in order. ``keys`` names
        each payload's decision, or is None where the caller names none."""

    @property
    def numerics(self) -> dict[str, Any] | None:
        """How the worker's forward computes the likelihoods it records, which an update scoring them must match;
        None where the worker declares none."""
        return None

    def batch_key(self, payload: dict[str, Any], sampling: dict[str, Any]) -> Any:
        """The sampling settings shared by decisions in one forward."""
        return sampling

    def resolve_draw_seed(self, sampling: Mapping[str, Any]) -> int | None:
        """The seed that, with each decision's key, seeds the decision's draws under ``sampling``
        (:func:`~halo.robotics.rollouts.decision_draws.build_decision_generators`); None where no draw is keyed."""
        return None

    async def act(
        self, payload: dict[str, Any], sampling: dict[str, Any], key: DecisionKey | None = None
    ) -> tuple[dict[str, Any], int]:
        """The raw result for one decision and the policy version that produced it. ``key`` names the decision; a
        worker that keys its draws refuses a decision without one."""
        batch_key = self.batch_key(payload, sampling)
        if key is None and self.resolve_draw_seed(sampling) is not None:
            require_decision_keys(None, 1, type(self).__name__)
        if self._queue is None:
            self._queue = asyncio.Queue()
            self._runner = asyncio.get_running_loop().create_task(self._serve())
        future = asyncio.get_running_loop().create_future()
        await self._queue.put(_QueuedDecision(payload, sampling, batch_key, key, future))
        return await future

    async def _serve(self) -> None:
        assert self._queue is not None
        # Decisions taken from the queue that wait for a forward of their own key, oldest first: the oldest heads the
        # next forward, so no decision waits behind ones that arrived after it.
        held: list[_QueuedDecision] = []
        while True:
            if not held:
                held.append(await self._queue.get())
            key = held[0].batch_key
            taken = [index for index, item in enumerate(held) if item.batch_key == key][: self.max_batch]
            batch = [held[index] for index in taken]
            held = [item for index, item in enumerate(held) if index not in taken]
            deadline = asyncio.get_running_loop().time() + self.batch_window_s
            while len(batch) < self.max_batch:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout)
                except TimeoutError:
                    break
                (batch if item.batch_key == key else held).append(item)
            keys = [item.decision_key for item in batch]
            try:
                results = await asyncio.to_thread(
                    self.act_batch,
                    [item.payload for item in batch],
                    batch[0].sampling,
                    None if any(key is None for key in keys) else keys,
                )
            except Exception as error:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(error)
                continue
            self.batches_run += 1
            self.decisions_answered += len(batch)
            # A decision whose episode was cancelled meanwhile holds a cancelled future, and setting it would raise
            # here and stop this loop for every other episode.
            for item, result in zip(batch, results, strict=True):
                if not item.future.done():
                    item.future.set_result((result, self.policy_version))

    async def close(self) -> None:
        if self._runner is not None:
            self._runner.cancel()
            await asyncio.gather(self._runner, return_exceptions=True)


def _padded[T](rows: Sequence[T], size: int) -> list[T]:
    """``rows`` padded to ``size`` by repeating the last. A padding row repeats the last decision's key too, so it
    draws what that decision draws and moves no other row's draw."""
    return [*rows, *[rows[-1]] * (size - len(rows))]


def _decode_data_uri(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def processor_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Engine-form messages (``image_url`` data URIs) back in the form a processor's chat template renders."""
    converted = []
    for message in messages:
        if isinstance(message["content"], list):
            parts = [
                {"type": "image", "image": _decode_data_uri(part["image_url"]["url"])}
                if part["type"] == "image_url"
                else part
                for part in message["content"]
            ]
            message = {**message, "content": parts}
        converted.append(message)
    return converted


def render_chat_inputs(processor, payload: dict[str, Any]):
    """The processor's tensors for a chat payload's prompt, rendered as the inference worker renders it."""
    return processor.apply_chat_template(
        processor_messages(payload["messages"]),
        tools=payload.get("tools"),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )


class ChatModelWorker(PolicyWorkerBase):
    """A transformers chat VLM sampling one completion per decision with ``generate``. ``token_logprobs`` are the
    log-probabilities of the sampled tokens under the distribution they were sampled from (after temperature and
    top-p), which is what an importance ratio against the trainer needs. Top-k stays off, and a sampled ``top_p=1``
    step whose scores another logits processor reshaped raises: the trainer rescores the temperature-scaled softmax."""

    def __init__(self, model, processor, *, policy_version: int, max_new_tokens: int = 512, **batching):
        super().__init__(policy_version=policy_version, max_batch=1, **batching)
        self.model = model.eval()
        self.processor = processor
        self.max_new_tokens = max_new_tokens

    @torch.no_grad()
    def act_batch(
        self, payloads: list[dict[str, Any]], sampling: dict[str, Any], keys: Sequence[DecisionKey] | None = None
    ) -> list[dict[str, Any]]:
        temperature, top_p = sampling.get("temperature", 1.0), sampling.get("top_p", 1.0)
        rescorable = temperature > 0 and top_p >= 1.0
        results = []
        for payload in payloads:
            inputs = render_chat_inputs(self.processor, payload).to(self.model.device)
            if sampling.get("seed") is not None:
                torch.manual_seed(int(sampling["seed"]))
            generated = self.model.generate(
                **inputs,
                do_sample=temperature > 0,
                temperature=temperature or None,
                top_p=top_p,
                # A top_k left unset inherits the checkpoint's or transformers' 50 and truncates the draw.
                top_k=0,
                max_new_tokens=sampling.get("max_new_tokens", self.max_new_tokens),
                output_scores=True,
                output_logits=True,
                return_dict_in_generate=True,
            )
            prompt_length = inputs["input_ids"].shape[1]
            tokens = generated.sequences[0, prompt_length:]
            logprobs = []
            for score, logit, token in zip(generated.scores, generated.logits, tokens, strict=True):
                drawn = torch.log_softmax(score[0].float(), dim=-1)
                if rescorable and not torch.allclose(
                    drawn, torch.log_softmax(logit[0].float() / temperature, dim=-1), rtol=0, atol=1e-5
                ):
                    raise ValueError(
                        "generate sampled from more than the temperature-scaled softmax: the model's "
                        "generation_config switches on a logits processor (repetition_penalty, min_p, typical_p, "
                        "...) that the trainer does not rescore; set it to its neutral value before collecting"
                    )
                logprobs.append(float(drawn[token]))
            results.append(
                {
                    "text": self.processor.tokenizer.decode(tokens, skip_special_tokens=False),
                    "token_ids": [int(t) for t in tokens],
                    "token_logprobs": logprobs,
                    "prompt_token_ids": [int(t) for t in inputs["input_ids"][0]],
                }
            )
        return results


def gem4_inputs(
    model,
    tokenizer,
    payloads: list[dict[str, Any]],
    build_batch: Callable[..., dict[str, torch.Tensor]] = build_gem4_batch,
) -> dict[str, torch.Tensor]:
    """``build_batch(tokenizer, payloads, prompt_max_len)``, GEM-4's CPU inputs for the payloads (by default
    :func:`build_gem4_batch`'s), on the model's device, its frames in the model's dtype."""
    batch = build_batch(tokenizer, payloads, model.config.prompt_max_len)
    for key in ("scene_image", "wrist_image"):
        batch[key] = batch[key].to(dtype=model.dtype)
    return {key: value.to(model.device) for key, value in batch.items()}


class Gem4ModelWorker(PolicyWorkerBase):
    """GEM-4-VLA answering a batch of decisions in one forward. Temperature is its mode: 0 decodes the mean chunk, 1
    draws from its Gaussian at the policy's exploration standard deviation, with per-element log-densities. Any other
    temperature raises, as do sampling settings naming an ``action_std`` the policy does not hold. A sampling forward
    always holds ``max_batch`` rows, the shape an update scores the samples at, its padding repeating the last
    decision. Under a ``seed`` in the sampling settings, each decision's noise comes from a generator of its own,
    seeded from that seed and its key; without one, from torch's default generator. ``build_batch`` builds the
    forward's inputs from the payloads, as :func:`gem4_inputs` takes it."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        policy_version: int,
        build_batch: Callable[..., dict[str, torch.Tensor]] = build_gem4_batch,
        **batching,
    ):
        super().__init__(policy_version=policy_version, **batching)
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.build_batch = build_batch

    @property
    def numerics(self) -> dict[str, Any]:
        return gem4_numerics(self.model, batch_size=self.max_batch)

    def resolve_draw_seed(self, sampling: Mapping[str, Any]) -> int | None:
        if sampling.get("temperature", 0.0) != 1 or sampling.get("seed") is None:
            return None
        return int(sampling["seed"])

    @torch.no_grad()
    def act_batch(
        self, payloads: list[dict[str, Any]], sampling: dict[str, Any], keys: Sequence[DecisionKey] | None = None
    ) -> list[dict[str, Any]]:
        if len(payloads) > self.max_batch:
            raise ValueError(f"Gem4ModelWorker answers at most max_batch={self.max_batch} decisions per forward")
        temperature = sampling.get("temperature", 0.0)
        if temperature not in (0, 1):
            raise ValueError(
                f"Gem4ModelWorker decodes the mean at temperature 0 and samples the policy's Gaussian at 1; temperature "
                f"{temperature} would scale neither. Set the exploration standard deviation with "
                "load_gem4_policy(action_std=...) instead"
            )
        if "action_std" in sampling and not self.model.holds_action_std(sampling["action_std"]):
            log_std = self.model.action_distribution.log_std.float().tolist()
            raise ValueError(
                f"the sampling settings name action_std {sampling['action_std']}, but the policy's log standard "
                f"deviations are {log_std}: load it with load_gem4_policy(action_std=...)"
            )
        sample = temperature == 1
        generator = None
        if (seed := self.resolve_draw_seed(sampling)) is not None:
            keys = require_decision_keys(keys, len(payloads), type(self).__name__)
            generator = build_decision_generators(
                seed, _padded(keys, self.max_batch), "action_noise", self.model.device
            )
        # The batch shape rounds the bf16 mean, so a recorded density holds only at the shape it was computed at.
        rows = _padded(payloads, self.max_batch) if sample else payloads
        inputs = gem4_inputs(self.model, self.tokenizer, rows, self.build_batch)
        output = self.model(**inputs, sample=sample, generator=generator)
        actions = output.sampled_actions if output.sampled_actions is not None else output.mean_actions
        log_probs = output.log_probs
        return [
            {
                "actions": actions[i].float().cpu().tolist(),
                "log_probs": None if log_probs is None else log_probs[i].float().cpu().tolist(),
            }
            for i in range(len(payloads))
        ]


def build_flow_sampling(schedule: FlowSdeSchedule) -> dict[str, Any]:
    """The sampling settings a flow-matching rollout decides with and records: the schedule its denoising follows."""
    return {FLOW_SCHEDULE_SAMPLING: schedule.to_json_dict()}


def resolve_flow_schedule(sampling: Mapping[str, Any]) -> FlowSdeSchedule:
    """The Flow-SDE schedule ``sampling`` names. Raises on settings that hold anything else, such as a temperature, which
    a flow policy has no use for, on a schedule of other fields, and on one :class:`FlowSdeSchedule` refuses."""
    if set(sampling) != {FLOW_SCHEDULE_SAMPLING}:
        raise ValueError(
            f"a flow-matching policy samples under a Flow-SDE schedule alone, given as {FLOW_SCHEDULE_SAMPLING!r}; "
            f"these sampling settings hold {sorted(sampling)}. Sample with build_flow_sampling(schedule)"
        )
    fields = sampling[FLOW_SCHEDULE_SAMPLING]
    if not isinstance(fields, Mapping) or set(fields) != set(FlowSdeSchedule().to_json_dict()):
        raise ValueError(
            f"a Flow-SDE schedule is given by {sorted(FlowSdeSchedule().to_json_dict())}, as "
            f"FlowSdeSchedule.to_json_dict writes it; got {fields}"
        )
    return FlowSdeSchedule(**fields)


def _denoised_answers(
    model,
    conditioning: Any,
    schedule: FlowSdeSchedule,
    generators: Sequence[torch.Generator],
    *,
    latent_shape: tuple[int, ...],
    answered: int,
) -> list[dict[str, Any]]:
    """The first ``answered`` rows of one Flow-SDE chain over ``conditioning``'s decisions, one per generator, each
    row's initial noise ``[*latent_shape]`` and then its transition noise drawn from its own generator: its decoded
    chunk, its path, the grid and, under a stochastic schedule, each transition's log-density."""
    noise = draw_normal((len(generators), *latent_shape), generators, device=model.device)
    trace = sample_flow_trace(lambda x, tau: model.velocity(x, tau, conditioning), schedule, noise, generators)
    actions = model.decode_actions(trace.states[:, -1]).cpu().numpy()
    states = trace.states.cpu().numpy()
    log_densities = None if trace.log_densities is None else trace.log_densities.cpu().numpy()
    return [
        {
            "actions": actions[row],
            "flow_states": states[row],
            "flow_times": trace.times.numpy(),
            "flow_diffusion": trace.diffusion.numpy(),
            "flow_log_densities": None if log_densities is None else log_densities[row],
            "schedule_kind": schedule.kind,
            "schedule_fingerprint": trace.schedule_fingerprint,
        }
        for row in range(answered)
    ]


class FlowModelWorker(PolicyWorkerBase):
    """A flow-matching policy (:class:`~halo.robotics.policies.flow_policy.FlowPolicy`) answering a batch of decisions
    in one denoising chain. ``build_observations(payloads)`` builds the observation tensors on the policy's device,
    which it encodes once for every velocity call of the chain. Every forward holds ``max_batch`` rows, its padding
    repeating the last decision, and ``describe_numerics(batch_size=max_batch)`` names how it computes, so an update
    can score the recorded paths at the shape they were sampled at. Each decision's initial noise ``[*latent_shape]``
    and transition noise come from a generator of its own, seeded from ``seed`` and the decision's key, so a decision
    draws the same noise in any batch. Each answer holds the decoded chunk, the row's path, its grid and, under a
    stochastic schedule, each transition's log-density."""

    def __init__(
        self,
        model,
        build_observations: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, torch.Tensor]],
        *,
        latent_shape: tuple[int, ...],
        describe_numerics: Callable[..., dict[str, Any]],
        policy_version: int,
        seed: int = 0,
        **batching,
    ):
        super().__init__(policy_version=policy_version, **batching)
        self.model = model.eval()
        self.build_observations = build_observations
        self.latent_shape = tuple(latent_shape)
        self.describe_numerics = describe_numerics
        self.seed = seed
        self.original_flow_noise = False

    @property
    def numerics(self) -> dict[str, Any]:
        return self.describe_numerics(batch_size=self.max_batch)

    def resolve_draw_seed(self, sampling: Mapping[str, Any]) -> int:
        return self.seed

    @torch.no_grad()
    def act_batch(
        self, payloads: list[dict[str, Any]], sampling: dict[str, Any], keys: Sequence[DecisionKey] | None = None
    ) -> list[dict[str, Any]]:
        if len(payloads) > self.max_batch:
            raise ValueError(f"FlowModelWorker answers at most max_batch={self.max_batch} decisions per forward")
        schedule = resolve_flow_schedule(sampling)
        keys = require_decision_keys(keys, len(payloads), type(self).__name__)
        # The batch shape rounds the bf16 velocity, so a recorded density holds only at the shape it was computed at.
        conditioning = self.model.encode_observation(self.build_observations(_padded(payloads, self.max_batch)))
        return _denoised_answers(
            self.model,
            conditioning,
            schedule,
            original_flow_generators(self.seed, _padded(keys, self.max_batch), self.model.device)
            if self.original_flow_noise
            else build_decision_generators(self.seed, _padded(keys, self.max_batch), "flow_noise", self.model.device),
            latent_shape=self.latent_shape,
            answered=len(payloads),
        )


@dataclass(frozen=True)
class CommandFlowSampling:
    """How a command flow decision samples: its span at ``temperature`` over at most ``max_tokens`` tokens, its path
    under ``schedule``."""

    schedule: FlowSdeSchedule
    temperature: float
    max_tokens: int


def build_command_flow_sampling(schedule: FlowSdeSchedule, *, temperature: float, max_tokens: int) -> dict[str, Any]:
    """The sampling settings a command flow rollout decides with and records: the Flow-SDE schedule its denoising
    follows, and the temperature and token bound its spans are drawn at."""
    return {
        **build_flow_sampling(schedule),
        COMMAND_SAMPLING: {"temperature": temperature, "max_tokens": max_tokens},
    }


def resolve_command_flow_sampling(sampling: Mapping[str, Any]) -> CommandFlowSampling:
    """The schedule and span settings ``sampling`` names. Raises on settings holding anything but
    :data:`FLOW_SCHEDULE_SAMPLING` and :data:`COMMAND_SAMPLING`, a stray ``temperature`` among them, on a command entry
    holding anything but its temperature and token bound, such as ``top_k`` or ``top_p``, which would draw a span from
    another distribution than the update scores, on a temperature that is not a positive finite number, on a bound
    that is not an int from 1, and on a schedule :func:`resolve_flow_schedule` refuses."""
    if set(sampling) != {FLOW_SCHEDULE_SAMPLING, COMMAND_SAMPLING}:
        raise ValueError(
            f"a command flow policy samples its span under {COMMAND_SAMPLING!r} and its path under "
            f"{FLOW_SCHEDULE_SAMPLING!r}; these sampling settings hold {sorted(sampling)}. Sample with "
            "build_command_flow_sampling"
        )
    temperature, max_tokens = resolve_command_span_settings(sampling[COMMAND_SAMPLING])
    schedule = resolve_flow_schedule({FLOW_SCHEDULE_SAMPLING: sampling[FLOW_SCHEDULE_SAMPLING]})
    return CommandFlowSampling(schedule=schedule, temperature=temperature, max_tokens=max_tokens)


def resolve_command_span_settings(command: Mapping[str, Any], *, allow_greedy: bool = False) -> tuple[float, int]:
    """Return the sampling temperature and token bound. A teacher can also decode greedily at temperature zero."""
    if not isinstance(command, Mapping) or set(command) != {"temperature", "max_tokens"}:
        raise ValueError(
            f"a command span is drawn from the full softmax at a temperature over a token bound, given as "
            f"{{'temperature', 'max_tokens'}}; got {command}, and top-k or top-p would draw it from another "
            "distribution than the update scores"
        )
    temperature, max_tokens = command["temperature"], command["max_tokens"]
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, int | float)
        or not 0 <= temperature < math.inf
        or (temperature == 0 and not allow_greedy)
    ):
        valid = "nonnegative" if allow_greedy else "positive"
        raise ValueError(f"a command span is drawn at a {valid}, finite temperature, got {temperature!r}")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError(f"a command span's token bound is an int from 1, got {max_tokens!r}")
    return float(temperature), max_tokens


class CommandSpanModelWorker(PolicyWorkerBase):
    """Draw the Phase-1 VLM's tool calls for execution on LIBERO and return the tokens and their log-probabilities."""

    def __init__(
        self,
        model: CommandFlowExpertPolicy,
        build_observations: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, torch.Tensor]],
        *,
        describe_numerics: Callable[..., dict[str, Any]],
        policy_version: int,
        seed: int = 0,
        **batching,
    ):
        super().__init__(policy_version=policy_version, **batching)
        self.model = model.eval()
        self.build_observations = build_observations
        self.describe_numerics = describe_numerics
        self.seed = seed

    @property
    def numerics(self) -> dict[str, Any]:
        return self.describe_numerics(batch_size=self.max_batch)

    def resolve_draw_seed(self, sampling: Mapping[str, Any]) -> int | None:
        temperature, _ = resolve_command_span_settings(sampling, allow_greedy=True)
        return self.seed if temperature else None

    @torch.no_grad()
    def act_batch(
        self, payloads: list[dict[str, Any]], sampling: dict[str, Any], keys: Sequence[DecisionKey] | None = None
    ) -> list[dict[str, Any]]:
        temperature, bound = resolve_command_span_settings(sampling, allow_greedy=True)
        if not 1 <= len(payloads) <= self.max_batch:
            raise ValueError(
                f"CommandSpanModelWorker received {len(payloads)} decisions for max_batch={self.max_batch}"
            )
        rows = _padded(payloads, self.max_batch)
        spans, ids = self._sample_spans(rows, len(payloads), keys, temperature, bound)
        prompts = spans.observations["input_ids"]
        attended = spans.observations["attention_mask"].bool()
        return [
            {
                "prompt_token_ids": prompts[i][attended[i]].tolist(),
                "span_ids": span,
                "token_logprobs": spans.log_probs[i, : len(span)].tolist() if temperature else [0.0] * len(span),
            }
            for i, span in enumerate(ids[: len(payloads)])
        ]

    def _sample_spans(
        self,
        rows: list[dict[str, Any]],
        drawn: int,
        keys: Sequence[DecisionKey] | None,
        temperature: float,
        bound: int,
    ) -> tuple[SampledSpans, list[list[int]]]:
        streams = None
        if temperature:
            streams = self._generators(require_decision_keys(keys, drawn, type(self).__name__), "span_tokens")
        spans = self.model.sample_span(
            dict(self.build_observations(rows)),
            temperature=temperature or 1.0,
            generator=streams,
            greedy=temperature == 0,
            max_tokens=bound,
            drawn_rows=drawn,
        )
        ids, lengths = spans.observations[SPAN_IDS_INPUT].cpu(), spans.observations[SPAN_LENGTHS_INPUT].tolist()
        return spans, [ids[row, :length].tolist() for row, length in enumerate(lengths)]

    def _generators(self, keys: Sequence[DecisionKey], stream: DrawStream) -> list[torch.Generator]:
        return build_decision_generators(self.seed, _padded(keys, self.max_batch), stream, self.model.device)


class CommandFlowModelWorker(CommandSpanModelWorker):
    """A :class:`~halo.robotics.policies.flow_expert.command_policy.CommandFlowExpertPolicy` answering a batch of
    decisions under :func:`resolve_command_flow_sampling`'s settings. A planning decision, whose payload's ``span_ids``
    is None, draws a span with ``sample_span``, reads it back with ``find_tool_command`` through the adapter's processor
    in ``tool_call_syntax`` and runs the Flow-SDE chain on its encode. If the expert reads numeric command features,
    the worker rebuilds them from the drawn span. A motor decision, whose payload carries an
    earlier decision's ``span_ids``, re-encodes that span on its own observation and runs the chain, drawing no token.
    ``build_observations(payloads)`` builds the observation tensors on the policy's device, each payload's span carried.
    Each kind runs in forwards of its own, every one of ``max_batch`` rows, its padding repeating the last decision, so
    an update scores each row at the shape it was sampled at; ``describe_numerics(batch_size=max_batch)`` names how they
    compute. Each decision draws its span tokens from one generator and its initial and transition noise from another,
    both seeded from ``seed`` and the decision's key, so a decision draws the same span and noise in any batch. A
    planning answer holds the span's ids, each token's fp32 log-probability, the span's text and the command it parsed
    to; every answer but for a span that parsed to none holds the decoded chunk and the path."""

    def __init__(
        self,
        model: CommandFlowExpertPolicy,
        build_observations: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, torch.Tensor]],
        *,
        tool_call_syntax: ToolCallSyntax,
        latent_shape: tuple[int, ...],
        describe_numerics: Callable[..., dict[str, Any]],
        policy_version: int,
        seed: int = 0,
        build_command_features: Callable[[Sequence[Mapping[str, Any]]], torch.Tensor] | None = None,
        **batching,
    ):
        super().__init__(
            model,
            build_observations,
            describe_numerics=describe_numerics,
            policy_version=policy_version,
            seed=seed,
            **batching,
        )
        self.build_command_features = build_command_features
        self.tool_call_syntax = tool_call_syntax
        self.latent_shape = tuple(latent_shape)

    def batch_key(self, payload: dict[str, Any], sampling: dict[str, Any]) -> Any:
        """The sampling settings and whether the decision plans, so a forward fills its rows with one kind."""
        return payload["span_ids"] is None, sampling

    def resolve_draw_seed(self, sampling: Mapping[str, Any]) -> int:
        return self.seed

    @torch.no_grad()
    def act_batch(
        self, payloads: list[dict[str, Any]], sampling: dict[str, Any], keys: Sequence[DecisionKey] | None = None
    ) -> list[dict[str, Any]]:
        if len(payloads) > self.max_batch:
            raise ValueError(
                f"CommandFlowModelWorker answers at most max_batch={self.max_batch} decisions per forward"
            )
        settings = resolve_command_flow_sampling(sampling)
        keys = require_decision_keys(keys, len(payloads), type(self).__name__)
        planning = [row for row, payload in enumerate(payloads) if payload["span_ids"] is None]
        motor = [row for row, payload in enumerate(payloads) if payload["span_ids"] is not None]
        answers = {}
        for rows, answer in ((planning, self._plan), (motor, self._carry)):
            if rows:
                answered = answer([payloads[row] for row in rows], [keys[row] for row in rows], settings)
                answers.update(zip(rows, answered, strict=True))
        return [answers[row] for row in range(len(payloads))]

    def _plan(
        self, payloads: list[dict[str, Any]], keys: list[DecisionKey], settings: CommandFlowSampling
    ) -> list[dict[str, Any]]:
        rows = _padded(payloads, self.max_batch)
        spans, drawn = self._sample_spans(rows, len(payloads), keys, settings.temperature, settings.max_tokens)
        conditioning = spans.conditioning
        if conditioning.command_features is not None:
            if self.build_command_features is None:
                raise ValueError(
                    "CommandFlowModelWorker: the policy reads command features, which a planning decision has only "
                    "once it drew its span; build the worker with build_command_features"
                )
            # The sampler encoded the decisions before their spans existed, under the features of no command.
            planned = [{**row, "span_ids": span, "span_sampled": True} for row, span in zip(rows, drawn, strict=True)]
            features = self.build_command_features(planned).to(conditioning.command_features.device)
            conditioning = replace(conditioning, command_features=features)
        paths = _denoised_answers(
            self.model,
            conditioning,
            settings.schedule,
            self._generators(keys, "flow_noise"),
            latent_shape=self.latent_shape,
            answered=len(payloads),
        )
        processor = self.model.adapter.processor
        answers = []
        for row, path in enumerate(paths):
            span = drawn[row]
            command = find_tool_command(processor, span, self.tool_call_syntax)
            answers.append(
                {
                    "span_ids": span,
                    "span_log_probs": spans.log_probs[row, : len(span)].cpu().tolist(),
                    "text": processor.tokenizer.decode(span, skip_special_tokens=False),
                    "command": command,
                    **({} if command is None else path),
                }
            )
        return answers

    def _carry(
        self, payloads: list[dict[str, Any]], keys: list[DecisionKey], settings: CommandFlowSampling
    ) -> list[dict[str, Any]]:
        observations = dict(self.build_observations(_padded(payloads, self.max_batch)))
        conditioning = self.model.adapter.encode(self.model.backbone, observations, span_logits=False)
        return _denoised_answers(
            self.model,
            conditioning,
            settings.schedule,
            self._generators(keys, "flow_noise"),
            latent_shape=self.latent_shape,
            answered=len(payloads),
        )
