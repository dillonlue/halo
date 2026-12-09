"""Policy inference workers: a model on one device that answers prepared decisions in batches. Concurrent episodes
submit one decision each; the worker gathers what arrives within ``batch_window_s`` (up to ``max_batch``) into one
forward. Every answer carries the policy version that produced it."""

import asyncio
import base64
import io
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from PIL import Image

from halo.robotics.policies.distributions.flow_sde import sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.gem4.processing import build_gem4_batch
from halo.robotics.policies.gem4.provenance import gem4_numerics

logger = logging.getLogger(__name__)

# The one sampling setting of a flow-matching decision: its Flow-SDE schedule, as ``FlowSdeSchedule.to_json_dict``.
FLOW_SCHEDULE_SAMPLING = "flow_schedule"


class PolicyWorkerBase(ABC):
    """Batches decisions for :meth:`act_batch`, which subclasses implement; ``policy_version`` names the weights."""

    def __init__(self, *, policy_version: int, max_batch: int = 8, batch_window_s: float = 0.005):
        self.policy_version = policy_version
        self.max_batch = max_batch
        self.batch_window_s = batch_window_s
        self._queue: asyncio.Queue[tuple[dict[str, Any], dict[str, Any], asyncio.Future]] | None = None
        self._runner: asyncio.Task | None = None
        self.batches_run = 0
        self.decisions_answered = 0

    @abstractmethod
    def act_batch(self, payloads: list[dict[str, Any]], sampling: dict[str, Any]) -> list[dict[str, Any]]:
        """One forward over ``payloads`` with one sampling setting; a raw result per payload, in order."""

    @property
    def numerics(self) -> dict[str, Any] | None:
        """How the worker's forward computes the likelihoods it records, which an update scoring them must match;
        None where the worker declares none."""
        return None

    async def act(self, payload: dict[str, Any], sampling: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """The raw result for one decision and the policy version that produced it."""
        if self._queue is None:
            self._queue = asyncio.Queue()
            self._runner = asyncio.get_running_loop().create_task(self._serve())
        future = asyncio.get_running_loop().create_future()
        await self._queue.put((payload, sampling, future))
        return await future

    async def _serve(self) -> None:
        assert self._queue is not None
        while True:
            pending = [await self._queue.get()]
            deadline = asyncio.get_running_loop().time() + self.batch_window_s
            while len(pending) < self.max_batch:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    pending.append(await asyncio.wait_for(self._queue.get(), timeout))
                except TimeoutError:
                    break
            # One sampling setting per forward: decisions asking for another wait for the next batch.
            sampling = pending[0][1]
            batch = [item for item in pending if item[1] == sampling]
            for item in pending:
                if item[1] != sampling:
                    self._queue.put_nowait(item)
            try:
                results = await asyncio.to_thread(self.act_batch, [item[0] for item in batch], sampling)
            except Exception as error:
                for _, _, future in batch:
                    if not future.done():
                        future.set_exception(error)
                continue
            self.batches_run += 1
            self.decisions_answered += len(batch)
            # A decision whose episode was cancelled meanwhile holds a cancelled future, and setting it would raise
            # here and stop this loop for every other episode.
            for (_, _, future), result in zip(batch, results, strict=True):
                if not future.done():
                    future.set_result((result, self.policy_version))

    async def close(self) -> None:
        if self._runner is not None:
            self._runner.cancel()
            await asyncio.gather(self._runner, return_exceptions=True)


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
    def act_batch(self, payloads: list[dict[str, Any]], sampling: dict[str, Any]) -> list[dict[str, Any]]:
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
    decision. ``build_batch`` builds the forward's inputs from the payloads, as :func:`gem4_inputs` takes it."""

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

    @torch.no_grad()
    def act_batch(self, payloads: list[dict[str, Any]], sampling: dict[str, Any]) -> list[dict[str, Any]]:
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
        device = self.model.device
        sample = temperature == 1
        generator = None
        if sampling.get("seed") is not None:
            generator = torch.Generator(device=device).manual_seed(int(sampling["seed"]))
        # The batch shape rounds the bf16 mean, so a recorded density holds only at the shape it was computed at.
        rows = payloads + [payloads[-1]] * (self.max_batch - len(payloads)) if sample else payloads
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


class FlowModelWorker(PolicyWorkerBase):
    """A flow-matching policy (:class:`~halo.robotics.policies.flow_policy.FlowPolicy`) answering a batch of decisions
    in one denoising chain. ``build_observations(payloads)`` builds the observation tensors on the policy's device,
    which it encodes once for every velocity call of the chain. Every forward holds ``max_batch`` rows, its padding
    repeating the last decision, and ``describe_numerics(batch_size=max_batch)`` names how it computes, so an update can score the
    recorded paths at the shape they were sampled at. Each row's initial noise ``[*latent_shape]`` and its transition
    noise come from one generator, seeded by ``seed``, so rows and batches draw independently. Each answer holds the
    decoded chunk, the row's path, its grid and, under a stochastic schedule, each transition's log-density."""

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
        self.generator = torch.Generator(device=model.device).manual_seed(seed)

    @property
    def numerics(self) -> dict[str, Any]:
        return self.describe_numerics(batch_size=self.max_batch)

    @torch.no_grad()
    def act_batch(self, payloads: list[dict[str, Any]], sampling: dict[str, Any]) -> list[dict[str, Any]]:
        if len(payloads) > self.max_batch:
            raise ValueError(f"FlowModelWorker answers at most max_batch={self.max_batch} decisions per forward")
        schedule = resolve_flow_schedule(sampling)
        # The batch shape rounds the bf16 velocity, so a recorded density holds only at the shape it was computed at.
        rows = payloads + [payloads[-1]] * (self.max_batch - len(payloads))
        conditioning = self.model.encode_observation(self.build_observations(rows))
        noise = torch.randn(
            (len(rows), *self.latent_shape),
            generator=self.generator,
            dtype=torch.float32,
            device=self.model.device,
        )
        trace = sample_flow_trace(
            lambda x, tau: self.model.velocity(x, tau, conditioning), schedule, noise, self.generator
        )
        actions = self.model.decode_actions(trace.states[:, -1]).cpu().numpy()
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
            for row in range(len(payloads))
        ]
