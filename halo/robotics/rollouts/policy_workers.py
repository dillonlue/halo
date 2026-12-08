"""Policy inference workers: a model on one device that answers prepared decisions in batches. Concurrent episodes
submit one decision each; the worker gathers what arrives within ``batch_window_s`` (up to ``max_batch``) into one
forward. Every answer carries the policy version that produced it."""

import asyncio
import base64
import io
import logging
from abc import ABC, abstractmethod
from typing import Any

import torch
from PIL import Image

from halo.robotics.policies.gem4.processing import build_gem4_batch
from halo.robotics.policies.gem4.provenance import gem4_numerics

logger = logging.getLogger(__name__)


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


def gem4_inputs(model, tokenizer, payloads: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """:func:`build_gem4_batch` on the model's device, its frames in the model's dtype."""
    batch = build_gem4_batch(tokenizer, payloads, model.config.prompt_max_len)
    for key in ("scene_image", "wrist_image"):
        batch[key] = batch[key].to(dtype=model.dtype)
    return {key: value.to(model.device) for key, value in batch.items()}


class Gem4ModelWorker(PolicyWorkerBase):
    """GEM-4-VLA answering a batch of decisions in one forward. Temperature is its mode: 0 decodes the mean chunk, 1
    draws from its Gaussian at the policy's exploration standard deviation, with per-element log-densities. Any other
    temperature raises, as do sampling settings naming an ``action_std`` the policy does not hold. A sampling forward
    always holds ``max_batch`` rows, the shape an update scores the samples at, its padding repeating the last
    decision."""

    def __init__(self, model, tokenizer, *, policy_version: int, **batching):
        super().__init__(policy_version=policy_version, **batching)
        self.model = model.eval()
        self.tokenizer = tokenizer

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
        output = self.model(**gem4_inputs(self.model, self.tokenizer, rows), sample=sample, generator=generator)
        actions = output.sampled_actions if output.sampled_actions is not None else output.mean_actions
        log_probs = output.log_probs
        return [
            {
                "actions": actions[i].float().cpu().tolist(),
                "log_probs": None if log_probs is None else log_probs[i].float().cpu().tolist(),
            }
            for i in range(len(payloads))
        ]
