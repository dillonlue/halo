"""The flow-expert policy over a backbone that writes a command span before the expert acts: its supervised loss is the
span's cross-entropy plus the weighted flow-matching loss, and it samples a span one token per forward, every forward
encoding the whole decision at one shape, so each token's recorded log-probability is the one a re-encode gives."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from halo.robotics.policies.flow_expert.conditioning import (
    SPAN_LENGTHS_INPUT,
    CommandConditioningAdapterBase,
    CommandFlowConditioning,
)
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy


class CommandFlowExpertConfig(FlowExpertConfig):
    """A :class:`FlowExpertConfig` whose supervised loss weighs the flow-matching term by ``flow_loss_weight``
    against the span's cross-entropy, and whose policy carries a sampled command for at most ``max_command_steps``
    executed steps before it samples another, the rest of the move among them."""

    model_type = "command_flow_expert"

    flow_loss_weight: float = 1.0
    # At least the 90th percentile of the demonstrations' reach and carry segments over the LIBERO-Object and
    # LIBERO-Spatial train splits, cut where each command completes: 58 and 74 steps, as #111's label checker measures
    # them on #120's labels. Counted in executed steps, so no executed_steps setting changes it.
    max_command_steps: int = 88

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        weight = self.flow_loss_weight
        if (
            isinstance(weight, bool)
            or not isinstance(weight, int | float)
            or not (math.isfinite(weight) and weight >= 0)
        ):
            raise ValueError(f"CommandFlowExpertConfig.flow_loss_weight must be a finite number >= 0, got {weight!r}")
        if type(self.max_command_steps) is not int or self.max_command_steps < 1:
            raise ValueError(
                f"CommandFlowExpertConfig.max_command_steps must be an int from 1, got {self.max_command_steps!r}"
            )


@dataclass(frozen=True, eq=False)
class SampledSpans:
    """The spans :meth:`CommandFlowExpertPolicy.sample_span` drew, one decision per row: the ``observations`` holding
    them, marked sampled, the ``conditioning`` they encode to for the denoising chain, without span logits, each drawn
    token's fp32 log-probability ``log_probs [B, M]`` (0 past a row's span), and ``terminated [B]``, false for a row
    that reached the span bound before its terminator."""

    observations: dict[str, torch.Tensor]
    conditioning: CommandFlowConditioning
    log_probs: torch.Tensor
    terminated: torch.Tensor


class CommandFlowExpertPolicy(FlowExpertPolicy):
    """A :class:`FlowExpertPolicy` over a :class:`CommandConditioningAdapterBase`: the expert reads the backbone's
    states over each decision's prompt and span. Given target actions, the forward returns the span's cross-entropy
    plus ``flow_loss_weight`` times the flow-matching loss, both from one encode."""

    config: CommandFlowExpertConfig
    config_class = CommandFlowExpertConfig

    def __init__(self, config: CommandFlowExpertConfig, backbone: nn.Module, adapter: CommandConditioningAdapterBase):
        if not isinstance(config, CommandFlowExpertConfig) or not isinstance(adapter, CommandConditioningAdapterBase):
            raise ValueError(
                f"CommandFlowExpertPolicy takes a CommandFlowExpertConfig and a CommandConditioningAdapterBase, got "
                f"{type(config).__name__} and {type(adapter).__name__}"
            )
        super().__init__(config, backbone, adapter)

    def supervised_terms(
        self, conditioning: CommandFlowConditioning, actions: torch.Tensor, target_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The base's flow-matching term of ``actions`` over the steps ``target_mask`` keeps, and
        ``span_cross_entropy``, :meth:`span_cross_entropy`."""
        return {
            **super().supervised_terms(conditioning, actions, target_mask),
            "span_cross_entropy": self.span_cross_entropy(conditioning),
        }

    def supervised_loss(self, terms: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """The fp32 span cross-entropy plus ``flow_loss_weight`` times the flow-matching loss."""
        return terms["span_cross_entropy"] + self.config.flow_loss_weight * terms["flow_matching"]

    def span_cross_entropy(self, conditioning: CommandFlowConditioning) -> torch.Tensor:
        """The fp32 mean negative log-likelihood at temperature 1 of every token the batch's decisions sampled, the
        reasoning, tool call and terminator alike, and of no prompt, feedback, padding or carried span. The softmax
        runs over those slots alone, so a batch whose every span is carried computes none and gives 0. Raises without
        span logits."""
        counted = conditioning.sampled_span_mask
        logits = conditioning.require_span_logits()[counted]
        drawn = torch.log_softmax(logits, dim=-1).gather(-1, conditioning.span_ids[counted][:, None])
        return -drawn.sum() / counted.sum().clamp(min=1)

    @torch.no_grad()
    def sample_span(
        self,
        observations: Mapping[str, torch.Tensor],
        *,
        temperature: float,
        generator: torch.Generator | None = None,
        max_tokens: int | None = None,
        greedy: bool = False,
    ) -> SampledSpans:
        """Draws one span per decision of ``observations``, each holding an empty span, from the backbone's softmax
        over the adapter's ``span_vocabulary`` at ``temperature``, one token per forward until every row has drawn the
        adapter's terminator or ``max_tokens`` tokens, the adapter's ``max_span_tokens`` unless given. The frames are
        encoded once; every forward then encodes the whole decision at one shape, its span so far appended, and draws
        slot ``j`` from ``tempered_log_probs(temperature)[:, j]``, so an update's encode of the finished span at this
        batch shape gives the recorded log-probabilities bit for bit. The conditioning it returns for the denoising
        chain holds no span logits. Runs the backbone directly, outside this module's call, so the module must be
        unsharded: how many forwards it runs depends on the rows. Under ``greedy`` each slot takes its most likely
        token instead, with its log-probability at ``temperature``. Raises when a row already holds a span, and on a
        ``max_tokens`` outside 1 to ``max_span_tokens``."""
        held = observations[SPAN_LENGTHS_INPUT]
        if bool(held.any()):
            raise ValueError(
                f"CommandFlowExpertPolicy.sample_span draws the span of decisions that hold none, and these hold spans "
                f"of {held.tolist()} tokens; draw from the adapter's build_observations, whose spans are empty"
            )
        adapter = self.adapter
        bound = adapter.max_span_tokens if max_tokens is None else max_tokens
        if type(bound) is not int or not 1 <= bound <= adapter.max_span_tokens:
            raise ValueError(
                f"CommandFlowExpertPolicy.sample_span draws at most the adapter's max_span_tokens "
                f"{adapter.max_span_tokens} tokens and at least one, got max_tokens {max_tokens!r}"
            )
        rows, device = held.shape[0], held.device
        frames = adapter.encode_frames(self.backbone, observations)
        span_ids = torch.zeros(rows, adapter.max_span_tokens, dtype=torch.long, device=device)
        span_lengths = torch.zeros(rows, dtype=torch.long, device=device)
        log_probs = torch.zeros(rows, adapter.max_span_tokens, dtype=torch.float32, device=device)
        finished = torch.zeros(rows, dtype=torch.bool, device=device)
        unsampled = torch.zeros(rows, dtype=torch.bool, device=device)
        for slot in range(bound):
            so_far = adapter.with_spans(observations, span_ids, span_lengths, sampled=unsampled)
            step = adapter.encode(self.backbone, so_far, frames=frames).tempered_log_probs(temperature)[:, slot]
            drawn = step.argmax(dim=-1) if greedy else torch.multinomial(step.exp(), 1, generator=generator).squeeze(1)
            drawing = ~finished
            span_ids[:, slot] = torch.where(drawing, drawn, 0)
            log_probs[:, slot] = torch.where(drawing, step.gather(1, drawn[:, None]).squeeze(1), 0.0)
            span_lengths += drawing.long()
            finished |= drawing & (drawn == adapter.span_terminator_id)
            if bool(finished.all()):
                break
        sampled = adapter.with_spans(observations, span_ids, span_lengths, sampled=~unsampled)
        return SampledSpans(
            observations=sampled,
            conditioning=adapter.encode(self.backbone, sampled, frames=frames, span_logits=False),
            log_probs=log_probs,
            terminated=finished,
        )
