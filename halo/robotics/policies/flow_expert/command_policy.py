"""The flow-expert policy over a backbone that writes a command span before the expert acts: its supervised loss is the
span's cross-entropy plus the weighted flow-matching loss, and it samples a span speculatively, a cached decode's
draft verified by one encode of the whole decision at one shape, so each token is drawn from that encode's softmax and
its recorded log-probability is the one a re-encode gives."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn

from halo.robotics.policies.distributions.row_draws import RowGenerators, draw_categorical
from halo.robotics.policies.flow_expert.conditioning import (
    SPAN_LENGTHS_INPUT,
    CommandConditioningAdapterBase,
    CommandFlowConditioning,
    tempered_log_softmax,
)
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy


class CommandFlowExpertConfig(FlowExpertConfig):
    """A :class:`FlowExpertConfig` whose supervised loss weighs the flow-matching term by ``flow_loss_weight``
    against the span's cross-entropy, and whose policy carries a sampled command for at most ``max_command_steps``
    executed steps before it samples another, the rest of the move among them. Under ``command_features`` the expert
    also reads the command as numbers its adapter hands over, beside the backbone's states over the span."""

    model_type = "command_flow_expert"

    flow_loss_weight: float = 1.0
    # At least the 90th percentile of the demonstrations' reach and carry segments over the LIBERO-Object and
    # LIBERO-Spatial train splits, cut where each command completes: 58 and 74 steps, as #111's label checker measures
    # them on #120's labels. Counted in executed steps, so no executed_steps setting changes it.
    max_command_steps: int = 88
    command_features: bool = False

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
        if type(self.command_features) is not bool:
            raise ValueError(
                f"CommandFlowExpertConfig.command_features must be true or false, got {self.command_features!r}"
            )


def _probabilities(log_probs: torch.Tensor) -> torch.Tensor:
    """The fp64 distributions of fp32 log-probabilities ``[..., V]``, each normalized to sum to 1 in fp64, so that a
    token's acceptance and the residual it is redrawn from read one distribution, and a rejection leaves the residual
    mass unless ``p`` and ``q`` agree to fp64 rounding."""
    probabilities = log_probs.double().exp()
    return probabilities / probabilities.sum(dim=-1, keepdim=True)


def _draw(log_probs: torch.Tensor, generator: RowGenerators, greedy: bool) -> torch.Tensor:
    """One token per row of ``log_probs [R, V]``: drawn from :func:`_probabilities` with ``generator``, or the most
    likely under ``greedy``."""
    if greedy:
        return log_probs.argmax(dim=-1)
    return draw_categorical(_probabilities(log_probs), generator)


def _find_rejection(
    drafted: torch.Tensor,
    draft_log_probs: torch.Tensor,
    log_probs: torch.Tensor,
    generator: torch.Generator | None,
    greedy: bool,
) -> tuple[int, int] | None:
    """The first of one row's ``drafted [n]`` tokens that does not stand against the encode's ``log_probs [n, V]``,
    and the token drawn in its place; None when every one stands. A token drawn from ``q`` of ``draft_log_probs [n,
    V]`` stands with probability ``min(1, p / q)`` at its id, and the first that does not is redrawn from ``max(0, p -
    q)``, normalized, so every token is distributed as ``p``. Under ``greedy`` a token stands when it is ``p``'s most
    likely, which replaces the first that is not."""
    if greedy:
        likeliest = log_probs.argmax(dim=-1)
        rejected = (drafted != likeliest).nonzero().flatten()
        return None if not rejected.numel() else (int(rejected[0]), int(likeliest[rejected[0]]))
    target, draft = _probabilities(log_probs), _probabilities(draft_log_probs)
    ratio = target.gather(1, drafted[:, None]).squeeze(1) / draft.gather(1, drafted[:, None]).squeeze(1)
    accepted = torch.rand(len(drafted), generator=generator, dtype=torch.float64, device=drafted.device) < ratio
    rejected = (~accepted).nonzero().flatten()
    if not rejected.numel():
        return None
    first = int(rejected[0])
    residual = (target[first] - draft[first]).clamp(min=0)
    return first, int(torch.multinomial(residual, 1, generator=generator))


@dataclass(frozen=True, eq=False)
class SampledSpans:
    """The spans :meth:`CommandFlowExpertPolicy.sample_span` drew, one decision per row: the ``observations`` holding
    them, each drawn row's marked sampled, the ``conditioning`` they encode to for the denoising chain, without span
    logits, each drawn token's fp32 log-probability ``log_probs [B, M]`` (0 past a row's span), and ``terminated
    [B]``, false for a row that reached the span bound before its terminator and for a padding row."""

    observations: dict[str, torch.Tensor]
    conditioning: CommandFlowConditioning
    log_probs: torch.Tensor
    terminated: torch.Tensor


class CommandFlowExpertPolicy(FlowExpertPolicy):
    """A :class:`FlowExpertPolicy` over a :class:`CommandConditioningAdapterBase`: the expert reads the backbone's
    states over each decision's prompt and span and, under the config's ``command_features``, the command features
    the adapter hands over. Given target actions, the forward returns the span's cross-entropy plus
    ``flow_loss_weight`` times the flow-matching loss, both from one encode."""

    config: CommandFlowExpertConfig
    config_class = CommandFlowExpertConfig

    def __init__(self, config: CommandFlowExpertConfig, backbone: nn.Module, adapter: CommandConditioningAdapterBase):
        if not isinstance(config, CommandFlowExpertConfig) or not isinstance(adapter, CommandConditioningAdapterBase):
            raise ValueError(
                f"CommandFlowExpertPolicy takes a CommandFlowExpertConfig and a CommandConditioningAdapterBase, got "
                f"{type(config).__name__} and {type(adapter).__name__}"
            )
        if config.command_features != bool(adapter.command_feature_dim):
            raise ValueError(
                f"CommandFlowExpertPolicy: the config's command_features is {config.command_features} and its "
                f"{type(adapter).__name__} hands command features {adapter.command_feature_dim} wide; build the "
                "adapter with command features exactly when the config reads them"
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
        generator: RowGenerators = None,
        max_tokens: int | None = None,
        greedy: bool = False,
        drawn_rows: int | None = None,
    ) -> SampledSpans:
        """Draws one span per decision of the first ``drawn_rows`` rows of ``observations``, every row unless given,
        each holding an empty span, from the backbone's softmax over the adapter's ``span_vocabulary`` at
        ``temperature``, until the row draws the adapter's terminator or ``max_tokens`` tokens, the adapter's
        ``max_span_tokens`` unless given; the rows after ``drawn_rows`` pad the batch, keep their empty spans and draw
        nothing. A sequence of generators supplies one stream per row for drafting, verifying and resampling.
        The frames are encoded once.

        The draw is speculative and exact. The adapter's cached decode drafts each span, one encode of the whole
        batch at its shape verifies the drafts, and :func:`_find_rejection` keeps each row's tokens up to the first
        it rejects and redraws that one; a row redrawn short of its end is drafted on from there and verified again.
        Each token is thus drawn from the encode's ``tempered_log_probs(temperature)``, and the encode that verified
        the finished spans records their log-probabilities, bit for bit what an update's encode of them at this batch
        shape gives, and the conditioning for the denoising chain, its span logits dropped. Under ``greedy`` each slot
        takes the encode's most likely token, with its log-probability at ``temperature``.

        Runs the backbone directly, outside this module's call, so the module must be unsharded: how many forwards it
        runs depends on the rows. Raises when a row already holds a span, on a ``max_tokens`` outside 1 to
        ``max_span_tokens`` and on a ``drawn_rows`` outside 1 to the batch's rows."""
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
        drawn = rows if drawn_rows is None else drawn_rows
        if type(drawn) is not int or not 1 <= drawn <= rows:
            raise ValueError(
                f"CommandFlowExpertPolicy.sample_span draws the spans of 1 to all {rows} rows, got drawn_rows "
                f"{drawn_rows!r}"
            )
        if isinstance(generator, Sequence) and len(generator) != rows:
            raise ValueError(f"one span generator per row expected {rows} generators, got {len(generator)}")
        frames = adapter.encode_frames(self.backbone, observations)
        drawing = torch.arange(rows, device=device) < drawn
        span_ids = torch.zeros(rows, adapter.max_span_tokens, dtype=torch.long, device=device)
        span_lengths = torch.zeros(rows, dtype=torch.long, device=device)
        unfinished = drawing.clone()
        while True:
            drafted, lengths, draft_log_probs = self._draft_spans(
                observations,
                frames,
                span_ids,
                span_lengths,
                unfinished,
                temperature=temperature,
                bound=bound,
                generator=generator,
                greedy=greedy,
            )
            verified = adapter.with_spans(observations, drafted, lengths, sampled=drawing)
            conditioning = adapter.encode(self.backbone, verified, frames=frames)
            log_probs = conditioning.tempered_log_probs(temperature)
            redrawn = False
            for row in unfinished.nonzero().flatten().tolist():
                start, end = int(span_lengths[row]), int(lengths[row])
                rejection = _find_rejection(
                    drafted[row, start:end],
                    draft_log_probs[row, start:end],
                    log_probs[row, start:end],
                    generator[row] if isinstance(generator, Sequence) else generator,
                    greedy,
                )
                if rejection is None:
                    span_ids[row], span_lengths[row], unfinished[row] = drafted[row], end, False
                    continue
                slot, token = start + rejection[0], rejection[1]
                span_ids[row] = 0
                span_ids[row, :slot], span_ids[row, slot], span_lengths[row] = drafted[row, :slot], token, slot + 1
                unfinished[row] = token != adapter.span_terminator_id and slot + 1 < bound
                redrawn = True
            if not redrawn:
                break
        last = drafted.gather(1, (lengths - 1).clamp(min=0)[:, None]).squeeze(1)
        return SampledSpans(
            observations=verified,
            conditioning=replace(conditioning, span_logits=None),
            log_probs=conditioning.span_log_probs(temperature),
            terminated=drawing & (last == adapter.span_terminator_id),
        )

    def _draft_spans(
        self,
        observations: Mapping[str, torch.Tensor],
        frames: Any,
        span_ids: torch.Tensor,
        span_lengths: torch.Tensor,
        unfinished: torch.Tensor,
        *,
        temperature: float,
        bound: int,
        generator: RowGenerators,
        greedy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Each ``unfinished`` row's span, its first ``span_lengths`` tokens of ``span_ids`` kept, drafted on through
        the adapter's cached decode until it draws the terminator or holds ``bound`` tokens: the ids ``[B, M]`` and
        lengths ``[B]``, every other row's span as given, and the fp32 log-probabilities ``[B, M, V]`` each drafted
        token was drawn from, None when no row is unfinished."""
        adapter = self.adapter
        ids, lengths = span_ids.clone(), span_lengths.clone()
        if not bool(unfinished.any()):
            return ids, lengths, None
        so_far = adapter.with_spans(observations, ids, lengths, sampled=lengths > 0)
        draft = adapter.prefill_span_draft(self.backbone, so_far, frames=frames)
        draft_log_probs = torch.zeros((*ids.shape, draft.logits.shape[-1]), dtype=torch.float32, device=ids.device)
        drafting = unfinished.clone()
        while bool(drafting.any()):
            ready = (drafting & (draft.slots == lengths)).nonzero().flatten()
            if ready.numel():
                slots = lengths[ready]
                step = tempered_log_softmax(draft.logits[ready], temperature)
                sources = [generator[row] for row in ready.tolist()] if isinstance(generator, Sequence) else generator
                tokens = _draw(step, sources, greedy)
                ids[ready, slots], draft_log_probs[ready, slots] = tokens, step
                lengths[ready] += 1
                drafting[ready] = (tokens != adapter.span_terminator_id) & (lengths[ready] < bound)
                if not bool(drafting.any()):
                    break
            draft = adapter.step_span_draft(self.backbone, draft, so_far, ids)
        return ids, lengths, draft_log_probs
