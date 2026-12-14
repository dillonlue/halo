"""What a backbone hands the flow expert, and the adapter interface each backbone implements to hand it over: its
hidden states with their mask and the robot's proprioception, read once per decision, and the decoding of a denoised
chunk into the robot's actions. A command adapter's backbone also writes a span after each prompt, whose positions the
expert reads with any numeric command features, and drafts spans using a cached decode."""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

# The observation entries holding a decision's span: the token ids [B, M], how many of them each row holds [B], and
# whether this decision sampled them [B].
SPAN_IDS_INPUT = "span_ids"
SPAN_LENGTHS_INPUT = "span_lengths"
SPAN_SAMPLED_INPUT = "span_sampled"
SPAN_INPUTS = frozenset({SPAN_IDS_INPUT, SPAN_LENGTHS_INPUT, SPAN_SAMPLED_INPUT})
# The observation entry holding the numbers that describe each decision's command [B, C], built from its span and states.
COMMAND_FEATURES_INPUT = "command_features"


@dataclass(frozen=True, eq=False)
class FlowConditioning:
    """One decision per row: the backbone's ``features [B, S, feature_dim]``, the bool ``feature_mask [B, S]`` that
    marks the positions holding a token, the normalized ``proprio [B, proprio_dim]`` and, from an adapter that hands
    them, the fp32 ``command_features [B, command_feature_dim]`` describing the command each decision acts on.
    ``encoded_with_grad`` is the grad mode in force when it was built. Raises on other shapes and on a row with no
    feature to attend to, whose attention would be NaN; that check reads the mask to the host."""

    features: torch.Tensor
    feature_mask: torch.Tensor
    proprio: torch.Tensor
    encoded_with_grad: bool = field(default_factory=torch.is_grad_enabled)
    command_features: torch.Tensor | None = None

    def __post_init__(self):
        batch = self.features.shape[0] if self.features.dim() == 3 else -1
        if (
            batch < 1
            or self.feature_mask.dtype != torch.bool
            or tuple(self.feature_mask.shape) != tuple(self.features.shape[:2])
            or self.proprio.dim() != 2
            or self.proprio.shape[0] != batch
            or not self.features.is_floating_point()
            or not self.proprio.is_floating_point()
        ):
            raise ValueError(
                f"FlowConditioning needs float features [B, S, C], a bool feature_mask [B, S] and float proprio "
                f"[B, P], got {self.features.dtype} {tuple(self.features.shape)}, {self.feature_mask.dtype} "
                f"{tuple(self.feature_mask.shape)} and {self.proprio.dtype} {tuple(self.proprio.shape)}"
            )
        command = self.command_features
        if command is not None and (command.dtype != torch.float32 or command.dim() != 2 or command.shape[0] != batch):
            raise ValueError(
                f"FlowConditioning needs fp32 command_features [{batch}, C] or none, got {command.dtype} "
                f"{tuple(command.shape)}"
            )
        if not bool(self.feature_mask.any(dim=1).all()):
            raise ValueError("FlowConditioning.feature_mask leaves a row with no feature for the expert to attend to")


def tempered_log_softmax(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """``log_softmax(logits / temperature)`` over the last dimension, the distribution a span token is drawn from and
    scored under. Raises unless the temperature is positive and finite."""
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(
            f"tempered_log_softmax: temperature {temperature} gives no distribution to draw from or score; "
            "sample at a positive, finite temperature"
        )
    return torch.log_softmax(logits / temperature, dim=-1)


@dataclass(frozen=True, eq=False, kw_only=True)
class CommandFlowConditioning(FlowConditioning):
    """A :class:`FlowConditioning` whose features and mask also cover the span the backbone writes after each prompt.
    ``span_ids [B, M]`` holds each row's span in its first slots and 0 after them, and ``span_mask [B, M]`` marks
    those slots. ``span_logits [B, M, V]``, when the encode computed them, are the fp32 logits predicting each slot,
    read at the position before it in the same forward, -inf at every id no span may hold. ``span_sampled [B]`` is
    true where this decision sampled its span, and false where it carries one sampled at an earlier decision, whose
    tokens are none of this decision's. Raises on other shapes or dtypes."""

    span_ids: torch.Tensor
    span_mask: torch.Tensor
    span_logits: torch.Tensor | None
    span_sampled: torch.Tensor

    def __post_init__(self):
        super().__post_init__()
        batch = self.features.shape[0]
        slots = self.span_ids.shape[1] if self.span_ids.dim() == 2 else -1
        logits = self.span_logits
        if (
            self.span_ids.dtype != torch.long
            or tuple(self.span_ids.shape) != (batch, slots)
            or self.span_mask.dtype != torch.bool
            or tuple(self.span_mask.shape) != (batch, slots)
            or (logits is not None and (logits.dtype != torch.float32 or logits.shape[:2] != (batch, slots)))
            or (logits is not None and logits.dim() != 3)
            or self.span_sampled.dtype != torch.bool
            or tuple(self.span_sampled.shape) != (batch,)
        ):
            raise ValueError(
                f"CommandFlowConditioning over {batch} rows needs int64 span_ids [B, M], a bool span_mask [B, M], fp32 "
                f"span_logits [B, M, V] or None and a bool span_sampled [B], got {self.span_ids.dtype} "
                f"{tuple(self.span_ids.shape)}, {self.span_mask.dtype} {tuple(self.span_mask.shape)}, "
                f"{None if logits is None else (logits.dtype, tuple(logits.shape))} and {self.span_sampled.dtype} "
                f"{tuple(self.span_sampled.shape)}"
            )

    @property
    def sampled_span_mask(self) -> torch.Tensor:
        """The bool ``[B, M]`` slots holding a token this decision sampled: every slot of a sampled span, none of a
        carried one."""
        return self.span_mask & self.span_sampled[:, None]

    def require_span_logits(self) -> torch.Tensor:
        """``span_logits``; raises when the encode that built this conditioning computed none."""
        if self.span_logits is None:
            raise ValueError(
                "CommandFlowConditioning was encoded without span logits, as a sampler hands the denoising chain its "
                "conditioning; encode the decision with span_logits=True to score its span"
            )
        return self.span_logits

    def tempered_log_probs(self, temperature: float) -> torch.Tensor:
        """The fp32 ``[B, M, V]`` ``log_softmax(span_logits / temperature)``: the distribution each slot is drawn from
        at that temperature, over the ids a span may hold. Raises unless the temperature is positive and finite, and
        without span logits."""
        return tempered_log_softmax(self.require_span_logits(), temperature)

    def span_log_probs(self, temperature: float) -> torch.Tensor:
        """The fp32 ``[B, M]`` log-probability of each span token under :meth:`tempered_log_probs`, 0 at a slot no span
        holds. A sampler that drew slot ``j`` from ``tempered_log_probs(temperature)[:, j]`` at this batch shape
        recorded these values bit for bit."""
        drawn = self.tempered_log_probs(temperature).gather(-1, self.span_ids[..., None]).squeeze(-1)
        return torch.where(self.span_mask, drawn, 0.0)


class ConditioningAdapterBase(ABC):
    """One backbone's side of a flow-expert policy, and its only model-specific part. ``feature_dim`` is the width of
    the hidden states it hands over, ``proprio_dim`` that of the proprioception and ``command_feature_dim`` that of the
    numbers describing each decision's command, 0 for an adapter that hands none; the expert projects each to its own
    width. An adapter holds no parameter: the backbone and the expert hold every weight."""

    feature_dim: int
    proprio_dim: int
    command_feature_dim: int = 0

    @abstractmethod
    def encode(self, backbone: nn.Module, observations: Mapping[str, torch.Tensor]) -> FlowConditioning:
        """Runs ``backbone`` on one decision per row of ``observations`` and returns the features the expert attends
        to. The policy calls it inside its own forward, so a gradient reaches the backbone when it trains; build the
        conditioning in the grad mode it was called in, which the conditioning records."""

    @abstractmethod
    def decode_actions(self, normalized_actions: torch.Tensor) -> torch.Tensor:
        """A denoised chunk ``[B, T, action_dim]`` in the space the expert was trained in, as the robot's fp32
        actions."""


@dataclass(frozen=True, eq=False)
class SpanDraft:
    """One position of a cached decode over each row's prompt and span, which a sampler drafts spans from: the fp32
    ``logits [B, V]``, -inf at every id outside the span vocabulary, predict span slot ``slots[b]`` of row ``b``,
    negative while the decode still reads that row's prompt, and ``cache`` holds what the next step continues from.
    The logits equal an encode's only up to float rounding."""

    logits: torch.Tensor
    slots: torch.Tensor
    cache: Any


class CommandConditioningAdapterBase(ConditioningAdapterBase):
    """An adapter whose backbone also writes a span after each decision's prompt, such as a chat model's reasoning,
    tool call and turn terminator. ``encode`` appends the span :meth:`with_spans` added and returns a
    :class:`CommandFlowConditioning`. A span holds at most ``max_span_tokens`` ids, each one the bool
    ``span_vocabulary [V]`` admits, and a sampled one ends at the first ``span_terminator_id``. A cached decode,
    :meth:`prefill_span_draft` then :meth:`step_span_draft`, drafts spans for a sampler to verify by encoding them."""

    max_span_tokens: int
    span_terminator_id: int
    span_vocabulary: torch.Tensor

    @abstractmethod
    def encode_frames(self, backbone: nn.Module, observations: Mapping[str, torch.Tensor]) -> Any:
        """The backbone's encoding of the frames of ``observations``, which :meth:`encode` takes as ``frames`` so a
        sampler encodes them once per decision."""

    @abstractmethod
    def encode(
        self,
        backbone: nn.Module,
        observations: Mapping[str, torch.Tensor],
        *,
        frames: Any = None,
        span_logits: bool = True,
    ) -> CommandFlowConditioning:
        """As :meth:`ConditioningAdapterBase.encode`, the span's positions read beside the prompt's. ``frames`` is
        :meth:`encode_frames` of these observations, encoded here when not given; under ``span_logits`` the same
        forward projects the logits predicting each span slot."""

    @abstractmethod
    def prefill_span_draft(
        self, backbone: nn.Module, observations: Mapping[str, torch.Tensor], *, frames: Any
    ) -> SpanDraft:
        """Starts a cached decode of the spans after each prompt of ``observations``: one forward over each row's
        prompt and the span :meth:`with_spans` gave it, on ``frames``, :meth:`encode_frames` of the observations."""

    @abstractmethod
    def step_span_draft(
        self,
        backbone: nn.Module,
        draft: SpanDraft,
        observations: Mapping[str, torch.Tensor],
        span_ids: torch.Tensor,
    ) -> SpanDraft:
        """``draft`` one position on: each row reads the next token of its prompt in ``observations`` while its slot
        is negative, and else slot ``draft.slots`` of ``span_ids [B, max_span_tokens]``."""

    def with_spans(
        self,
        observations: Mapping[str, torch.Tensor],
        span_ids: torch.Tensor,
        span_lengths: torch.Tensor,
        *,
        sampled: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """``observations`` with each row's span: the first ``span_lengths [B]`` of int64 ``span_ids [B,
        max_span_tokens]``, and the bool ``sampled [B]`` marking the rows whose decision sampled theirs. Raises on
        other shapes or dtypes, on a length outside ``[0, max_span_tokens]``, on a span holding an id outside
        ``span_vocabulary`` and on a sampled row whose span is empty. The checks read the spans to the host."""
        batch = span_lengths.shape[0] if span_lengths.dim() == 1 else -1
        name = type(self).__name__
        if (
            span_ids.dtype != torch.long
            or tuple(span_ids.shape) != (batch, self.max_span_tokens)
            or span_lengths.dtype != torch.long
            or sampled.dtype != torch.bool
            or tuple(sampled.shape) != (batch,)
        ):
            raise ValueError(
                f"{name}.with_spans takes int64 span_ids [B, {self.max_span_tokens}], int64 span_lengths [B] and a "
                f"bool sampled [B], got {span_ids.dtype} {tuple(span_ids.shape)}, {span_lengths.dtype} "
                f"{tuple(span_lengths.shape)} and {sampled.dtype} {tuple(sampled.shape)}: pad each span with zeros to "
                "max_span_tokens and give its length"
            )
        if bool(((span_lengths < 0) | (span_lengths > self.max_span_tokens)).any()):
            raise ValueError(
                f"{name}.with_spans: span lengths {span_lengths.tolist()} fall outside 0 to max_span_tokens "
                f"{self.max_span_tokens}; cut the span, or build the adapter with a larger max_span_tokens"
            )
        held = span_ids[torch.arange(self.max_span_tokens, device=span_ids.device)[None] < span_lengths[:, None]]
        vocabulary = self.span_vocabulary.to(held.device)
        admitted = (held >= 0) & (held < vocabulary.shape[0]) & vocabulary[held.clamp(0, vocabulary.shape[0] - 1)]
        excluded = held[~admitted]
        if excluded.numel():
            raise ValueError(
                f"{name}.with_spans: the spans hold ids {sorted(set(excluded.tolist()))}, which no span may hold: an "
                "image or video placeholder the backbone would read as a frame, or an id the tokenizer does not "
                "have. Write a span from text through the tokenizer, or draw it with sample_span, which never draws "
                "them"
            )
        if bool((sampled & (span_lengths == 0)).any()):
            raise ValueError(
                f"{name}.with_spans: a row marked sampled holds an empty span; a sampled span holds at least its first "
                "token, so mark an empty span unsampled"
            )
        return {
            **observations,
            SPAN_IDS_INPUT: span_ids,
            SPAN_LENGTHS_INPUT: span_lengths,
            SPAN_SAMPLED_INPUT: sampled,
        }
