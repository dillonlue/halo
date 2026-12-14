"""A tiny backbone behind the flow expert for CPU tests: token embeddings and a per-token MLP over a right-padded
instruction, its adapter handing the hidden states, their pad mask and the state to the expert and decoding a chunk by
a fixed affine map, a command adapter writing a span after the instruction whose draft can be set apart from its
encode, the policies joining them, and observation tensors for them."""

import torch
import torch.nn.functional as F
from torch import nn

from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertConfig, CommandFlowExpertPolicy
from halo.robotics.policies.flow_expert.conditioning import (
    SPAN_IDS_INPUT,
    SPAN_LENGTHS_INPUT,
    SPAN_SAMPLED_INPUT,
    CommandConditioningAdapterBase,
    CommandFlowConditioning,
    ConditioningAdapterBase,
    FlowConditioning,
    SpanDraft,
)
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy

TINY_VOCAB = 8
TINY_PROMPT_LENGTH = 4
TINY_STATE_DIM = 3
# The ids a tiny command span may hold besides its terminator, which ends it.
TINY_SPAN_IDS = (1, 2, 3)
TINY_SPAN_TERMINATOR = 7
# The robot's actions are ACTION_SCALE times the normalized chunk plus ACTION_OFFSET.
ACTION_SCALE = 2.0
ACTION_OFFSET = 0.5
# The backbone LoRA adapts, by full module path: its two MLP projections and nothing of the expert's.
TINY_BACKBONE_LORA_TARGETS = r"backbone\.(up_proj|down_proj)"


class TinyBackbone(nn.Module):
    """A plain module, not a ``PreTrainedModel``: nothing marks its weights as initialized."""

    def __init__(self, width: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(TINY_VOCAB, width)
        self.up_proj = nn.Linear(width, 2 * width)
        self.down_proj = nn.Linear(2 * width, width)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        return hidden + self.down_proj(F.silu(self.up_proj(hidden)))


class TinyAdapter(ConditioningAdapterBase):
    """Hands the backbone's hidden states of the instruction, masked by its attention mask, and the state as is."""

    proprio_dim = TINY_STATE_DIM

    def __init__(self, feature_dim: int):
        self.feature_dim = feature_dim

    def encode(self, backbone, observations):
        return FlowConditioning(
            features=backbone(observations["input_ids"]),
            feature_mask=observations["attention_mask"].bool(),
            proprio=observations["state"],
        )

    def decode_actions(self, normalized_actions):
        return normalized_actions.float() * ACTION_SCALE + ACTION_OFFSET


class TinyCommandAdapter(CommandConditioningAdapterBase):
    """A command adapter over :class:`TinyBackbone`: each row's span written after its instruction, the backbone's
    states over both as features, and each span slot's logits through the tied embedding at the position before it,
    so a token's distribution reads the token before it alone. Its draft computes the same logits one row at a time,
    plus ``draft_bias [TINY_VOCAB]``, so that a sampler's draft can be set to differ from what verifies it."""

    proprio_dim = TINY_STATE_DIM
    span_terminator_id = TINY_SPAN_TERMINATOR

    def __init__(self, feature_dim: int, max_span_tokens: int, draft_bias: torch.Tensor | None = None):
        self.feature_dim = feature_dim
        self.max_span_tokens = max_span_tokens
        self.span_vocabulary = torch.zeros(TINY_VOCAB, dtype=torch.bool)
        self.span_vocabulary[[*TINY_SPAN_IDS, TINY_SPAN_TERMINATOR]] = True
        self.draft_bias = torch.zeros(TINY_VOCAB) if draft_bias is None else draft_bias

    def encode_frames(self, backbone, observations):
        return None

    def encode(self, backbone, observations, *, frames=None, span_logits=True):
        input_ids, attention_mask = observations["input_ids"], observations["attention_mask"]
        span_ids, span_lengths = observations[SPAN_IDS_INPUT], observations[SPAN_LENGTHS_INPUT]
        slots = torch.arange(self.max_span_tokens)
        span_mask = slots[None] < span_lengths[:, None]
        positions = attention_mask.sum(dim=1, keepdim=True) + slots[None]
        written = torch.where(span_mask, span_ids, input_ids.gather(1, positions))
        hidden = backbone(input_ids.scatter(1, positions, written))
        before = hidden.gather(1, (positions - 1)[..., None].expand(-1, -1, hidden.shape[-1]))
        return CommandFlowConditioning(
            features=hidden,
            feature_mask=attention_mask.scatter(1, positions, span_mask.to(attention_mask.dtype)).bool(),
            proprio=observations["state"],
            span_ids=torch.where(span_mask, span_ids, 0),
            span_mask=span_mask,
            span_logits=self._logits(backbone, before) if span_logits else None,
            span_sampled=observations[SPAN_SAMPLED_INPUT],
        )

    def prefill_span_draft(self, backbone, observations, *, frames):
        prompt_lengths = observations["attention_mask"].sum(dim=1)
        slots = (prompt_lengths + observations[SPAN_LENGTHS_INPUT]).min() - prompt_lengths
        return self._draft(backbone, observations, observations[SPAN_IDS_INPUT], slots)

    def step_span_draft(self, backbone, draft, observations, span_ids):
        return self._draft(backbone, observations, span_ids, draft.slots + 1)

    def decode_actions(self, normalized_actions):
        return normalized_actions.float() * ACTION_SCALE + ACTION_OFFSET

    def _logits(self, backbone: TinyBackbone, hidden: torch.Tensor) -> torch.Tensor:
        """fp32 logits of ``hidden [..., width]`` through the embedding, scaled to a spread a few ids share, -inf
        outside the span vocabulary."""
        logits = hidden @ backbone.embed_tokens.weight.T / self.feature_dim**0.5
        return logits.float().masked_fill(~self.span_vocabulary, float("-inf"))

    def _draft(self, backbone, observations, span_ids, slots) -> SpanDraft:
        """The draft predicting slot ``slots[b]`` of each row from the token before it, which a negative slot's
        prompt holds."""
        input_ids = observations["input_ids"]
        before = (observations["attention_mask"].sum(dim=1) + slots - 1).clamp(min=0)
        previous = torch.where(
            slots[:, None] > 0,
            span_ids.gather(1, (slots - 1).clamp(0, self.max_span_tokens - 1)[:, None]),
            input_ids.gather(1, before[:, None]),
        )
        logits = self._logits(backbone, backbone(previous))[:, 0] + self.draft_bias
        return SpanDraft(logits=logits, slots=slots, cache=None)


def tiny_flow_expert_config(config_class: type[FlowExpertConfig] = FlowExpertConfig, **overrides) -> FlowExpertConfig:
    """A ``config_class`` at the tiny expert's sizes, ``overrides`` set over them."""
    fields = {
        "chunk_size": 2,
        "action_dim": 2,
        "hidden_size": 32,
        "num_layers": 2,
        "num_heads": 4,
        "intermediate_size": 64,
        "num_action_queries": 2,
    }
    return config_class(**{**fields, **overrides})


def tiny_flow_expert_policy(feature_dim: int = 24, seed: int = 0, **overrides) -> FlowExpertPolicy:
    """A random policy over a :class:`TinyBackbone` ``feature_dim`` wide, drawn from ``seed``."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        backbone = TinyBackbone(feature_dim)
        return FlowExpertPolicy(tiny_flow_expert_config(**overrides), backbone, TinyAdapter(feature_dim))


def tiny_observations(tasks: list[int], seed: int = 0) -> dict[str, torch.Tensor]:
    """One row per task token: the instruction ``[task, 4, 5]`` with its last token padded off in row 0, as HF's
    integer attention mask marks it, and a random fp32 state."""
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.tensor([[task, 4, 5, 0] for task in tasks])
    attention_mask = torch.ones_like(input_ids)
    attention_mask[:, -1] = 0
    attention_mask[0, -2] = 0
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "state": torch.randn(len(tasks), TINY_STATE_DIM, generator=generator),
    }


def tiny_command_policy(
    max_span_tokens: int, feature_dim: int = 24, seed: int = 0, draft_bias: torch.Tensor | None = None
) -> CommandFlowExpertPolicy:
    """A random command flow policy over a :class:`TinyBackbone` ``feature_dim`` wide and a
    :class:`TinyCommandAdapter`, drawn from ``seed``."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        backbone = TinyBackbone(feature_dim)
        adapter = TinyCommandAdapter(feature_dim, max_span_tokens, draft_bias)
        return CommandFlowExpertPolicy(tiny_flow_expert_config(CommandFlowExpertConfig), backbone, adapter)


def tiny_command_observations(adapter: TinyCommandAdapter, tasks: list[int], seed: int = 0) -> dict[str, torch.Tensor]:
    """:func:`tiny_observations` of ``tasks`` with room after each instruction for a span of the adapter's bound, each
    row's span empty."""
    observations = tiny_observations(tasks, seed)
    for name in ("input_ids", "attention_mask"):
        observations[name] = F.pad(observations[name], (0, adapter.max_span_tokens))
    rows = len(tasks)
    return adapter.with_spans(
        observations,
        torch.zeros(rows, adapter.max_span_tokens, dtype=torch.long),
        torch.zeros(rows, dtype=torch.long),
        sampled=torch.zeros(rows, dtype=torch.bool),
    )


def draw_command_projection(policy: FlowExpertPolicy, seed: int = 0) -> None:
    """Draws the output layer of the expert's command projection, which starts at zero, from ``seed``, as training
    would move it, so the command features move the velocity."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        layer = policy.expert.command_proj[-1]
        torch.nn.init.normal_(layer.weight, std=0.1)
        torch.nn.init.normal_(layer.bias, std=0.1)


def tiny_noisy_actions(config: FlowExpertConfig, batch: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, config.chunk_size, config.action_dim, generator=generator)
