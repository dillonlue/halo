"""A tiny backbone behind the flow expert for CPU tests: token embeddings and a per-token MLP over a right-padded
instruction, its adapter handing the hidden states, their pad mask and the state to the expert and decoding a chunk by
a fixed affine map, the policy joining them, and observation tensors for it."""

import torch
import torch.nn.functional as F
from torch import nn

from halo.robotics.policies.flow_expert.conditioning import ConditioningAdapterBase, FlowConditioning
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy

TINY_VOCAB = 8
TINY_PROMPT_LENGTH = 4
TINY_STATE_DIM = 3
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


def tiny_noisy_actions(config: FlowExpertConfig, batch: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, config.chunk_size, config.action_dim, generator=generator)
