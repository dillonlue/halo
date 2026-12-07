"""GEM-4-VLA's action head: an MLP-ResNet whose blocks each read one Gemma layer, attending jointly over the action
positions themselves, Gemma's states at the action queries, at the task tokens (scene, wrist, proprio, prompt) and at
the soft prompt. The arithmetic follows upstream op for op, so a bf16 forward rounds where upstream's does."""

import math

import torch
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer

ROPE_BASE = 10000.0
# The logit a padded prompt position gets; upstream's value, not -inf, so a bf16 softmax rounds as it does there.
MASKED_LOGIT = -1e4


def rotary_tables(lengths: set[int], head_dim: int, device: torch.device, dtype: torch.dtype) -> dict:
    """``{length: (cos, sin)}`` for each stream length, built as upstream builds them once its policy is cast to the
    compute dtype: fp32 frequencies rounded to ``dtype``, positions in ``dtype`` and their product in ``dtype``. The
    release trained in bf16, so its task stream's positions past 256 are bf16-rounded too."""
    inv_freq = (1.0 / (ROPE_BASE ** (torch.arange(0, head_dim, 2).float() / head_dim))).to(device=device, dtype=dtype)
    tables = {}
    for length in lengths:
        # An elementwise product, as upstream's outer-product einsum computes it; never a matmul TF32 would round.
        freqs = torch.arange(length, device=device, dtype=dtype)[:, None] * inv_freq[None, :]
        angles = torch.cat([freqs, freqs], dim=-1)
        tables[length] = (angles.cos(), angles.sin())
    return tables


def _rotate_interleaved_pairs(x: torch.Tensor) -> torch.Tensor:
    # Upstream rotates interleaved pairs against a cos/sin laid out in halves; kept as is, since the weights learned it.
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).reshape_as(x)


def _apply_rotary(x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = table
    return (x * cos) + (_rotate_interleaved_pairs(x) * sin)


class Gem4HeadBlock(GradientCheckpointingLayer):
    """One head block: four key/value streams under one softmax, then a pre-LN GELU MLP added back through a
    per-channel layer scale."""

    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_self = nn.Linear(hidden_size, hidden_size)
        self.v_self = nn.Linear(hidden_size, hidden_size)
        self.k_adapter = nn.Linear(hidden_size, hidden_size)
        self.v_adapter = nn.Linear(hidden_size, hidden_size)
        self.k_task = nn.Linear(hidden_size, hidden_size)
        self.v_task = nn.Linear(hidden_size, hidden_size)
        self.k_soft_prompt = nn.Linear(hidden_size, hidden_size)
        self.v_soft_prompt = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.layer_scale = nn.Parameter(torch.empty(hidden_size))

    def forward(
        self,
        x: torch.Tensor,
        action_states: torch.Tensor,
        task_states: torch.Tensor,
        soft_prompt_states: torch.Tensor,
        task_mask: torch.Tensor,
        rotary: dict,
    ) -> torch.Tensor:
        """``x`` is ``[B, T, D]``; the states are ``[B, K, D]`` slices of one Gemma layer; ``task_mask`` is ``[B, K_task]``
        with False at padded prompt positions."""
        batch, steps, width = x.shape

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, t.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        q = _apply_rotary(heads(self.q_proj(x)), rotary[steps])
        keys = (
            _apply_rotary(heads(self.k_self(x)), rotary[steps]),
            _apply_rotary(heads(self.k_adapter(action_states)), rotary[action_states.shape[1]]),
            _apply_rotary(heads(self.k_task(task_states)), rotary[task_states.shape[1]]),
            _apply_rotary(heads(self.k_soft_prompt(soft_prompt_states)), rotary[soft_prompt_states.shape[1]]),
        )
        values = (
            heads(self.v_self(x)),
            heads(self.v_adapter(action_states)),
            heads(self.v_task(task_states)),
            heads(self.v_soft_prompt(soft_prompt_states)),
        )
        scores = torch.cat([torch.matmul(q, k.transpose(-2, -1)) for k in keys], dim=-1) / math.sqrt(self.head_dim)
        attended = torch.ones(batch, scores.shape[-1], dtype=torch.bool, device=x.device)
        task_start = steps + action_states.shape[1]
        attended[:, task_start : task_start + task_states.shape[1]] = task_mask
        scores = scores.masked_fill(~attended[:, None, None, :], MASKED_LOGIT)
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, torch.cat(values, dim=2)).transpose(1, 2).reshape(batch, steps, width)
        return x + self.ffn(self.o_proj(out) + x) * self.layer_scale


class Gem4ActionHead(nn.Module):
    """``LN -> Linear -> ReLU``, the blocks, then ``LN -> Linear``: ``[B, T, action_dim * D]`` in, ``[B, T, D]`` out."""

    def __init__(self, hidden_size: int, action_dim: int, num_blocks: int, num_heads: int):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(action_dim * hidden_size)
        self.fc1 = nn.Linear(action_dim * hidden_size, hidden_size)
        self.relu = nn.ReLU()
        self.blocks = nn.ModuleList(Gem4HeadBlock(hidden_size, num_heads) for _ in range(num_blocks))
        self.layer_norm2 = nn.LayerNorm(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        action_states: list[torch.Tensor],
        task_states: list[torch.Tensor],
        soft_prompt_states: list[torch.Tensor],
        task_mask: torch.Tensor,
    ) -> torch.Tensor:
        """The per-block state lists hold one ``[B, K, D]`` tensor per block, in block order."""
        x = self.relu(self.fc1(self.layer_norm1(x)))
        lengths = {x.shape[1], action_states[0].shape[1], task_states[0].shape[1], soft_prompt_states[0].shape[1]}
        rotary = rotary_tables(lengths, self.blocks[0].head_dim, x.device, x.dtype)
        for block, action, task, soft_prompt in zip(
            self.blocks, action_states, task_states, soft_prompt_states, strict=True
        ):
            x = block(x, action, task, soft_prompt, task_mask, rotary)
        return self.fc2(self.layer_norm2(x))
