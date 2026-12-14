# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for Halo from lerobot v0.6.0 (30da8e68), src/lerobot/policies/smolvla/modeling_smolvla.py and
# smolvlm_with_expert.py. Changes: the prefix and the action expert run as separate forwards of one module, the prefix
# returning every text layer's keys and values as the conditioning in place of a cache dict; each decoder layer is a
# module with its own forward; the joint training forward, real-time chunking, image special tokens, prefix padding,
# the ALOHA adapters and torch.compile are dropped, the time embedding moves to time_embedding.py, and the conditioning
# also carries the last text layer's hidden states, which a value head pools, and the grad mode it was encoded in.
# RoPE, the masks, the eager attention and every dtype cast are lerobot's.
"""SmolVLA's flow policy: a SmolVLM2 prefix over the cameras, the instruction and the state, whose per-layer keys and
values condition a half-width Llama action expert that predicts the velocity of a noisy action chunk, and whose last
hidden states a value head reads. The prefix runs once per decision and the expert once per denoising step, both as
calls of this module."""

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import LlamaConfig, PreTrainedModel
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector, SmolVLMVisionTransformer
from transformers.utils import ModelOutput

from halo.robotics.policies.smolvla.config import SmolVLAConfig
from halo.robotics.policies.smolvla.normalization import unnormalize_mean_std
from halo.robotics.policies.time_embedding import sinusoidal_time_embedding
from halo.robotics.policies.value_head import StateValueHead

# lerobot's apply_rope default: SmolVLA never reads the text config's rope_theta.
ROPE_MAX_WAVELENGTH = 10_000


@dataclass
class SmolVLAConditioning(ModelOutput):
    """One decision's prefix per row: ``pad_mask [B, P]`` marks the positions holding tokens, ``prefix_keys`` and
    ``prefix_values`` hold one ``[B, P, kv_heads, head_dim]`` tensor per text layer, keys after RoPE, and
    ``prefix_hidden [B, P, hidden]`` is the last text layer's output, which the value head pools. Encoded with grad
    enabled, they carry the prefix's gradient into every call that reads them; ``encoded_with_grad`` records that
    mode."""

    pad_mask: torch.Tensor | None = None
    prefix_keys: tuple[torch.Tensor, ...] | None = None
    prefix_values: tuple[torch.Tensor, ...] | None = None
    prefix_hidden: torch.Tensor | None = None
    encoded_with_grad: bool | None = None


@dataclass
class SmolVLAOutput(ModelOutput):
    """The fp32 ``velocity [B, chunk_size, max_action_dim]`` when the forward was given noisy actions, the
    ``conditioning`` it encoded or was given, and the value head's fp32 ``state_values [B]`` under ``with_values``."""

    velocity: torch.Tensor | None = None
    conditioning: SmolVLAConditioning | None = None
    state_values: torch.Tensor | None = None


def build_expert_config(config: SmolVLAConfig) -> LlamaConfig:
    """The action expert's layout: the text model's heads, head size and depth at ``expert_width_multiplier`` of its
    width, its MLP four times two thirds of that width rounded up to a multiple of 256."""
    expert = copy.deepcopy(config.text_config)
    expert.hidden_size = int(config.text_config.hidden_size * config.expert_width_multiplier)
    intermediate = 4 * int(2 * expert.hidden_size / 3)
    expert.intermediate_size = 256 * ((intermediate + 255) // 256)
    return expert


def rotary_position_embedding(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """RoPE at ``positions [B, L]`` on ``x [B, L, H, D]``, rotating the two halves of D in fp32, returned in ``x``'s
    dtype."""
    half = x.shape[-1] // 2
    dtype = x.dtype
    x = x.to(torch.float32)
    exponents = (2.0 / x.shape[-1]) * torch.arange(half, dtype=torch.float32, device=x.device)
    timescale = ROPE_MAX_WAVELENGTH**exponents
    radians = (positions[..., None].to(torch.float32) / timescale[None, None, :])[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    first, second = x.split(half, dim=-1)
    rotated = torch.empty_like(x)
    rotated[..., :half] = first * cos - second * sin
    rotated[..., half:] = second * cos + first * sin
    return rotated.to(dtype)


def build_attention_mask(pad_mask: torch.Tensor, block_starts: torch.Tensor) -> torch.Tensor:
    """``[B, L, L]``, True where a token attends: to every non-padding token whose count of block starts up to it is at
    most its own (big_vision's prefix-LM mask)."""
    blocks = torch.cumsum(block_starts, dim=1)
    return (blocks[:, None, :] <= blocks[:, :, None]) & (pad_mask[:, None, :] * pad_mask[:, :, None])


def eager_attention(
    mask: torch.Tensor, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, num_kv_heads: int
) -> torch.Tensor:
    """Grouped-query attention of ``query [B, Q, H, D]`` over ``key``/``value [B, K, num_kv_heads, D]`` where
    ``mask [B, Q, K]`` allows it: scores and softmax in fp32, the weighted sum in ``value``'s dtype. ``[B, Q, H·D]``."""
    batch, length, _, head_dim = key.shape
    heads = query.shape[2]
    groups = heads // num_kv_heads
    key = key[:, :, :, None, :].expand(batch, length, num_kv_heads, groups, head_dim).reshape(batch, length, heads, -1)
    value = value[:, :, :, None, :].expand(batch, length, num_kv_heads, groups, head_dim)
    value = value.reshape(batch, length, heads, head_dim)
    scores = torch.matmul(
        query.to(torch.float32).transpose(1, 2), key.to(torch.float32).transpose(1, 2).transpose(2, 3)
    )
    scores *= head_dim**-0.5
    scores = torch.where(mask[:, None, :, :], scores, torch.finfo(torch.float32).min)
    probs = F.softmax(scores, dim=-1).to(value.dtype)
    output = torch.matmul(probs, value.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
    return output.reshape(batch, -1, heads * head_dim)


class SmolVLAAttention(nn.Module):
    """A Llama layer's query, key, value and output projections. Keys and values read ``key_value_input_size``
    features: the layer's own width, or the prefix's key width in an expert layer that cross-attends."""

    def __init__(self, config: LlamaConfig, key_value_input_size: int):
        super().__init__()
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        heads, kv_width = config.num_attention_heads * self.head_dim, self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, heads, bias=config.attention_bias)
        self.k_proj = nn.Linear(key_value_input_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(key_value_input_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(heads, config.hidden_size, bias=config.attention_bias)


class SmolVLADecoderLayer(nn.Module):
    """A Llama decoder layer of SmolVLM2's text model or of the action expert. A self-attention layer attends over the
    prefix's keys and values, when given, followed by its own; a cross-attention layer (``cross_attention_input_size``
    set) attends only to the prefix's, projected by its own key and value projections."""

    # The first layer of each stack takes an fp32 hidden state (the prefix, which the fp32 state token promotes, and the
    # expert's action-time embedding), so the FSDP2 wrap leaves its forward-input cast off, the policy's fp32 noisy
    # actions and times included.
    _fp32_interlayer_residual = True

    def __init__(self, config: LlamaConfig, cross_attention_input_size: int | None = None):
        super().__init__()
        self.cross_attention = cross_attention_input_size is not None
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = SmolVLAAttention(config, cross_attention_input_size or config.hidden_size)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LlamaMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prefix_key: torch.Tensor | None = None,
        prefix_value: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """The layer's output ``[B, L, hidden]`` and, for a self-attention layer, its own keys (after RoPE) and values
        ``[B, L, kv_heads, head_dim]``. ``attention_mask [B, L, P + L]`` covers the prefix's positions, then the
        layer's own; a cross-attention layer reads its first P columns and numbers its queries from 0."""
        attention = self.self_attn
        normed = self.input_layernorm(hidden_states).to(attention.q_proj.weight.dtype)
        shape = (*normed.shape[:-1], -1, attention.head_dim)
        query = attention.q_proj(normed).view(shape)
        own_key = own_value = None
        if self.cross_attention:
            key = attention.k_proj(prefix_key.to(attention.k_proj.weight.dtype).flatten(2))
            value = attention.v_proj(prefix_value.to(attention.v_proj.weight.dtype).flatten(2))
            key = key.view(*prefix_key.shape[:2], -1, attention.head_dim)
            value = value.view(*prefix_value.shape[:2], -1, attention.head_dim)
            query = rotary_position_embedding(query, position_ids - position_ids.min(dim=1, keepdim=True).values)
            attention_mask = attention_mask[:, :, : key.shape[1]]
        else:
            own_key, own_value = attention.k_proj(normed).view(shape), attention.v_proj(normed).view(shape)
            query, own_key = (
                rotary_position_embedding(query, position_ids),
                rotary_position_embedding(own_key, position_ids),
            )
            key, value = own_key, own_value
            if prefix_key is not None:
                key, value = torch.cat([prefix_key, key], dim=1), torch.cat([prefix_value, value], dim=1)
        output = eager_attention(attention_mask, query, key, value, attention.num_kv_heads)
        hidden = attention.o_proj(output.to(attention.o_proj.weight.dtype))
        hidden += hidden_states
        residual = hidden.clone()
        hidden = self.mlp(self.post_attention_layernorm(hidden))
        hidden += residual
        return hidden, own_key, own_value


class SmolVLAPolicy(PreTrainedModel):
    """SmolVLA's velocity network behind the :class:`~halo.robotics.policies.flow_policy.FlowPolicy` interface:
    :meth:`encode_observation` builds a decision's conditioning, :meth:`velocity` predicts the flow velocity under it
    and :meth:`decode_actions` maps a denoised chunk to the robot's actions; with a value head, :meth:`state_values`
    values the decision's state from the conditioning alone. Time runs from noise at τ=1 to the action at τ=0, with
    ``x_τ = τ·ε + (1-τ)·a`` and velocity ``ε - a``, SmolVLA's own convention."""

    config: SmolVLAConfig
    config_class = SmolVLAConfig
    base_model_prefix = "smolvla"
    main_input_name = "pixel_values"
    _supports_sdpa = True
    _no_split_modules = ["SmolVLADecoderLayer", "SmolVLMEncoderLayer"]
    # The action expert beside the VLM trunk, as lerobot's train_expert_only trains it with train_state_proj: the
    # expert's layers and norm and the state, action and time projections.
    ACTION_EXPERT_MODULES: ClassVar[tuple[str, ...]] = (
        "expert_layers",
        "expert_norm",
        "state_proj",
        "action_in_proj",
        "action_out_proj",
        "action_time_mlp_in",
        "action_time_mlp_out",
    )

    def __init__(self, config: SmolVLAConfig):
        super().__init__(config)
        text, expert = config.text_config, build_expert_config(config)
        prefix_key_width = text.num_key_value_heads * text.head_dim
        self.vision_model = SmolVLMVisionTransformer(config.vision_config)
        self.connector = SmolVLMConnector(config)
        self.embed_tokens = nn.Embedding(text.vocab_size, text.hidden_size, text.pad_token_id)
        self.text_layers = nn.ModuleList(SmolVLADecoderLayer(text) for _ in range(text.num_hidden_layers))
        self.expert_layers = nn.ModuleList(
            SmolVLADecoderLayer(expert, None if index % config.self_attn_every_n_layers == 0 else prefix_key_width)
            for index in range(text.num_hidden_layers)
        )
        self.expert_norm = LlamaRMSNorm(expert.hidden_size, eps=expert.rms_norm_eps)
        self.state_proj = nn.Linear(config.max_state_dim, text.hidden_size)
        self.action_in_proj = nn.Linear(config.max_action_dim, expert.hidden_size)
        self.action_out_proj = nn.Linear(expert.hidden_size, config.max_action_dim)
        self.action_time_mlp_in = nn.Linear(2 * expert.hidden_size, expert.hidden_size)
        self.action_time_mlp_out = nn.Linear(expert.hidden_size, expert.hidden_size)
        self.value_head: StateValueHead | None = None
        self.post_init()
        # After post_init, whose generic init would overwrite RLinf's: a head built here starts as an attached one.
        if config.value_head:
            self.attach_value_head()

    def attach_value_head(self) -> None:
        """Add a fresh :class:`StateValueHead` over the prefix's last hidden states, at the device and dtype of the
        action head, and set ``value_head`` in the config, so a saved policy reloads with it. Run before sharding or
        building an optimizer; raises when the policy has one."""
        if self.value_head is not None:
            raise ValueError("SmolVLAPolicy already has a value head")
        anchor = self.action_out_proj.weight
        head = StateValueHead(
            self.config.text_config.hidden_size,
            self.config.value_head_widths,
            detach_input=self.config.detach_critic_input,
        )
        self.value_head = head.to(device=anchor.device, dtype=anchor.dtype)
        self.config.value_head = True

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        image_masks: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        noisy_actions: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        conditioning: SmolVLAConditioning | None = None,
        with_values: bool = False,
    ) -> SmolVLAOutput:
        """Encodes the observation unless ``conditioning`` is given, then, given ``noisy_actions [B, chunk_size,
        max_action_dim]`` at ``timesteps [B]``, predicts their velocity, and under ``with_values`` values each row's
        state from the conditioning. The observation is ``pixel_values [B, cameras, 3, S, S]`` in [-1, 1],
        ``image_masks [B, cameras]``, the right-padded instruction ``input_ids`` and ``attention_mask [B, T]``, and the
        normalized, zero-padded ``state [B, max_state_dim]``. Raises under ``with_values`` without a value head, and
        when a grad-enabled call reuses a conditioning encoded without grad while the prefix holds a trainable
        parameter: its gradient would be lost, and after an update the conditioning would be stale."""
        if with_values and self.value_head is None:
            raise ValueError(
                "SmolVLAPolicy.forward was asked for state values and has no value head: set value_head in its "
                "config, or call attach_value_head before sharding"
            )
        observation = (pixel_values, image_masks, input_ids, attention_mask, state)
        if conditioning is None:
            if any(tensor is None for tensor in observation):
                raise ValueError(
                    "SmolVLAPolicy.forward needs every observation tensor, or the conditioning they encode"
                )
            conditioning = self._encode_prefix(*observation)
        elif any(tensor is not None for tensor in observation):
            raise ValueError("SmolVLAPolicy.forward takes an observation or its conditioning, not both")
        elif noisy_actions is None and not with_values:
            raise ValueError(
                "SmolVLAPolicy.forward was given a conditioning with no noisy actions to score under it and no "
                "with_values"
            )
        # The recorded grad mode, not the keys' requires_grad: no key reads the last text layer past its input norm
        # and key projection, and those parameters may be all that trains.
        elif torch.is_grad_enabled() and not conditioning.encoded_with_grad and self._has_trainable_prefix():
            raise ValueError(
                "SmolVLAPolicy.forward: a gradient-bearing call was given a conditioning encoded without grad while the "
                "prefix trains; encode_observation again under grad for every update"
            )
        if (noisy_actions is None) != (timesteps is None):
            raise ValueError("SmolVLAPolicy.forward takes noisy_actions and timesteps together")
        velocity = None if noisy_actions is None else self._expert_velocity(noisy_actions, timesteps, conditioning)
        values = self.value_head(conditioning.prefix_hidden, conditioning.pad_mask) if with_values else None
        return SmolVLAOutput(velocity=velocity, conditioning=conditioning, state_values=values)

    def encode_observation(self, observations: Mapping[str, torch.Tensor]) -> SmolVLAConditioning:
        """The conditioning of one decision per row, computed once and read by every velocity call of that decision.
        ``observations`` holds the forward's observation tensors, as ``build_smolvla_inputs`` returns them. Runs as a
        call of this module, so FSDP2's hooks unshard and reshard around it."""
        return self(**observations).conditioning

    def state_values(self, conditioning: SmolVLAConditioning) -> torch.Tensor:
        """The value head's fp32 ``[B]`` value of each decision's pre-action state: the masked mean of the prefix's
        last hidden states through its MLP, never a sampled action or a denoising state. Runs as a call of this module,
        so FSDP2's hooks unshard and reshard around it; raises without a value head."""
        return self(conditioning=conditioning, with_values=True).state_values

    def velocity(
        self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, conditioning: SmolVLAConditioning
    ) -> torch.Tensor:
        """The fp32 velocity ``[B, chunk_size, max_action_dim]`` of ``noisy_actions`` at fp32 ``timesteps [B]`` under
        ``conditioning``, in Halo's Flow-SDE convention unchanged. Runs as a call of this module, so FSDP2's hooks
        unshard and reshard around it and a gradient reaches every parameter it reads."""
        return self(noisy_actions=noisy_actions, timesteps=timesteps, conditioning=conditioning).velocity

    def decode_actions(self, normalized_actions: torch.Tensor) -> torch.Tensor:
        """A normalized chunk ``[B, T, max_action_dim]`` as the robot's fp32 actions ``[B, T, action_dim]``: the padding
        dropped, then unnormalized with ``action_stats``."""
        return unnormalize_mean_std(normalized_actions[..., : self.config.action_dim], self.config.action_stats)

    def _has_trainable_prefix(self) -> bool:
        prefix = (self.vision_model, self.connector, self.embed_tokens, self.text_layers, self.state_proj)
        return any(parameter.requires_grad for module in prefix for parameter in module.parameters())

    def _encode_prefix(
        self,
        pixel_values: torch.Tensor,
        image_masks: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        state: torch.Tensor,
    ) -> SmolVLAConditioning:
        """Each camera's image tokens, scaled by √width in their own dtype, then the instruction's embeddings, scaled
        by √width in Python float, then one state token that sees everything before it and nothing sees."""
        embeds, pad_masks, block_starts = [], [], []
        for camera in range(pixel_values.shape[1]):
            frames = pixel_values[:, camera].contiguous().to(self.vision_model.dtype)
            image = self.connector(self.vision_model(pixel_values=frames).last_hidden_state)
            image = image * torch.tensor(image.shape[-1] ** 0.5, dtype=image.dtype, device=image.device)
            embeds.append(image)
            pad_masks.append(image_masks[:, camera, None].expand(-1, image.shape[1]))
            block_starts.append(torch.zeros_like(pad_masks[-1]))
        language = self.embed_tokens(input_ids)
        embeds.append(language * math.sqrt(language.shape[-1]))
        pad_masks.append(attention_mask)
        block_starts.append(torch.zeros_like(attention_mask))
        embeds.append(self.state_proj(state.to(self.state_proj.weight.dtype))[:, None, :])
        pad_masks.append(torch.ones_like(attention_mask[:, :1]))
        block_starts.append(torch.ones_like(attention_mask[:, :1]))
        hidden, pad_mask = torch.cat(embeds, dim=1), torch.cat(pad_masks, dim=1)
        mask = build_attention_mask(pad_mask, torch.cat(block_starts, dim=1))
        positions = torch.cumsum(pad_mask, dim=1) - 1
        keys, values = [], []
        for layer in self.text_layers:
            hidden, key, value = layer(hidden, positions, mask)
            keys.append(key)
            values.append(value)
        return SmolVLAConditioning(
            pad_mask=pad_mask,
            prefix_keys=tuple(keys),
            prefix_values=tuple(values),
            prefix_hidden=hidden,
            encoded_with_grad=torch.is_grad_enabled(),
        )

    def _expert_velocity(
        self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, conditioning: SmolVLAConditioning
    ) -> torch.Tensor:
        """The expert over the chunk's tokens, causal among themselves, each seeing every prefix token; its queries sit
        at the positions after the prefix's tokens. Raises on any shape but the chunk's and on a non-fp32 input: bf16
        rounds τ=0.7 to 0.6992, which turns the time embedding's fastest feature by 1.2 rad."""
        config = self.config
        batch = conditioning.pad_mask.shape[0]
        if noisy_actions.shape != (batch, config.chunk_size, config.max_action_dim) or timesteps.shape != (batch,):
            raise ValueError(
                f"SmolVLAPolicy takes noisy actions [{batch}, {config.chunk_size}, {config.max_action_dim}] and "
                f"timesteps [{batch}], got {tuple(noisy_actions.shape)} and {tuple(timesteps.shape)}"
            )
        if noisy_actions.dtype != torch.float32 or timesteps.dtype != torch.float32:
            raise ValueError(
                f"SmolVLAPolicy takes fp32 noisy actions and timesteps, got {noisy_actions.dtype} and "
                f"{timesteps.dtype}: a wrap that casts forward inputs rounds them, so leave its cast off"
            )
        actions = self.action_in_proj(noisy_actions.to(self.action_in_proj.weight.dtype))
        time = sinusoidal_time_embedding(timesteps, actions.shape[-1], config.min_period, config.max_period)
        hidden = torch.cat([actions, time.to(actions.dtype)[:, None, :].expand_as(actions)], dim=2)
        hidden = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(hidden)))
        chunk_pad = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        prefix_pad = conditioning.pad_mask
        mask = torch.cat(
            [prefix_pad[:, None, :].expand(-1, config.chunk_size, -1), build_attention_mask(chunk_pad, chunk_pad)],
            dim=2,
        )
        positions = prefix_pad.sum(dim=-1)[:, None] + torch.cumsum(chunk_pad, dim=1) - 1
        for layer, key, value in zip(
            self.expert_layers, conditioning.prefix_keys, conditioning.prefix_values, strict=True
        ):
            hidden, _, _ = layer(hidden, positions, mask, key, value)
        # The release's head is fp32, so the expert's output rises to fp32 as lerobot upcasts it; a wrap computing
        # every parameter in bf16 keeps the head's dtype, and the velocity still leaves in fp32.
        return self.action_out_proj(self.expert_norm(hidden).to(self.action_out_proj.weight.dtype)).float()
