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
# Modified for Halo from lerobot v0.6.0 (30da8e68): resize_with_pad and pad_vector from
# src/lerobot/policies/smolvla/modeling_smolvla.py, the newline and tokenizer steps from src/lerobot/processor/. The
# frame conversion, tokenization and normalization are gathered into one batch builder; the arithmetic is unchanged.
"""SmolVLA's inputs as lerobot prepares them: frames in [0, 1] resized with padding to the vision tower's size and
mapped to [-1, 1], the instruction ending in a newline tokenized right-padded to the longest, and the state
MEAN_STD-normalized and zero-padded to the model's width."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from halo.robotics.policies.smolvla.config import SmolVLAConfig
from halo.robotics.policies.smolvla.normalization import normalize_mean_std


def frames_to_unit_range(frames: torch.Tensor) -> torch.Tensor:
    """uint8 ``[B, H, W, 3]`` frames as fp32 ``[B, 3, H, W]`` in [0, 1], as lerobot's ``preprocess_observation``."""
    if frames.dtype != torch.uint8 or frames.dim() != 4 or frames.shape[-1] != 3:
        raise ValueError(
            f"frames_to_unit_range takes uint8 [B, H, W, 3] frames, got {frames.dtype} {tuple(frames.shape)}"
        )
    return frames.permute(0, 3, 1, 2).contiguous().type(torch.float32) / 255


def resize_with_pad(images: torch.Tensor, size: int, pad_value: float) -> torch.Tensor:
    """``[B, C, H, W]`` scaled bilinearly to fit ``size`` x ``size`` with its aspect ratio kept, then padded at the top
    and left with ``pad_value``."""
    if images.dim() != 4:
        raise ValueError(f"resize_with_pad takes [B, C, H, W] images, got {tuple(images.shape)}")
    height, width = images.shape[2:]
    ratio = max(width / size, height / size)
    resized_height, resized_width = int(height / ratio), int(width / ratio)
    resized = F.interpolate(images, size=(resized_height, resized_width), mode="bilinear", align_corners=False)
    return F.pad(resized, (max(0, size - resized_width), 0, max(0, size - resized_height), 0), value=pad_value)


def pixel_values_from_frames(frames: torch.Tensor, size: int) -> torch.Tensor:
    """``[B, 3, H, W]`` frames in [0, 1] resized with zero padding to ``size`` and mapped to [-1, 1], so the padding
    reads -1."""
    return resize_with_pad(frames, size, pad_value=0) * 2.0 - 1.0


def tokenize_instructions(
    tokenizer, instructions: Sequence[str], max_length: int, *, pad_to_max_length: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """``input_ids`` and a bool ``attention_mask``, each ``[B, T]``: every instruction ending in a newline, truncated to
    ``max_length`` tokens and right-padded to the longest, or to ``max_length`` under ``pad_to_max_length`` (lerobot's
    ``pad_language_to: max_length``)."""
    texts = [text if text.endswith("\n") else f"{text}\n" for text in instructions]
    encoded = tokenizer(
        texts,
        max_length=max_length,
        truncation=True,
        padding="max_length" if pad_to_max_length else "longest",
        padding_side="right",
        return_tensors="pt",
    )
    return encoded["input_ids"], encoded["attention_mask"].bool()


def pad_vector(vector: torch.Tensor, width: int) -> torch.Tensor:
    """``vector`` zero-padded along its last dimension to ``width``."""
    if vector.shape[-1] > width:
        raise ValueError(f"pad_vector cannot pad a last dimension of {vector.shape[-1]} to {width}")
    return F.pad(vector, (0, width - vector.shape[-1]))


def build_smolvla_inputs(
    tokenizer,
    config: SmolVLAConfig,
    frames: Sequence[torch.Tensor],
    states: torch.Tensor,
    instructions: Sequence[str],
    *,
    pad_to_max_length: bool = False,
) -> dict[str, torch.Tensor]:
    """The observation tensors :meth:`SmolVLAPolicy.forward` takes, on the frames' device: ``frames`` holds one
    ``[B, 3, H, W]`` batch in [0, 1] per camera in ``config.camera_names`` order, and ``states`` the raw
    ``[B, state_dim]`` state. The instructions pad to the longest, or to ``config.tokenizer_max_length`` under
    ``pad_to_max_length``; a padded token is masked out of the prefix either way."""
    if len(frames) != len(config.camera_names):
        raise ValueError(
            f"build_smolvla_inputs takes one frame batch per camera {config.camera_names}, got {len(frames)}"
        )
    device = frames[0].device
    size = config.vision_config.image_size
    pixel_values = torch.stack([pixel_values_from_frames(batch, size) for batch in frames], dim=1)
    input_ids, attention_mask = tokenize_instructions(
        tokenizer, instructions, config.tokenizer_max_length, pad_to_max_length=pad_to_max_length
    )
    state = normalize_mean_std(states.to(device), config.state_stats, config.normalization_eps)
    return {
        "pixel_values": pixel_values,
        "image_masks": torch.ones(pixel_values.shape[:2], dtype=torch.bool, device=device),
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "state": pad_vector(state, config.max_state_dim),
    }
