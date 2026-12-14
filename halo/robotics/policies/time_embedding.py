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
# Modified for Halo from lerobot v0.6.0 (30da8e68): create_sinusoidal_pos_embedding from
# src/lerobot/policies/smolvla/modeling_smolvla.py, renamed; the arithmetic is unchanged.
"""The sine-cosine embedding of a flow time that SmolVLA's expert and the shared flow expert read."""

import math

import torch


def sinusoidal_time_embedding(
    time: torch.Tensor, dimension: int, min_period: float, max_period: float
) -> torch.Tensor:
    """``[sin, cos]`` of each row's time ``[B]`` at periods spread geometrically from ``min_period`` to ``max_period``,
    in float64: ``[B, dimension]``."""
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64, device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    angles = (1.0 / period * 2 * math.pi)[None, :] * time[:, None]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
