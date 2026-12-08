"""What a backbone hands the flow expert, and the adapter interface each backbone implements to hand it over: its
hidden states with their mask and the robot's proprioception, read once per decision, and the decoding of a denoised
chunk into the robot's actions."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass(frozen=True, eq=False)
class FlowConditioning:
    """One decision per row: the backbone's ``features [B, S, feature_dim]``, the bool ``feature_mask [B, S]`` that
    marks the positions holding a token, and the normalized ``proprio [B, proprio_dim]``. ``encoded_with_grad`` is
    the grad mode in force when it was built. Raises on other shapes and on a row with no feature to attend to, whose
    attention would be NaN; that check reads the mask to the host."""

    features: torch.Tensor
    feature_mask: torch.Tensor
    proprio: torch.Tensor
    encoded_with_grad: bool = field(default_factory=torch.is_grad_enabled)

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
        if not bool(self.feature_mask.any(dim=1).all()):
            raise ValueError("FlowConditioning.feature_mask leaves a row with no feature for the expert to attend to")


class ConditioningAdapterBase(ABC):
    """One backbone's side of a flow-expert policy, and its only model-specific part. ``feature_dim`` is the width of
    the hidden states it hands over and ``proprio_dim`` that of the proprioception; the expert projects both to its
    own width. An adapter holds no parameter: the backbone and the expert hold every weight."""

    feature_dim: int
    proprio_dim: int

    @abstractmethod
    def encode(self, backbone: nn.Module, observations: Mapping[str, torch.Tensor]) -> FlowConditioning:
        """Runs ``backbone`` on one decision per row of ``observations`` and returns the features the expert attends
        to. The policy calls it inside its own forward, so a gradient reaches the backbone when it trains; build the
        conditioning in the grad mode it was called in, which the conditioning records."""

    @abstractmethod
    def decode_actions(self, normalized_actions: torch.Tensor) -> torch.Tensor:
        """A denoised chunk ``[B, T, action_dim]`` in the space the expert was trained in, as the robot's fp32
        actions."""
