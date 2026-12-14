"""The critic every flow policy shares: the value of a decision's pre-action state, read from the tokens its
conditioning holds and the proprioception beside them, so it never sees a sampled action or a denoising state."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

# RLinf's pi0.5 critic over the pooled prefix (value_after_vlm in rlinf/models/embodiment/openpi/tasks/rl.py).
VALUE_HEAD_WIDTHS = (1024, 512, 256)
# RLinf's init of the critic's output layer (rlinf/models/embodiment/modules/value_head.py).
_OUTPUT_INIT_STD = 0.02


def validate_value_head_widths(widths: Sequence[int]) -> tuple[int, ...]:
    """``widths`` as a tuple, which a config's JSON round trip turns into a list; raises unless it names one or more
    positive int widths."""
    widths = tuple(widths)
    if not widths or any(type(width) is not int or width < 1 for width in widths):
        raise ValueError(f"value_head_widths must hold one or more positive ints, got {widths}")
    return widths


class StateValueHead(nn.Module):
    """The critic ``V(o)``, one decision per row: the tokens ``features [B, S, feature_dim]`` RMS-normalized one by
    one in fp32 and mean-pooled over the positions the bool ``feature_mask [B, S]`` keeps, joined by
    ``proprio [B, proprio_dim]`` when ``proprio_dim`` is set, then a ReLU layer per entry of ``widths`` and a linear
    output, computed in the weights' dtype. Under ``detach_input`` a value loss trains the head alone, never the trunk
    that computed its input."""

    def __init__(self, feature_dim: int, widths: Sequence[int], *, detach_input: bool, proprio_dim: int = 0):
        super().__init__()
        self.proprio_dim = proprio_dim
        self.detach_input = detach_input
        layers: list[nn.Module] = []
        width = feature_dim + proprio_dim
        for hidden in validate_value_head_widths(widths):
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 1))
        self.reset_parameters()

    def forward(
        self, features: torch.Tensor, feature_mask: torch.Tensor, proprio: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The fp32 value ``[B]``. A position the mask drops adds nothing to the pool and receives no gradient,
        whatever it holds; a row keeping none is NaN. Raises when ``proprio`` is given without a ``proprio_dim`` or
        missing with one."""
        if (proprio is None) != (self.proprio_dim == 0):
            raise ValueError(
                f"StateValueHead was built for proprio_dim {self.proprio_dim} and given "
                f"{'no proprio' if proprio is None else f'proprio {tuple(proprio.shape)}'}"
            )
        if self.detach_input:
            features = features.detach()
            proprio = None if proprio is None else proprio.detach()
        kept = feature_mask[..., None]
        # A conditioning need not hold normalized states (SmolVLA's prefix skips the text model's final norm), so each
        # token is normalized as that norm would; its per-channel scale would only rescale the first layer's inputs.
        tokens = F.rms_norm(torch.where(kept, features.float(), 0.0), (features.shape[-1],))
        pooled = tokens.sum(dim=1) / kept.sum(dim=1)
        if proprio is not None:
            pooled = torch.cat([pooled, proprio.float()], dim=-1)
        return self.mlp(pooled.to(self.mlp[0].weight.dtype)).squeeze(-1).float()

    def reset_parameters(self) -> None:
        """RLinf's init: Kaiming's normal init for ReLU, fanned out, on each hidden layer, a normal of std 0.02 on the
        output layer, and zero biases."""
        *hidden, output = (layer for layer in self.mlp if isinstance(layer, nn.Linear))
        for layer in hidden:
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.normal_(output.weight, std=_OUTPUT_INIT_STD)
        nn.init.zeros_(output.bias)
