"""What scoring recorded decisions hands a policy-gradient objective, whatever the policy's likelihood: each decision's
log-density per likelihood unit under the policy being trained, the behavior policy's recorded log-density of the same
units, which units count, and the critic's value of the state before the action."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class PolicyEvaluation:
    """``N`` decisions of ``U`` likelihood units each, padding decisions included: ``log_probs [N, U]`` fp32 under the
    policy being trained, carrying its gradient; ``behavior_log_probs [N, U]`` fp32 and detached, as the behavior
    policy recorded them when it sampled; ``unit_mask [N, U]`` bool, the units the objective counts; ``values [N]``
    fp32, the critic's value of each decision's pre-action state, or None without a critic. A padding decision has no
    counted unit, so ``unit_mask.any(dim=1)`` masks its value too. A Flow-SDE decision's units are its K denoising
    transitions."""

    log_probs: torch.Tensor
    behavior_log_probs: torch.Tensor
    unit_mask: torch.Tensor
    values: torch.Tensor | None = None

    def __post_init__(self):
        shape = tuple(self.log_probs.shape)
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError(f"PolicyEvaluation.log_probs must be [N, U] with N, U >= 1, got {shape}")
        for name in ("log_probs", "behavior_log_probs"):
            tensor = getattr(self, name)
            if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
                raise ValueError(
                    f"PolicyEvaluation.{name} must be fp32 {list(shape)}, got {tensor.dtype} {list(tensor.shape)}"
                )
        if self.behavior_log_probs.requires_grad:
            raise ValueError("PolicyEvaluation.behavior_log_probs are recorded data and must carry no gradient")
        if self.unit_mask.dtype != torch.bool or tuple(self.unit_mask.shape) != shape:
            raise ValueError(
                f"PolicyEvaluation.unit_mask must be bool {list(shape)}, got {self.unit_mask.dtype} "
                f"{list(self.unit_mask.shape)}"
            )
        if self.values is not None and (self.values.dtype != torch.float32 or tuple(self.values.shape) != shape[:1]):
            raise ValueError(
                f"PolicyEvaluation.values must be fp32 [{shape[0]}], got {self.values.dtype} {list(self.values.shape)}"
            )

    def log_ratios(self) -> torch.Tensor:
        """``log_probs - behavior_log_probs`` on the counted units and exactly 0 on the others, ``[N, U]``. The mask is
        applied before any exp, so a masked unit, finite or not, gives a ratio of 1 and its ``log_probs`` entry a
        gradient of exactly 0."""
        return torch.where(self.unit_mask, self.log_probs - self.behavior_log_probs, 0.0)
