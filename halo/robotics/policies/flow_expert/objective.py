"""The supervised conditional flow-matching objective in Halo's Flow-SDE convention: a demonstrated chunk ``a`` and
Gaussian noise ``ε`` meet at ``x_τ = (1-τ)a + τε``, and the velocity is regressed onto ``ε - a`` over the steps a
target mask keeps."""

import torch

from halo.robotics.policies.distributions.flow_sde import VelocityFn, flow_interpolation

# SmolVLA's training times (lerobot v0.6.0 sample_time): u ~ Beta(1.5, 1), squeezed into [0.001, 1].
_TIME_BETA_ALPHA = 1.5
_TIME_FLOOR = 0.001


def sample_flow_times(batch: int, *, device: torch.device, generator: torch.Generator | None = None) -> torch.Tensor:
    """fp32 ``[batch]`` times ``0.001 + 0.999·u`` with ``u ~ Beta(1.5, 1)``, which weighs the noisy end, as SmolVLA
    trains. ``u`` is drawn as ``U^(2/3)`` for a uniform ``U``, the inverse of Beta(1.5, 1)'s CDF ``u^1.5``, so a
    generator can seed it."""
    uniform = torch.rand(batch, generator=generator, dtype=torch.float32, device=device)
    return _TIME_FLOOR + (1.0 - _TIME_FLOOR) * uniform.pow(1.0 / _TIME_BETA_ALPHA)


def flow_matching_loss(
    velocity_fn: VelocityFn,
    actions: torch.Tensor,
    target_mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """The fp32 mean squared error between ``velocity_fn(x_τ, τ)`` and ``ε - a`` over every element of the steps
    ``target_mask [B, T]`` keeps, at fresh noise and one time per row from :func:`sample_flow_times`. ``actions [B, T,
    width]`` are the normalized targets. A dropped step, such as one past an episode's end, enters the path as a zero
    action whatever it holds, and neither counts nor scales the mean. The mask marks supervised targets only: which
    transitions an RL likelihood counts is the evaluator's mask. Raises when the mask keeps no step, a check that reads
    it to the host."""
    if actions.dim() != 3 or target_mask.dtype != torch.bool or tuple(target_mask.shape) != tuple(actions.shape[:2]):
        raise ValueError(
            f"flow_matching_loss takes actions [B, T, width] and a bool target_mask [B, T], got actions "
            f"{tuple(actions.shape)} and target_mask {target_mask.dtype} {tuple(target_mask.shape)}"
        )
    if not bool(target_mask.any()):
        raise ValueError(
            "flow_matching_loss: target_mask keeps no step, so the batch holds no target to regress; a demonstrated "
            "decision keeps at least its first step, so check the collator that built target_mask"
        )
    kept = target_mask[..., None].expand(actions.shape)
    noise = torch.randn(actions.shape, generator=generator, dtype=torch.float32, device=actions.device)
    tau = sample_flow_times(actions.shape[0], device=actions.device, generator=generator)
    noisy_actions, target = flow_interpolation(torch.where(kept, actions.float(), 0.0), noise, tau)
    error = (velocity_fn(noisy_actions, tau).float() - target).square()
    return torch.where(kept, error, 0.0).sum() / kept.sum()
