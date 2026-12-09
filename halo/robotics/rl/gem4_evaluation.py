"""GEM-4's likelihood for the continuous-policy update: each recorded chunk's per-element Gaussian log-densities around
the mean its forward returns, taken in fp32 outside the forward, grouped into the chunk, action-step or element units
the update's ``logprob_level`` names, with the closed-form KL from the Gaussian the trainer froze before the update."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from halo.robotics.policies.gem4.action_distribution import gaussian_kl, gaussian_log_density
from halo.robotics.rl.gem4_update_rows import UPDATE_TARGETS
from halo.robotics.rl.policy_evaluation import PolicyEvaluation, PolicyEvaluatorBase

# Batch fields the update reads; every other field of a batch is an input of the policy's forward.
UPDATE_FIELDS = ("policy_actions", "rollout_log_probs", "action_mask", "element_mask", "row_mask", *UPDATE_TARGETS)


def policy_forward_inputs(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in batch.items() if name not in UPDATE_FIELDS}


def _terms(values: torch.Tensor, level: str) -> torch.Tensor:
    """``[B, T, D]`` per-element values as ``[B, U, E]`` units of terms at ``level``: the chunk one unit of every
    element, an action step one unit of its dimensions, an element a unit of its own."""
    if level == "chunk":
        return values.reshape(values.shape[0], 1, -1)
    if level == "action":
        return values
    return values.reshape(values.shape[0], -1, 1)


class Gem4GaussianEvaluator(PolicyEvaluatorBase):
    """Over :class:`~halo.robotics.rl.gem4_update_rows.Gem4UpdateCollator` batches: GEM-4's forward, called with
    ``perturb_head_input=False`` so a sample scores as it was drawn, returns the Gaussian's ``mean_actions``, its
    ``action_log_std`` and under a value head ``state_values``. The recorded ``policy_actions`` are scored against them
    outside the forward, where a sharded model's cast of its inputs cannot round the sample; a sample outside the
    batch's ``element_mask`` is replaced by 0 first, so a NaN there leaves every gradient finite."""

    LOGPROB_LEVELS = ("chunk", "action", "element")
    TERM = "element"
    FROZEN_FIELDS = ("old_log_probs", "old_means", "old_log_std")
    # GEM-4's Gaussian has no closed-form KL to a reference policy.
    UNREAD_SETTINGS = ("kl_coef",)

    def evaluate(
        self, model: nn.Module, batch: Mapping[str, Any], *, level: str, with_values: bool
    ) -> PolicyEvaluation:
        return self._score(model, batch, level, with_values)[0]

    def score_before_update(
        self, model: nn.Module, batch: Mapping[str, Any], *, level: str, with_values: bool
    ) -> tuple[PolicyEvaluation, list[dict[str, Any]]]:
        """Also freezes each decision's per-element ``old_log_probs [T, D]``, its ``old_means [T, D]`` and the
        ``old_log_std [D]``, which the analytic KL reads."""
        evaluation, scored, mean, log_std = self._score(model, batch, level, with_values)
        old_log_std = log_std.float().tolist()
        fields = [
            {"old_log_probs": log_probs.tolist(), "old_means": means.tolist(), "old_log_std": old_log_std}
            for log_probs, means in zip(scored.detach().cpu(), mean.detach().cpu(), strict=True)
        ]
        return evaluation, fields

    def state_values(self, model: nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
        return model(**policy_forward_inputs(batch), perturb_head_input=False).state_values.float()

    def term_mask(self, batch: Mapping[str, Any], level: str) -> torch.Tensor:
        return _terms(batch["element_mask"], level)

    def decision_mask(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return batch["row_mask"]

    def row_units(self, row: Mapping[str, Any], level: str) -> int:
        """A row with an executed step at ``chunk`` level, and each executed step below it: every step holds the same
        elements, so at ``element`` level its steps stand in proportion to its units."""
        return int(any(row["action_mask"])) if level == "chunk" else sum(row["action_mask"])

    def snapshot_settings(self) -> dict[str, Any]:
        return {}

    def _score(
        self, model: nn.Module, batch: Mapping[str, Any], level: str, with_values: bool
    ) -> tuple[PolicyEvaluation, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The evaluation, and the per-element log-densities ``[B, T, D]``, fp32 means and log standard deviation it
        was taken from."""
        outputs = model(**policy_forward_inputs(batch), perturb_head_input=False)
        mean, log_std = outputs.mean_actions.float(), outputs.action_log_std
        elements = batch["element_mask"]
        actions = torch.where(elements, batch["policy_actions"], torch.zeros_like(batch["policy_actions"]))
        scored = gaussian_log_density(actions, mean, log_std)
        old_log_probs = old_kl = None
        if "old_log_probs" in batch:
            if "old_means" not in batch:
                raise ValueError(
                    "Gem4GaussianEvaluator: the batch holds the frozen old_log_probs without the old_means and "
                    "old_log_std the analytic KL reads; freeze all three, as score_before_update returns them"
                )
            old_log_probs = _terms(batch["old_log_probs"].float(), level)
        if "old_means" in batch:
            old_log_std = batch["old_log_std"].float().unsqueeze(1)
            old_kl = _terms(gaussian_kl(batch["old_means"].float(), old_log_std, mean, log_std), level)
        evaluation = PolicyEvaluation(
            log_probs=_terms(scored, level),
            behavior_log_probs=_terms(batch["rollout_log_probs"].float(), level),
            term_mask=self.term_mask(batch, level),
            decision_mask=self.decision_mask(batch),
            old_log_probs=old_log_probs,
            values=outputs.state_values.float() if with_values else None,
            old_kl=old_kl,
        )
        return evaluation, scored, mean, log_std
