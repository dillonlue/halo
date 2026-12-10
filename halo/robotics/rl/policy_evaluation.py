"""What scoring recorded decisions hands a policy-gradient objective, whatever the policy's likelihood, and the
interface a policy's scorer implements: each decision's log-density terms per likelihood unit under the policy being
trained, as the behavior policy recorded them and as the trainer scored them before the update, which terms count, and
the critic's value of the state before the action."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True, eq=False)
class PolicyEvaluation:
    """``N`` decisions of ``U`` likelihood units of ``E`` log-density terms each, padding decisions included. A unit's
    log-density is the sum of its counted terms: a Gaussian chunk's elements, or a Flow-SDE transition's one density.

    ``log_probs [N, U, E]`` fp32 under the policy being trained, carrying its gradient; ``behavior_log_probs`` fp32 and
    detached, as the behavior policy recorded them when it sampled; ``term_mask`` bool, the terms the objective counts;
    ``decision_mask [N]`` bool, the decisions that are not padding, none of whose terms counts; ``old_log_probs`` fp32
    and detached, the trainer's own scores from before the update, or None before it has them; ``values [N]`` fp32, the
    critic's value of each decision's pre-action state, or None without a critic; ``old_kl`` fp32, each term of the
    closed-form KL from the policy before the update to the one being trained, or None where the policy has none;
    ``reference_kl`` fp32, each term of the closed-form KL from the policy being trained to a frozen reference policy,
    carrying the policy's gradient, or None without a reference; ``unit_branch [N, U]`` int64, each unit's index into
    the evaluator's ``BRANCHES``, or None from an evaluator that declares none.
    Raises on other shapes or dtypes, on a recorded tensor that carries a gradient, and on a counted term of a padding
    decision, which reads the masks to the host."""

    log_probs: torch.Tensor
    behavior_log_probs: torch.Tensor
    term_mask: torch.Tensor
    decision_mask: torch.Tensor
    old_log_probs: torch.Tensor | None = None
    values: torch.Tensor | None = None
    old_kl: torch.Tensor | None = None
    reference_kl: torch.Tensor | None = None
    unit_branch: torch.Tensor | None = None

    def __post_init__(self):
        shape = tuple(self.log_probs.shape)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError(f"PolicyEvaluation.log_probs must be [N, U, E] with N, U, E >= 1, got {shape}")
        for name in ("log_probs", "behavior_log_probs", "old_log_probs", "old_kl", "reference_kl"):
            tensor = getattr(self, name)
            if tensor is not None and (tensor.dtype != torch.float32 or tuple(tensor.shape) != shape):
                raise ValueError(
                    f"PolicyEvaluation.{name} must be fp32 {list(shape)}, got {tensor.dtype} {list(tensor.shape)}"
                )
        for name in ("behavior_log_probs", "old_log_probs"):
            tensor = getattr(self, name)
            if tensor is not None and tensor.requires_grad:
                raise ValueError(f"PolicyEvaluation.{name} are recorded data and must carry no gradient")
        if self.term_mask.dtype != torch.bool or tuple(self.term_mask.shape) != shape:
            raise ValueError(
                f"PolicyEvaluation.term_mask must be bool {list(shape)}, got {self.term_mask.dtype} "
                f"{list(self.term_mask.shape)}"
            )
        if self.decision_mask.dtype != torch.bool or tuple(self.decision_mask.shape) != shape[:1]:
            raise ValueError(
                f"PolicyEvaluation.decision_mask must be bool [{shape[0]}], got {self.decision_mask.dtype} "
                f"{list(self.decision_mask.shape)}"
            )
        if self.values is not None and (self.values.dtype != torch.float32 or tuple(self.values.shape) != shape[:1]):
            raise ValueError(
                f"PolicyEvaluation.values must be fp32 [{shape[0]}], got {self.values.dtype} {list(self.values.shape)}"
            )
        branch = self.unit_branch
        if branch is not None and (branch.dtype != torch.int64 or tuple(branch.shape) != shape[:2]):
            raise ValueError(
                f"PolicyEvaluation.unit_branch must be int64 [{shape[0]}, {shape[1]}], got {branch.dtype} "
                f"{list(branch.shape)}"
            )
        if bool((self.term_mask.flatten(1).any(-1) & ~self.decision_mask).any()):
            raise ValueError(
                "PolicyEvaluation.term_mask counts a term of a padding decision; a padding decision counts nothing"
            )

    @property
    def unit_mask(self) -> torch.Tensor:
        """``[N, U]``: the units holding a counted term."""
        return self.term_mask.any(-1)

    def unit_sums(self, terms: torch.Tensor) -> torch.Tensor:
        """``terms [N, U, E]`` summed over each unit's counted terms, ``[N, U]``. Every other term is replaced by 0
        before the sum, so a NaN or inf there reaches no unit and receives a gradient of exactly 0."""
        return torch.where(self.term_mask, terms, torch.zeros((), dtype=terms.dtype, device=terms.device)).sum(-1)

    def log_ratios(self, denominator: str) -> torch.Tensor:
        """Each unit's log-ratio against the ``behavior`` or the ``trainer`` log-densities, ``[N, U]``: the sum over
        its counted terms of each term's difference, and exactly 0 on a unit with none. The difference is taken per
        term before the sum, so a unit of large log-densities keeps the precision of each term's difference. Raises
        on ``trainer`` before the trainer's scores exist."""
        if denominator == "behavior":
            old = self.behavior_log_probs
        elif denominator == "trainer" and self.old_log_probs is not None:
            old = self.old_log_probs
        else:
            raise ValueError(
                f"PolicyEvaluation.log_ratios takes 'behavior', or 'trainer' once old_log_probs are set; got "
                f"{denominator!r} with old_log_probs {'set' if self.old_log_probs is not None else 'unset'}"
            )
        return self.unit_sums(self.log_probs - old)


class PolicyEvaluatorBase(ABC):
    """How one kind of policy scores the batches of its update rows for the continuous-policy update.
    ``LOGPROB_LEVELS`` names the likelihood units it can group a decision's terms into, the values of the update's
    ``logprob_level`` it accepts, the first when that is unset. ``TERM`` is what one log-density term is, as messages
    name it. ``FROZEN_FIELDS`` are the row fields :meth:`score_before_update` freezes, which the behavior snapshot
    holds. ``UNREAD_SETTINGS`` are the update config's fields this policy reads none of, which the trainer refuses off
    their defaults. ``BRANCHES`` names the branches its evaluations label units by, in the order ``unit_branch``
    indexes them; an evaluator declaring any labels every evaluation, and one declaring none labels none. Every
    evaluation it returns counts the terms :meth:`term_mask` reads from the batch and the decisions
    :meth:`decision_mask` reads. ``model`` is always the module a wrap such as FSDP2 shards in place, called as a
    module so the wrap's hooks run."""

    LOGPROB_LEVELS: tuple[str, ...]
    TERM: str
    FROZEN_FIELDS: tuple[str, ...]
    UNREAD_SETTINGS: tuple[str, ...]
    BRANCHES: tuple[str, ...] = ()

    @abstractmethod
    def evaluate(
        self, model: nn.Module, batch: Mapping[str, Any], *, level: str, with_values: bool
    ) -> PolicyEvaluation:
        """``batch`` scored under ``model`` at ``level``, with the critic's values under ``with_values``; the
        ``old_log_probs`` and ``old_kl`` are set once the batch holds what the trainer froze before the update."""

    @abstractmethod
    def score_before_update(
        self, model: nn.Module, batch: Mapping[str, Any], *, level: str, with_values: bool
    ) -> tuple[PolicyEvaluation, list[dict[str, Any]]]:
        """:meth:`evaluate` from one forward, and for every decision of the batch, in order, the
        :attr:`FROZEN_FIELDS` the trainer freezes on its row: ``old_log_probs`` in the row's own layout, and whatever
        ``old_kl`` reads later."""

    @abstractmethod
    def state_values(self, model: nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
        """The critic's fp32 ``[N]`` value of each decision's pre-action state, from rows that need hold no sample."""

    @abstractmethod
    def term_mask(self, batch: Mapping[str, Any], level: str) -> torch.Tensor:
        """``[N, U, E]`` bool, the terms the batch's evaluations count at ``level``, read without a forward."""

    def unit_mask(self, batch: Mapping[str, Any], level: str) -> torch.Tensor:
        """``[N, U]`` bool, the units of :meth:`term_mask` holding a counted term."""
        return self.term_mask(batch, level).any(-1)

    @abstractmethod
    def decision_mask(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """``[N]`` bool, the decisions of the batch that are not padding."""

    @abstractmethod
    def row_units(self, row: Mapping[str, Any], level: str) -> int:
        """An update row's share of its rollout's units at ``level``, read without a forward: its count of units, or
        a count every unit of the store's rows holds in one proportion to, and 0 exactly when the row counts none."""

    @abstractmethod
    def snapshot_settings(self) -> dict[str, Any]:
        """What the evaluator scores under beyond the update's config, JSON values the behavior snapshot freezes."""

    def reference_means(self, model: nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
        """What :meth:`evaluate` reads a frozen reference ``model`` through to take ``reference_kl``, per decision of
        the batch. Raises here: a policy without a closed-form KL to a reference has none."""
        raise ValueError(
            f"{type(self).__name__} has no closed-form KL to a reference policy; set kl_coef: 0 and pass no "
            "reference_model"
        )
