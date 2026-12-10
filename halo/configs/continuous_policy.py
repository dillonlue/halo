"""Config of the continuous-action policy update: PPO's clipped surrogate over a policy's sampled action chunks, with
group-relative advantages (GRPO) or GAE over a learned value head (PPO), after RLinf's embodied PPO and GRPO."""

from dataclasses import dataclass, field
from typing import Literal

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, reject_non_default_args, require_finite, require_int

AdvantageEstimator = Literal["group", "value"]
LogprobLevel = Literal["chunk", "action", "element", "transition", "path", "factor"]
OldLogProbSource = Literal["behavior", "trainer"]
LossReduction = Literal["decision", "trajectory", "fixed"]
DiscountUnit = Literal["primitive_step", "decision"]
Truncation = Literal["bootstrap", "terminal"]

_GROUP_ONLY = ("scale_rewards", "advantage_std_floor", "drop_tied_groups")
_VALUE_ONLY = (
    "discount",
    "discount_unit",
    "gae_lambda",
    "truncation",
    "value_loss_coef",
    "value_clip",
    "value_huber_delta",
    "value_learning_rate",
)


@dataclass
class ContinuousPolicyConfig(ValidatedConfig, TrainingArguments):
    """One estimator per run. ``group`` reads each rollout's reward against its group's; ``value`` runs GAE over the
    rollout's decisions with the value head's estimates from before the update."""

    advantage_estimator: AdvantageEstimator = field(
        default="group",
        metadata={
            "help": "'group': GRPO, the rollout's reward normalized within its group of rollouts from one start "
            "state. 'value': PPO, GAE over the decisions with a value head the value loss trains."
        },
    )
    logprob_level: LogprobLevel | None = field(
        default=None,
        metadata={
            "help": "What one ratio covers. GEM-4's Gaussian: 'chunk' sums the log-densities over a decision's "
            "executed steps and action dimensions, 'action' over one step's dimensions, 'element' keeps each element "
            "(RLinf's logprob_type). A Flow-SDE policy: 'transition', one denoising transition; 'path', a decision's "
            "whole path. A command flow policy: 'factor', each span token and each transition. Unset takes the "
            "policy's first: 'chunk' for GEM-4, 'transition' for a flow policy, 'factor' for a command flow policy."
        },
    )
    old_log_prob_source: OldLogProbSource = field(
        default="behavior",
        metadata={
            "help": "The ratio's denominator: 'behavior', the log-densities the inference worker recorded; 'trainer', "
            "the trainer's own before the first step, which a store collected without fingerprints and numerics needs."
        },
    )
    behavior_gap_tolerance: float = field(
        default=1e-3,
        metadata={
            "help": "Largest gap, in nats, allowed between the trainer's pre-update log-densities and the worker's, per "
            "element and per ratio unit, before the first step under 'behavior' or behavior_correction; more raises."
        },
    )
    behavior_correction: bool = field(
        default=False,
        metadata={
            "help": "Under old_log_prob_source 'trainer', weigh each unit's clipped surrogate by the detached "
            "exp(trainer - behavior) of its pre-update log-densities."
        },
    )
    max_log_ratio: float = field(
        default=20.0,
        metadata={
            "help": "Largest log-ratio, in nats either way, a unit may reach; a step holding a non-finite one or a "
            "larger one applies nothing and is reported."
        },
    )
    max_consecutive_skipped_steps: int = field(
        default=5,
        metadata={
            "help": "Raise once more steps in a row than this applied nothing (a refused unit, no unit carrying a "
            "gradient) without passing target_kl: a skipped step leaves the policy where it was."
        },
    )
    target_kl: float | None = field(
        default=None,
        metadata={
            "help": "End the update at the first step whose approx KL, over its usable units on every rank, exceeds it, "
            "even if the step is skipped for another reason; that step applies nothing. Unset never ends it early."
        },
    )
    mask_constant_action_dims: bool = field(
        default=True,
        metadata={
            "help": "Leave out of every log-density the normalized action dimensions whose q01 equals their q99 in the "
            "store's bounds: every sample of one maps to the same executed action."
        },
    )
    loss_reduction: LossReduction = field(
        default="decision",
        metadata={
            "help": "What weighs a step's units. 'decision' and 'trajectory' divide the step's loss by its unit count "
            "on every rank. 'decision': each ratio unit weighs the same, so a rollout weighs in proportion to its "
            "units. 'trajectory': a unit weighs the mean units per rollout over its own rollout's, so every rollout "
            "weighs the same. 'fixed': each unit weighs the same, and the policy and KL terms divide by the decisions "
            "a full step holds, per_device_train_batch_size x gradient_accumulation_steps x the data-parallel size, "
            "whatever the step's unit count."
        },
    )
    kl_coef: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the closed-form KL from the policy to a frozen reference policy, per unit under the "
            "loss's weights and divisor; above 0 the trainer needs the reference_model. Flow-SDE policies only."
        },
    )
    clip_epsilon_low: float = field(default=0.2, metadata={"help": "The ratio's lower clip: 1 - epsilon."})
    clip_epsilon_high: float = field(default=0.2, metadata={"help": "The ratio's upper clip: 1 + epsilon."})
    branch_clip_epsilons: dict[str, list[float]] = field(
        default_factory=dict,
        metadata={
            "help": "[low, high] clip epsilons by branch name, for the units a policy evaluator that declares BRANCHES "
            "labels with that branch; a branch not named clips at clip_epsilon_low and clip_epsilon_high (YAML only)."
        },
    )
    scale_rewards: Literal["group", "batch", "none"] = field(
        default="group",
        metadata={
            "help": "Divisor of the group advantages: the group's std, the whole batch's, or none. 'group' only."
        },
    )
    advantage_std_floor: float = field(
        default=0.1,
        metadata={
            "help": "Least standard deviation, in reward units, that divides the group advantages under scale_rewards, "
            "so rewards a shaping term spreads by little stay small advantages; 0 divides by the std alone. 'group' "
            "only."
        },
    )
    drop_tied_groups: bool = field(
        default=True,
        metadata={
            "help": "Train only on groups whose rewards differ; a tied group carries no advantage. 'group' only."
        },
    )
    discount: float = field(
        default=0.99,
        metadata={
            "help": "GAE's discount gamma: per executed step under discount_unit primitive_step, so it sets the "
            "horizon in steps. 'value' only."
        },
    )
    discount_unit: DiscountUnit = field(
        default="primitive_step",
        metadata={
            "help": "What gamma discounts. 'primitive_step': each executed environment step, so a decision that ran m "
            "steps earns its steps' rewards discounted within it and discounts the next decision's value by gamma^m "
            "(the semi-Markov convention). 'decision': each decision, whatever its length. 'value' only."
        },
    )
    gae_lambda: float = field(default=0.95, metadata={"help": "GAE's lambda, per decision. 'value' only."})
    truncation: Truncation = field(
        default="bootstrap",
        metadata={
            "help": "How GAE ends a rollout its horizon cut: 'bootstrap' continues it from the value of the observation "
            "it stopped on; 'terminal' ends it at 0, as a rollout that succeeded ends. 'value' only."
        },
    )
    value_loss_coef: float = field(default=1.0, metadata={"help": "Weight of the value loss. 'value' only."})
    value_clip: float = field(
        default=0.2,
        metadata={"help": "How far a value estimate may move from its pre-update value in the loss. 'value' only."},
    )
    value_huber_delta: float = field(
        default=10.0, metadata={"help": "Huber threshold of the value loss. 'value' only."}
    )
    value_learning_rate: float | None = field(
        default=None,
        metadata={
            "help": "Learning rate of the value head, in optimizer groups of its own; unset trains it at "
            "learning_rate. 'value' only."
        },
    )
    action_std: float | None = field(
        default=None,
        metadata={
            "help": "The Gaussian's exploration standard deviation, the same on every action dimension: the rollouts "
            "must have been sampled at it. Unset, the update takes the action_std the rollouts' sampling settings "
            "name, else the checkpoint's own."
        },
    )
    action_std_trainable: bool = field(
        default=False,
        metadata={
            "help": "Train the Gaussian's log standard deviation with the policy, clamped into action_std_bounds and "
            "weight-decayed like the other weights; unset holds it at the exploration standard deviation."
        },
    )
    action_std_bounds: list[float] | None = field(
        default=None,
        metadata={
            "help": "[low, high] the Gaussian's standard deviation is clamped into, saved with the policy so its "
            "rollouts sample inside them too; unset leaves it free."
        },
    )
    allow_action_std_bounds_change: bool = field(
        default=False,
        metadata={
            "help": "Let action_std_bounds differ from the bounds the checkpoint carries; the standard deviation the "
            "rollouts were sampled at must stay as it was either way."
        },
    )
    remove_unused_columns: bool = field(
        default=False,
        metadata={
            "help": "Kept False: the collator reads the rows' frame paths and instruction, no forward argument."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, gt=0, lt=1, clip_epsilon_low=self.clip_epsilon_low)
        require_finite(owner, gt=0, clip_epsilon_high=self.clip_epsilon_high)
        for branch, epsilons in self.branch_clip_epsilons.items():
            if not isinstance(epsilons, list | tuple) or len(epsilons) != 2:
                raise ValueError(f"{owner}.branch_clip_epsilons[{branch!r}] must be [low, high], got {epsilons!r}")
            name = f"branch_clip_epsilons[{branch!r}]"
            require_finite(owner, gt=0, lt=1, **{f"{name}[0]": epsilons[0]})
            require_finite(owner, gt=0, **{f"{name}[1]": epsilons[1]})
        require_finite(owner, ge=0, behavior_gap_tolerance=self.behavior_gap_tolerance)
        # Past 40 a ratio's square, which the ESS sums, nears fp32's largest value.
        require_finite(owner, gt=0, le=40, max_log_ratio=self.max_log_ratio)
        require_int(owner, ge=0, max_consecutive_skipped_steps=self.max_consecutive_skipped_steps)
        if self.target_kl is not None:
            require_finite(owner, gt=0, target_kl=self.target_kl)
        if self.behavior_correction and self.old_log_prob_source != "trainer":
            raise ValueError(
                f"{owner}.behavior_correction weighs the trainer's pre-update densities against the worker's; under "
                "old_log_prob_source 'behavior' the worker's are the denominator already, so set it to 'trainer'"
            )
        require_finite(owner, gt=0, le=1, discount=self.discount)
        require_finite(owner, ge=0, le=1, gae_lambda=self.gae_lambda)
        require_finite(owner, ge=0, advantage_std_floor=self.advantage_std_floor)
        require_finite(owner, ge=0, kl_coef=self.kl_coef)
        if self.action_std is not None:
            require_finite(owner, gt=0, action_std=self.action_std)
        require_finite(
            owner,
            gt=0,
            value_loss_coef=self.value_loss_coef,
            value_clip=self.value_clip,
            value_huber_delta=self.value_huber_delta,
        )
        if self.value_learning_rate is not None:
            require_finite(owner, gt=0, value_learning_rate=self.value_learning_rate)
        reject_non_default_args(owner, self, *(_VALUE_ONLY if self.advantage_estimator == "group" else _GROUP_ONLY))
        if self.scale_rewards == "none":
            reject_non_default_args(f"{owner} with scale_rewards: none", self, "advantage_std_floor")
        if self.action_std_bounds is not None:
            low, high = self.action_std_bounds if len(self.action_std_bounds) == 2 else (0, -1)
            if not 0 < low <= high:
                raise ValueError(f"{owner}.action_std_bounds must be [low, high] with 0 < low <= high")
        if self.remove_unused_columns:
            raise ValueError(
                f"{owner}.remove_unused_columns would drop the frame paths and instruction the collator reads; "
                "leave it False"
            )
