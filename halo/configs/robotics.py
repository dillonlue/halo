"""Script arguments of the robot-policy entry points: SFT on RoboCasa or LIBERO demonstrations and a policy update on
recorded RoboCasa rollouts, all over a trajectory store, and a chat policy's environmental GRPO over an episode
cohort."""

from dataclasses import dataclass, field, fields
from typing import ClassVar, Literal, get_args

from halo.config_validation import present, reject_non_default_args, require_bool, require_finite, require_int
from halo.configs.script_arguments import CommonScriptArguments, VisionTrainingArguments

# What a robot-policy RL run selects, each a column of the RL bindings: the policy's model, the action expert it decides
# through (its own flow head, Halo's shared flow expert, that expert under a command span the backbone writes, or
# GEM-4's regression head), the simulator it acts in, and the action distribution the update scores.
RobotRLPolicy = Literal["gem4", "smolvla", "ministral", "neso"]
RobotActionExpert = Literal["native_flow", "flow_expert", "command_flow_expert", "regression_head"]
RobotRLEnvironment = Literal["libero", "robocasa"]
RobotActionDistribution = Literal["flow_sde", "command_flow_sde", "gaussian"]
# The parameters a flow policy's update trains: its action expert beside a frozen trunk, the trunk beside a frozen
# expert, or the whole policy.
RobotTrainableScope = Literal["action_expert", "backbone", "full"]
# The parameters LIBERO flow SFT trains: the expert over the frozen backbone, or the whole policy.
FlowSFTTrainableScope = Literal["action_expert", "full"]
# The branches a command flow update scores: each sampled span token, and each transition of a decision's path.
RobotScoredBranch = Literal["command", "flow"]
# The corrections a robot-policy RL run's rollouts are collected with: none, or the rule worker's.
RobotRolloutFeedback = Literal["none", "rule"]


@dataclass
class Gem4SFTScriptArguments(CommonScriptArguments):
    """``dataset`` names the train split manifest; its trajectories are read from ``demonstration_store``."""

    PROJECT_NAME: ClassVar[str] = "robocasa-gem4-sft"

    demonstration_store: str = field(
        default="/path/to/store", metadata={"help": "Trajectory store the split manifests were written over."}
    )
    eval_manifest: str | None = field(
        default=None, metadata={"help": "Validation split manifest scored at each evaluation; unset = no evaluation."}
    )
    decision_stride: int = field(
        default=1, metadata={"help": "Demonstration steps between training chunks; 1 trains on every step."}
    )
    growth_seed: int = field(
        default=0,
        metadata={"help": "Seed of the RoboCasa row grown onto a release checkpoint; unused on a fine-tuned one."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(owner, ge=1, decision_stride=self.decision_stride)
        require_int(owner, ge=0, growth_seed=self.growth_seed)


@dataclass
class LiberoFlowSFTScriptArguments(CommonScriptArguments):
    """``dataset`` names one train split manifest per LIBERO suite, trained on together; their trajectories are read
    from ``demonstration_store``. ``flow_family`` names the LIBERO flow family whose policy trains."""

    PROJECT_NAME: ClassVar[str] = "libero-flow-sft"

    flow_family: str = field(
        default="vlm",
        metadata={
            "help": "LIBERO flow family of the policy (LIBERO_FLOW_FAMILIES): vlm for Ministral 3 and Neso-4B, gem4 "
            "for GEM-4's LIBERO releases."
        },
    )

    demonstration_store: str = field(
        default="/path/to/store", metadata={"help": "Trajectory store the split manifests were written over."}
    )
    eval_manifests: list[str] | None = field(
        default=None,
        metadata={
            "help": "Validation split manifest of each train manifest in `dataset`, in its order, scored at each "
            "evaluation; unset = no evaluation."
        },
    )
    decision_stride: int = field(
        default=1, metadata={"help": "Demonstration steps between training windows; 1 trains on every step."}
    )
    eval_decision_stride: int = field(
        default=1, metadata={"help": "Demonstration steps between validation windows; 1 scores every step."}
    )
    flow_expert: dict[str, int] = field(
        default_factory=dict,
        metadata={"help": "FlowExpertConfig sizes to set, by field (YAML only); the rest keep its defaults."},
    )
    expert_save_steps: int | None = field(
        default=None,
        metadata={
            "help": "Optimizer steps between saves of the expert into output_dir/expert-<step>, each as the final "
            "save writes output_dir; unset = the final save only."
        },
    )
    trainable_scope: FlowSFTTrainableScope = field(
        default="action_expert",
        metadata={
            "help": "What the run trains: 'action_expert', the expert over the frozen backbone; 'full', the whole "
            "policy in fp32, its backbone then saved with the expert as an update of init_expert, which it needs."
        },
    )
    init_expert: str | None = field(
        default=None,
        metadata={
            "help": "A saved flow expert whose weights outside the backbone start the policy's expert, as the family "
            "warm-starts one (vlm_command: a vlm expert of the same backbone); unset = a fresh expert."
        },
    )
    flow_loss_weight: float | None = field(
        default=None,
        metadata={
            "help": "A command family's weight on the flow-matching loss beside its span's cross-entropy; unset = "
            "its expert config's default."
        },
    )
    command_features: bool | None = field(
        default=None,
        metadata={
            "help": "A command family's expert also reads each window's command as numbers (tool, issuing and "
            "target pose, remaining error, gripper, elapsed steps) through a projection of its own; unset = its "
            "expert config's default, off."
        },
    )
    expert_learning_rate: float | None = field(
        default=None,
        metadata={
            "help": "Learning rate of the policy's action expert (ACTION_EXPERT_MODULES, a command projection "
            "included), in optimizer groups of its own beside the rest at learning_rate; needs a stock optimizer. "
            "Unset = every parameter at learning_rate."
        },
    )
    subgoal_report: str | None = field(
        default=None,
        metadata={
            "help": "check_libero_subgoals.py's report.json over every manifest the run reads, labeled at the "
            "expert's chunk_size, from which a command family drops the flagged demonstrations."
        },
    )
    exclude_flagged: bool = field(
        default=True,
        metadata={
            "help": "A command family drops every demonstration subgoal_report flags from its train and validation "
            "windows; false keeps them and reads no report."
        },
    )
    train_grasp_recoveries: bool = field(
        default=False,
        metadata={"help": "Add successful retries after an empty grasp from flagged training demonstrations."},
    )
    primitive_store: str | None = field(
        default=None,
        metadata={"help": "Trajectory store build_libero_primitives.py wrote; unset = no primitives."},
    )
    primitive_manifests: list[str] | None = field(
        default=None,
        metadata={
            "help": "Train split manifests of primitive_store whose primitives a command family trains on beside the "
            "demonstrations, each row carrying its primitive's command; unset = none."
        },
    )
    teacher_store: str | None = field(
        default=None, metadata={"help": "Trajectory store of successful LIBERO command-teacher episodes."}
    )
    teacher_manifest: str | None = field(
        default=None, metadata={"help": "Train split of teacher_store supplying command-conditioned FM targets."}
    )
    instruction_dropout: float = field(
        default=0.0,
        metadata={
            "help": "Share of a command family's training rows that carry their span and show a neutral task in "
            "place of the instruction, frames and state kept; 0 = none."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(owner, ge=1, decision_stride=self.decision_stride, eval_decision_stride=self.eval_decision_stride)
        require_int(owner, ge=1, **present(expert_save_steps=self.expert_save_steps))
        require_finite(owner, ge=0, **present(flow_loss_weight=self.flow_loss_weight))
        require_finite(owner, gt=0, **present(expert_learning_rate=self.expert_learning_rate))
        require_bool(
            owner,
            exclude_flagged=self.exclude_flagged,
            train_grasp_recoveries=self.train_grasp_recoveries,
            **present(command_features=self.command_features),
        )
        if self.train_grasp_recoveries and not self.exclude_flagged:
            raise ValueError(f"{owner}: train_grasp_recoveries needs exclude_flagged to discard the failed attempts")
        require_finite(owner, ge=0, lt=1, instruction_dropout=self.instruction_dropout)
        if (self.primitive_store is None) != (self.primitive_manifests is None):
            raise ValueError(f"{owner}: primitive_manifests are read from primitive_store; set both, or neither")
        if (self.teacher_store is None) != (self.teacher_manifest is None):
            raise ValueError(f"{owner}: teacher_manifest and teacher_store must be set together")
        train = [self.dataset] if isinstance(self.dataset, str) else self.dataset
        if self.eval_manifests is not None and len(self.eval_manifests) != len(train):
            raise ValueError(
                f"{owner}.eval_manifests names {len(self.eval_manifests)} validation manifests for "
                f"{len(train)} train manifests in dataset; give one per train manifest, in its order"
            )


@dataclass
class RobotPolicyRLScriptArguments(CommonScriptArguments):
    """``model_name_or_path`` must be the checkpoint the rollouts in ``rollout_store`` were sampled from, under the same
    path: every decision's rebuilt input is checked against the digest the rollout recorded."""

    PROJECT_NAME: ClassVar[str] = "robot-policy-rl"

    policy: RobotRLPolicy = field(
        default="gem4",
        metadata={"help": "The model the rollouts were sampled by: 'gem4', 'smolvla', 'ministral' or 'neso'."},
    )
    action_expert: RobotActionExpert | None = field(
        default=None,
        metadata={
            "help": "The action expert the policy decides through: 'native_flow', its own flow head; 'flow_expert', "
            "Halo's shared flow expert; 'command_flow_expert', that expert under a command span the backbone writes; "
            "'regression_head', GEM-4's. Unset takes the policy's one RL binding."
        },
    )
    environment: RobotRLEnvironment | None = field(
        default=None,
        metadata={
            "help": "The simulator the rollouts ran in: 'libero', native LIBERO; 'robocasa'. Unset takes the policy's "
            "one RL binding."
        },
    )
    distribution: RobotActionDistribution | None = field(
        default=None,
        metadata={
            "help": "The action distribution the update scores: 'flow_sde', a flow expert's denoising transitions; "
            "'command_flow_sde', a command span's tokens and the transitions under it; 'gaussian', GEM-4's regression "
            "head. Unset takes the binding's own."
        },
    )
    trainable_scope: RobotTrainableScope | None = field(
        default=None,
        metadata={
            "help": "What a flow policy's update trains, each parameter in fp32 as the checkpoint stores it: "
            "'action_expert' (unset, but 'full' under command_flow_sde), the expert and its projections beside a "
            "frozen trunk; 'backbone', the trunk beside a frozen expert; 'full', the whole policy. "
            "prepare_flow_rl.py stores a checkpoint's scope in fp32. Flow policies only."
        },
    )
    scored_branches: list[str] = field(
        default_factory=lambda: list(get_args(RobotScoredBranch)),
        metadata={
            "help": "The branches a command_flow_sde update scores, each unit of the others left out of its loss: "
            "'command', the span tokens a decision sampled; 'flow', its path's transitions (YAML only)."
        },
    )
    reference_model_name_or_path: str | None = field(
        default=None,
        metadata={
            "help": "The frozen policy whose closed-form KL kl_coef above 0 adds to the loss, loaded as "
            "model_name_or_path is; required there and refused otherwise. Flow-SDE policies only."
        },
    )
    expert_learning_rate: float | None = field(
        default=None,
        metadata={
            "help": "Learning rate of the policy's action expert (ACTION_EXPERT_MODULES, a command projection "
            "included), in optimizer groups of its own beside the rest at learning_rate; needs a stock optimizer. Flow policies only. "
            "Unset = every parameter at learning_rate."
        },
    )

    rollout_store: str = field(
        default="/path/to/rollouts", metadata={"help": "Trajectory store of the rollouts collect_rollouts.py wrote."}
    )
    policy_version: int = field(
        default=0,
        metadata={
            "help": "Version the rollouts were sampled at (collect_rollouts.py --policy-version); others raise."
        },
    )
    reward_weights: dict[str, float] = field(
        default_factory=lambda: {"task_success": 1.0},
        metadata={"help": "Episode reward as term: weight, over episode_reward's terms (YAML only)."},
    )
    rollout_feedback: RobotRolloutFeedback = field(
        default="none",
        metadata={
            "help": "The corrections rl_rounds.py collects each round's rollouts with: 'none', or 'rule', the rule "
            "worker's, shown to a policy that reads them. The update refuses rollouts holding a correction of "
            "another mode."
        },
    )
    rollout_feedback_every: int | None = field(
        default=None,
        metadata={
            "help": "rollout_feedback 'rule': ask the worker every N decisions (unset: collect_rollouts.py's default)."
        },
    )
    rollout_feedback_max: int | None = field(
        default=None,
        metadata={
            "help": "rollout_feedback 'rule': corrections per episode at most (unset: collect_rollouts.py's default)."
        },
    )
    rollout_feedback_stalled_holding: bool = field(
        default=False,
        metadata={
            "help": "rollout_feedback 'rule': also tell a gripper closed on something, with the arm stopped, to "
            "release it."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        require_int(type(self).__name__, ge=0, policy_version=self.policy_version)
        require_finite(type(self).__name__, gt=0, **present(expert_learning_rate=self.expert_learning_rate))
        if not self.reward_weights:
            raise ValueError("RobotPolicyRLScriptArguments.reward_weights names no reward term; give at least one")
        for name, choices in (
            ("policy", RobotRLPolicy),
            ("action_expert", RobotActionExpert),
            ("environment", RobotRLEnvironment),
            ("distribution", RobotActionDistribution),
            ("trainable_scope", RobotTrainableScope),
            ("rollout_feedback", RobotRolloutFeedback),
        ):
            value = getattr(self, name)
            if value is not None and value not in get_args(choices):
                raise ValueError(f"RobotPolicyRLScriptArguments.{name} {value!r} is not one of {get_args(choices)}")
        owner = type(self).__name__
        require_int(
            owner,
            ge=1,
            **present(
                rollout_feedback_every=self.rollout_feedback_every, rollout_feedback_max=self.rollout_feedback_max
            ),
        )
        require_bool(owner, rollout_feedback_stalled_holding=self.rollout_feedback_stalled_holding)
        branches = self.scored_branches
        if (
            not branches
            or len(set(branches)) != len(branches)
            or not set(branches) <= set(get_args(RobotScoredBranch))
        ):
            raise ValueError(
                f"{owner}.scored_branches {branches!r} must name each of {get_args(RobotScoredBranch)} at most once, "
                "and at least one"
            )
        if self.rollout_feedback == "none":
            reject_non_default_args(
                "A run with rollout_feedback none",
                self,
                "rollout_feedback_every",
                "rollout_feedback_max",
                "rollout_feedback_stalled_holding",
            )


# The fields naming the corrections a run's rollouts are collected with, the only ones the two arms of a feedback
# comparison differ in.
ROLLOUT_FEEDBACK_FIELDS = tuple(
    spec.name for spec in fields(RobotPolicyRLScriptArguments) if spec.name.startswith("rollout_feedback")
)


@dataclass
class RoboCasaChatGRPOScriptArguments(VisionTrainingArguments, CommonScriptArguments):
    """Each episode of ``episode_cohort`` is one prompt row, a start state ``num_generations`` episodes play."""

    PROJECT_NAME: ClassVar[str] = "robocasa-chat-grpo"

    episode_cohort: str = field(
        default="/path/to/cohort.json",
        metadata={"help": "Episode cohort JSON written by scripts/robocasa/build_cohort.py: the run's start states."},
    )
