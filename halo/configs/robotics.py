"""Script arguments of the robot-policy entry points: SFT on RoboCasa or LIBERO demonstrations and a policy update on
recorded RoboCasa rollouts, all over a trajectory store, and a chat policy's environmental GRPO over an episode
cohort."""

from dataclasses import dataclass, field
from typing import ClassVar

from halo.config_validation import require_int
from halo.configs.script_arguments import CommonScriptArguments, VisionTrainingArguments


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
        metadata={"help": "LIBERO flow family of the policy (LIBERO_FLOW_FAMILIES): vlm for Ministral 3 and Neso-4B."},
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

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(owner, ge=1, decision_stride=self.decision_stride, eval_decision_stride=self.eval_decision_stride)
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

    def _validate_fields(self) -> None:
        super()._validate_fields()
        require_int(type(self).__name__, ge=0, policy_version=self.policy_version)
        if not self.reward_weights:
            raise ValueError("RobotPolicyRLScriptArguments.reward_weights names no reward term; give at least one")


@dataclass
class RoboCasaChatGRPOScriptArguments(VisionTrainingArguments, CommonScriptArguments):
    """Each episode of ``episode_cohort`` is one prompt row, a start state ``num_generations`` episodes play."""

    PROJECT_NAME: ClassVar[str] = "robocasa-chat-grpo"

    episode_cohort: str = field(
        default="/path/to/cohort.json",
        metadata={"help": "Episode cohort JSON written by scripts/robocasa/build_cohort.py: the run's start states."},
    )
