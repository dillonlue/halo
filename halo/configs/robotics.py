"""Script arguments of the robot-policy entry points: SFT on RoboCasa demonstrations and a policy update on recorded
RoboCasa rollouts, both over a trajectory store, and a chat policy's environmental GRPO over an episode cohort."""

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
class Gem4RLScriptArguments(CommonScriptArguments):
    """``model_name_or_path`` must be the checkpoint the rollouts in ``rollout_store`` were sampled from, under the same
    path: every decision's rebuilt input is checked against the digest the rollout recorded."""

    PROJECT_NAME: ClassVar[str] = "robocasa-gem4-rl"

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
            raise ValueError("Gem4RLScriptArguments.reward_weights names no reward term; give at least one")


@dataclass
class RoboCasaChatGRPOScriptArguments(VisionTrainingArguments, CommonScriptArguments):
    """Each episode of ``episode_cohort`` is one prompt row, a start state ``num_generations`` episodes play."""

    PROJECT_NAME: ClassVar[str] = "robocasa-chat-grpo"

    episode_cohort: str = field(
        default="/path/to/cohort.json",
        metadata={"help": "Episode cohort JSON written by scripts/robocasa/build_cohort.py: the run's start states."},
    )
