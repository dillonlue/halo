"""Script arguments of the robot-policy SFT entry point that reads RoboCasa demonstrations from a trajectory store."""

from dataclasses import dataclass, field
from typing import ClassVar

from halo.config_validation import require_int
from halo.configs.script_arguments import CommonScriptArguments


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
