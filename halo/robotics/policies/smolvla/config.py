"""SmolVLA's config: the SmolVLM2 vision and text sub-configs, the action expert's width and attention interleave, the
chunk and the padded state and action widths, the time embedding's periods, the MEAN_STD statistics the policy
normalizes its state and unnormalizes its actions with, and its value head."""

from transformers import LlamaConfig, PreTrainedConfig
from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig

from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.value_head import VALUE_HEAD_WIDTHS, validate_value_head_widths


class SmolVLAConfig(PreTrainedConfig):
    """``camera_names`` orders the frames the prefix embeds. ``state_dim`` and ``action_dim`` are the robot's widths,
    zero-padded to ``max_state_dim`` and ``max_action_dim`` inside the model; a chunk holds ``chunk_size`` actions, of
    which a rollout executes ``n_action_steps``. Expert layer ``i`` attends to its own tokens beside the prefix when
    ``i % self_attn_every_n_layers == 0`` and cross-attends to the prefix alone otherwise. ``state_stats`` and
    ``action_stats`` hold MEAN_STD ``mean`` and ``std`` lists; ``num_steps`` is the native Euler sampler's step count.
    ``value_head`` adds the state-value head a PPO update trains beside the policy, ``value_head_widths`` its hidden
    layers' widths, and ``detach_critic_input`` keeps the value loss's gradient out of the prefix."""

    model_type = "smolvla"
    sub_configs_defaults = {"text_config": LlamaConfig, "vision_config": SmolVLMVisionConfig}

    text_config: dict | PreTrainedConfig | None = None
    vision_config: dict | PreTrainedConfig | None = None
    scale_factor: int = 4
    camera_names: tuple[str, ...] | list[str] = ("image", "image2")
    state_dim: int = 8
    action_dim: int = 7
    max_state_dim: int = 32
    max_action_dim: int = 32
    chunk_size: int = 50
    n_action_steps: int = 1
    num_steps: int = 10
    tokenizer_max_length: int = 48
    expert_width_multiplier: float = 0.5
    self_attn_every_n_layers: int = 2
    min_period: float = 4e-3
    max_period: float = 4.0
    normalization_eps: float = 1e-8
    state_stats: dict | None = None
    action_stats: dict | None = None
    value_head: bool = False
    value_head_widths: tuple[int, ...] | list[int] = VALUE_HEAD_WIDTHS
    detach_critic_input: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.camera_names = tuple(self.camera_names)
        self.value_head_widths = validate_value_head_widths(self.value_head_widths)
        if not self.camera_names or self.state_dim > self.max_state_dim or self.action_dim > self.max_action_dim:
            raise ValueError(
                f"SmolVLAConfig needs a camera, state_dim <= max_state_dim and action_dim <= max_action_dim, got "
                f"cameras {self.camera_names}, state {self.state_dim}/{self.max_state_dim} and action "
                f"{self.action_dim}/{self.max_action_dim}"
            )
        if not 1 <= self.n_action_steps <= self.chunk_size or self.self_attn_every_n_layers < 1:
            raise ValueError(
                f"SmolVLAConfig needs 1 <= n_action_steps <= chunk_size and self_attn_every_n_layers >= 1, got "
                f"{self.n_action_steps}, {self.chunk_size} and {self.self_attn_every_n_layers}"
            )
        for name, width in (("state_stats", self.state_dim), ("action_stats", self.action_dim)):
            stats = getattr(self, name)
            if stats is not None and (
                set(stats) != {"mean", "std"} or len(stats["mean"]) != width or len(stats["std"]) != width
            ):
                raise ValueError(f"SmolVLAConfig.{name} must hold a mean and a std of {width} values, got {stats}")

    @property
    def native_schedule(self) -> FlowSdeSchedule:
        """SmolVLA's own sampler, ``num_steps`` deterministic Euler steps, as a Flow-SDE schedule."""
        return FlowSdeSchedule(kind="zero", scale=0.0, num_steps=self.num_steps)
