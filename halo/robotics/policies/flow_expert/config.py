"""The flow expert's own dimensions: the action chunk it denoises, its width, depth, heads and learned query tokens, the
periods of its time embedding, and the policy's value head. The backbone's feature width and the proprioception's come
from the conditioning adapter, never from this config."""

from transformers import PreTrainedConfig

from halo.robotics.policies.value_head import VALUE_HEAD_WIDTHS, validate_value_head_widths


class FlowExpertConfig(PreTrainedConfig):
    """A chunk holds ``chunk_size`` actions of ``action_dim`` normalized values, the latent the flow runs over. The
    expert is ``num_layers`` decoder layers ``hidden_size`` wide with ``num_heads`` heads and an MLP
    ``intermediate_size`` wide, over the proprioception token, ``num_action_queries`` learned query tokens and the
    chunk's tokens. The time embedding spreads its periods from ``min_period`` to ``max_period``, as SmolVLA's does.
    ``value_head`` adds the state-value head a PPO update trains beside the policy, ``value_head_widths`` its hidden
    layers' widths, and ``detach_critic_input`` keeps the value loss's gradient out of the backbone."""

    model_type = "flow_expert"

    chunk_size: int = 8
    action_dim: int = 7
    hidden_size: int = 512
    num_layers: int = 6
    num_heads: int = 8
    intermediate_size: int = 2048
    num_action_queries: int = 4
    min_period: float = 4e-3
    max_period: float = 4.0
    rms_norm_eps: float = 1e-6
    value_head: bool = False
    value_head_widths: tuple[int, ...] | list[int] = VALUE_HEAD_WIDTHS
    detach_critic_input: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.value_head_widths = validate_value_head_widths(self.value_head_widths)
        sizes = {
            name: getattr(self, name)
            for name in (
                "chunk_size",
                "action_dim",
                "hidden_size",
                "num_layers",
                "num_heads",
                "intermediate_size",
                "num_action_queries",
            )
        }
        if any(type(size) is not int or size < 1 for size in sizes.values()):
            raise ValueError(f"FlowExpertConfig sizes must be positive ints, got {sizes}")
        # The time embedding fills the width with one sine and one cosine per period.
        if self.hidden_size % self.num_heads or self.hidden_size % 2:
            raise ValueError(
                f"FlowExpertConfig.hidden_size {self.hidden_size} must split evenly into num_heads {self.num_heads} "
                "heads and into sine and cosine halves"
            )
        if not 0 < self.min_period < self.max_period:
            raise ValueError(
                f"FlowExpertConfig needs 0 < min_period < max_period, got {self.min_period} and {self.max_period}"
            )
