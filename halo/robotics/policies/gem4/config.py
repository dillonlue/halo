"""The GEM-4-VLA policy's config: the Gemma-4 text and SigLIP vision sub-configs, the placeholder token ids of the
policy's fixed input layout, and the shape of its projectors, action head and action distribution."""

from transformers import PreTrainedConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig


class Gem4Config(PreTrainedConfig):
    """``num_domains`` rows per domain-aware projector; ``action_dim`` is the arm decoder's width, which also fixes the
    action head's input at ``action_dim * hidden_size``, and ``extra_action_dim`` adds a second decoder beside it
    (PandaOmron's base motion, torso and control mode). ``head_layer_indices`` names the Gemma hidden state each head
    block reads, by hidden-state index (0 is the embedding output). Placeholder ids are Gemma-4 ``<unused>`` tokens:
    the per-layer embeddings read them even where a projected embedding replaces the token. ``robocasa_bounds`` holds
    the ``action`` and ``proprio`` q01/q99 blocks a RoboCasa fine-tune normalized with, so its checkpoints carry them;
    ``libero_release`` holds the LIBERO release a native-LIBERO policy runs as (its suite, domain row and the release's
    ``action`` and ``proprio`` blocks), so a policy saved after an update reloads on that row and statistics.
    ``value_head`` adds the state-value head a value-baseline policy update trains beside the policy,
    ``action_std_bounds`` holds the Gaussian's standard deviation inside ``[low, high]``, and ``fp32_action_decoder``
    runs the action decoders in fp32 on fp32 copies of their weights."""

    model_type = "gem4_vla"
    sub_configs_defaults = {"text_config": Gemma4TextConfig, "vision_config": SiglipVisionConfig}

    text_config: dict | PreTrainedConfig | None = None
    vision_config: dict | PreTrainedConfig | None = None
    num_domains: int = 13
    action_dim: int = 7
    extra_action_dim: int = 0
    action_chunk_len: int = 8
    proprio_dim: int = 8
    prompt_max_len: int = 20
    num_soft_prompt_tokens: int = 32
    num_action_queries: int = 64
    head_layer_indices: tuple[int, ...] | list[int] = tuple(range(1, 36, 2))
    head_num_heads: int = 8
    layer_scale_init: float = 1e-4
    vision_feature_layer: int = -2
    action_std_init: float = 0.1
    bos_token_id: int = 2
    eos_token_id: int = 1
    action_token_start: int = 258885
    scene_token_start: int = 258949
    proprio_token_id: int = 259461
    soft_prompt_token_start: int = 259462
    wrist_token_start: int = 259494
    robocasa_bounds: dict | None = None
    libero_release: dict | None = None
    value_head: bool = False
    action_std_bounds: tuple[float, float] | list[float] | None = None
    fp32_action_decoder: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.head_layer_indices = tuple(int(index) for index in self.head_layer_indices)
        if self.action_std_bounds is not None:
            low, high = (float(bound) for bound in self.action_std_bounds)
            if not 0 < low <= high:
                raise ValueError(f"Gem4Config.action_std_bounds {self.action_std_bounds} must satisfy 0 < low <= high")
            self.action_std_bounds = (low, high)
        layers = self.text_config.num_hidden_layers
        if any(not 1 <= index <= layers for index in self.head_layer_indices):
            raise ValueError(f"Gem4Config.head_layer_indices {self.head_layer_indices} must lie in [1, {layers}]")
        if len(set(self.head_layer_indices)) != len(self.head_layer_indices):
            raise ValueError(f"Gem4Config.head_layer_indices {self.head_layer_indices} repeats a layer")
        if self.hidden_size % self.head_num_heads:
            raise ValueError(
                f"Gem4Config.head_num_heads {self.head_num_heads} does not divide the hidden size {self.hidden_size}"
            )
        if self.extra_action_dim < 0 or self.action_std_init <= 0:
            raise ValueError(
                f"Gem4Config needs extra_action_dim >= 0 and action_std_init > 0, got {self.extra_action_dim} and "
                f"{self.action_std_init}"
            )

    @property
    def hidden_size(self) -> int:
        return self.text_config.hidden_size

    @property
    def total_action_dim(self) -> int:
        return self.action_dim + self.extra_action_dim

    @property
    def num_image_tokens(self) -> int:
        return (self.vision_config.image_size // self.vision_config.patch_size) ** 2
