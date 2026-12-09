"""Each vision-language family the conditioning adapter serves, keyed by its composite config's ``model_type``: the
depth its hidden states are read at, the frame side its processor maps unchanged, its chat template's keywords and
the tensors its processor hands the model."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from transformers import PretrainedConfig


@dataclass(frozen=True)
class VlmConditioningFamily:
    """``feature_depth`` places the hidden state the expert reads as a fraction of the text tower's decoder layers.
    ``image_side`` is a square frame side the family's processor maps onto itself, so a frame of that side reaches
    the vision tower unresampled. ``chat_template_kwargs`` are (keyword, value) pairs of the family's chat template,
    and ``model_inputs`` the tensors its processor returns, every one of which the backbone's forward takes."""

    feature_depth: float
    image_side: int
    model_inputs: tuple[str, ...]
    chat_template_kwargs: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        if not 0 < self.feature_depth < 1:
            raise ValueError(
                f"VlmConditioningFamily: feature_depth must lie strictly between 0 and 1, got {self.feature_depth}"
            )

    def resolve_feature_layer(self, text_config: PretrainedConfig) -> int:
        """The index into the backbone's ``hidden_states`` of the state the expert reads. Entry ``k`` is decoder layer
        ``k - 1``'s output and the last entry has passed the final norm, so the read must land between them; raises
        on a tower too shallow for that."""
        depth = text_config.num_hidden_layers
        index = int(self.feature_depth * depth)
        if not 1 <= index < depth:
            raise ValueError(
                f"VlmConditioningFamily: feature_depth {self.feature_depth} of {depth} decoder layers reads hidden "
                f"state {index}, outside the layer outputs 1 to {depth - 1} below the final norm"
            )
        return index


# Both read half the text tower, as GR00T N1 reads a middle layer of its language model and SmolVLA keeps the first
# half of its VLM's layers.
VLM_CONDITIONING_FAMILIES: Mapping[str, VlmConditioningFamily] = MappingProxyType(
    {
        # Ministral 3's Pixtral processor rounds each side up to a multiple of 28 px (14-px patches merged 2 x 2).
        # 280 px is one, and the side at which vLLM's Pixtral pixels equal transformers'.
        "mistral3": VlmConditioningFamily(
            feature_depth=0.5,
            image_side=280,
            model_inputs=("input_ids", "attention_mask", "pixel_values", "image_sizes"),
        ),
        # Qwen3.5, Neso-4B's architecture: 16-px patches merged 2 x 2, at least 256 x 256 pixels, so LIBERO's 256-px
        # frames pass unchanged. Every fourth decoder layer attends fully, so half depth reads the output of one.
        "qwen3_5": VlmConditioningFamily(
            feature_depth=0.5,
            image_side=256,
            model_inputs=("input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw"),
            chat_template_kwargs=(("enable_thinking", False),),
        ),
    }
)


def require_vlm_conditioning_family(config: PretrainedConfig) -> VlmConditioningFamily:
    """The family of the backbone ``config`` configures; raises for a model type no family covers."""
    family = VLM_CONDITIONING_FAMILIES.get(config.model_type)
    if family is None:
        raise ValueError(
            f"No VlmConditioningFamily covers a {config.model_type!r} backbone; VLM_CONDITIONING_FAMILIES covers "
            f"{sorted(VLM_CONDITIONING_FAMILIES)}"
        )
    return family
