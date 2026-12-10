"""The conditioning adapter Hugging Face vision-language backbones share: a decision written as one chat turn by a
:class:`FlowChatPrompt` and rendered by the model's own processor and chat template, the backbone's own forward run
once with its hidden states (a Pixtral tower's frames encoded one per call before it), and one layer's states over
every image and text token handed to the flow expert beside the normalized state."""

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Self

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import PretrainedConfig, ProcessorMixin
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

from halo.robotics.artifacts import canonical_json, sha256_hex
from halo.robotics.policies.fingerprints import tokenizer_state
from halo.robotics.policies.flow_expert.conditioning import ConditioningAdapterBase, FlowConditioning
from halo.robotics.policies.normalization import BoundsQ99, denormalize, normalize
from halo.robotics.policies.vlm_conditioning.families import require_vlm_conditioning_family

# The observation entry holding the normalized state; every other entry is one of the backbone's model inputs.
PROPRIO_INPUT = "proprio"


@dataclass(frozen=True)
class FlowChatPrompt:
    """How a decision is written as one chat turn for a flow expert's backbone: ``system_prompt``, then the task, a
    labelled frame per camera of ``cameras`` (pairs of the camera and its label, in order) and the state vectors of
    ``state_layout`` (pairs of a name and its width) to ``state_decimals`` decimals. Each text part ends at a frame,
    so no chat template joins two text parts, and the turn holds nothing a rollout and a demonstration count
    differently, such as a step index."""

    system_prompt: str
    cameras: tuple[tuple[str, str], ...]
    state_layout: tuple[tuple[str, int], ...]
    state_decimals: int = 4

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> "FlowChatPrompt":
        """The prompt :func:`dataclasses.asdict` wrote, its pairs read back as tuples."""
        pairs = {name: tuple(tuple(pair) for pair in data[name]) for name in ("cameras", "state_layout")}
        return cls(**{**data, **pairs})

    def messages(self, instruction: str, state: Sequence[float], feedback: str | None = None) -> list[dict[str, Any]]:
        """The system and user turns of one decision, each frame an ``{"type": "image"}`` placeholder in camera order,
        and a ``feedback`` text, when given, on a line of its own after the state. Raises when ``state`` is not as wide
        as ``state_layout``."""
        widths = [width for _, width in self.state_layout]
        if len(state) != sum(widths):
            raise ValueError(
                f"FlowChatPrompt: the state {self.state_layout} holds {sum(widths)} values, got {len(state)}"
            )
        bounds = np.cumsum([0, *widths])
        vectors = "; ".join(
            f"{name}=[{', '.join(f'{v:.{self.state_decimals}f}' for v in state[start:stop])}]"
            for (name, _), start, stop in zip(self.state_layout, bounds[:-1], bounds[1:], strict=True)
        )
        content: list[dict[str, Any]] = []
        text = f"Task: {instruction}"
        for _, label in self.cameras:
            content += [{"type": "text", "text": f"{text}\n{label}:"}, {"type": "image"}]
            text = ""
        shown = "" if feedback is None else f"\nFeedback: {feedback}"
        content.append({"type": "text", "text": f"\nState: {vectors}{shown}"})
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": content}]


def _square_frame(frame: np.ndarray, side: int) -> Image.Image:
    """A uint8 ``[H, W, 3]`` frame at ``side`` x ``side``, resampled bicubically by PIL only when its side differs, so
    no processor's own resize runs; raises on a frame that is not square, which a resize would stretch."""
    image = Image.fromarray(frame)
    if image.width != image.height:
        raise ValueError(
            f"VlmConditioningAdapter takes square frames, got {image.width} x {image.height}: resizing it to "
            f"{side} x {side} would stretch it"
        )
    return image if image.width == side else image.resize((side, side), Image.Resampling.BICUBIC)


def _with_frames(messages: list[dict[str, Any]], frames: Sequence[Image.Image]) -> list[dict[str, Any]]:
    """``messages`` whose image placeholders each hold the next of ``frames``."""
    pending = iter(frames)
    return [
        {
            **message,
            "content": [
                {**part, "image": next(pending)} if part["type"] == "image" else part for part in message["content"]
            ],
        }
        if isinstance(message["content"], list)
        else message
        for message in messages
    ]


def _encode_frames_alone(
    backbone: nn.Module, pixel_values: torch.Tensor, image_sizes: torch.Tensor
) -> BaseModelOutputWithPooling:
    """The image features of a Pixtral backbone's frames ``pixel_values [N, 3, H, W]`` at ``image_sizes [N, 2]``, each
    frame encoded in a call of its own, as the backbone's forward takes them in ``mm_encoder_outputs``."""
    features = [
        backbone.model.get_image_features(
            pixel_values=pixel_values[frame : frame + 1], image_sizes=image_sizes[frame : frame + 1], return_dict=True
        ).pooler_output
        for frame in range(pixel_values.shape[0])
    ]
    return BaseModelOutputWithPooling(pooler_output=tuple(part for frame in features for part in frame))


class VlmConditioningAdapter(ConditioningAdapterBase):
    """A Hugging Face vision-language backbone's side of a flow-expert policy, configured by the entry of
    ``VLM_CONDITIONING_FAMILIES`` covering its ``config``. ``prompt`` writes a decision as one chat turn, and
    ``max_length``, when set, pads every row to that many tokens, so a forward's shape does not depend on its rows.
    ``proprio_bounds`` normalize the state, in the prompt's layout, into the expert's proprioception; ``action_bounds``
    map demonstrated actions to the expert's targets and back. The language-model head stays as loaded, and no text
    is generated. ``record_format`` is the ``format`` of the record an expert over this adapter saves."""

    # Bumped when the conditioning record changes meaning, so an older record is refused instead of misread.
    record_format: ClassVar[str] = "halo-vlm-flow-expert/3"

    def __init__(
        self,
        config: PretrainedConfig,
        processor: ProcessorMixin,
        prompt: FlowChatPrompt,
        *,
        proprio_bounds: BoundsQ99,
        action_bounds: BoundsQ99,
        max_length: int | None = None,
    ):
        self.model_type = config.model_type
        self.family = require_vlm_conditioning_family(config)
        text_config = config.get_text_config()
        self.feature_dim = text_config.hidden_size
        self.feature_layer = self.family.resolve_feature_layer(text_config)
        self.proprio_dim = len(proprio_bounds.q01)
        self.processor = processor
        self.prompt = prompt
        self.proprio_bounds = proprio_bounds
        self.action_bounds = action_bounds
        self.max_length = max_length

    @classmethod
    def from_record(
        cls, config: PretrainedConfig, processor: ProcessorMixin, record: Mapping[str, Any], **settings: Any
    ) -> Self:
        """The adapter over ``config`` and ``processor`` that a saved :meth:`to_json_dict` ``record`` describes: its
        prompt, bounds and ``max_length``, with ``settings``, a subclass's own."""
        return cls(
            config,
            processor,
            FlowChatPrompt.from_json_dict(record["prompt"]),
            proprio_bounds=BoundsQ99.from_stats_block(record["proprio_bounds"]),
            action_bounds=BoundsQ99.from_stats_block(record["action_bounds"]),
            max_length=record["max_length"],
            **settings,
        )

    @property
    def observation_inputs(self) -> frozenset[str]:
        """The entries :meth:`encode` takes: the family's model inputs and :data:`PROPRIO_INPUT`."""
        return frozenset({*self.family.model_inputs, PROPRIO_INPUT})

    def build_observations(
        self, instructions: Sequence[str], states: torch.Tensor, frames: Mapping[str, np.ndarray]
    ) -> dict[str, torch.Tensor]:
        """The observation tensors of one decision per instruction: the processor's model inputs for its chat turn,
        each camera's uint8 frame ``frames[camera] [B, H, W, 3]`` resized to the family's ``image_side`` and the
        generation prompt appended, right-padded to ``max_length`` or else the longest row, and the raw ``states [B,
        proprio_dim]`` normalized under :data:`PROPRIO_INPUT`. Raises when the processor returns other tensors than the
        family's ``model_inputs``, when a row renders past ``max_length`` or the state is another width than the
        bounds."""
        return self._render_decisions(instructions, states, frames, feedback=None, tools=None)

    def encode(self, backbone: nn.Module, observations: Mapping[str, torch.Tensor]) -> FlowConditioning:
        """Runs the backbone's own forward on the model inputs, a Pixtral tower's frames encoded one per call, and reads
        ``feature_layer``'s hidden states over every position the attention mask keeps, frames and template included,
        so a row encodes alike in every slot of a batch of one shape. Raises unless ``observations`` holds exactly the
        family's model inputs and :data:`PROPRIO_INPUT`."""
        self._validate_observations(observations)
        inputs = {name: observations[name] for name in self.family.model_inputs}
        # The head projects one position per row: the expert reads hidden states, never logits.
        outputs = self._backbone_outputs(backbone, inputs, logits_to_keep=1)
        return FlowConditioning(
            features=outputs.hidden_states[self.feature_layer],
            feature_mask=inputs["attention_mask"].bool(),
            proprio=observations[PROPRIO_INPUT].float(),
        )

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Demonstrated actions ``[..., action_dim]`` as the expert's fp32 targets, under the bounds
        :meth:`decode_actions` inverts."""
        return normalize(actions.float(), self.action_bounds)

    def decode_actions(self, normalized_actions: torch.Tensor) -> torch.Tensor:
        return denormalize(normalized_actions.float(), self.action_bounds)

    def to_json_dict(self) -> dict[str, Any]:
        """Everything the expert's training conditioned on besides the backbone: the model type, the family's
        settings, the read layer and width, the prompt, both bounds, and as sha256s the processor (its settings, chat
        template and tokenizer) and the text a probe decision renders to, which a change to how decisions are written
        moves."""
        processor = {
            "processor": self.processor.to_dict(),
            "chat_template": self.processor.chat_template,
            "tokenizer": tokenizer_state(self.processor.tokenizer),
        }
        return {
            "model_type": self.model_type,
            "family": asdict(self.family),
            "feature_layer": self.feature_layer,
            "feature_dim": self.feature_dim,
            "prompt": asdict(self.prompt),
            "max_length": self.max_length,
            "rendered_prompt_sha256": sha256_hex(self._render_probe().encode()),
            "processor_sha256": sha256_hex(canonical_json(processor)),
            "proprio_bounds": asdict(self.proprio_bounds),
            "action_bounds": asdict(self.action_bounds),
        }

    def _render_decisions(
        self,
        instructions: Sequence[str],
        states: torch.Tensor,
        frames: Mapping[str, np.ndarray],
        *,
        feedback: Sequence[str | None] | None,
        tools: Sequence[Mapping[str, Any]] | None,
    ) -> dict[str, torch.Tensor]:
        """:meth:`build_observations`' tensors, each row's turn ending at its ``feedback`` text when one is given and
        the chat template listing ``tools`` when given."""
        if states.dim() != 2 or states.shape != (len(instructions), self.proprio_dim):
            raise ValueError(
                f"VlmConditioningAdapter: {len(instructions)} decisions take states [{len(instructions)}, "
                f"{self.proprio_dim}], got {tuple(states.shape)}"
            )
        side = self.family.image_side
        shown = [None] * len(instructions) if feedback is None else feedback
        conversations = [
            _with_frames(
                self.prompt.messages(instruction, state, text),
                [_square_frame(frames[camera][row], side) for camera, _ in self.prompt.cameras],
            )
            for row, (instruction, state, text) in enumerate(zip(instructions, states.tolist(), shown, strict=True))
        ]
        padding = (
            {"padding": True} if self.max_length is None else {"padding": "max_length", "max_length": self.max_length}
        )
        try:
            rendered = self.processor.apply_chat_template(
                conversations,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                # Right padding: causal attention and a hybrid's recurrent layers read every real token before any
                # pad, so a row's states do not depend on its batch.
                processor_kwargs={"padding_side": "right", **padding},
                **self._template_kwargs(tools),
            )
        except ValueError as error:
            # Padded to max_length, rows of unequal lengths mean one renders past it: the processor reports a ragged
            # batch.
            if self.max_length is None or "Unable to create tensor" not in str(error):
                raise
            raise ValueError(
                f"VlmConditioningAdapter: a decision renders past max_length {self.max_length}; build the adapter "
                "with a longer max_length"
            ) from error
        if set(rendered) != set(self.family.model_inputs):
            raise ValueError(
                f"VlmConditioningAdapter: {type(self.processor).__name__} returned {sorted(rendered)}, not the "
                f"{self.model_type} family's model_inputs {sorted(self.family.model_inputs)}"
            )
        if self.max_length is not None and rendered["input_ids"].shape[1] != self.max_length:
            raise ValueError(
                f"VlmConditioningAdapter: a decision renders to {rendered['input_ids'].shape[1]} tokens, past "
                f"max_length {self.max_length}; build the adapter with a longer max_length"
            )
        return {
            **{name: rendered[name] for name in self.family.model_inputs},
            PROPRIO_INPUT: normalize(states.float(), self.proprio_bounds),
        }

    def _template_kwargs(self, tools: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
        """The chat template's keywords: the family's, and ``tools`` when given."""
        return {**dict(self.family.chat_template_kwargs), **({} if tools is None else {"tools": list(tools)})}

    def _validate_observations(self, observations: Mapping[str, torch.Tensor]) -> None:
        """Raises unless ``observations`` holds exactly :attr:`observation_inputs`."""
        if set(observations) != self.observation_inputs:
            raise ValueError(
                f"{type(self).__name__}.encode takes {sorted(self.observation_inputs)}, got {sorted(observations)}: "
                "build them with build_observations"
            )

    def _backbone_outputs(
        self,
        backbone: nn.Module,
        inputs: Mapping[str, torch.Tensor],
        *,
        logits_to_keep: int | torch.Tensor,
        frames: Mapping[str, BaseModelOutputWithPooling] | None = None,
    ) -> Any:
        """The backbone's own forward on its model ``inputs`` with every hidden state, the head projecting the
        positions ``logits_to_keep`` names as the backbone's forward takes it. ``frames``, :meth:`_encode_frames` of
        these inputs, replace the pixels when given; a Pixtral tower's are encoded here when not."""
        inputs = dict(inputs)
        if frames is None and isinstance(getattr(backbone.model, "vision_tower", None), PixtralVisionModel):
            frames = self._encode_frames(backbone, inputs)
        if frames is not None:
            inputs.pop("pixel_values")
            inputs["mm_encoder_outputs"] = dict(frames)
        return backbone(**inputs, output_hidden_states=True, use_cache=False, logits_to_keep=logits_to_keep)

    def _encode_frames(
        self, backbone: nn.Module, inputs: Mapping[str, torch.Tensor]
    ) -> dict[str, BaseModelOutputWithPooling]:
        """The features of every frame in the model ``inputs``, as the backbone's forward takes them in
        ``mm_encoder_outputs``: the tower's ``get_image_features`` on the inputs it names, as the forward calls it."""
        if isinstance(getattr(backbone.model, "vision_tower", None), PixtralVisionModel):
            # Pixtral packs every frame of a call into one attention sequence under a block mask, so a frame's features
            # would round by its offset there, which the other decisions of its batch set.
            return {"image": _encode_frames_alone(backbone, inputs["pixel_values"], inputs["image_sizes"])}
        encode = backbone.model.get_image_features
        named = {name: inputs[name] for name in inspect.signature(encode).parameters if name in inputs}
        return {"image": encode(**named, return_dict=True)}

    def _render_probe(self, *, feedback: str | None = None, tools: Sequence[Mapping[str, Any]] | None = None) -> str:
        """The chat text of a fixed decision under ``prompt``, its frames left as the template's placeholders, with
        ``feedback`` and ``tools`` rendered as :meth:`_render_decisions` renders them."""
        messages = self.prompt.messages("probe", [0.0] * self.proprio_dim, feedback)
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **self._template_kwargs(tools)
        )
