"""The conditioning adapter Hugging Face vision-language backbones share: a decision written as one chat turn and
rendered by the model's own processor and chat template, the backbone's own forward run once with its hidden states,
and one layer's states over every image and text token handed to the flow expert beside the normalized state."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import torch
from PIL import Image
from torch import nn
from transformers import PretrainedConfig, ProcessorMixin

from halo.robotics.artifacts import ImageStore, canonical_json, sha256_hex
from halo.robotics.policies.chat_policy import ChatPromptFormat, decision_messages, with_images
from halo.robotics.policies.fingerprints import tokenizer_state
from halo.robotics.policies.flow_expert.conditioning import ConditioningAdapterBase, FlowConditioning
from halo.robotics.policies.normalization import BoundsQ99, denormalize, normalize
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.vlm_conditioning.families import require_vlm_conditioning_family
from halo.robotics.schema import ImageRef, RobotObservation

# The observation entry holding the normalized state; every other entry is one of the backbone's model inputs.
PROPRIO_INPUT = "proprio"


def _square_frame(image: Image.Image, side: int) -> Image.Image:
    """``image`` at ``side`` x ``side``, resampled bicubically by PIL only when its side differs, so no processor's own
    resize runs; raises on a frame that is not square, which a resize would stretch."""
    if image.width != image.height:
        raise ValueError(
            f"VlmConditioningAdapter takes square frames, got {image.width} x {image.height}: resizing it to "
            f"{side} x {side} would stretch it"
        )
    return image if image.width == side else image.resize((side, side), Image.Resampling.BICUBIC)


def _with_square_frames(messages: list[dict[str, Any]], side: int) -> list[dict[str, Any]]:
    """``messages`` whose image parts each hold its frame at ``side`` x ``side``."""
    return [
        {
            **message,
            "content": [
                {**part, "image": _square_frame(part["image"], side)} if part["type"] == "image" else part
                for part in message["content"]
            ],
        }
        if isinstance(message["content"], list)
        else message
        for message in messages
    ]


class VlmConditioningAdapter(ConditioningAdapterBase):
    """A Hugging Face vision-language backbone's side of a flow-expert policy, configured by the entry of
    ``VLM_CONDITIONING_FAMILIES`` covering its ``config``. ``prompt`` writes a decision as one chat turn: the task, a
    label and a frame per camera, and the state as text. ``proprio_bounds`` normalize the prompt's state vectors,
    concatenated in its order, into the expert's proprioception; ``action_bounds`` normalized the training targets,
    and ``decode_actions`` undoes them. The language-model head stays as loaded, and no text is generated."""

    def __init__(
        self,
        config: PretrainedConfig,
        processor: ProcessorMixin,
        prompt: ChatPromptFormat,
        *,
        proprio_bounds: BoundsQ99,
        action_bounds: BoundsQ99,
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

    def build_observations(self, contexts: Sequence[DecisionContext], images: ImageStore) -> dict[str, torch.Tensor]:
        """The observation tensors of one decision per context: the processor's model inputs for the decision's chat
        turn, its frames resized to the family's ``image_side`` and the generation prompt appended, right-padded to
        the longest row, and the current observation's normalized state under :data:`PROPRIO_INPUT`. Raises when the
        processor returns other tensors than the family's ``model_inputs`` or the state another width than the
        bounds."""
        conversations = []
        for context in contexts:
            messages, frames = decision_messages(context, self.prompt)
            conversations.append(_with_square_frames(with_images(messages, frames, images), self.family.image_side))
        rendered = self.processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            # Right padding: causal attention and a hybrid's recurrent layers read every real token before any pad, so
            # a row's states do not depend on its batch.
            processor_kwargs={"padding": True, "padding_side": "right"},
            **dict(self.family.chat_template_kwargs),
        )
        if set(rendered) != set(self.family.model_inputs):
            raise ValueError(
                f"VlmConditioningAdapter: {type(self.processor).__name__} returned {sorted(rendered)}, not the "
                f"{self.model_type} family's model_inputs {sorted(self.family.model_inputs)}"
            )
        states = torch.tensor(
            [
                [v for key in self.prompt.state_keys for v in context.observations[-1].state[key]]
                for context in contexts
            ],
            dtype=torch.float32,
        )
        if states.shape[1] != self.proprio_dim:
            raise ValueError(
                f"VlmConditioningAdapter: the state vectors {self.prompt.state_keys} hold {states.shape[1]} values, "
                f"and proprio_bounds {self.proprio_dim}"
            )
        return {
            **{name: rendered[name] for name in self.family.model_inputs},
            PROPRIO_INPUT: normalize(states, self.proprio_bounds),
        }

    def encode(self, backbone: nn.Module, observations: Mapping[str, torch.Tensor]) -> FlowConditioning:
        """Runs the backbone's own forward on the model inputs and reads ``feature_layer``'s hidden states over every
        position the attention mask keeps, frames and template included. Raises unless ``observations`` holds exactly
        the family's model inputs and :data:`PROPRIO_INPUT`."""
        expected = {*self.family.model_inputs, PROPRIO_INPUT}
        if set(observations) != expected:
            raise ValueError(
                f"VlmConditioningAdapter.encode takes {sorted(expected)}, got {sorted(observations)}: build them with "
                "build_observations"
            )
        inputs = {name: observations[name] for name in self.family.model_inputs}
        # The head projects one position per row: the expert reads hidden states, never logits.
        outputs = backbone(**inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1)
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
            "rendered_prompt_sha256": sha256_hex(self._render_probe().encode()),
            "processor_sha256": sha256_hex(canonical_json(processor)),
            "proprio_bounds": asdict(self.proprio_bounds),
            "action_bounds": asdict(self.action_bounds),
        }

    def _render_probe(self) -> str:
        """The chat text of a fixed decision under ``prompt``, its frames left as the template's placeholders."""
        frames = tuple(
            ImageRef(digest="0" * 64, camera=camera, height=self.family.image_side, width=self.family.image_side)
            for camera in self.prompt.cameras
        )
        state = {key: (0.0,) for key in self.prompt.state_keys}
        observation = RobotObservation(step_index=0, images=frames, state=state, instruction="probe")
        messages, _ = decision_messages(DecisionContext(instruction="probe", observations=(observation,)), self.prompt)
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **dict(self.family.chat_template_kwargs)
        )
