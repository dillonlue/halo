"""The VLM conditioning adapter for a backbone that writes a command before the flow expert acts: a decision's chat
turn rendered with the tool schema and a feedback line, the assistant span (reasoning, tool call and the tokenizer's
end of turn) appended as given ids, and one forward that gives the expert's features over prompt and span and the
logits predicting each span token over the ids a span may hold."""

import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Self

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig, ProcessorMixin
from transformers.modeling_outputs import BaseModelOutputWithPooling

from halo.robotics.artifacts import sha256_hex
from halo.robotics.policies.flow_expert.conditioning import (
    SPAN_IDS_INPUT,
    SPAN_INPUTS,
    SPAN_LENGTHS_INPUT,
    SPAN_SAMPLED_INPUT,
    CommandConditioningAdapterBase,
    CommandFlowConditioning,
)
from halo.robotics.policies.libero_tool_commands import LIBERO_TOOL_COMMAND_MAX_TOKENS
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.policies.vlm_conditioning.adapter import PROPRIO_INPUT, FlowChatPrompt, VlmConditioningAdapter
from halo.robotics.policies.vlm_conditioning.families import require_vlm_conditioning_family

# The tokens every decision is padded to, span included, by family: the longest LIBERO-Object or LIBERO-Spatial
# instruction under LIBERO_FLOW_PROMPT with ROBOT_TOOLS, the longest rule feedback and a state of -12.3456 in every
# value renders to 796 for Ministral 3 and 908 for Qwen3.5, which LIBERO_TOOL_COMMAND_MAX_TOKENS takes to 908 and 1020.
COMMAND_FLOW_TOKEN_BUDGETS: Mapping[str, int] = MappingProxyType({"mistral3": 912, "qwen3_5": 1024})
# The feedback line of a decision shown no correction.
NO_FEEDBACK = "none."


class CommandConditioningAdapter(VlmConditioningAdapter, CommandConditioningAdapterBase):
    """A :class:`VlmConditioningAdapter` whose decisions end in an assistant span: the reasoning, tool call and turn
    terminator a chat model writes after the generation prompt, the terminator being the tokenizer's ``eos_token``,
    which ends every assistant turn of both families' templates. A span holds no image or video placeholder of the
    backbone's config, which its forward would read as a frame, and no id past the tokenizer's vocabulary: the
    sampler's softmax runs over the rest. ``tools``, when given, is the tool schema the chat
    template lists, and ``show_feedback`` ends every user turn with a feedback line, ``Feedback: none.`` for a
    decision shown no correction; with neither, a prompt renders as the base adapter renders it. A span holds at most
    ``max_span_tokens`` tokens, a LIBERO command's bound unless given, and every row is right-padded to ``max_length``,
    the family's :data:`COMMAND_FLOW_TOKEN_BUDGETS` entry unless given, so every forward of a sampler has one shape.
    Its record adds the tool schema, the feedback line, the span bound and the terminator."""

    record_format = "halo-vlm-command-flow/1"

    def __init__(
        self,
        config: PretrainedConfig,
        processor: ProcessorMixin,
        prompt: FlowChatPrompt,
        *,
        proprio_bounds: BoundsQ99,
        action_bounds: BoundsQ99,
        tools: Sequence[Mapping[str, Any]] | None = None,
        show_feedback: bool = False,
        max_span_tokens: int = LIBERO_TOOL_COMMAND_MAX_TOKENS,
        max_length: int | None = None,
    ):
        # Raises for a model type no family covers, before the budget table is read.
        require_vlm_conditioning_family(config)
        super().__init__(
            config,
            processor,
            prompt,
            proprio_bounds=proprio_bounds,
            action_bounds=action_bounds,
            max_length=COMMAND_FLOW_TOKEN_BUDGETS[config.model_type] if max_length is None else max_length,
        )
        if type(max_span_tokens) is not int or not 1 <= max_span_tokens < self.max_length:
            raise ValueError(
                f"CommandConditioningAdapter: max_span_tokens must be an int from 1 to below max_length "
                f"{self.max_length}, got {max_span_tokens!r}"
            )
        eos = processor.tokenizer.eos_token
        turn = [
            {"role": "user", "content": [{"type": "text", "text": "probe"}]},
            {"role": "assistant", "content": "probe"},
        ]
        rendered = processor.apply_chat_template(turn, tokenize=False, **dict(self.family.chat_template_kwargs))
        if eos is None or f"probe{eos}" not in rendered:
            raise ValueError(
                f"CommandConditioningAdapter: the processor's chat template does not end an assistant turn with its "
                f"tokenizer's eos_token {eos!r}, so a sampled span would never stop at it; load the release's own "
                "processor"
            )
        self.span_terminator_id = processor.tokenizer.eos_token_id
        vocabulary = torch.ones(config.get_text_config().vocab_size, dtype=torch.bool)
        vocabulary[len(processor.tokenizer) :] = False
        for placeholder in ("image_token_id", "video_token_id"):
            if getattr(config, placeholder, None) is not None:
                vocabulary[getattr(config, placeholder)] = False
        self.span_vocabulary = vocabulary
        self.tools = None if tools is None else tuple(tools)
        self.show_feedback = show_feedback
        self.max_span_tokens = max_span_tokens

    @classmethod
    def from_record(
        cls, config: PretrainedConfig, processor: ProcessorMixin, record: Mapping[str, Any], **settings: Any
    ) -> Self:
        """The base adapter's rebuild with the record's tool schema, read back in its own key order, feedback line and
        span bound."""
        return super().from_record(
            config,
            processor,
            record,
            tools=None if record["tools"] is None else json.loads(record["tools"]),
            show_feedback=record["show_feedback"],
            max_span_tokens=record["max_span_tokens"],
            **settings,
        )

    @property
    def observation_inputs(self) -> frozenset[str]:
        """The entries :meth:`encode` takes: the base adapter's and the span's."""
        return super().observation_inputs | SPAN_INPUTS

    def build_observations(
        self,
        instructions: Sequence[str],
        states: torch.Tensor,
        frames: Mapping[str, np.ndarray],
        feedback: Sequence[str | None] | None = None,
    ) -> dict[str, torch.Tensor]:
        """The base adapter's observation tensors, the prompt listing ``tools`` and, under ``show_feedback``, each
        row's user turn ending at ``Feedback: <text>``, the row's ``feedback`` entry or :data:`NO_FEEDBACK` where it
        is None or ``feedback`` is, with an empty, unsampled span per row, which :meth:`with_spans` replaces. Raises
        on feedback given without ``show_feedback`` or not one per instruction, and when a prompt leaves fewer than
        ``max_span_tokens`` positions before ``max_length``."""
        if feedback is not None and not self.show_feedback:
            raise ValueError(
                "CommandConditioningAdapter was built without show_feedback, so its prompt has no feedback line for "
                "the feedback given; build it with show_feedback=True"
            )
        if feedback is not None and len(feedback) != len(instructions):
            raise ValueError(
                f"CommandConditioningAdapter: {len(instructions)} decisions take a feedback entry each, got "
                f"{len(feedback)}"
            )
        shown = None
        if self.show_feedback:
            shown = [NO_FEEDBACK if text is None else text for text in (feedback or [None] * len(instructions))]
        observations = self._render_decisions(instructions, states, frames, feedback=shown, tools=self.tools)
        longest = int(observations["attention_mask"].sum(dim=1).max())
        if longest + self.max_span_tokens > self.max_length:
            raise ValueError(
                f"CommandConditioningAdapter: a prompt renders to {longest} tokens, which leaves fewer than "
                f"max_span_tokens {self.max_span_tokens} of max_length {self.max_length}; build the adapter with a "
                "longer max_length"
            )
        rows = len(instructions)
        return self.with_spans(
            observations,
            torch.zeros(rows, self.max_span_tokens, dtype=torch.long),
            torch.zeros(rows, dtype=torch.long),
            sampled=torch.zeros(rows, dtype=torch.bool),
        )

    def encode_frames(
        self, backbone: nn.Module, observations: Mapping[str, torch.Tensor]
    ) -> dict[str, BaseModelOutputWithPooling]:
        """The features of every frame of ``observations``, as the backbone's forward takes them in
        ``mm_encoder_outputs``; a Pixtral tower's frames encoded one per call."""
        return self._encode_frames(backbone, {name: observations[name] for name in self.family.model_inputs})

    def encode(
        self,
        backbone: nn.Module,
        observations: Mapping[str, torch.Tensor],
        *,
        frames: Mapping[str, BaseModelOutputWithPooling] | None = None,
        span_logits: bool = True,
    ) -> CommandFlowConditioning:
        """One forward of the backbone over each prompt with its span's ids appended, attended, at the row's first
        pad, on ``frames``, :meth:`encode_frames` of these observations, encoded here when not given. The features
        are ``feature_layer``'s states over prompt and span. Under ``span_logits`` the head projects, at each row's
        positions before its span slots, the logits predicting them, cast to fp32 with every id outside
        ``span_vocabulary`` at -inf. Raises unless ``observations`` holds the family's model inputs,
        :data:`PROPRIO_INPUT` and a span for every row."""
        self._validate_observations(observations)
        inputs = {name: observations[name] for name in self.family.model_inputs}
        input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
        span_ids, span_lengths = observations[SPAN_IDS_INPUT], observations[SPAN_LENGTHS_INPUT]
        if span_ids.shape != (input_ids.shape[0], self.max_span_tokens):
            raise ValueError(
                f"CommandConditioningAdapter.encode: {input_ids.shape[0]} decisions take span_ids "
                f"[{input_ids.shape[0]}, {self.max_span_tokens}], got {tuple(span_ids.shape)}; add the spans with "
                "with_spans"
            )
        slots = torch.arange(self.max_span_tokens, device=input_ids.device)
        span_mask = slots[None] < span_lengths[:, None]
        # Every row's prompt is right-padded, so its span starts at its first pad.
        positions = attention_mask.sum(dim=1, keepdim=True) + slots[None]
        inputs["input_ids"] = input_ids.scatter(
            1, positions, torch.where(span_mask, span_ids, input_ids.gather(1, positions))
        )
        inputs["attention_mask"] = attention_mask.scatter(1, positions, span_mask.to(attention_mask.dtype))
        if frames is None:
            frames = self._encode_frames(backbone, inputs)
        # Position p predicts the token at p + 1, so the head reads the position before each slot.
        outputs = self._backbone_outputs(
            backbone, inputs, logits_to_keep=positions - 1 if span_logits else 1, frames=frames
        )
        logits = None
        if span_logits:
            excluded = ~self.span_vocabulary.to(outputs.logits.device)
            # In place: the head's output is the forward's largest tensor, and no backward reads it.
            logits = outputs.logits.float().masked_fill_(excluded, float("-inf"))
        return CommandFlowConditioning(
            features=outputs.hidden_states[self.feature_layer],
            feature_mask=inputs["attention_mask"].bool(),
            proprio=observations[PROPRIO_INPUT].float(),
            span_ids=torch.where(span_mask, span_ids, 0),
            span_mask=span_mask,
            span_logits=logits,
            span_sampled=observations[SPAN_SAMPLED_INPUT],
        )

    def to_json_dict(self) -> dict[str, Any]:
        """The base adapter's record with the probe decision rendered as this adapter renders it, tools and feedback
        line included, and the tool schema as JSON text, whether the feedback line shows, the span bound and the
        terminator. The schema is text because a chat template's ``tojson`` writes its keys in their own order, which
        a record stored with sorted keys would lose."""
        probe = self._render_probe(feedback=NO_FEEDBACK if self.show_feedback else None, tools=self.tools)
        return {
            **super().to_json_dict(),
            "rendered_prompt_sha256": sha256_hex(probe.encode()),
            "tools": None if self.tools is None else json.dumps(list(self.tools)),
            "show_feedback": self.show_feedback,
            "max_span_tokens": self.max_span_tokens,
            "span_terminator": self.processor.tokenizer.eos_token,
        }
