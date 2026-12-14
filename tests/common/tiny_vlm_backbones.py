"""Tiny Ministral 3 3B and Neso-4B backbones for CPU tests: each release's own config at its pinned revision with the
towers cut to a few narrow layers, its own processor and chat template, the conditioning adapters and flow policies over
them, the assistant spans its template writes, and LIBERO decisions to render through them."""

import copy
import dataclasses
import functools
import math
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, PreTrainedModel

from halo.robotics.artifacts import ImageStore
from halo.robotics.libero import LEROBOT_LIBERO_STATE_LAYOUT, LIBERO_ACTION_SPEC, LIBERO_CAMERAS
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertConfig, CommandFlowExpertPolicy
from halo.robotics.policies.flow_expert.conditioning import CommandConditioningAdapterBase, SpanDraft
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.libero_policy import build_libero_payload
from halo.robotics.policies.libero_tool_commands import LIBERO_ROBOT_TOOLS, ToolCommand, render_tool_command_ids
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.robot_tools import ROBOT_TOOLS
from halo.robotics.policies.vlm_conditioning.adapter import VlmConditioningAdapter
from halo.robotics.policies.vlm_conditioning.checkpoints import save_vlm_flow_expert
from halo.robotics.policies.vlm_conditioning.command_libero import resolve_command_feature_scales
from halo.robotics.policies.vlm_conditioning.commands import CommandConditioningAdapter
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.policies.vlm_conditioning.libero import (
    LIBERO_FLOW_PROMPT,
    LIBERO_FLOW_TOKEN_BUDGETS,
)
from halo.robotics.schema import RobotObservation
from tests.common.flow_expert_backbone import draw_command_projection, tiny_flow_expert_config
from tests.common.models import MINISTRAL_3_3B, NESO_4B, PINNED_REVISIONS
from tests.common.tokenizers import load_cached_config, load_cached_processor

VLM_RELEASES = {"mistral3": MINISTRAL_3_3B, "qwen3_5": NESO_4B}
# A command no native LIBERO decision completes: its target is in the robot's base frame, which LIBERO does not record.
MOVE_TO = ToolCommand("Moving above the bowl.", "move_to", {"eef_position": [0.45, 0.0, 0.25]})
# The span bound of a tiny command policy: room for the assistant span below, and logits [B, M, V] a CPU test holds.
TINY_SPAN_TOKENS = 64
LIBERO_ACTION_DIM = LIBERO_ACTION_SPEC.dim
LIBERO_FRAME_SIDE = 256
# LIBERO-Spatial's train-split 1st and 99th percentiles of the 8-D state and the 7-D action, rounded.
LIBERO_STATE_BOUNDS = BoundsQ99(
    q01=(-0.27, -0.24, 0.92, 2.78, -1.32, -0.43, 0.0015, -0.04),
    q99=(0.13, 0.36, 1.29, 3.28, 0.94, 0.63, 0.04, -0.0017),
    mask=(True,) * 8,
)
LIBERO_ACTION_BOUNDS = BoundsQ99(
    q01=(-0.75, -0.65, -0.94, -0.11, -0.21, -0.19, -1.0),
    q99=(0.94, 0.88, 0.93, 0.1, 0.18, 0.14, 1.0),
    mask=(True,) * 7,
)
# The towers each release's config keeps, cut to a few narrow layers. Qwen3.5 keeps its head width, which its M-RoPE
# sections split, and its first eight layer types: three linear-attention layers before each full-attention one.
_TINY_TOWERS = {
    "mistral3": (
        {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
        },
        {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "head_dim": 16},
    ),
    "qwen3_5": (
        {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
        },
        {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64},
    ),
}


@functools.cache
def release_config(model_type: str):
    """The release's config, shared: copy it before changing it."""
    release = VLM_RELEASES[model_type]
    return load_cached_config(release, revision=PINNED_REVISIONS[release])


@functools.cache
def _release_processor(model_type: str):
    release = VLM_RELEASES[model_type]
    return load_cached_processor(release, revision=PINNED_REVISIONS[release])


def release_processor(model_type: str):
    """A copy of the release's processor, loaded once. A render padded to a fixed length leaves that padding on the
    fast tokenizer's backend, which ``save_pretrained`` writes into ``tokenizer.json`` and a reload then applies to
    every render, so one shared processor would carry a test's padding into the backbones later tests save."""
    return copy.deepcopy(_release_processor(model_type))


def tiny_vlm_backbone(model_type: str, seed: int = 0, attn_implementation: str | dict = "eager") -> PreTrainedModel:
    """The release's model class at its config with narrow towers, random fp32 weights drawn from ``seed``, under eager
    attention by default, so a row encodes the same alone or batched up to float rounding; ``attn_implementation`` may
    name each tower's by its config, as transformers takes it."""
    config = copy.deepcopy(release_config(model_type))
    text, vision = _TINY_TOWERS[model_type]
    text_config = config.get_text_config()
    text_config.update(text)
    if getattr(text_config, "layer_types", None) is not None:
        text_config.layer_types = text_config.layer_types[: text["num_hidden_layers"]]
    config.vision_config.update(vision)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return AutoModelForImageTextToText.from_config(
            config, attn_implementation=attn_implementation, dtype=torch.float32
        )


def save_tiny_vlm_backbone(path: Path, model_type: str = "qwen3_5") -> Path:
    """:func:`tiny_vlm_backbone` and the release's processor saved at ``path``, a backbone a script loads by name."""
    tiny_vlm_backbone(model_type).save_pretrained(path)
    release_processor(model_type).save_pretrained(path)
    return Path(path)


def save_tiny_vlm_flow_expert(root: Path, model_type: str = "qwen3_5") -> Path:
    """A tiny flow expert over the frozen fp32 backbone :func:`save_tiny_vlm_backbone` saves in ``root/backbone``,
    saved by its family's record into ``root/expert`` with the backbone named by that directory, as
    libero_flow_sft.py saves one."""
    backbone_dir, expert_dir = save_tiny_vlm_backbone(root / "backbone", model_type), root / "expert"
    backbone = tiny_vlm_backbone(model_type)
    adapter = VlmConditioningAdapter(
        backbone.config,
        AutoProcessor.from_pretrained(backbone_dir),
        LIBERO_FLOW_PROMPT,
        proprio_bounds=LIBERO_STATE_BOUNDS,
        action_bounds=LIBERO_ACTION_BOUNDS,
        max_length=LIBERO_FLOW_TOKEN_BUDGETS[model_type],
    )
    policy = FlowExpertPolicy(tiny_flow_expert_config(chunk_size=4, action_dim=LIBERO_ACTION_DIM), backbone, adapter)
    policy.backbone.requires_grad_(False)
    return save_vlm_flow_expert(policy, expert_dir, backbone_name=str(backbone_dir), backbone_revision=None)


def save_tiny_command_flow_expert(root: Path, model_type: str = "qwen3_5", **expert) -> Path:
    """A tiny command flow expert over the frozen fp32 backbone :func:`save_tiny_vlm_backbone` saves in
    ``root/backbone``, as the ``vlm_command`` family builds one: ``LIBERO_ROBOT_TOOLS`` listed, a feedback line, the
    LIBERO span bound and the family's command budget; ``expert`` sets the expert config's fields. An expert that reads
    command features has its projection's output layer drawn, as training would move it. Saved by its family's record
    into ``root/expert`` with the backbone named by its directory."""
    backbone_dir, expert_dir = save_tiny_vlm_backbone(root / "backbone", model_type), root / "expert"
    backbone = tiny_vlm_backbone(model_type)
    config = tiny_flow_expert_config(
        CommandFlowExpertConfig, **{"chunk_size": 4, "action_dim": LIBERO_ACTION_DIM, **expert}
    )
    adapter = CommandConditioningAdapter(
        backbone.config,
        AutoProcessor.from_pretrained(backbone_dir),
        LIBERO_FLOW_PROMPT,
        proprio_bounds=LIBERO_STATE_BOUNDS,
        action_bounds=LIBERO_ACTION_BOUNDS,
        tools=LIBERO_ROBOT_TOOLS,
        show_feedback=True,
        command_feature_scales=resolve_command_feature_scales(config),
    )
    policy = CommandFlowExpertPolicy(config, backbone, adapter)
    if config.command_features:
        draw_command_projection(policy)
    policy.backbone.requires_grad_(False)
    return save_vlm_flow_expert(policy, expert_dir, backbone_name=str(backbone_dir), backbone_revision=None)


def command_span_ids(policy: CommandFlowExpertPolicy, command: ToolCommand) -> list[int]:
    """The span ``command`` renders to through the policy's own processor and chat template."""
    family = VLM_CONDITIONING_FAMILIES[policy.adapter.model_type]
    kwargs = dict(family.chat_template_kwargs)
    return list(render_tool_command_ids(policy.adapter.processor, command, chat_template_kwargs=kwargs))


def change_span_drafts(adapter: CommandConditioningAdapterBase, change: Callable[[SpanDraft], SpanDraft]) -> ExitStack:
    """Has every step of ``adapter``'s cached decode, its prefill included, hand on ``change`` of its draft."""
    restore = ExitStack()
    prefill, step = adapter.prefill_span_draft, adapter.step_span_draft
    restore.callback(setattr, adapter, "prefill_span_draft", prefill)
    restore.callback(setattr, adapter, "step_span_draft", step)
    adapter.prefill_span_draft = lambda *args, **kwargs: change(prefill(*args, **kwargs))
    adapter.step_span_draft = lambda *args, **kwargs: change(step(*args, **kwargs))
    return restore


def force_command_span(
    policy: CommandFlowExpertPolicy, span: list[int], temperature: float, rows: list[int] | None = None
) -> ExitStack:
    """Raises the logit of ``span[j]`` at span slot ``j`` of every forward that projects the span's logits and of every
    draft step that predicts slot ``j``, so a draw at ``temperature`` writes ``span`` with probability about ``1 -
    exp(-20)`` per token, in the requested rows. Close the returned stack to restore the policy."""
    head = policy.backbone.get_output_embeddings()
    slots, ids = torch.arange(len(span)), torch.tensor(span)
    raised = temperature * (math.log(head.out_features) + 20)

    def raise_span(_module, _args, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] != policy.adapter.max_span_tokens:
            return logits
        logits = logits.clone()
        forced = torch.arange(logits.shape[0]) if rows is None else torch.tensor(rows, dtype=torch.long)
        logits[forced[:, None], slots, ids] += raised
        return logits

    def raise_draft(draft: SpanDraft) -> SpanDraft:
        forced = (
            torch.arange(len(draft.slots), device=draft.slots.device) if rows is None else draft.slots.new_tensor(rows)
        )
        slots = draft.slots[forced]
        forced = forced[(slots >= 0) & (slots < len(span))]
        logits = draft.logits.clone()
        logits[forced, ids.to(forced.device)[draft.slots[forced]]] += raised
        return dataclasses.replace(draft, logits=logits)

    restore = change_span_drafts(policy.adapter, raise_draft)
    restore.callback(head.register_forward_hook(raise_span).remove)
    return restore


def build_forced_span_loader(loader, command: ToolCommand = MOVE_TO):
    """``loader`` of a command flow expert's binding and worker, the worker's spans forced to ``command`` at
    temperature 1."""

    def load(*args, **kwargs):
        binding, worker = loader(*args, **kwargs)
        force_command_span(worker.model, command_span_ids(worker.model, command), 1.0)
        return binding, worker

    return load


def blind_to_spans(encode):
    """A command adapter's ``encode`` with the span positions out of the features the expert attends to: an expert
    that reads nothing of the command."""

    def masked(adapter, backbone, observations, **kwargs):
        conditioning = encode(adapter, backbone, observations, **kwargs)
        return dataclasses.replace(conditioning, feature_mask=observations["attention_mask"].bool())

    return masked


def tiny_vlm_adapter(model_type: str, backbone: PreTrainedModel) -> VlmConditioningAdapter:
    return VlmConditioningAdapter(
        backbone.config,
        release_processor(model_type),
        LIBERO_FLOW_PROMPT,
        proprio_bounds=LIBERO_STATE_BOUNDS,
        action_bounds=LIBERO_ACTION_BOUNDS,
        max_length=LIBERO_FLOW_TOKEN_BUDGETS[model_type],
    )


def tiny_vlm_flow_policy(model_type: str, seed: int = 0, **expert) -> FlowExpertPolicy:
    """A flow policy over :func:`tiny_vlm_backbone` with a tiny expert over LIBERO's 7-D actions, drawn from
    ``seed``."""
    backbone = tiny_vlm_backbone(model_type, seed)
    config = tiny_flow_expert_config(**{"chunk_size": 4, "action_dim": LIBERO_ACTION_DIM, **expert})
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return FlowExpertPolicy(config, backbone, tiny_vlm_adapter(model_type, backbone))


def tiny_command_adapter(model_type: str, backbone: PreTrainedModel, **settings) -> CommandConditioningAdapter:
    """A command adapter over the release's processor at the family's token budget, listing ``ROBOT_TOOLS`` with a
    feedback line, a span of at most :data:`TINY_SPAN_TOKENS`; ``settings`` override any of these, the processor
    included."""
    defaults = {
        "processor": release_processor(model_type),
        "prompt": LIBERO_FLOW_PROMPT,
        "proprio_bounds": LIBERO_STATE_BOUNDS,
        "action_bounds": LIBERO_ACTION_BOUNDS,
        "tools": ROBOT_TOOLS,
        "show_feedback": True,
        "max_span_tokens": TINY_SPAN_TOKENS,
    }
    return CommandConditioningAdapter(backbone.config, **{**defaults, **settings})


def tiny_command_flow_policy(
    model_type: str, seed: int = 0, max_span_tokens: int = TINY_SPAN_TOKENS, **expert
) -> CommandFlowExpertPolicy:
    """A command flow policy over :func:`tiny_vlm_backbone` and :func:`tiny_command_adapter`, its spans at most
    ``max_span_tokens``, with a tiny expert over LIBERO's 7-D actions, drawn from ``seed``; an expert that reads command
    features gets the adapter that hands them, at the vlm_command family's scales."""
    backbone = tiny_vlm_backbone(model_type, seed)
    config = tiny_flow_expert_config(
        CommandFlowExpertConfig, **{"chunk_size": 4, "action_dim": LIBERO_ACTION_DIM, **expert}
    )
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        adapter = tiny_command_adapter(
            model_type,
            backbone,
            max_span_tokens=max_span_tokens,
            command_feature_scales=resolve_command_feature_scales(config),
        )
        return CommandFlowExpertPolicy(config, backbone, adapter)


def assistant_span(model_type: str, content: str, tool_calls: list[dict]) -> list[int]:
    """The ids the release's chat template writes for an assistant turn of ``content`` and ``tool_calls`` (each
    ``{"name", "arguments"}``) after the generation prompt, through its tokenizer's ``eos_token``; asserts that the
    prompt's ids followed by them are the ids of the whole conversation, so appending them reproduces the template."""
    processor = release_processor(model_type)
    settings = {"tools": list(ROBOT_TOOLS), **dict(VLM_CONDITIONING_FAMILIES[model_type].chat_template_kwargs)}
    turn = [{"role": "user", "content": [{"type": "text", "text": "Task: probe"}]}]
    answer = {
        "role": "assistant",
        "content": content,
        "tool_calls": [{"type": "function", "function": call} for call in tool_calls],
    }
    prompt = processor.apply_chat_template(turn, add_generation_prompt=True, tokenize=False, **settings)
    full = processor.apply_chat_template([*turn, answer], tokenize=False, **settings)
    assert full.startswith(prompt), "the template writes the assistant turn after its generation prompt"
    tokenizer = processor.tokenizer
    ids = tokenizer(full[len(prompt) :], add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    assert tokenizer(full, add_special_tokens=False)["input_ids"] == prompt_ids + ids
    end = ids.index(tokenizer.eos_token_id)
    return ids[: end + 1]


def span_tensors(spans: list[list[int]], max_span_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``spans`` as int64 ids ``[B, max_span_tokens]``, 0 after each span, and their int64 lengths ``[B]``."""
    ids = torch.zeros(len(spans), max_span_tokens, dtype=torch.long)
    for row, span in enumerate(spans):
        ids[row, : len(span)] = torch.tensor(span)
    return ids, torch.tensor([len(span) for span in spans])


def libero_observation(
    images: ImageStore, instruction: str, step: int, state: list[float], generator: np.random.Generator
) -> RobotObservation:
    """A LIBERO observation at ``step`` as a demonstration records it: a random 256-px frame per LIBERO camera and the
    8-D ``state`` split into LeRobot's vectors."""
    frames = tuple(
        images.put(generator.integers(0, 256, (LIBERO_FRAME_SIDE, LIBERO_FRAME_SIDE, 3), dtype=np.uint8), camera)
        for camera in LIBERO_CAMERAS
    )
    widths = [size for _, size in LEROBOT_LIBERO_STATE_LAYOUT]
    split = np.split(np.asarray(state, dtype=np.float64), np.cumsum(widths)[:-1])
    return RobotObservation(
        step_index=step,
        images=frames,
        state={
            key: tuple(float(v) for v in part)
            for (key, _), part in zip(LEROBOT_LIBERO_STATE_LAYOUT, split, strict=True)
        },
        instruction=instruction,
    )


def libero_contexts(images: ImageStore, instructions: list[str], seed: int = 0) -> list[DecisionContext]:
    """One decision per instruction, each at a random step and state inside LIBERO's bounds."""
    generator = np.random.default_rng(seed)
    low, high = np.array(LIBERO_STATE_BOUNDS.q01), np.array(LIBERO_STATE_BOUNDS.q99)
    contexts = []
    for instruction in instructions:
        state = (low + (high - low) * generator.random(len(low))).tolist()
        observation = libero_observation(images, instruction, int(generator.integers(0, 200)), state, generator)
        contexts.append(DecisionContext(instruction=instruction, observations=(observation,)))
    return contexts


def libero_payloads(images: ImageStore, contexts: list[DecisionContext]) -> list[dict]:
    """Each context's shared LIBERO payload, as a rollout or a training row prepares it."""
    return [build_libero_payload(images, context) for context in contexts]


def libero_rows(images: ImageStore, instructions: list[str], seed: int = 0) -> list[dict]:
    """The payloads of :func:`libero_contexts`."""
    return libero_payloads(images, libero_contexts(images, instructions, seed))
