"""Render complete Neso-18K transcripts with Ministral's assistant-only mask."""

import io
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

DATASET = "molinx-ai/Neso-18K"
DATA_REVISION = "68c367810eb45a50b61722440dd9f293f9b1e8f2"
MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
MODEL_REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
# The released Neso corpus was curated with Qwen's tokenizer. The longest
# retained trajectory is 65,823 tokens after Ministral's multimodal rendering.
MAX_CONTEXT = 65_823
GLOBAL_BATCH = 64


def adjust_assistant_masks(processor, encoded, generation_indices):
    """Use the native overlap rule without visiting each token for every assistant turn."""
    offsets = encoded["offset_mapping"]
    replacements = encoded.get("text_replacement_offsets") or [[] for _ in offsets]
    assistant_masks = []
    for row_offsets, spans, row_replacements in zip(offsets, generation_indices, replacements, strict=True):
        if not spans:
            assistant_masks.append([0] * len(row_offsets))
            continue
        ends = [entry["span"][1] for entry in row_replacements]
        shifts = np.array([0, *(entry["new_span"][1] - entry["span"][1] for entry in row_replacements)])
        spans = np.asarray(spans)
        expanded = spans + shifts[np.searchsorted(ends, spans, side="right")]
        if np.any(np.diff(ends) < 0) or np.any(expanded[1:, 0] < expanded[:-1, 1]):
            return type(processor)._adjust_assistant_masks_indices(processor, encoded, generation_indices)
        tokens = np.asarray(row_offsets)
        hit = np.searchsorted(expanded[:, 1], tokens[:, 0], side="right")
        valid = hit < len(expanded)
        valid[valid] = expanded[hit[valid], 0] < tokens[valid, 1]
        assistant_masks.append(valid.astype(int).tolist())
    encoded.pop("offset_mapping")
    encoded.pop("text_replacement_offsets", None)
    encoded["assistant_masks"] = assistant_masks
    return encoded


def load_processor():
    processor = AutoProcessor.from_pretrained(MODEL, revision=MODEL_REVISION, token=False)
    original = "{{- '[TOOL_RESULTS]' ~ message['content']|string ~ '[/TOOL_RESULTS]' }}"
    replacement = (
        "{{- '[TOOL_RESULTS]' }}"
        "{{- render_content(message['content'], 'tool result', 'text and image', true) }}"
        "{{- '[/TOOL_RESULTS]' }}"
    )
    if processor.chat_template.count(original) != 1 or "{%- generation -%}" not in processor.chat_template:
        raise ValueError("The pinned Ministral tool/generation template changed")
    # Native tool results need the same image rendering used by native user messages.
    processor.chat_template = processor.chat_template.replace(original, replacement)
    processor.image_processor.do_pad = True
    processor._adjust_assistant_masks_indices = MethodType(adjust_assistant_masks, processor)
    return processor


def conversation(row):
    messages = json.loads(row["messages"])
    images = iter(row["images"])
    for message in messages:
        if message["role"] == "assistant":
            reasoning = message.pop("reasoning_content", None)
            if reasoning:
                message["content"] = f"<think>\n{reasoning}\n</think>\n{message.get('content') or ''}"
        if not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if block["type"] == "image":
                record = next(images, None)
                if record is None:
                    raise ValueError(f"Missing observation in Neso row {row['id']}")
                if isinstance(record, Image.Image):
                    block["image"] = record.convert("RGB")
                else:
                    if record.get("path") and Path(record["path"]).name != Path(block["image"]).name:
                        raise ValueError(f"Observation order changed in Neso row {row['id']}")
                    with Image.open(io.BytesIO(record["bytes"])) as image:
                        block["image"] = image.convert("RGB")
    if next(images, None) is not None:
        raise ValueError(f"Unused observations in Neso row {row['id']}")
    return messages


class NesoCollator:
    def __init__(self, processor, max_context=MAX_CONTEXT):
        self.processor = processor
        self.max_context = max_context
        self.image_id = processor.tokenizer.convert_tokens_to_ids("[IMG]")

    def __call__(self, rows):
        if len(rows) != 1:
            raise ValueError("The Neso recipe uses one full trajectory per device microbatch")
        row = rows[0]
        messages = conversation(row)
        encoded = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            return_assistant_tokens_mask=True,
        )
        ids = encoded["input_ids"]
        mask = encoded.pop("assistant_masks").bool()
        spans = int((mask[:, 1:] & ~mask[:, :-1]).sum())
        # The native template merges consecutive messages with the same role except system/tool.
        expected_spans = sum(
            message["role"] == "assistant" and (index == 0 or messages[index - 1]["role"] != "assistant")
            for index, message in enumerate(messages)
        )
        if ids.shape != mask.shape or spans != expected_spans or bool(mask[:, 0].any()):
            raise ValueError(f"Assistant mask disagrees with dialogue in Neso row {row['id']}")
        if not bool(mask.any()) or bool((mask & (ids == self.image_id)).any()):
            raise ValueError(f"Missing assistant targets or unmasked image tokens in Neso row {row['id']}")
        if ids.shape[1] > self.max_context:
            raise ValueError(f"Neso row {row['id']} renders to {ids.shape[1]} tokens, above {self.max_context}")
        result = {key: encoded[key] for key in ("input_ids", "attention_mask", "pixel_values", "image_sizes")}
        result["labels"] = torch.where(mask, ids, -100)
        return result
