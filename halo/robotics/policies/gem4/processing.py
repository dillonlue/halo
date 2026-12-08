"""What GEM-4-VLA reads besides its weights: the instruction as a fixed-length Gemma prompt, and camera frames through
SigLIP's resize, crop and normalization, batched from prepared payloads. A payload may turn its stored frames and resize
them first, as the LIBERO adapter does to match the release's training frames."""

import logging
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import PreTrainedTokenizerBase

from halo.log import warn_once

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = "What action should the robot take to {instruction}?"
# SigLIP-so400m's transform: the shorter side resized to 248 (bicubic, antialiased), a centre crop of 224, then
# [0, 1] mapped to [-1, 1].
RESIZE_SHORTER_SIDE = 248
CROP_SIZE = 224

# Instructions whose cut prompt was already logged, so a run warns once per instruction, not once per decision.
_cut_instructions: set[str] = set()

# How a stored frame (top-down rows, as Halo keeps every frame) is turned before preprocessing: ``none`` keeps it,
# ``mirror`` flips it left to right, ``raw`` restores MuJoCo's bottom-up rows.
FrameOrientation = Literal["none", "mirror", "raw"]


def orient_frame(frame: np.ndarray, orientation: FrameOrientation) -> np.ndarray:
    """A stored frame ``[H, W, 3]`` turned to ``orientation``. Mirroring it reproduces MuJoCo's render rotated 180
    degrees, the form LIBERO's training frames took."""
    if orientation == "none":
        return frame
    if orientation == "mirror":
        return frame[:, ::-1]
    if orientation == "raw":
        return frame[::-1]
    raise ValueError(f"orient_frame: unknown orientation {orientation!r}")


def format_prompt(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction=instruction.lower().strip())


def tokenize_instructions(
    tokenizer: PreTrainedTokenizerBase, instructions: list[str], max_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(input_ids, attention_mask)``, each ``[B, max_length]``: the formatted prompts with no special tokens (the
    policy places BOS itself), right-padded with the pad token. A prompt longer than ``max_length`` (the policy's
    ``prompt_max_len``) keeps its first ``max_length`` tokens, every one attended, as upstream's tokenizer truncates
    it in training and evaluation; the first cut of each instruction logs a warning naming both lengths."""
    encoded = tokenizer(
        [format_prompt(text) for text in instructions],
        max_length=max_length,
        padding="max_length",
        # Cut below instead, once the warning has read each prompt's full length.
        truncation=False,
        padding_side="right",
        add_special_tokens=False,
    )
    for instruction, ids in zip(instructions, encoded["input_ids"], strict=True):
        if len(ids) > max_length:
            warn_once(
                logger,
                _cut_instructions,
                instruction,
                "GEM-4's prompt for instruction %r renders to %d tokens, past prompt_max_len=%d; the policy reads its "
                "first %d, as upstream truncates it",
                instruction,
                len(ids),
                max_length,
                max_length,
            )
    return (
        torch.tensor([ids[:max_length] for ids in encoded["input_ids"]], dtype=torch.long),
        torch.tensor([mask[:max_length] for mask in encoded["attention_mask"]], dtype=torch.long),
    )


def preprocess_frames(frames: torch.Tensor, *, frame_size: int | None = None) -> torch.Tensor:
    """uint8 ``[B, H, W, 3]`` frames to the float ``[B, 3, 224, 224]`` pixel values the vision tower reads.
    ``frame_size`` first resizes a frame of another size to that square, bicubic and antialiased, clamped to [0, 1],
    as upstream's LIBERO evaluation does."""
    if frames.dtype != torch.uint8 or frames.dim() != 4 or frames.shape[-1] != 3:
        raise ValueError(
            f"preprocess_frames takes uint8 [B, H, W, 3] frames, got {frames.dtype} {tuple(frames.shape)}"
        )
    pixels = frames.permute(0, 3, 1, 2).to(torch.float32) / 255.0
    if frame_size is not None and tuple(pixels.shape[-2:]) != (frame_size, frame_size):
        pixels = F.interpolate(
            pixels, size=(frame_size, frame_size), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
    height, width = pixels.shape[-2:]
    short, long = min(height, width), max(height, width)
    resized_long = int(RESIZE_SHORTER_SIDE * long / short)
    size = (RESIZE_SHORTER_SIDE, resized_long) if height <= width else (resized_long, RESIZE_SHORTER_SIDE)
    pixels = F.interpolate(pixels, size=size, mode="bicubic", align_corners=False, antialias=True)
    top = int(round((size[0] - CROP_SIZE) / 2.0))
    left = int(round((size[1] - CROP_SIZE) / 2.0))
    pixels = pixels[..., top : top + CROP_SIZE, left : left + CROP_SIZE]
    return (pixels - 0.5) / 0.5


def _read_frame(payload: dict[str, Any], key: str) -> np.ndarray:
    frame = np.asarray(Image.open(payload[key]).convert("RGB"))
    return np.ascontiguousarray(orient_frame(frame, payload.get("frame_orientations", {}).get(key, "none")))


def build_gem4_batch(
    tokenizer: PreTrainedTokenizerBase, payloads: list[dict[str, Any]], prompt_max_len: int
) -> dict[str, torch.Tensor]:
    """GEM-4's forward inputs, on the CPU in fp32, for prepared decision payloads: the frames their paths name, turned
    as a payload's ``frame_orientations`` asks and resized to its ``frame_size`` first, the tokenized instruction, the
    normalized proprio and the domain. Raises when the payloads ask for different frame sizes."""
    sizes = {payload.get("frame_size") for payload in payloads}
    if len(sizes) != 1:
        raise ValueError(f"build_gem4_batch: one batch resizes its frames one way, got frame sizes {sizes}")
    (frame_size,) = sizes

    def frames(key: str) -> torch.Tensor:
        stack = np.stack([_read_frame(payload, key) for payload in payloads])
        return preprocess_frames(torch.from_numpy(stack), frame_size=frame_size)

    input_ids, attention_mask = tokenize_instructions(
        tokenizer, [payload["instruction"] for payload in payloads], prompt_max_len
    )
    return {
        "scene_image": frames("scene_image"),
        "wrist_image": frames("wrist_image"),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "proprio": torch.tensor([payload["proprio"] for payload in payloads], dtype=torch.float32),
        "domain_id": torch.tensor([payload["domain_id"] for payload in payloads]),
    }


class Gem4Rows(torch.utils.data.Dataset):
    """Training rows in memory, each a prepared payload plus its targets: a row names its frame files, so it stays
    small."""

    def __init__(self, rows: list[dict[str, Any]]):
        if not rows:
            raise ValueError("Gem4Rows needs at least one row; the source held no decision to train on")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]
