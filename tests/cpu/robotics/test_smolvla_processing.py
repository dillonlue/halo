"""SmolVLA's inputs as lerobot v0.6.0 prepares them: uint8 frames to [0, 1], a bilinear resize padded at the top and
left to the vision tower's size and mapped to [-1, 1], the instruction ending in one newline and tokenized right-padded
to the longest, and the state MEAN_STD-normalized with eps in the denominator and zero-padded."""

import pytest
import torch
import torch.nn.functional as F
from transformers import BatchEncoding

from halo.robotics.policies.smolvla.normalization import normalize_mean_std, unnormalize_mean_std
from halo.robotics.policies.smolvla.processing import (
    build_smolvla_inputs,
    frames_to_unit_range,
    pixel_values_from_frames,
    resize_with_pad,
    tokenize_instructions,
)
from tests.common.smolvla_policy import TINY_IMAGE_SIZE, tiny_smolvla_config


class _RecordingTokenizer:
    """Records what it was asked to tokenize; every text tokenizes to one id per character."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        longest = max(map(len, texts))
        ids = torch.tensor([[ord(c) for c in text] + [0] * (longest - len(text)) for text in texts])
        mask = torch.tensor([[1] * len(text) + [0] * (longest - len(text)) for text in texts])
        return BatchEncoding({"input_ids": ids, "attention_mask": mask})


def test_frames_become_channel_first_fp32_in_unit_range():
    frames = torch.randint(0, 256, (2, 5, 7, 3), dtype=torch.uint8)
    converted = frames_to_unit_range(frames)
    assert converted.dtype == torch.float32 and converted.shape == (2, 3, 5, 7)
    assert torch.equal(converted, frames.permute(0, 3, 1, 2).float() / 255)
    with pytest.raises(ValueError, match="uint8"):
        frames_to_unit_range(frames.float())


def test_a_square_frame_resizes_without_padding_and_a_wide_one_pads_above():
    square = torch.rand(1, 3, 16, 16)
    assert torch.equal(
        resize_with_pad(square, 32, pad_value=-5.0),
        F.interpolate(square, size=(32, 32), mode="bilinear", align_corners=False),
    )
    wide = torch.rand(1, 3, 8, 16)
    padded = resize_with_pad(wide, 32, pad_value=-5.0)
    assert padded.shape == (1, 3, 32, 32)
    assert torch.all(padded[:, :, :16] == -5.0)
    assert torch.equal(padded[:, :, 16:], F.interpolate(wide, size=(16, 32), mode="bilinear", align_corners=False))


def test_pixel_values_map_unit_range_to_minus_one_one_with_padding_at_minus_one():
    tall = torch.ones(1, 3, 16, 8)
    pixels = pixel_values_from_frames(tall, 16)
    assert torch.all(pixels[..., :8] == -1.0) and torch.all(pixels[..., 8:] == 1.0)


def test_instructions_end_in_one_newline_and_pad_right_to_the_longest():
    tokenizer = _RecordingTokenizer()
    ids, mask = tokenize_instructions(tokenizer, ["pick it", "place it\n"], max_length=48)
    (texts, kwargs) = tokenizer.calls[0]
    assert texts == ["pick it\n", "place it\n"]
    assert kwargs == {
        "max_length": 48,
        "truncation": True,
        "padding": "longest",
        "padding_side": "right",
        "return_tensors": "pt",
    }
    assert mask.dtype == torch.bool and mask.sum(dim=1).tolist() == [8, 9] and ids.shape == (2, 9)


def test_the_batch_normalizes_and_pads_the_state_and_stacks_cameras_in_order():
    config = tiny_smolvla_config()
    frames = [torch.rand(2, 3, TINY_IMAGE_SIZE // 2, TINY_IMAGE_SIZE // 2) for _ in config.camera_names]
    states = torch.randn(2, config.state_dim, dtype=torch.float64)
    batch = build_smolvla_inputs(_RecordingTokenizer(), config, frames, states, ["a", "bc"])
    mean, std = torch.tensor(config.state_stats["mean"]), torch.tensor(config.state_stats["std"])
    expected = (states.float() - mean) / (std + config.normalization_eps)
    assert torch.equal(batch["state"][:, : config.state_dim], expected)
    assert torch.equal(batch["state"][:, config.state_dim :], torch.zeros(2, config.max_state_dim - config.state_dim))
    for camera, camera_frames in enumerate(frames):
        assert torch.equal(batch["pixel_values"][:, camera], pixel_values_from_frames(camera_frames, TINY_IMAGE_SIZE))
    assert batch["image_masks"].all() and batch["attention_mask"].sum().item() == 5
    with pytest.raises(ValueError, match="one frame batch per camera"):
        build_smolvla_inputs(_RecordingTokenizer(), config, frames[:1], states, ["a", "bc"])


def test_unnormalizing_inverts_normalizing_up_to_eps_and_mismatched_statistics_raise():
    stats = {"mean": [1.0, -2.0], "std": [0.5, 3.0]}
    values = torch.randn(4, 2)
    assert torch.allclose(unnormalize_mean_std(normalize_mean_std(values, stats, 1e-8), stats), values, atol=1e-6)
    with pytest.raises(ValueError, match="do not fit"):
        normalize_mean_std(torch.randn(4, 3), stats, 1e-8)
    with pytest.raises(ValueError, match="no MEAN_STD statistics"):
        unnormalize_mean_std(values, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
