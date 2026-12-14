"""GEM-4-VLA's inputs: the instruction as upstream's fixed-length prompt with no special tokens, and frames through the
torchvision transform upstream builds (Resize 248 bicubic antialiased, CenterCrop 224, Normalize 0.5)."""

import logging

import pytest
import torch
import torchvision.transforms as T
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torchvision.transforms import InterpolationMode
from transformers import BatchEncoding, PreTrainedTokenizerFast

from halo.robotics.policies.gem4.config import Gem4Config
from halo.robotics.policies.gem4.processing import format_prompt, preprocess_frames, tokenize_instructions

WORDS = ["<pad>", "<bos>", "<eos>", "<unk>", "What", "action", "should", "the", "robot", "take", "to"]
WORDS += ["pick", "up", "soup?", "bowl?", "a", "very", "long", "instruction", "indeed?"]
WORDS += ["soup", "and", "place", "it", "in", "basket", "then"]


def _tokenizer() -> PreTrainedTokenizerFast:
    model = WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="<unk>")
    tokenizer = Tokenizer(model)
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", padding_side="left"
    )


def _upstream_tokenize(instructions: list[str], max_length: int) -> BatchEncoding:
    """``GemmaPromptTokenizer.batch`` at GEM-4-VLA@d933f9d4: the tokenizer set to right padding, then truncated and
    padded to ``max_length`` with no special tokens."""
    tokenizer = _tokenizer()
    tokenizer.padding_side = "right"
    return tokenizer(
        [format_prompt(text) for text in instructions],
        max_length=max_length,
        padding="max_length",
        truncation=True,
        add_special_tokens=False,
    )


def _upstream_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize(248, interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.CenterCrop(224),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def test_prompts_are_formatted_right_padded_and_carry_no_special_tokens():
    assert format_prompt("  Pick UP the Soup ") == "What action should the robot take to pick up the soup?"
    tokenizer = _tokenizer()
    ids, mask = tokenize_instructions(tokenizer, ["pick up the soup", "a very long instruction indeed"], 12)
    expected_first = [WORDS.index(w) for w in "What action should the robot take to pick up the soup?".split()]
    assert ids[0].tolist() == expected_first + [0]
    assert mask[0].tolist() == [1] * 11 + [0]
    assert ids.shape == (2, 12) and mask[1].tolist() == [1] * 12
    assert WORDS.index("<bos>") not in ids and WORDS.index("<eos>") not in ids


def test_an_instruction_past_the_prompt_length_keeps_its_first_tokens_as_upstream_cuts_it(caplog):
    """The release trained and was evaluated on upstream's truncated prompt: its first ``prompt_max_len`` tokens, every
    position attended. The cut is logged once per instruction."""
    length = Gem4Config.prompt_max_len
    instructions = ["pick up the soup", "pick up the soup and place it in the basket then pick up the bowl"]
    words = format_prompt(instructions[1]).split()
    assert len(words) == length + 2
    with caplog.at_level(logging.WARNING, logger=tokenize_instructions.__module__):
        ids, mask = tokenize_instructions(_tokenizer(), instructions, length)
        assert tokenize_instructions(_tokenizer(), instructions, length)[0].equal(ids)
    upstream = _upstream_tokenize(instructions, length)
    assert ids.tolist() == upstream["input_ids"] and mask.tolist() == upstream["attention_mask"]
    assert ids[1].tolist() == [WORDS.index(word) for word in words[:length]] and mask[1].tolist() == [1] * length
    assert mask[0].tolist() == [1] * 11 + [0] * (length - 11)
    (message,) = [record.getMessage() for record in caplog.records]
    assert repr(instructions[1]) in message and f"{length + 2} tokens" in message
    assert f"prompt_max_len={length}" in message


@pytest.mark.parametrize("shape", [(224, 224), (256, 256), (180, 320), (300, 200)])
def test_frames_match_the_torchvision_transform(shape):
    generator = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (2, *shape, 3), generator=generator, dtype=torch.uint8)
    pixels = preprocess_frames(frames)
    reference = torch.stack([_upstream_transform()(f.permute(2, 0, 1).float() / 255.0) for f in frames])
    assert pixels.shape == (2, 3, 224, 224)
    torch.testing.assert_close(pixels, reference, rtol=0, atol=1e-6)


def test_frames_must_be_uint8_rgb():
    with pytest.raises(ValueError, match="uint8"):
        preprocess_frames(torch.zeros(1, 224, 224, 3))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
