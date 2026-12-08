#!/usr/bin/env python
"""Environmental GRPO on image turns, on the tiny Qwen3.5 composite and its processor: each turn's frames ride beside
its row, through the batch, TRL's shuffle and split and the scoring forwards, so every row scores as it does alone with
its own frames; a turn the processor expands otherwise than the engine, whose frame does not decode, or that the
processor cannot expand fails the step through the batch fence, on every rank; and the settings whose shared code is
text-only are refused."""

import base64
import inspect
import io
import types

import pytest
import torch
from trl.trainer.utils import (
    shuffle_sequence_dict,
    split_pixel_values_by_grid,
    split_tensor_dict,
    unsplit_pixel_values_by_grid,
)

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental import image_trainer
from halo.trainers.grpo.environmental.image_trainer import (
    IMAGE_COUNT_KEY,
    IMAGE_LOG_MARKER,
    ImageEnvironmentalGRPOTrainer,
    TurnImages,
    find_uneven_frames,
    reject_image_rollout_config,
    reject_image_rollout_parallelism,
)
from halo.trainers.grpo.objective.loss_inputs import REF_LOGPS_KEY
from tests.common.env_grpo_batch import batch_host
from tests.common.offline_grpo_vlm import noise_image
from tests.common.tiny_models import TINY_QWEN3_5_COMPOSITE_FAMILY, tiny_family_model
from tests.common.tiny_processors import tiny_processor

_TEXT = "Describe the image ."


def _data_uri(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _user(seed: int) -> Message:
    return Message.user(
        [{"type": "text", "text": _TEXT}, {"type": "image_url", "image_url": {"url": _data_uri(noise_image(seed))}}]
    )


def _engine_inputs(processor, seed: int) -> dict[str, torch.Tensor]:
    """What a server holding this processor feeds the model for the turn: transformers' own tokenizing render."""
    messages = [
        {"role": "user", "content": [{"type": "text", "text": _TEXT}, {"type": "image", "image": noise_image(seed)}]}
    ]
    return processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )


def _markovian_env() -> types.SimpleNamespace:
    """The engine reads the latest user turn alone, as an environment that shows only the current frames."""
    return types.SimpleNamespace(
        observation_view=lambda messages: [next(m for m in reversed(messages) if m.role == "user")],
        rewrites_history_in_view=True,
        TOOLS_ARRIVE_ON_RESET=False,
        get_tools_schema=lambda: None,
    )


# Each turn's sampled reply, by the seed of the frame it answers.
_REPLIES = {0: ("A", "square"), 1: ("of", "noise", "."), 2: ("noise",)}


class _Setup:
    def __init__(self):
        self.processor = tiny_processor("qwen3_5_moe")
        torch.manual_seed(0)
        self.model = tiny_family_model(TINY_QWEN3_5_COMPOSITE_FAMILY, self.processor.tokenizer).eval()
        self.model.config.image_token_id = self.processor.image_token_id
        vocab = self.processor.tokenizer.get_vocab()
        self.completions = {seed: [vocab[word] for word in words] for seed, words in _REPLIES.items()}

    def turn(self, seed: int, *, drop_image_token: bool = False) -> tuple[Message, Message]:
        engine_ids = _engine_inputs(self.processor, seed)["input_ids"][0].tolist()
        if drop_image_token:
            engine_ids.remove(self.processor.image_token_id)
        reply = self.completions[seed]
        return _user(seed), Message.assistant(
            "reply", token_ids=reply, token_logprobs=[-1.0] * len(reply), prompt_token_ids=engine_ids
        )


@pytest.fixture(scope="module")
def setup() -> _Setup:
    return _Setup()


def _episode(setup: _Setup, seeds: tuple[int, ...], reward: float, **turn_options) -> RolloutResult:
    messages = [message for seed in seeds for message in setup.turn(seed, **turn_options)]
    return RolloutResult(prompt="p", trajectory=Trajectory(messages=messages), total_reward=reward)


def _host(setup: _Setup, scoring_rows: int, *, beta: float = 0.0, row_multiple: int = 1):
    """The image trainer's real tokenize, stack and score methods; the scorer runs TRL's full-logits forward through
    the trainer's own override, ``scoring_rows`` rows per call. A step's rows are padded with frameless dummy rows to a
    multiple of ``row_multiple``."""
    host = batch_host([], torch.empty(0), training=True, beta=beta, trainer_cls=ImageEnvironmentalGRPOTrainer)
    host.args.steps_per_generation = row_multiple
    del host._tokenize_step_rows, host._get_per_token_logps_and_entropies, host._compute_ref_logps
    host.async_config = AsyncRolloutConfig(train_on_sampled_tokens=True)
    host.num_iterations = 2  # so the batch carries the recompute as old_per_token_logps
    host._processor = setup.processor
    host._row_images, host._step_images, host._sampled_images = [], {}, {}
    host._rollout_env = _markovian_env()
    host._warned_once = set()
    host._context_limit = lambda: 10_000
    host.pad_token_id = setup.processor.tokenizer.pad_token_id
    host.model = setup.model
    host.ref_model = setup.model
    host.model_kwarg_keys = set(inspect.signature(setup.model.forward).parameters)
    host.temperature = 1.0
    host._entropy_bonus_enabled = False
    host.calls = []

    def score(model, ids, mask, keep, compute_entropy=False, **image_inputs):
        host.calls.append(image_inputs)
        return host._full_logits_logps(model, ids, mask, keep, scoring_rows, compute_entropy, False, **image_inputs)

    host._get_per_token_logps_and_entropies = score
    return host


def _alone(setup: _Setup, seed: int) -> torch.Tensor:
    """The turn's completion log-probs from a forward of that turn alone, with its own frames."""
    inputs = _engine_inputs(setup.processor, seed)
    completion = torch.tensor([setup.completions[seed]])
    prompt_length = inputs["input_ids"].size(1)
    with torch.no_grad():
        logits = setup.model(
            input_ids=torch.cat([inputs["input_ids"], completion], dim=1),
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            mm_token_type_ids=torch.cat([inputs["mm_token_type_ids"], torch.zeros_like(completion)], dim=1),
        ).logits
    scored = logits[0, prompt_length - 1 : -1].float().log_softmax(-1)
    return scored.gather(-1, completion[0].unsqueeze(-1)).squeeze(-1)


def _build(host, episodes: list[RolloutResult]) -> dict:
    with torch.no_grad():
        return host._build_training_tensors(episodes, torch.device("cpu"), "train", 0, [[] for _ in episodes])


@pytest.mark.parametrize("scoring_rows", [1, 2, 3])
def test_each_row_scores_as_it_does_alone_with_its_own_frames(setup, scoring_rows):
    host = _host(setup, scoring_rows, row_multiple=5)
    batch = _build(host, [_episode(setup, (0, 1), 1.0), _episode(setup, (2,), 0.0)])
    # Rows: two turns of the first episode, one of the second, then the dummy rows, which show no image.
    assert batch[IMAGE_COUNT_KEY] == [1, 1, 1, 0, 0]
    assert (
        batch["image_grid_thw"].size(0) == 3
        and batch["pixel_values"].size(0) == batch["image_grid_thw"].prod(-1).sum()
    )
    prompt_width = batch["prompt_ids"].size(1)
    is_image_token = (batch["prompt_ids"] == setup.processor.image_token_id).long()
    assert torch.equal(batch["mm_token_type_ids"][:, :prompt_width], is_image_token)
    assert not batch["mm_token_type_ids"][:, prompt_width:].any()
    for row, seed in enumerate((0, 1, 2)):
        expected = _alone(setup, seed)
        torch.testing.assert_close(batch["old_per_token_logps"][row, : len(expected)], expected, atol=1e-5, rtol=1e-5)
    # Every scoring call held the step's frames; a chunk of the padding row alone forwarded none.
    assert all(IMAGE_COUNT_KEY in call for call in host.calls)


def test_a_lost_episode_and_a_capped_turn_leave_the_other_rows_frames_in_place(setup):
    """A masked row between image rows and a turn the row cap drops shift no row onto another's frames."""
    host = _host(setup, 2)
    prompt = _engine_inputs(setup.processor, 0)["input_ids"].size(1)
    host.async_config = AsyncRolloutConfig(
        train_on_sampled_tokens=True, rollout_max_tokens=8, max_train_row_tokens=prompt + 2
    )
    lost = RolloutResult.errored("p", "the engine went away")
    batch = _build(host, [_episode(setup, (0, 1), 1.0), lost, _episode(setup, (2,), 0.0), _episode(setup, (0,), 1.0)])
    # Seed 1's three-token reply is over the cap; the lost episode is one masked row.
    assert batch[IMAGE_COUNT_KEY] == [1, 0, 1, 1]
    for row, seed in ((0, 0), (2, 2), (3, 0)):
        expected = _alone(setup, seed)
        torch.testing.assert_close(batch["old_per_token_logps"][row, : len(expected)], expected, atol=1e-5, rtol=1e-5)


def test_the_trainers_own_scorer_admits_an_image_batch(setup):
    """Through the trainer's scorer chain, whose image gate raises on a trainer that declares its batches text-only."""
    host = _host(setup, 2)
    del host._get_per_token_logps_and_entropies
    host._use_chunked_grpo_logprobs = True
    host.accelerator.unwrap_model = lambda model: model
    host.accelerator.is_main_process = True
    host.args.per_device_train_batch_size = host.args.per_device_eval_batch_size = 2
    batch = _build(host, [_episode(setup, (0,), 1.0), _episode(setup, (2,), 0.0)])
    for row, seed in enumerate((0, 2)):
        expected = _alone(setup, seed)
        torch.testing.assert_close(batch["old_per_token_logps"][row, : len(expected)], expected, atol=1e-5, rtol=1e-5)


def test_frames_stack_only_at_one_shape(setup):
    """Qwen3.5's processor flattens every frame into patches, so two sizes stack; Pixtral's keeps each frame whole."""
    sizes = []
    for image in (noise_image(0), noise_image(1).resize((112, 84))):
        messages = [{"role": "user", "content": [{"type": "image", "image": image}]}]
        encoded = setup.processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt")
        sizes.append(TurnImages(1, {"pixel_values": encoded["pixel_values"]}, {}))
    assert find_uneven_frames([*sizes, None]) is None
    pixtral = [TurnImages(1, {"pixel_values": torch.zeros(1, 3, h, h)}, {}) for h in (28, 56)]
    assert find_uneven_frames(pixtral) == {"pixel_values": [(3, 28, 28), (3, 56, 56)]}


def test_an_image_episode_that_falls_back_to_a_re_render_leaves_the_baseline(setup):
    """Under a view that keeps history a turn without ids falls back to one re-rendered row, which holds no frames."""
    host = _host(setup, 2)
    host._rollout_env = types.SimpleNamespace(**{**vars(_markovian_env()), "rewrites_history_in_view": False})
    episode = _episode(setup, (0,), 1.0)
    episode.trajectory.messages[1].token_ids = None
    rows = host._tokenize_trajectory_turns(episode)
    assert [row.loss_mask.tolist() for row in rows] == [[0]]
    assert episode.trajectory.episode_invalid


def test_the_frames_change_the_scores(setup):
    """The comparison above would pass vacuously if the frames never reached the forward."""
    host = _host(setup, 2)
    batch = _build(host, [_episode(setup, (0,), 1.0), _episode(setup, (1,), 0.0)])
    without_frames = host._full_logits_logps(
        setup.model,
        torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1),
        torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1),
        batch["completion_ids"].size(1),
    )[0]
    assert not torch.allclose(batch["old_per_token_logps"], without_frames, atol=1e-3)


def test_the_reference_pass_reads_the_frames_too(setup):
    host = _host(setup, 2, beta=0.1)
    batch = _build(host, [_episode(setup, (0,), 1.0), _episode(setup, (1,), 0.0)])
    # The reference is the policy itself here, so its frames-read scores equal the recompute's.
    torch.testing.assert_close(batch[REF_LOGPS_KEY], batch["old_per_token_logps"])


def test_trl_shuffle_and_split_keep_each_rows_frames(setup):
    host = _host(setup, 1, row_multiple=5)
    batch = _build(host, [_episode(setup, (0, 1), 1.0), _episode(setup, (2,), 0.0)])
    torch.manual_seed(3)
    shuffled = shuffle_sequence_dict(split_pixel_values_by_grid(batch))
    for micro_batch in (unsplit_pixel_values_by_grid(part) for part in split_tensor_dict(shuffled, 2)):
        ids = torch.cat([micro_batch["prompt_ids"], micro_batch["completion_ids"]], dim=1)
        mask = torch.cat([micro_batch["prompt_mask"], micro_batch["completion_mask"]], dim=1)
        image_inputs = {
            key: micro_batch[key] for key in ("pixel_values", "image_grid_thw", "num_images", "mm_token_type_ids")
        }
        logps, _, _ = host._full_logits_logps(
            setup.model, ids, mask, micro_batch["completion_ids"].size(1), **image_inputs
        )
        torch.testing.assert_close(logps, micro_batch["old_per_token_logps"], atol=1e-5, rtol=1e-5)


def test_a_chunk_without_frames_forwards_none(setup):
    """A vision tower fails on an empty pixel_values, which a chunk of padding rows would hand it."""
    host = _host(setup, 1, row_multiple=4)
    batch = _build(host, [_episode(setup, (0,), 1.0), _episode(setup, (1,), 0.0)])
    assert batch[IMAGE_COUNT_KEY] == [1, 1, 0, 0]
    ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)[2:]
    mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)[2:]
    empty = {
        "pixel_values": batch["pixel_values"][:0],
        "image_grid_thw": batch["image_grid_thw"][:0],
        IMAGE_COUNT_KEY: [0, 0],
        "mm_token_type_ids": batch["mm_token_type_ids"][2:],
    }
    logps, _, _ = host._full_logits_logps(setup.model, ids, mask, batch["completion_ids"].size(1), **empty)
    assert logps.shape == (2, batch["completion_ids"].size(1))


def test_a_turn_the_processor_expands_otherwise_fails_the_step(setup):
    host = _host(setup, 2)
    with pytest.raises(ValueError, match=r"expands to (\d+) tokens .* prompt_token_ids hold (\d+)"):
        _build(host, [_episode(setup, (0,), 1.0), _episode(setup, (1,), 0.0, drop_image_token=True)])


def test_a_frame_that_does_not_decode_fails_the_step_through_the_fence(setup):
    host = _host(setup, 2)
    episode = _episode(setup, (0,), 1.0)
    user = episode.trajectory.messages[0]
    user.content = [
        {**part, "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"not a png").decode()}}
        if part["type"] == "image_url"
        else part
        for part in user.content
    ]
    with pytest.raises(ValueError, match="holds a frame that does not decode"):
        _build(host, [episode, _episode(setup, (1,), 0.0)])


def test_a_turn_the_processor_cannot_expand_fails_the_step_through_the_fence(setup, monkeypatch):
    host = _host(setup, 2)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("no image processor")

    monkeypatch.setattr(image_trainer, "run_vlm_processor", refuse)
    with pytest.raises(ValueError, match="could not render or expand an image turn"):
        _build(host, [_episode(setup, (0,), 1.0), _episode(setup, (1,), 0.0)])


def test_an_image_turn_without_the_engines_prompt_ids_fails_the_step(setup):
    host = _host(setup, 2)
    episode = _episode(setup, (0,), 1.0)
    episode.trajectory.messages[1].prompt_token_ids = None
    host._render_messages_to_ids = lambda *args: [1, 2, 3]
    with pytest.raises(ValueError, match="without the engine's prompt_token_ids"):
        _build(host, [episode, _episode(setup, (1,), 0.0)])


def test_the_completions_record_shows_a_marker_for_each_frame(setup):
    host = object.__new__(ImageEnvironmentalGRPOTrainer)
    user, reply = setup.turn(0)
    rendered = host._render_trajectory_for_log(Trajectory(messages=[user, reply]))
    assert IMAGE_LOG_MARKER in rendered and "base64" not in rendered and _TEXT in rendered


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ({"train_on_sampled_tokens": False}, "train_on_sampled_tokens"),
        ({"packed_microbatch_tokens": 4096}, "packed_microbatch_tokens"),
        ({"score_centering_top_k": 4, "rollout_backend": "sglang"}, "score_centering_top_k"),
        ({"isr_engine_reference": True}, "isr_engine_reference"),
        ({"routing_replay": "recompute"}, "routing_replay"),
        ({"length_ordered_microbatches": True}, "length_ordered_microbatches"),
        ({"rollout_backend": "sglang"}, "rollout_backend"),
    ],
)
def test_text_only_rollout_settings_are_refused(override, named):
    with pytest.raises(ValueError, match=named):
        reject_image_rollout_config(AsyncRolloutConfig(**override))
    reject_image_rollout_config(AsyncRolloutConfig())


_EIGHT_GPUS = {"world_size": 8, "gpus_per_node": 8, "nvlink_domain_size": 8}


@pytest.mark.parametrize(
    ("sizes", "named"),
    [
        ({"tp_size": 2}, "tensor_parallel_size"),
        ({"ep_size": 4, "expert_tp_size": 2}, "expert_tensor_parallel_size"),
        ({"ep_size": 8}, "expert_parallel_size"),
        ({"cp_size": 2}, "context_parallel_size"),
        ({"pp_size": 2, "nvlink_domain_size": 4, "gpus_per_node": 4}, "pipeline_parallel_size"),
    ],
)
def test_every_axis_but_data_parallel_is_refused(sizes, named):
    with pytest.raises(ValueError, match=named):
        reject_image_rollout_parallelism(ParallelismConfig(**{**_EIGHT_GPUS, **sizes}))
    reject_image_rollout_parallelism(ParallelismConfig(**_EIGHT_GPUS))


def test_construction_refuses_before_the_model_is_touched(setup):
    with pytest.raises(ValueError, match="needs the checkpoint's processor"):
        ImageEnvironmentalGRPOTrainer(processor=setup.processor.tokenizer)
    with pytest.raises(ValueError, match="train_on_sampled_tokens"):
        ImageEnvironmentalGRPOTrainer(
            processor=setup.processor, async_config=AsyncRolloutConfig(train_on_sampled_tokens=False)
        )


def test_the_length_deal_stays_off_unset_and_reordered_scoring_raises(setup):
    host = _host(setup, 2)
    host._resolve_length_ordered_rows()
    assert host._orders_rows_by_length is False
    ids = torch.ones(2, 3, dtype=torch.long)
    with pytest.raises(RuntimeError, match="reordered rows"):
        host._scored_rows(setup.model, ids, torch.ones_like(ids), 1, torch.tensor([1, 0]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
