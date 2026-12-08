"""GEM-4-VLA SFT rows hold each demonstrated chunk normalized with the policy's bounds and masked past the episode's end,
and name only frames that pass the store's digest check; Halo's SFT trainer takes a step on them, the checkpoint
carries the bounds that loading then enforces, and a Hub fine-tune loads at its pinned revision."""

import dataclasses
import math
from unittest import mock

import pytest
import torch
from PIL import Image
from trl import SFTConfig

from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.artifacts import ImageStore
from halo.robotics.datasets.robocasa_demonstrations import build_demonstration
from halo.robotics.policies.demonstrated_decisions import demonstrated_decisions
from halo.robotics.policies.gem4 import checkpoints
from halo.robotics.policies.gem4.checkpoints import (
    gem4_bounds_blocks,
    gem4_bounds_from_blocks,
    load_gem4_tokenizer,
    load_robocasa_gem4,
    resolve_gem4_revision,
)
from halo.robotics.policies.gem4.demonstration_chunks import Gem4ChunkCollator, gem4_training_rows
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.normalization import normalize
from halo.robotics.policies.gem4.processing import Gem4Rows
from halo.robotics.policies.gem4.robocasa import robocasa_bounds
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.rollouts.policy_loading import demonstration_arrays, load_gem4_policy
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.gem4_policy import PROMPT_WORDS, robocasa_tiny_gem4_config
from tests.common.robocasa_exports import build_export, write_export
from tests.common.tiny_models import word_level_tokenizer

EPISODE_LENGTH = 11
CHUNK = robocasa_tiny_gem4_config().action_chunk_len


@pytest.fixture
def demonstration(tmp_path):
    images = ImageStore(tmp_path / "images")
    payload, frames = build_export(length=EPISODE_LENGTH)
    trajectory = build_demonstration(write_export(tmp_path, payload, frames), images, scene_split="target")
    action_bounds, proprio_bounds = robocasa_bounds(*demonstration_arrays([trajectory]))
    policy = Gem4RobotPolicy("gem4:test", images, action_bounds=action_bounds, proprio_bounds=proprio_bounds)
    return trajectory, images, policy


def test_rows_hold_the_normalized_chunk_and_mask_the_episode_end(demonstration):
    trajectory, _, policy = demonstration
    rows = list(gem4_training_rows(trajectory, policy, chunk_len=CHUNK, stride=1))
    executed = torch.tensor([t.executed_action for t in trajectory.transitions], dtype=torch.float32)
    assert len(rows) == EPISODE_LENGTH
    for start, row in enumerate(rows):
        steps = min(CHUNK, EPISODE_LENGTH - start)
        targets = torch.tensor(row["actions"])
        assert row["action_mask"] == [index < steps for index in range(CHUNK)]
        assert torch.equal(targets[:steps], normalize(executed[start : start + steps], policy.action_bounds))
        assert not targets[steps:].any()
    decisions = demonstrated_decisions(trajectory, policy_class=Gem4RobotPolicy, stride=1, chunk_len=CHUNK)
    for row, decision in zip(rows, decisions, strict=True):
        payload = policy.prepare(decision.context).payload
        assert {key: row[key] for key in payload} == payload


def test_one_sft_step_trains_the_policy_and_its_checkpoint_carries_the_bounds(demonstration, tmp_path):
    trajectory, _, policy = demonstration
    torch.manual_seed(0)
    model = Gem4Policy(robocasa_tiny_gem4_config())
    model.config.robocasa_bounds = gem4_bounds_blocks(policy.action_bounds, policy.proprio_bounds)
    rows = Gem4Rows(list(gem4_training_rows(trajectory, policy, chunk_len=CHUNK, stride=1)))
    tokenizer = word_level_tokenizer(PROMPT_WORDS)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    args = SFTConfig(
        output_dir=str(tmp_path / "run"),
        use_cpu=True,
        bf16=False,
        per_device_train_batch_size=4,
        max_steps=1,
        logging_steps=1,
        learning_rate=1e-2,
        lr_scheduler_type="constant",
        save_strategy="steps",
        save_steps=1,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        label_names=["actions"],
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        seed=0,
    )
    trainer = DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=rows,
        eval_dataset=rows,
        processing_class=tokenizer,
        data_collator=Gem4ChunkCollator(tokenizer, model.config.prompt_max_len),
        parallelism_config=ParallelismConfig(),
    )
    trainer.train()
    assert math.isfinite(trainer.state.log_history[0]["loss"])
    changed = {name for name, parameter in model.named_parameters() if not torch.equal(parameter, before[name])}
    assert any(name.startswith("action_decoder.") for name in changed)
    assert any(name.startswith("language_model.") for name in changed)
    assert math.isfinite(trainer.evaluate()["eval_loss"])
    saved = Gem4Policy.from_pretrained(tmp_path / "run" / "checkpoint-1")
    assert gem4_bounds_from_blocks(saved.config.robocasa_bounds) == (policy.action_bounds, policy.proprio_bounds)
    assert (tmp_path / "run" / "checkpoint-1" / "tokenizer_config.json").is_file()


def test_a_fine_tuned_checkpoint_serves_with_its_own_bounds_and_tokenizer(demonstration, tmp_path):
    _, images, policy = demonstration
    model = Gem4Policy(robocasa_tiny_gem4_config())
    model.config.robocasa_bounds = gem4_bounds_blocks(policy.action_bounds, policy.proprio_bounds)
    model.save_pretrained(tmp_path / "checkpoint")
    tokenizer = word_level_tokenizer(PROMPT_WORDS)
    tokenizer.save_pretrained(tmp_path / "checkpoint")
    served, worker = load_gem4_policy(str(tmp_path / "checkpoint"), images, device="cpu")
    assert (served.action_bounds, served.proprio_bounds) == (policy.action_bounds, policy.proprio_bounds)
    assert worker.tokenizer.get_vocab() == tokenizer.get_vocab()


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_a_fine_tune_loads_cast_whole_at_the_frequencies_it_trained_with(tmp_path, attn_implementation):
    """The release load rounds the whole policy to the run dtype, buffers included, so a fine-tune loads the same
    way, with the run's attention implementation in both towers."""
    exact = Gem4Policy(robocasa_tiny_gem4_config())
    exact.save_pretrained(tmp_path / "checkpoint")
    loaded = load_robocasa_gem4(
        str(tmp_path / "checkpoint"), device="cpu", dtype=torch.bfloat16, attn_implementation=attn_implementation
    )
    towers = (loaded.vision_model, loaded.language_model)
    assert {tower.config._attn_implementation for tower in towers} == {attn_implementation}
    floats = [t for t in (*loaded.parameters(), *loaded.buffers()) if t.is_floating_point()]
    assert {t.dtype for t in floats} == {torch.bfloat16}
    rope = {name: buffer for name, buffer in exact.named_buffers() if name.endswith("inv_freq")}
    assert rope
    for name, buffer in rope.items():
        assert torch.equal(loaded.get_buffer(name), buffer.to(torch.bfloat16)), name


def test_bounds_are_passed_together_or_not_at_all(demonstration, tmp_path):
    _, images, policy = demonstration
    with pytest.raises(ValueError, match="together, or neither"):
        load_gem4_policy(str(tmp_path / "unread"), images, device="cpu", action_bounds=policy.action_bounds)


@pytest.mark.parametrize("carried", [True, False])
def test_loading_refuses_bounds_that_differ_from_the_checkpoints_or_none_at_all(demonstration, tmp_path, carried):
    _, images, policy = demonstration
    model = Gem4Policy(robocasa_tiny_gem4_config())
    if carried:
        model.config.robocasa_bounds = gem4_bounds_blocks(policy.action_bounds, policy.proprio_bounds)
    model.save_pretrained(tmp_path / "checkpoint")
    shifted = dataclasses.replace(policy.action_bounds, q99=tuple(v + 1.0 for v in policy.action_bounds.q99))
    given = {"action_bounds": shifted, "proprio_bounds": policy.proprio_bounds} if carried else {}
    with pytest.raises(ValueError, match="trained with other bounds" if carried else "carries no RoboCasa bounds"):
        load_gem4_policy(str(tmp_path / "checkpoint"), images, device="cpu", **given)


def test_a_replaced_frame_stops_the_rows(demonstration):
    """A row names its frame files, which the collator opens only when it trains: a file that no longer holds the pixels
    its digest names stops the build instead of being trained on."""
    trajectory, images, policy = demonstration
    frame = trajectory.transitions[3].observation.image(policy.wrist_camera)
    Image.fromarray(255 - images.get(frame)).save(images.path(frame), format="PNG")
    with pytest.raises(ValueError, match="the store was modified"):
        list(gem4_training_rows(trajectory, policy, chunk_len=CHUNK, stride=1))


def test_a_hub_fine_tune_loads_at_its_revision_and_a_local_directory_refuses_one(tmp_path):
    with (
        mock.patch.object(Gem4Policy, "from_pretrained", side_effect=RuntimeError("weights")) as weights,
        mock.patch.object(checkpoints.AutoTokenizer, "from_pretrained", return_value="tokenizer") as tokenizer,
    ):
        with pytest.raises(RuntimeError, match="weights"):
            load_robocasa_gem4("org/gem4-robocasa", device="cpu", dtype=torch.bfloat16, revision="abc123")
        assert load_gem4_tokenizer("org/gem4-robocasa", revision="abc123") == "tokenizer"
    assert weights.call_args.kwargs["revision"] == "abc123"
    assert tokenizer.call_args.kwargs["revision"] == "abc123"
    for load in (
        lambda: load_robocasa_gem4(str(tmp_path), device="cpu", dtype=torch.bfloat16, revision="abc123"),
        lambda: load_gem4_tokenizer(str(tmp_path), revision="abc123"),
    ):
        with pytest.raises(ValueError, match="local directory"):
            load()


def test_only_a_pinned_model_revision_reaches_the_load():
    pinned = ModelArguments(model_name_or_path="org/gem4-robocasa", model_revision="abc123")
    assert resolve_gem4_revision(pinned, from_checkpoint=False) == "abc123"
    assert resolve_gem4_revision(pinned, from_checkpoint=True) is None
    assert resolve_gem4_revision(ModelArguments(model_name_or_path="checkpoints/gem4"), from_checkpoint=False) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
