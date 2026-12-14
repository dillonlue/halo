"""CPU checks for the Neso checkpoint handoff and mixed training objective."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from neso_sft_migration import prepare_rank_rng
from prepare_neso_opd_general import PromptOverlap
from train_neso_opd import CAPABILITIES, ENTRY, MixedOPDTrainer, batch_plan
from train_neso_sft import StopAtUpdate
from transformers import TrainerControl, TrainerState


def test_recovery_prefix_uses_distinct_examples_in_the_recorded_order():
    recipe = yaml.safe_load((ENTRY / "neso_opd_recipe.yaml").read_text())
    prompts = [{"id": (c, i), "capability": c} for i in range(1500) for c in CAPABILITIES]
    robots = [{"index": i} for i in range(2000)]
    plan = batch_plan(
        prompts, robots, recipe["general_prompts_per_capability"], recipe["robotics_traces_per_update"], 500
    )
    prefix = plan[: 75 * 16]
    assert [row["index"] for row in prefix if row["stream"] == "robotics"] == list(range(300))
    for step in range(75):
        for offset, capability in enumerate(CAPABILITIES):
            start = 16 * step + 4 * offset
            assert [prompts[row["index"]]["id"] for row in plan[start : start + 3]] == [
                (capability, 3 * step + i) for i in range(3)
            ]
            assert plan[start + 3] == {"stream": "robotics", "index": step * 4 + offset}

    with pytest.raises(ValueError, match="Robotics row indices"):
        batch_plan(prompts, robots + [robots[0]], 3, 4, 500)
    with pytest.raises(ValueError, match="General OPD prompt IDs"):
        batch_plan(prompts + [prompts[0]], robots, 3, 4, 500)
    with pytest.raises(ValueError, match="Insufficient distinct"):
        batch_plan(prompts[:-1], robots, 3, 4, 500)


def test_loss_averages_each_stream_before_weighting():
    recipe = yaml.safe_load((ENTRY / "neso_opd_recipe.yaml").read_text())
    trainer = SimpleNamespace(
        opd_weight=recipe["opd_weight"], example_counts={"general": 12, "robotics": 4}, stream_losses={}
    )
    student = torch.tensor([[[1.0, 2.0], [0.0, 0.0]]], requires_grad=True)
    teacher = torch.tensor([[2.0, 1.0], [0.0, 0.0]], requires_grad=True)
    model = Mock(return_value=SimpleNamespace(logits=student))
    inputs = {
        "stream": "general",
        "prompt_length": 3,
        "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
        "labels": torch.tensor([[-100, -100, -100, 4, 5]]),
        "teacher_logits": teacher,
    }
    general = MixedOPDTrainer.compute_loss(trainer, model, inputs)
    assert model.call_args.kwargs["logits_to_keep"].tolist() == [2, 3]
    expected = (student[0].softmax(-1) * (student[0].log_softmax(-1) - teacher.log_softmax(-1))).sum(-1).mean()
    torch.testing.assert_close(general * 12, expected * 0.75)
    general.backward()
    assert student.grad.abs().sum() > 0
    assert teacher.grad is None

    model.return_value = SimpleNamespace(loss=torch.tensor(2.0))
    robotics = MixedOPDTrainer.compute_loss(
        trainer, model, {"stream": "robotics", "labels": torch.tensor([[-100, -100, 1, 2, 3]])}
    )
    assert model.call_args.kwargs["num_items_in_batch"] == 3
    torch.testing.assert_close(robotics * 4, torch.tensor(2.0 * 0.25))


@pytest.mark.parametrize(("start", "target", "total"), [(0, 50, 572), (50, 250, 572), (0, 75, 500)])
def test_stop_at_selected_update_keeps_original_schedule(start, target, total):
    state = TrainerState(global_step=start, max_steps=total)
    control = TrainerControl()
    callback = StopAtUpdate(target)
    callback.on_train_begin(None, state, control)
    state.global_step = target - 1
    callback.on_step_end(None, state, control)
    assert not control.should_save and not control.should_training_stop
    state.global_step = target
    callback.on_step_end(None, state, control)
    assert control.should_save and control.should_training_stop
    assert state.max_steps == total
    with pytest.raises(ValueError, match="Stop update"):
        callback.on_train_begin(None, state, control)


def test_migration_preserves_the_original_rng(tmp_path):
    state = {"cpu": torch.get_rng_state(), "cuda": [torch.tensor([42], dtype=torch.uint8)]}
    torch.save(state, tmp_path / "rng_state.pth")
    prepare_rank_rng(tmp_path)
    for rank in range(2):
        restored = torch.load(tmp_path / f"rng_state_{rank}.pth", weights_only=True)
        torch.testing.assert_close(restored["cpu"], state["cpu"])
        torch.testing.assert_close(restored["cuda"], state["cuda"] * 2)
    assert len(torch.load(tmp_path / "rng_state.pth", weights_only=True)["cuda"]) == 1


def test_general_pool_rejects_exact_and_near_holdouts():
    prompt = "one two three four five six seven eight nine ten eleven twelve"
    overlap = PromptOverlap([{"prompts": [prompt]}])
    assert overlap.match(prompt.upper() + "!") == "exact"
    assert overlap.match(prompt + " thirteen") == "near"
    assert overlap.match("an unrelated question") is None
