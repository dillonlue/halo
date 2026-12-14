"""Phase-1 VLM commands through the LIBERO executor and the collection entry point."""

import json
import shutil

import pytest
import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.libero_teacher import build_teacher_rows
from halo.robotics.datasets.splits import read_split
from halo.robotics.policies.libero_flow_families import resolve_libero_flow_family
from halo.robotics.policies.libero_tool_commands import ToolCommand
from halo.robotics.rollouts.decision_draws import DecisionKey
from halo.robotics.rollouts.policy_loading import load_libero_command_teacher
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO_FAKE
from tests.common.tiny_vlm_backbones import (
    command_span_ids,
    force_command_span,
    libero_rows,
    save_tiny_command_flow_expert,
)

COLLECT = load_script_module("scripts/robocasa/collect_rollouts.py")


@pytest.fixture(scope="module")
def expert(tmp_path_factory):
    return save_tiny_command_flow_expert(tmp_path_factory.mktemp("model"), "qwen3_5")


def test_phase1_teacher_cli_executes_vlm_commands_and_pins_only_successes(expert, monkeypatch, tmp_path, capsys):
    flags = [
        "--policy",
        "command_teacher",
        "--model",
        str(expert),
        "--device",
        "cpu",
        "--seed",
        "1",
        "--scene-split",
        "libero_object",
        "--task",
        "pick_up_the_alphabet_soup",
        "--horizon",
        "5",
        "--image-size",
        "32",
    ]
    command = ToolCommand("Closing on the object.", "set_gripper", {"gripper": "close"})
    models = []

    def load(*args, **kwargs):
        policy, worker = load_libero_command_teacher(*args, **kwargs)
        models.append(worker.model)
        span = command_span_ids(worker.model, command)
        force_command_span(worker.model, span, 1.0)
        monkeypatch.setattr(worker.model.expert, "forward", lambda *a, **kw: pytest.fail("teacher ran flow head"))
        return policy, worker

    monkeypatch.setattr(COLLECT, "load_libero_command_teacher", load)
    with LIBERO_FAKE.running("--success-at", "3") as url:
        flags.extend(["--sim-endpoints", url])
        for name, extra in (("success", []), ("invalid", ["--command-max-tokens", "2"])):
            store = TrajectoryStore(tmp_path / name)
            if name == "invalid":
                shutil.copytree(tmp_path / "success", store.root, ignore=shutil.ignore_patterns("manifests"))
            assert COLLECT.main([*flags, *extra, "--store", str(store.root)]) == 0
            events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
            episode, summary = events[-2:]
            pinned = list(read_split(store, store.root / "manifests" / "train.json"))
            if name == "invalid":
                assert not pinned and summary["invalid_outputs"] == 1 and episode["termination"] == "invalid_action"
                assert len(store.trajectory_ids()) == 1
                continue
            assert pinned == list(store)
            (trajectory,) = pinned
            (decision,) = trajectory.decisions
            assert summary["success_rate"] == 1 and episode["steps"] == decision.executed_steps == 3
            assert decision.prompt_token_ids and command.reasoning in decision.output.text
            assert decision.output.token_logprobs == (0.0,) * len(decision.output.token_ids)
            assert decision.output.fingerprints and decision.output.trace_kind == "categorical"
            assert trajectory.provenance["step_controller_outcomes"] == [{"decision_index": 0, "outcome": None}]
            assert decision.output.action_chunk == tuple(t.executed_action for t in trajectory.transitions)
            model = models[-1]
            rows = build_teacher_rows(
                store,
                store.root / "manifests" / "train.json",
                model.adapter,
                chunk_len=model.config.chunk_size,
                stride=1,
            )
            batch = resolve_libero_flow_family(expert).collator(model)(rows)
            assert batch["target_mask"].sum(dim=1).tolist() == [3, 2, 1]
            assert batch["span_ids"][0, : len(decision.output.token_ids)].tolist() == list(decision.output.token_ids)
            assert not batch["span_sampled"].any()
            assert (
                tuple(batch["input_ids"][0][batch["attention_mask"][0].bool()].tolist()) == decision.prompt_token_ids
            )
        with pytest.raises(SystemExit, match="already pins a teacher collection"):
            COLLECT.main([*flags, "--store", str(tmp_path / "success")])


def test_teacher_scores_the_drawn_tokens_under_the_saved_command_vlm(expert, tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    _, worker = load_libero_command_teacher(expert, store.images, device="cpu", max_batch=2, seed=11)
    rows = libero_rows(store.images, ["pick up the bowl", "open the drawer"])
    keys = [DecisionKey("bowl", 0, 0), DecisionKey("drawer", 0, 0)]
    sampling = {"temperature": 0.7, "max_tokens": 3}
    answers = worker.act_batch(rows, sampling, keys)
    assert worker.act_batch(rows[::-1], sampling, keys[::-1])[::-1] == answers
    encoded = worker.build_observations(
        [{**row, "span_ids": a["span_ids"]} for row, a in zip(rows, answers, strict=True)]
    )
    with torch.no_grad():
        scores = worker.model.adapter.encode(worker.model.backbone, encoded).span_log_probs(sampling["temperature"])
    for row, answer in enumerate(answers):
        assert answer["prompt_token_ids"] == encoded["input_ids"][row][encoded["attention_mask"][row].bool()].tolist()
        assert answer["token_logprobs"] == scores[row, : len(answer["span_ids"])].tolist()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
