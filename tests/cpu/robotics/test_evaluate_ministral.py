"""Check how the two native LIBERO interfaces are selected and seeded without downloading any weights."""

from types import SimpleNamespace

import pytest

from halo.robotics.rollouts.decision_draws import DecisionKey
from scripts.robocasa import evaluate_ministral as evaluation


def test_base_draws_depend_on_episode_and_seed_not_server_order(monkeypatch):
    def decode(self, payloads, sampling, keys):
        return [{"token_ids": [12, 2], "token_logprobs": [-0.7, -0.1], "seed": sampling["seed"]}]

    monkeypatch.setattr(evaluation.ChatModelWorker, "act_batch", decode)
    worker = evaluation.ToolWorker(SimpleNamespace(eval=lambda: None), None, 11)
    sampling = {"temperature": 1.0}

    def draw(episode):
        return worker.act_batch([{}], sampling, [DecisionKey(episode, 0, 0)])[0]

    first = draw("bowl")
    assert first["token_ids"] == first["span_ids"] == [12, 2]
    assert first["token_logprobs"] == [-0.7, -0.1]
    assert first["seed"] != draw("juice")["seed"]
    assert draw("bowl") == first
    assert sampling == {"temperature": 1.0}
    worker.seed = 23
    assert draw("bowl")["seed"] != first["seed"]
    with pytest.raises(ValueError, match="keyed"):
        worker.act_batch([{}], sampling)


def test_trained_policy_uses_the_existing_flow_evaluator(monkeypatch):
    argv = ["--model", "princeton-halo/ministral-3-3b-libero-command-flow-sft", "--seed", "23"]
    monkeypatch.setattr(evaluation.evaluate_libero, "main", lambda flags: flags)
    assert evaluation.main(argv) == ["--policy", "command_flow_expert", *argv]


def test_base_refuses_a_different_revision():
    with pytest.raises(SystemExit, match=evaluation.MODEL_REVISION):
        evaluation.main(["--model", evaluation.MODEL, "--revision", "other"])
