"""The demonstration replay harness against both backends' fake servers: it sends the bundle, writes the report and
one step-log line per action, and exits non-zero when the success detector never fires."""

import json

import numpy as np
import pytest

from tests.common.repo import load_script_module
from tests.common.simulator_servers import FAKE_BACKENDS


@pytest.mark.parametrize("fake", FAKE_BACKENDS, ids=lambda fake: fake.backend.server_name)
@pytest.mark.parametrize(("flags", "exit_code"), [((), 0), (("--success-at", "0"), 1)], ids=["succeeds", "never"])
def test_a_replay_writes_its_report_and_step_log_and_fails_when_success_never_fires(fake, flags, exit_code, tmp_path):
    script = load_script_module("scripts/robocasa/replay_demonstration.py")
    dim, episode = fake.backend.action_spec.dim, fake.episode()
    bundle = tmp_path / "demo.npz"
    actions = np.linspace(-1, 1, 5 * dim).reshape(5, dim)
    np.savez(
        bundle,
        actions=actions,
        states=np.zeros((6, 4)),
        model_xml="<mujoco/>",
        scene="{}",
        task=episode.task,
        scene_split=episode.scene_split,
    )
    out = tmp_path / "out"
    with fake.server.running(*flags) as url:
        argv = ["--bundle", str(bundle), "--sim-endpoint", url, "--backend", fake.backend.server_name]
        assert script.main([*argv, "--out", str(out), "--image-size", "4"]) == exit_code
    report = json.loads((out / "report.json").read_text())
    steps = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    assert report["steps"] == len(steps) == 5 and "step_log" not in report
    np.testing.assert_array_equal([step["action"] for step in steps], actions)
    assert (report["first_success_step"] is None) == (exit_code == 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
