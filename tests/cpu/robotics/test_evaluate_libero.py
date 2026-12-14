"""evaluate_libero.py on the fake LIBERO server: a tiny SmolVLA scores two frozen cohorts in this process, each on
servers the script starts through the simulator environment's interpreter, one per episode, and stops; its score line
counts each cohort's successes from the report, and a Hub model is scored only at a named revision."""

import contextlib
import io
import json
import os
import stat
from pathlib import Path
from unittest import mock

import pytest

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.evaluation.cohorts import read_cohort
from halo.robotics.rollouts import policy_loading
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO_FAKE
from tests.common.smolvla_policy import CharacterTokenizer, save_tiny_libero_smolvla

EVALUATE = load_script_module("scripts/robocasa/evaluate_libero.py")
BUILD = load_script_module("scripts/robocasa/build_cohort.py")
TASKS = "pick_up_the_alphabet_soup,pick_up_the_milk"


def _freeze(url: str, out: Path, name: str, *extra: str) -> Path:
    flags = ["--name", name, "--backend", "libero", "--scene-split", "libero_object", "--tasks", TASKS]
    flags += ["--episodes-per-task", "1", "--first-seed", "0", "--image-size", "32", "--executed-steps", "1"]
    flags += ["--flow-schedule", "sqrt_tau", "--flow-steps", "4", "--sim-endpoints", url, "--out", str(out), *extra]
    assert BUILD.main(flags) == 0
    return out


def _fake_simulator_environment(directory: Path, launches: Path) -> Path:
    """A built simulator environment whose interpreter, run as ``python -m halo_libero.serve <flags>``, serves the
    fake instead and appends its pid, MUJOCO_GL and LIBERO_CONFIG_PATH to ``launches``."""
    fake = LIBERO_FAKE.launch()
    python = directory / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/bin/sh\n"
        f'echo "$$ $MUJOCO_GL $LIBERO_CONFIG_PATH" >> {launches}\n'
        "shift 2\n"
        f'PYTHONPATH={fake.env["PYTHONPATH"]} exec {" ".join(fake.command)} "$@"\n'
    )
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    (directory / "libero-config").mkdir()
    (directory / "libero-config" / "config.yaml").write_text("assets: unused\n")
    return directory


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    """The score line of a tiny SmolVLA on two cohorts, one whose horizon (2) ends each episode before the fake's
    success at step 3, the launches its servers recorded, and the paths it read and wrote."""
    root = tmp_path_factory.mktemp("evaluate-libero")
    model = save_tiny_libero_smolvla(root / "smolvla")
    with LIBERO_FAKE.running() as url:
        reached = _freeze(url, root / "reached.json", "reached")
        cut = _freeze(url, root / "cut.json", "cut", "--horizons", json.dumps(dict.fromkeys(TASKS.split(","), 2)))
    sim_env = _fake_simulator_environment(root / "sim", root / "launches")
    out = root / "out"
    argv = ["--policy", "smolvla", "--model", str(model), "--seed", "7", "--cohort", str(reached)]
    argv += ["--cohort", str(cut), "--sim-env", str(sim_env), "--device", "cpu", "--out", str(out)]
    output = io.StringIO()
    with (
        mock.patch.object(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer),
        mock.patch.dict(os.environ),
        contextlib.redirect_stdout(output),
    ):
        os.environ.pop("MUJOCO_GL", None)
        assert EVALUATE.main(argv) == 0
    score = json.loads(output.getvalue().splitlines()[-1])
    launches = [line.split() for line in (root / "launches").read_text().splitlines()]
    return score, launches, {"reached": reached, "cut": cut, "sim_env": sim_env, "out": out}


def test_score_line_counts_each_cohorts_successes_from_its_report(scored):
    score, _, paths = scored
    assert score["event"] == "score" and score["seed"] == 7 and score["policy"] == "smolvla"
    assert (score["successes"], score["attempts"], score["success_rate"]) == (2, 4, 0.5)
    assert score["cohorts"] == {
        "reached": {
            "digest": read_cohort(paths["reached"]).digest,
            "successes": 2,
            "attempts": 2,
            "success_rate": 1.0,
        },
        "cut": {"digest": read_cohort(paths["cut"]).digest, "successes": 0, "attempts": 2, "success_rate": 0.0},
    }
    assert json.loads((paths["out"] / "score.json").read_text()) == score


def test_each_cohort_runs_once_per_episode_at_the_seed_without_feedback(scored):
    _, _, paths = scored
    for name in ("reached", "cut"):
        cohort = read_cohort(paths[name])
        trajectories = list(TrajectoryStore(paths["out"] / name / "rollouts"))
        assert sorted(t.episode.episode_id for t in trajectories) == sorted(s.episode_id for s in cohort.episodes)
        assert {t.provenance["feedback"]["mode"] for t in trajectories} == {"none"}
        assert (paths["out"] / name / "report.json").is_file()


def test_servers_start_one_per_episode_with_egl_and_the_libero_config_and_stop_at_exit(scored):
    _, launches, paths = scored
    assert len(launches) == 4
    config = str(paths["sim_env"].resolve() / "libero-config")
    assert {(gl, path) for _, gl, path in launches} == {("egl", config)}
    for pid, _, _ in launches:
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)


def test_a_hub_model_is_scored_only_at_a_named_revision(tmp_path):
    with pytest.raises(SystemExit, match="--revision"):
        EVALUATE._resolve_model("org/policy", None)
    with pytest.raises(SystemExit, match="drop --revision"):
        EVALUATE._resolve_model(str(tmp_path), "main")


def test_a_used_out_directory_is_refused(tmp_path):
    (tmp_path / "earlier").touch()
    argv = ["--policy", "smolvla", "--model", "m", "--seed", "1", "--sim-env", str(tmp_path / "sim")]
    with pytest.raises(SystemExit, match="not empty"):
        EVALUATE.main([*argv, "--out", str(tmp_path)])
    assert not (tmp_path / "sim").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_original_gemma_resets_resolve_only_frozen_starts(tmp_path):
    data = Path(__file__).resolve().parents[3] / "competition/results/evidence/gem4"
    cohort = read_cohort(data / "cohort-libero_spatial-02.json")
    sequences = EVALUATE.collect_rollouts._reset_sequences(cohort, data / "reset-sequences.json")
    drawer = [spec for spec in cohort.episodes if "in_the_top_drawer" in spec.task]
    assert len(drawer) == len(sequences) == 4
    for spec in drawer:
        resets = sequences[spec.episode_id]
        assert resets[0].task != spec.task
        assert len(resets) == (2 if spec.seed == 12 else 1)
        if spec.seed == 12:
            assert resets[-1].task == spec.task and resets[-1].seed == 2
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({drawer[0].episode_id: ["unknown"]}))
    with pytest.raises(ValueError, match="episode IDs"):
        EVALUATE.collect_rollouts._reset_sequences(cohort, invalid)
