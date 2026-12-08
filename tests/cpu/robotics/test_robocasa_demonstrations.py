"""Exported RoboCasa demonstrations become trajectories only when every check holds: frames line up with actions,
the frame and time grid is whole, one task, success at the end and in the replayed final state; the frames are stored
in step order and the actions keep their bits."""

import ast
import copy
import json

import numpy as np
import pytest

from halo.robotics.artifacts import ImageStore, TrajectoryStore
from halo.robotics.datasets.robocasa_demonstrations import (
    _EXPECTED_ENV_SLICES,
    DemonstrationError,
    build_demonstration,
)
from halo.robotics.robocasa import (
    PANDA_OMRON_ACTION_SPEC,
    ROBOCASA_ACTION_PARTS,
    ROBOCASA_BACKEND,
    ROBOCASA_STATE_KEYS,
)
from halo.robotics.simulation.backend import SimulatorActionSpace, verify_action_space
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.robocasa_exports import CAMERAS, build_export, write_export


def _ingest(tmp_path, payload, frames, **kwargs):
    directory = write_export(tmp_path / "exports", payload, frames)
    return build_demonstration(directory, ImageStore(tmp_path / "images"), scene_split="target", **kwargs)


def test_a_valid_export_becomes_a_demonstration_with_aligned_frames(tmp_path):
    payload, frames = build_export(length=6)
    store = ImageStore(tmp_path / "images")
    directory = write_export(tmp_path / "exports", payload, frames)
    trajectory = build_demonstration(directory, store, scene_split="target")
    assert trajectory.source == "demonstration" and trajectory.success
    assert trajectory.episode.seed is None and trajectory.episode.scene == payload["scene"]
    assert [t.executed_action for t in trajectory.transitions] == [tuple(a) for a in payload["env_actions"]]
    for t, transition in enumerate(trajectory.transitions):
        for camera, ref in zip(CAMERAS, transition.observation.images, strict=True):
            np.testing.assert_array_equal(store.get(ref), frames[camera][t])
        assert transition.observation.state["robot0_gripper_qpos"] == tuple(payload["state"]["robot0_gripper_qpos"][t])
    assert [t.success for t in trajectory.transitions] == [False] * 4 + [True, True]
    assert trajectory.provenance["replay"]["final_state_success"]
    assert trajectory.trajectory_id.startswith("CloseFridge-target-")


def test_the_instruction_is_the_one_the_simulator_shows(tmp_path):
    """The simulator shows ep_meta's lang; the dataset's tasks.jsonl says it differently."""
    payload, frames = build_export()
    assert payload["tasks"]["0"] != payload["scene"]["lang"]
    trajectory = _ingest(tmp_path, payload, frames)
    assert {t.observation.instruction for t in trajectory.transitions} == {payload["scene"]["lang"]}


def test_ingested_demonstrations_round_trip_through_the_store(tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    payload, frames = build_export()
    trajectory = build_demonstration(
        write_export(tmp_path / "exports", payload, frames), store.images, scene_split="target"
    )
    store.write(trajectory)
    assert store.read(trajectory.trajectory_id) == trajectory


def test_a_camera_subset_keeps_only_those_frames(tmp_path):
    payload, frames = build_export()
    trajectory = _ingest(tmp_path, payload, frames, cameras=("robot0_eye_in_hand",))
    assert trajectory.episode.cameras == ("robot0_eye_in_hand",)
    assert all(len(t.observation.images) == 1 for t in trajectory.transitions)


def _corrupt(mutation):
    payload, frames = build_export()
    mutation(payload, frames)
    return payload, frames


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda p, f: f.__setitem__(CAMERAS[0], f[CAMERAS[0]][:-1]), "frames for 5 actions"),
        (lambda p, f: p["rows"]["timestamp"].__setitem__(2, 0.5), "timestamps leave the 20 fps grid"),
        (lambda p, f: p["rows"]["frame_index"].reverse(), "frame_index is not 0..n-1"),
        (lambda p, f: p["rows"]["task_index"].__setitem__(1, 1), "several tasks in one episode"),
        (lambda p, f: p["rows"]["next.done"].__setitem__(1, True), "next.done is set somewhere other"),
        (lambda p, f: p["rows"]["next.reward"].__setitem__(-1, 0.0), "did not end in success"),
        (lambda p, f: p["replay"].__setitem__("final_state_success", False), "fails RoboCasa's success check"),
        (lambda p, f: p.__setitem__("replay", None), "exported without --replay"),
        (lambda p, f: p["env_action_slices"].__setitem__("gripper_close", [11, 12]), "env action layout changed"),
        (lambda p, f: p.__setitem__("env_actions", p["env_actions"][:-1]), "4 actions for 5 rows"),
        (lambda p, f: p.__setitem__("horizon", 3), "exceed the task horizon 3"),
        (lambda p, f: p.__setitem__("version", 2), "format 'halo-robocasa-demonstration' version 2"),
        (lambda p, f: p["scene"].pop("lang"), "has no 'lang'"),
    ],
)
def test_broken_exports_are_refused(tmp_path, mutation, match):
    payload, frames = _corrupt(mutation)
    with pytest.raises(DemonstrationError, match=match):
        _ingest(tmp_path, payload, frames)


def test_an_unreplayed_export_passes_only_when_allowed(tmp_path):
    payload, frames = build_export()
    payload["replay"] = None
    assert _ingest(tmp_path, copy.deepcopy(payload), frames, require_replay=False).success


def test_an_out_of_bounds_action_is_refused_naming_the_episode(tmp_path):
    payload, frames = build_export()
    payload["env_actions"][2][0] = 1.5
    with pytest.raises(DemonstrationError, match="lerobot/episode 0: .*out of bounds at indices \\[0\\]"):
        _ingest(tmp_path, payload, frames)


def test_ingestion_refuses_a_broken_episode_and_keeps_going(tmp_path, monkeypatch, capsys):
    ingest = load_script_module("scripts/before_training/ingest_robocasa_demonstrations.py")
    for index in range(3):
        payload, frames = build_export(episode_index=index, seed=index)
        if index == 1:
            payload["env_actions"][2][0] = 1.5
        write_export(tmp_path / "exports", payload, frames)
    monkeypatch.chdir(tmp_path)
    arguments = ["exports", "--store", "store", "--manifest-dir", "manifests", "--scene-split", "target"]
    assert ingest.main([*arguments, "--splits", "train=1.0"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["event"] for event in events] == ["ingested", "refused", "ingested", "summary"]
    assert "episode_000001" in events[1]["export"] and "out of bounds" in events[1]["reason"]
    assert events[-1]["splits"]["train"]["trajectories"] == 2


def test_another_camera_set_is_another_trajectory(tmp_path, monkeypatch, capsys):
    """Re-ingesting with other cameras into the same store adds trajectories instead of colliding with the first."""
    ingest = load_script_module("scripts/before_training/ingest_robocasa_demonstrations.py")
    for index in range(2):
        write_export(tmp_path / "exports", *build_export(episode_index=index, seed=index))
    monkeypatch.chdir(tmp_path)
    arguments = ["exports", "--store", "store", "--scene-split", "target", "--splits", "train=1.0"]
    assert ingest.main([*arguments, "--manifest-dir", "all-cameras"]) == 0
    assert ingest.main([*arguments, "--manifest-dir", "wrist", "--cameras", "robot0_eye_in_hand"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["event"] for event in events] == ["ingested", "ingested", "summary"] * 2
    assert len(TrajectoryStore(tmp_path / "store").trajectory_ids()) == 4


def test_an_id_holding_other_content_refuses_only_that_episode(tmp_path, monkeypatch, capsys):
    ingest = load_script_module("scripts/before_training/ingest_robocasa_demonstrations.py")
    for index in range(2):
        write_export(tmp_path / "exports", *build_export(episode_index=index, seed=index))
    monkeypatch.chdir(tmp_path)
    arguments = ["exports", "--store", "store", "--scene-split", "target", "--splits", "train=1.0"]
    assert ingest.main([*arguments, "--manifest-dir", "first"]) == 0
    changed, frames = build_export(episode_index=0, seed=0)
    changed["env_actions"][0][0] = 0.0
    write_export(tmp_path / "exports", changed, frames)
    assert ingest.main([*arguments, "--manifest-dir", "second"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()][3:]
    assert [event["event"] for event in events] == ["refused", "ingested", "summary"]
    assert "immutable" in events[0]["reason"] and events[-1]["splits"]["train"]["trajectories"] == 1


def test_a_relative_dataset_path_is_refused(tmp_path):
    """The path is hashed into the trajectory id as written, and a relative one names no one dataset."""
    payload, frames = build_export()
    payload["dataset"]["path"] = "lerobot"
    with pytest.raises(DemonstrationError, match="relative dataset path"):
        _ingest(tmp_path, payload, frames)


def test_env_slices_agree_with_the_action_spec():
    """The export's base_motion covers the spec's base translation, base yaw and torso; every other component sits
    where the spec puts it."""
    for name, (start, stop) in _EXPECTED_ENV_SLICES.items():
        if name == "base_motion":
            covered = [PANDA_OMRON_ACTION_SPEC.component(n) for n in ("base_translation", "base_yaw", "torso")]
            assert (covered[0].start, covered[-1].stop) == (start, stop)
        else:
            component = PANDA_OMRON_ACTION_SPEC.component(name)
            assert (component.start, component.stop) == (start, stop)


def _server_constant(name: str):
    """A literal of the RoboCasa server's backend module, read from its source: the trainer never imports
    halo_robocasa."""
    backend = REPO_ROOT / "packages" / "halo-robocasa" / "src" / "halo_robocasa" / "backend.py"
    return next(
        ast.literal_eval(node.value)
        for node in ast.parse(backend.read_text()).body
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == [name]
    )


def test_halo_and_the_server_default_to_the_same_state_keys_and_splits():
    assert _server_constant("DEFAULT_STATE_KEYS") == ROBOCASA_STATE_KEYS == ROBOCASA_BACKEND.state_keys
    assert _server_constant("ROBOCASA_SCENE_SPLITS") == ROBOCASA_BACKEND.scene_splits


def test_simulator_action_space_check():
    def check(**overrides):
        fields = {
            "dim": 12,
            "low": (-1.0,) * 12,
            "high": (1.0,) * 12,
            "parts": ROBOCASA_ACTION_PARTS,
            "control_frequency_hz": 20.0,
        }
        live = SimulatorActionSpace(**{**fields, **overrides})
        verify_action_space(ROBOCASA_BACKEND, live)

    check()
    for overrides in (
        {"control_frequency_hz": 10.0},
        {"dim": 7, "low": (-1.0,) * 7, "high": (1.0,) * 7},
        {"high": (1.0,) * 11 + (2.0,)},
        {"parts": tuple(reversed(ROBOCASA_ACTION_PARTS))},
    ):
        with pytest.raises(RuntimeError, match="executes actions as"):
            check(**overrides)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
