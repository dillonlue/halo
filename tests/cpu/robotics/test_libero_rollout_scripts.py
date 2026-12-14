"""The entry scripts on native LIBERO with SmolVLA: build_cohort.py freezing a LIBERO cohort with its Flow-SDE schedule
against the fake LIBERO server, collect_rollouts.py running grouped SmolVLA rollouts from each episode's pinned start,
and both refusing, before anything loads, flags and cohorts that name another sampler or simulator."""

import dataclasses
import json

import pytest
import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.evaluation.cohorts import EvaluationSettings, read_cohort, write_cohort
from halo.robotics.libero import LIBERO_BACKEND, LIBERO_CAMERAS
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.smolvla.config import SmolVLAConfig
from halo.robotics.policies.smolvla.libero import build_libero_fingerprints, libero_embodiment
from halo.robotics.rl.flow_update_rows import read_flow_trace
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rollouts import policy_loading
from halo.robotics.rollouts.policy_workers import build_flow_sampling
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO_FAKE, LIBERO_FAKE_IDENTITY, ROBOCASA_FAKE_IDENTITY, build_fake_cohort
from tests.common.smolvla_policy import CharacterTokenizer, save_tiny_libero_smolvla

COLLECT = load_script_module("scripts/robocasa/collect_rollouts.py")
BUILD = load_script_module("scripts/robocasa/build_cohort.py")
SIZE = 32
SDE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)


def _cohort_flags(url, out, *extra):
    flags = ["--name", "libero", "--backend", "libero", "--tasks", "pick_up_the_alphabet_soup,pick_up_the_milk"]
    flags += ["--scene-split", "libero_object", "--episodes-per-task", "1", "--first-seed", "0"]
    flags += ["--image-size", str(SIZE), "--executed-steps", "1", "--sim-endpoints", url, "--out", str(out), *extra]
    return flags


def test_build_cohort_freezes_a_libero_cohort_with_its_flow_schedule(tmp_path, capsys):
    out = tmp_path / "cohort.json"
    with LIBERO_FAKE.running() as url:
        assert BUILD.main(_cohort_flags(url, out, "--flow-schedule", "sqrt_tau", "--flow-steps", "4")) == 0
        zero = ("--flow-schedule", "zero", "--flow-steps", "10")
        robocasa = ("--backend", "robocasa", "--scene-split", "target")
        refused = [
            (("--temperature", "0", *zero), "and not both"),
            ((), "give --temperature, or --flow-schedule"),
            (("--flow-schedule", "zero"), "give --flow-steps"),
            ((*zero, "--scene-split", "target"), "not target"),
            (("--temperature", "0", *zero, *robocasa), "and not both"),
            ((*zero, *robocasa), "runs no flow-matching policy"),
        ]
        for extra, match in refused:
            with pytest.raises(SystemExit, match=match):
                BUILD.main(_cohort_flags(url, tmp_path / "refused.json", *extra))
        no_steps = _cohort_flags(url, tmp_path / "refused.json", *zero)
        del no_steps[no_steps.index("--executed-steps") : no_steps.index("--executed-steps") + 2]
        with pytest.raises(SystemExit, match="give --executed-steps"):
            BUILD.main(no_steps)
    cohort = read_cohort(out)
    assert cohort.settings.sampling == build_flow_sampling(SDE) and cohort.settings.executed_steps == 1
    assert [spec.cameras for spec in cohort.episodes] == [LIBERO_BACKEND.default_cameras] * 2
    for spec in cohort.episodes:
        assert set(spec.expected_scene) == set(LIBERO_BACKEND.scene_ids) and spec.expected_scene["init_state_id"] == 0
        assert spec.expected_initial_state_digest is not None
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["digest"] == cohort.digest


def test_collect_rollouts_runs_smolvla_groups_from_each_episode_s_pinned_start(monkeypatch, tmp_path, capsys):
    """collect_rollouts.py --policy smolvla on a frozen LIBERO cohort with --group-size 3: every member starts from
    the state its episode pins, records a Flow-SDE path and the fingerprints of the checkpoint it loaded at each
    decision, and draws its own noise."""
    monkeypatch.setattr(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer)
    checkpoint = save_tiny_libero_smolvla(tmp_path / "smolvla")
    cohort_path, store = tmp_path / "cohort.json", TrajectoryStore(tmp_path / "rollouts")
    with LIBERO_FAKE.running() as url:
        BUILD.main(_cohort_flags(url, cohort_path, "--flow-schedule", "sqrt_tau", "--flow-steps", "4"))
        flags = ["--policy", "smolvla", "--model", str(checkpoint), "--cohort", str(cohort_path), "--group-size", "3"]
        flags += ["--seed", "11"]
        assert COLLECT.main([*flags, "--sim-endpoints", url, "--device", "cpu", "--store", str(store.root)]) == 0
    cohort = read_cohort(cohort_path)
    config = SmolVLAConfig.from_pretrained(checkpoint)
    fingerprints = build_libero_fingerprints(config, checkpoint)
    groups = group_rollouts(store)
    assert [len(members) for members in groups] == [3, 3]
    for members, spec in zip(groups, cohort.episodes, strict=True):
        assert {member.initial_state_digest for member in members} == {spec.expected_initial_state_digest}
        first_noise = []
        for member in members:
            assert member.provenance["embodiment_adapter"] == libero_embodiment(config)
            assert member.provenance["settings"]["sampling"] == cohort.settings.sampling
            assert member.provenance["inference"]["batch_size"] == 8
            assert member.provenance["inference"]["instruction_length"] == config.tokenizer_max_length
            for decision in member.decisions:
                assert decision.output.trace_kind == "flow_sde" and decision.output.fingerprints == fingerprints
                assert len(decision.output.action_chunk[0]) == LIBERO_BACKEND.action_spec.dim
            first_noise.append(read_flow_trace(member.decisions[0].output.flow_trace, store.tensors).states[0, 0])
        assert all(not torch.equal(a, b) for i, a in enumerate(first_noise) for b in first_noise[i + 1 :])
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["episodes"] == 6 and summary["embodiment_adapter"] == libero_embodiment(config)


def test_collect_rollouts_seeds_smolvla_s_noise_with_seed(monkeypatch, tmp_path):
    monkeypatch.setattr(policy_loading, "load_smolvla_tokenizer", CharacterTokenizer)
    checkpoint = save_tiny_libero_smolvla(tmp_path / "smolvla")
    flags = ["--policy", "smolvla", "--model", str(checkpoint), "--device", "cpu", "--sim-endpoints", "http://h:1"]
    flags += ["--flow-schedule", "zero", "--executed-steps", "1", "--scene-split", "libero_object"]
    for seed in (0, 7):
        args = COLLECT.parse_args([*flags, "--seed", str(seed), "--store", str(tmp_path / f"store-{seed}")])
        policy_class = COLLECT._resolve_policy_class(args, COLLECT._resolve_backend(args, None))
        sampling = COLLECT._rollout_settings(args, None).sampling
        _, worker = COLLECT._policy(args, policy_class, TrajectoryStore(args.store), sampling)
        assert worker.resolve_draw_seed(sampling) == seed


def test_a_schedule_without_steps_takes_the_policy_s_native_step_count(tmp_path):
    """--flow-schedule zero with no --flow-steps runs the checkpoint's own sampler: its config's num_steps, read before
    any weight loads, not FlowSdeSchedule's default. Another Hub id than the release is named as one."""
    checkpoint = save_tiny_libero_smolvla(tmp_path / "smolvla", num_steps=6)
    task = ["--task", "pick_up_the_milk", "--horizon", "4", "--scene-split", "libero_object", "--seed", "0"]
    run = ["--policy", "smolvla", "--executed-steps", "1", "--flow-schedule", "zero", *task, "--sim-endpoints", "x"]

    def sampling(model, *extra):
        args = COLLECT.parse_args([*run, "--model", model, *extra, "--store", str(tmp_path / "s")])
        return COLLECT._rollout_settings(args, None).sampling

    assert sampling(str(checkpoint)) == build_flow_sampling(FlowSdeSchedule("zero", 0.0, 6))
    assert sampling(str(checkpoint), "--flow-steps", "3") == build_flow_sampling(FlowSdeSchedule("zero", 0.0, 3))
    with pytest.raises(SystemExit, match="neither the release's Hub id"):
        sampling("org/another-policy")


# The flags a SmolVLA --task run needs besides the one each case changes.
_SMOLVLA = (
    "--policy",
    "smolvla",
    "--flow-schedule",
    "zero",
    "--flow-steps",
    "10",
    "--executed-steps",
    "1",
    "--seed",
    "0",
)


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ((*_SMOLVLA, "--temperature", "0"), "drop --temperature"),
        ((*_SMOLVLA, "--gem4-bounds", "bounds.json"), "drop --gem4-bounds"),
        ((*_SMOLVLA, "--gem4-scene-camera", "agentview"), "give --policy gem4"),
        ((*_SMOLVLA, "--flow-scale", "0.4"), "scale 0.0"),
        ((*_SMOLVLA, "--scene-split", "target"), "no binding to halo-robocasa"),
        (("--policy", "smolvla", "--executed-steps", "1", "--seed", "0"), "samples under --flow-schedule; give it"),
        (("--policy", "smolvla", "--executed-steps", "1", "--flow-scale", "0.4"), "give it too"),
        (("--policy", "smolvla", "--flow-schedule", "sqrt_tau", "--flow-steps", "4"), "give them"),
        (_SMOLVLA[:-2], "draws each decision's noise from --seed"),
        (("--policy", "gem4", "--flow-schedule", "sqrt_tau", "--scene-split", "target"), "give --policy one of"),
    ],
)
def test_collect_rollouts_refuses_what_a_smolvla_run_cannot_honour_before_loading(tmp_path, extra, match):
    task = ["--task", "pick_up_the_milk", "--horizon", "4", "--scene-split", "libero_object"]
    flags = [*task, "--model", "unloaded", "--sim-endpoints", "http://127.0.0.1:1", "--store", str(tmp_path / "s")]
    with pytest.raises(SystemExit, match=match):
        COLLECT.main([*flags, *extra])


def _libero_cohort(sampling: dict, executed_steps: int | None = 1):
    """The fake RoboCasa cohort's episode moved onto LIBERO-Object and the fake LIBERO server, frozen with
    ``sampling``."""
    cohort = build_fake_cohort([0], cameras=LIBERO_CAMERAS, side=SIZE)
    return dataclasses.replace(
        cohort,
        simulator=LIBERO_FAKE_IDENTITY,
        settings=EvaluationSettings(executed_steps=executed_steps, sampling=sampling),
        episodes=tuple(dataclasses.replace(spec, scene_split="libero_object") for spec in cohort.episodes),
    )


def test_collect_rollouts_refuses_a_cohort_frozen_for_another_sampler_or_simulator(tmp_path):
    flags = ["--model", "unloaded", "--sim-endpoints", "http://127.0.0.1:1", "--store", str(tmp_path / "s")]
    refused = [
        ("smolvla", _libero_cohort({"temperature": 0.0}), (), "cannot sample with"),
        ("smolvla", _libero_cohort(build_flow_sampling(SDE), executed_steps=None), (), "give them"),
        (
            "smolvla",
            _libero_cohort(build_flow_sampling(SDE)),
            ("--flow-schedule", "zero", "--flow-steps", "10"),
            "would run it otherwise",
        ),
        ("smolvla", build_fake_cohort([0], cameras=LIBERO_CAMERAS, side=SIZE), (), "no binding to halo-robocasa"),
        ("gem4", _libero_cohort(build_flow_sampling(SDE)), (), "samples otherwise"),
        (
            "gem4",
            dataclasses.replace(_libero_cohort({"temperature": 0.0}), simulator=ROBOCASA_FAKE_IDENTITY),
            (),
            "frozen against, does not serve",
        ),
        ("gem4", dataclasses.replace(_libero_cohort({"temperature": 0.0}), simulator={"other": {}}), (), "names none"),
        (
            "gem4",
            dataclasses.replace(
                _libero_cohort({"temperature": 0.0}), simulator={**LIBERO_FAKE_IDENTITY, **ROBOCASA_FAKE_IDENTITY}
            ),
            (),
            "names \\['halo-robocasa', 'halo-libero'\\]",
        ),
    ]
    for index, (policy, cohort, extra, match) in enumerate(refused):
        path = write_cohort(cohort, tmp_path / f"cohort-{index}.json")
        with pytest.raises(SystemExit, match=match):
            COLLECT.main(["--policy", policy, "--cohort", str(path), *extra, *flags])
    flow_on_robocasa = dataclasses.replace(
        build_fake_cohort([0], cameras=LIBERO_CAMERAS, side=SIZE),
        settings=EvaluationSettings(executed_steps=1, sampling=build_flow_sampling(SDE)),
    )
    with pytest.raises(SystemExit, match="samples otherwise"):
        COLLECT.main(
            ["--policy", "gem4", "--cohort", str(write_cohort(flow_on_robocasa, tmp_path / "f.json")), *flags]
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
