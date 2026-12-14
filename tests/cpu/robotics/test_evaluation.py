"""Cohorts freeze the simulator's identity, its native horizons (an override marked as one), the scene and start state
each seed resolves to and the decision settings under one digest, and a cohort frozen before the start state was
pinned still reads; a run on another simulator or kitchen, with other settings or through mixed embodiment adapters
is refused; metrics count each outcome; the report is titled with the cohort and carries its simulator and each run's
adapter."""

import asyncio
import dataclasses
import json
import sys

import aiohttp
import pytest

from halo.robotics.artifacts import ImageStore, TrajectoryStore
from halo.robotics.evaluation.cohorts import (
    EvaluationCohort,
    EvaluationSettings,
    TaskHorizon,
    build_cohort,
    read_cohort,
    write_cohort,
)
from halo.robotics.evaluation.metrics import cohort_metrics
from halo.robotics.evaluation.report import write_report
from halo.robotics.robocasa import ROBOCASA_BACKEND, ROBOCASA_SCENE_IDS
from halo.robotics.rollouts.episode_runner import RolloutSettings
from halo.robotics.schema import EpisodeSpec, FeedbackEvent, Termination
from halo.robotics.simulation.client import SimulatorClient
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.robot_episodes import CAMERAS, build_policy_rollout
from tests.common.simulator_servers import LIBERO, LIBERO_FAKE_IDENTITY, ROBOCASA_FAKE

FAKE_IDENTITY = json.loads((ROBOCASA_FAKE.wire_fixtures / "server_identity.json").read_text())["identity"]
OTHER_COMMIT = "1" * 40
SETTINGS = EvaluationSettings(executed_steps=2, sampling={"temperature": 0.0})
BUILD_SCRIPT = load_script_module("scripts/robocasa/build_cohort.py")
COLLECT_SCRIPT = load_script_module("scripts/robocasa/collect_rollouts.py")
REPORT_SCRIPT = load_script_module("scripts/robocasa/report_evaluation.py")


def _frozen(episodes_per_task=2) -> EvaluationCohort:
    """A cohort as build_cohort freezes one, without a server."""
    return EvaluationCohort(
        name="eval",
        simulator=FAKE_IDENTITY,
        horizons={"CloseFridge": TaskHorizon(10, "native", 10)},
        settings=SETTINGS,
        episodes=tuple(
            EpisodeSpec(
                f"eval-CloseFridge-target-seed{seed}",
                "CloseFridge",
                "target",
                seed,
                10,
                CAMERAS,
                8,
                6,
                expected_scene={"layout_id": seed + 11, "style_id": 30},
            )
            for seed in range(7, 7 + episodes_per_task)
        ),
    )


def _build_kwargs(**overrides):
    return {
        "scene_split": "target",
        "episodes_per_task": 2,
        "first_seed": 7,
        "cameras": ("robot0_agentview_left", "robot0_eye_in_hand"),
        "image_size": 4,
        "settings": SETTINGS,
        "scene_ids": ROBOCASA_SCENE_IDS,
        **overrides,
    }


def _build(tmp_path, tasks=("CloseFridge",), **overrides) -> EvaluationCohort:
    async def run():
        async with SimulatorWorkerPool(
            ImageStore(tmp_path / "frames"), backend=ROBOCASA_BACKEND, launch=ROBOCASA_FAKE.launch()
        ) as pool:
            return await build_cohort(pool, "eval", tasks, **_build_kwargs(**overrides))

    return asyncio.run(run())


def test_a_cohort_freezes_the_simulator_its_horizons_scenes_and_settings(tmp_path):
    cohort = _build(tmp_path, ("CloseFridge", "OpenDrawer"), horizon_overrides={"OpenDrawer": 9})
    assert cohort.simulator == FAKE_IDENTITY and cohort.settings == SETTINGS
    assert cohort.horizons == {
        "CloseFridge": TaskHorizon(6, "native", 6),
        "OpenDrawer": TaskHorizon(9, "override", 750),
    }
    # The fake draws layout seed % 50 + 11 and style 30.
    assert [(s.episode_id, s.horizon, s.expected_scene) for s in cohort.episodes] == [
        ("eval-CloseFridge-target-seed7", 6, {"layout_id": 18, "style_id": 30}),
        ("eval-CloseFridge-target-seed8", 6, {"layout_id": 19, "style_id": 30}),
        ("eval-OpenDrawer-target-seed7", 9, {"layout_id": 18, "style_id": 30}),
        ("eval-OpenDrawer-target-seed8", 9, {"layout_id": 19, "style_id": 30}),
    ]


def test_a_task_needs_a_native_horizon_or_an_override_for_itself(tmp_path):
    async def run():
        async with SimulatorWorkerPool(
            ImageStore(tmp_path), backend=ROBOCASA_BACKEND, launch=ROBOCASA_FAKE.launch()
        ) as pool:
            with pytest.raises(ValueError, match="no native horizon for \\['TurnOnStove'\\]"):
                await build_cohort(pool, "eval", ["CloseFridge", "TurnOnStove"], **_build_kwargs())
            with pytest.raises(ValueError, match="\\['OpenDrawer'\\] that the cohort does not run"):
                await build_cohort(pool, "eval", ["CloseFridge"], **_build_kwargs(horizon_overrides={"OpenDrawer": 9}))
            cohort = await build_cohort(
                pool, "eval", ["TurnOnStove"], **_build_kwargs(horizon_overrides={"TurnOnStove": 450})
            )
            assert cohort.horizons == {"TurnOnStove": TaskHorizon(450, "override", None)}

    asyncio.run(run())


@pytest.mark.parametrize(
    "edit",
    [
        lambda data: data["simulator"]["robocasa"].update(commit=OTHER_COMMIT),
        lambda data: data["episodes"][0]["expected_scene"].update(layout_id=99),
        lambda data: data["settings"].update(executed_steps=8),
        lambda data: data["settings"]["sampling"].update(temperature=1.0),
        lambda data: data["horizons"]["CloseFridge"].update(source="override"),
        lambda data: data.update(name="representative"),
        lambda data: data["episodes"][0].update(expected_initial_state_digest="0" * 64),
    ],
    ids=["simulator", "scene", "executed_steps", "sampling", "horizon_source", "name", "start_state"],
)
def test_every_frozen_fact_is_under_the_digest(tmp_path, edit):
    path = write_cohort(_frozen(), tmp_path / "cohort.json")
    assert read_cohort(path) == _frozen()
    payload = json.loads(path.read_text())
    edit(payload["cohort"]["data"])
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="was edited"):
        read_cohort(path)


def test_a_cohort_pins_the_state_each_seed_starts_from(tmp_path):
    cohort = _build(tmp_path, ("CloseFridge", "OpenDrawer"))

    async def starts():
        async with SimulatorWorkerPool(
            ImageStore(tmp_path), backend=ROBOCASA_BACKEND, launch=ROBOCASA_FAKE.launch()
        ) as pool:
            return await asyncio.gather(
                *(
                    pool.run_episode(spec, lambda _client, session: asyncio.sleep(0, session.initial_state_digest))
                    for spec in cohort.episodes
                )
            )

    pinned = [spec.expected_initial_state_digest for spec in cohort.episodes]
    assert pinned == asyncio.run(starts())
    assert len(set(pinned[:2])) == 2, "two seeds of one task pinned one start"
    path = write_cohort(cohort, tmp_path / "cohort.json")
    assert read_cohort(path) == cohort
    payload = json.loads(path.read_text())
    payload["cohort"]["data"]["episodes"][1]["expected_initial_state_digest"] = pinned[0]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="was edited"):
        read_cohort(path)


def test_a_cohort_frozen_before_the_start_state_was_pinned_reads_and_rewrites_unchanged(tmp_path):
    """The RoboCasa 1.0.1 diagnostic cohort as build_cohort.py froze it under schema 1.2: its digest covers the
    re-encoded record, so a field the reader writes for it, even a null one, would refuse it as edited."""
    frozen = REPO_ROOT / "tests" / "common" / "robocasa_diagnostic_cohort_1_2.json"
    cohort = read_cohort(frozen)
    assert cohort.digest == json.loads(frozen.read_text())["digest"]
    assert len(cohort.episodes) == 10 and {spec.expected_initial_state_digest for spec in cohort.episodes} == {None}
    assert write_cohort(cohort, tmp_path / "rewritten.json").read_bytes() == frozen.read_bytes()


def test_a_cohort_that_froze_nothing_is_refused(tmp_path):
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"name": "eval", "digest": "0" * 64, "episodes": []}))
    with pytest.raises(ValueError, match="holds no frozen cohort"):
        read_cohort(legacy)
    cohort = _frozen()
    with pytest.raises(ValueError, match="names no simulator identity"):
        dataclasses.replace(cohort, simulator={})
    unpinned = (dataclasses.replace(cohort.episodes[0], expected_scene=None), *cohort.episodes[1:])
    with pytest.raises(ValueError, match="pin no resolved scene"):
        dataclasses.replace(cohort, episodes=unpinned)
    longer = (dataclasses.replace(cohort.episodes[0], horizon=11), *cohort.episodes[1:])
    with pytest.raises(ValueError, match="another horizon than their task's"):
        dataclasses.replace(cohort, episodes=longer)
    with pytest.raises(ValueError, match="not the registry's"):
        TaskHorizon(900, "native", 750)


def test_a_run_refuses_another_simulator_and_another_kitchen(tmp_path):
    cohort = _build(tmp_path)

    async def first_scene(launch):
        pool = SimulatorWorkerPool(
            ImageStore(tmp_path), backend=ROBOCASA_BACKEND, launch=launch, simulator_identity=cohort.simulator
        )
        async with pool:
            return await pool.run_episode(cohort.episodes[0], lambda _client, session: asyncio.sleep(0, session.scene))

    assert asyncio.run(first_scene(ROBOCASA_FAKE.launch()))["layout_id"] == 18
    with pytest.raises(RuntimeError, match="runs the simulator .* not the .* this run requires"):
        asyncio.run(first_scene(ROBOCASA_FAKE.launch("--robocasa-commit", OTHER_COMMIT)))

    async def start_elsewhere(url):
        async with aiohttp.ClientSession() as http:
            client = SimulatorClient(url, http, ImageStore(tmp_path), backend=ROBOCASA_BACKEND)
            with pytest.raises(RuntimeError, match="resolved the scene \\{'layout_id': 19, 'style_id': 30\\}"):
                await client.start(cohort.episodes[0], session_id="refused")
            return await client.health()

    with ROBOCASA_FAKE.running("--layout-shift", "1") as url:
        assert asyncio.run(start_elsewhere(url))["sessions"] == 0, "the refused session was left open"


def _collect_args(*flags):
    return COLLECT_SCRIPT.parse_args(["--model", "m", "--store", "s", "--sim-endpoints", "http://unused", *flags])


def test_collect_rollouts_holds_its_servers_to_the_cohorts_simulator(tmp_path):
    def identity(url):
        async def run():
            args = _collect_args("--policy", "gem4", "--sim-endpoints", url)
            async with COLLECT_SCRIPT._simulator_pool(args, ImageStore(tmp_path), _frozen()) as pool:
                return pool.require_server_info()["identity"]

        return asyncio.run(run())

    with ROBOCASA_FAKE.running() as same, ROBOCASA_FAKE.running("--robocasa-commit", OTHER_COMMIT) as other:
        assert identity(same) == FAKE_IDENTITY
        with pytest.raises(RuntimeError, match="runs the simulator"):
            identity(other)


def test_collect_rollouts_runs_a_cohort_with_its_frozen_settings():
    cohort = _frozen()

    def settings(*flags, policy="gem4", frozen=cohort):
        return COLLECT_SCRIPT._rollout_settings(_collect_args("--policy", policy, *flags), frozen)

    assert settings() == RolloutSettings(sampling={"temperature": 0.0}, executed_steps=2)
    assert settings("--executed-steps", "2", "--temperature", "0") == settings()
    assert settings(policy="chat").sampling == {"temperature": 0.0, "max_new_tokens": 512}
    with pytest.raises(SystemExit, match="--temperature 1.0 would run it otherwise"):
        settings("--temperature", "1")
    with pytest.raises(SystemExit, match="--executed-steps 8 would run it otherwise"):
        settings("--executed-steps", "8")
    assert settings("--executed-steps", "8", frozen=None) == RolloutSettings(executed_steps=8)


def test_build_cohort_freezes_one_against_running_servers(tmp_path, capsys):
    out = tmp_path / "cohort.json"
    flags = ["--name", "diag", "--tasks", "CloseFridge", "--episodes-per-task", "1", "--first-seed", "0"]
    flags += ["--image-size", "4", "--executed-steps", "8", "--temperature", "0", "--out", str(out)]
    with ROBOCASA_FAKE.running() as url:
        assert BUILD_SCRIPT.main([*flags, "--sim-endpoints", url]) == 0
        with pytest.raises(SystemExit):
            BUILD_SCRIPT.main([*flags, "--sim-endpoints", url, "--sim-python", sys.executable])
    cohort = read_cohort(out)
    assert cohort.simulator == FAKE_IDENTITY
    assert cohort.settings == EvaluationSettings(executed_steps=8, sampling={"temperature": 0.0})
    assert [(s.episode_id, s.horizon, s.expected_scene) for s in cohort.episodes] == [
        ("diag-CloseFridge-target-seed0", 6, {"layout_id": 11, "style_id": 30})
    ]
    assert json.loads(capsys.readouterr().out)["digest"] == cohort.digest


def _without_feedback(trajectory):
    decisions = tuple(dataclasses.replace(d, feedback_indices=()) for d in trajectory.decisions)
    return dataclasses.replace(trajectory, decisions=decisions, feedback=())


def _recorded(simulator=FAKE_IDENTITY, executed_steps=2, temperature=0.0):
    sampling = {"temperature": temperature, "max_new_tokens": 512}
    return {"simulator": simulator, "settings": {"sampling": sampling, "executed_steps": executed_steps}}


def _rollouts(tmp_path, cohort):
    store = ImageStore(tmp_path / "images")
    success = build_policy_rollout(store, steps=4, chunk=2, success=True)
    failure = build_policy_rollout(store, steps=4, chunk=2, success=False)
    corrected = dataclasses.replace(failure, feedback=success.feedback)
    return [
        dataclasses.replace(_without_feedback(success), episode=cohort.episodes[0], provenance=_recorded()),
        dataclasses.replace(corrected, episode=cohort.episodes[1], provenance=_recorded()),
    ]


def test_a_four_suite_cohort_replays_only_on_the_matching_libero90_release(tmp_path, monkeypatch):
    old = {"source_sha256": "eef8bfb3f0a69ec41ba65cee60f88f5c4c0bd785621f6b5a40dccfda0cb2ce6b"}
    new = {"source_sha256": "7c53e56a4b74e8014fe4815ba49b5d8c5ee81755a792d8384924eabf2c1afe93"}
    frozen = {**LIBERO_FAKE_IDENTITY, "halo-libero": old}
    current = {**frozen, "halo-libero": new}
    specs = tuple(LIBERO.episode(seed=seed, horizon=280, expected_scene={"init_state_id": seed}) for seed in (0, 1))
    cohort = EvaluationCohort("object", frozen, {specs[0].task: TaskHorizon(280, "native", 280)}, SETTINGS, specs)
    cohort = read_cohort(write_cohort(cohort, tmp_path / "object.json"))
    args = COLLECT_SCRIPT.parse_args(
        ["--policy", "gem4", "--model", "unused", "--store", str(tmp_path), "--sim-endpoints", "http://unused"]
    )

    async def collect_identity(identity):
        async def server_info(_client):
            return {"name": "halo-libero", "protocol_version": "1.1", "identity": identity}

        monkeypatch.setattr(SimulatorClient, "server_info", server_info)
        async with COLLECT_SCRIPT._simulator_pool(args, ImageStore(tmp_path), cohort) as pool:
            return pool.require_server_info()["identity"]

    assert asyncio.run(collect_identity(frozen)) == frozen
    assert asyncio.run(collect_identity(current)) == current
    rollouts = [dataclasses.replace(t, provenance=_recorded(current)) for t in _rollouts(tmp_path, cohort)]
    original = [dataclasses.replace(t, provenance=_recorded(frozen)) for t in rollouts]
    with pytest.raises(ValueError, match="separate run"):
        cohort_metrics(cohort, [original[0], rollouts[1]])
    runs = {"original": (cohort_metrics(cohort, original), {}), "current": (cohort_metrics(cohort, rollouts), {})}
    json_path, markdown_path = write_report(cohort, runs, tmp_path / "report")
    report = json.loads(json_path.read_text())
    assert report["cohort"]["simulator"] == frozen
    assert report["runs"]["original"]["run"]["simulator"] == frozen
    assert report["runs"]["current"]["run"]["simulator"] == current
    assert "| simulator revision | cohort pin | halo-libero source_sha256 7c53e56a4b74 |" in markdown_path.read_text()
    for different in (
        {**current, "libero-assets": {"sha256": "0" * 64}},
        {**current, "halo-libero": {"source_sha256": "0" * 64}},
    ):
        with pytest.raises(RuntimeError, match="runs the simulator"):
            asyncio.run(collect_identity(different))
        with pytest.raises(ValueError, match="record another simulator"):
            cohort_metrics(cohort, [dataclasses.replace(t, provenance=_recorded(different)) for t in rollouts])
    mixed = (specs[0], dataclasses.replace(specs[1], scene_split="libero_90"))
    assert dataclasses.replace(cohort, episodes=mixed).compatible_simulator is None


def test_metrics_count_each_outcome(tmp_path):
    cohort = _frozen()
    metrics = cohort_metrics(cohort, _rollouts(tmp_path, cohort))
    assert metrics.episodes == 2 and metrics.successes == 1 and metrics.success_rate == 0.5
    assert metrics.corrected_episodes == 1
    assert metrics.success_rate_after_correction == 0.0 and metrics.success_rate_without_correction == 1.0
    assert metrics.valid_output_rate == 1.0 and metrics.mean_steps_to_success == 4.0
    assert metrics.feedback_events_per_episode == 0.5 and metrics.privileged_feedback_events == 0
    assert metrics.terminations == {"horizon": 1, "success": 1}
    assert metrics.env_steps == 8 and metrics.decisions == 4


def test_metrics_refuse_a_partial_or_mismatched_run(tmp_path):
    cohort = _frozen()
    rollouts = _rollouts(tmp_path, cohort)
    with pytest.raises(ValueError, match="missing"):
        cohort_metrics(cohort, rollouts[:1])
    other = dataclasses.replace(rollouts[1], episode=dataclasses.replace(cohort.episodes[1], horizon=9))
    with pytest.raises(ValueError, match="ran other specs"):
        cohort_metrics(cohort, [rollouts[0], other])


@pytest.mark.parametrize(
    ("provenance", "match"),
    [
        (
            _recorded(simulator={**FAKE_IDENTITY, "robocasa": {"version": "1.0.1", "commit": OTHER_COMMIT}}),
            "simulator",
        ),
        ({"policy_id": "p"}, "simulator"),
        (_recorded(executed_steps=8), "other settings"),
        (_recorded(executed_steps=None), "other settings"),
        (_recorded(temperature=1.0), "other settings"),
        ({"simulator": FAKE_IDENTITY}, "other settings"),
        (
            {**_recorded(), "embodiment_adapter": {"adapter": "libero", "scene_orientation": "none"}},
            "embodiment adapter",
        ),
    ],
    ids=["other_commit", "no_record", "executed_steps", "whole_chunks", "temperature", "no_settings", "adapter"],
)
def test_metrics_refuse_rollouts_off_the_frozen_simulator_or_settings(tmp_path, provenance, match):
    cohort = _frozen()
    rollouts = _rollouts(tmp_path, cohort)
    with pytest.raises(ValueError, match=match):
        cohort_metrics(cohort, [rollouts[0], dataclasses.replace(rollouts[1], provenance=provenance)])


def test_privileged_feedback_is_counted(tmp_path):
    cohort = _frozen()
    rollouts = _rollouts(tmp_path, cohort)
    oracle = FeedbackEvent(0, "oracle", "offset", "move left", "oracle:x", 1, (1,), privileged=True)
    rollouts[1] = dataclasses.replace(rollouts[1], feedback=(oracle,))
    assert cohort_metrics(cohort, rollouts).privileged_feedback_events == 1


def test_report_is_titled_with_the_cohort_and_carries_its_simulator(tmp_path):
    cohort = _frozen()
    rollouts = _rollouts(tmp_path, cohort)
    plain = [_without_feedback(t) for t in rollouts]
    plain[1] = dataclasses.replace(plain[1], termination=Termination("horizon", 3))
    runs = {
        "feedback-off": (cohort_metrics(cohort, plain), {"feedback": "none"}),
        "feedback-on": (cohort_metrics(cohort, rollouts), {"feedback": "rule"}),
    }
    json_path, markdown_path = write_report(cohort, runs, tmp_path / "report")
    report = json.loads(json_path.read_text())
    assert report["cohort"]["name"] == "eval" and report["cohort"]["digest"] == cohort.digest
    assert report["cohort"]["simulator"] == FAKE_IDENTITY
    assert report["cohort"]["settings"] == {"executed_steps": 2, "sampling": {"temperature": 0.0}}
    assert report["cohort"]["horizons"] == {"CloseFridge": {"horizon": 10, "source": "native", "native_horizon": 10}}
    assert report["runs"]["feedback-on"]["metrics"]["corrected_episodes"] == 1
    lines = markdown_path.read_text().splitlines()
    assert lines[0] == "# Cohort `eval`"
    assert "robocasa 1.0.1 commit 000000000000" in lines[2] and "halo-robocasa source_sha256 ffffffffffff" in lines[2]
    assert "Each decision executes 2 actions" in lines[3]
    table = "\n".join(lines)
    assert "| success rate | 0.500 | 0.500 |" in table and "| success after a correction | n/a | 0.000 |" in table
    assert "| embodiment adapter | none | none |" in table and "| scenes | target | target |" in table
    assert report["cohort"]["scene_splits"] == ["target"]


@pytest.mark.parametrize(
    ("release_suite", "scenes"),
    [
        ("libero_object", "libero_spatial, release fine-tuned on libero_object (transfer)"),
        ("libero_spatial", "libero_spatial, release fine-tuned on libero_spatial (its own suite)"),
    ],
)
def test_report_labels_a_release_run_on_another_suite_s_scenes_a_transfer(tmp_path, release_suite, scenes):
    cohort = _frozen()
    cohort = dataclasses.replace(
        cohort, episodes=tuple(dataclasses.replace(spec, scene_split="libero_spatial") for spec in cohort.episodes)
    )
    adapter = {"adapter": "native_libero", "release_suite": release_suite}
    rollouts = [
        dataclasses.replace(t, episode=spec)
        for t, spec in zip(_rollouts(tmp_path, _frozen()), cohort.episodes, strict=True)
    ]
    runs = {"gem4": (cohort_metrics(cohort, rollouts), {"embodiment_adapter": adapter})}
    _, markdown_path = write_report(cohort, runs, tmp_path / "report")
    assert f"| scenes | {scenes} |" in markdown_path.read_text().splitlines()


def test_report_evaluation_records_and_shows_each_run_s_adapter_and_refuses_a_mixed_store(tmp_path):
    cohort = _frozen()
    cohort_path = write_cohort(cohort, tmp_path / "cohort.json")
    robocasa_row = {"adapter": "robocasa", "domain_id": 13, "scene_camera": "robot0_agentview_left"}
    libero = {"adapter": "libero", "domain_id": 11, "scene_orientation": "none"}

    def store(name, *adapters):
        rollouts = TrajectoryStore(tmp_path / name)
        for rollout, adapter in zip(_rollouts(rollouts.root, cohort), adapters, strict=True):
            provenance = {**rollout.provenance, "policy_id": f"gem4:{name}", "embodiment_adapter": adapter}
            rollouts.write(
                dataclasses.replace(rollout, trajectory_id=rollout.episode.episode_id, provenance=provenance)
            )
        return f"{name}={rollouts.root}"

    out = tmp_path / "report"
    runs = ["--run", store("robocasa-row", robocasa_row, robocasa_row), "--run", store("libero", libero, libero)]
    assert REPORT_SCRIPT.main(["--cohort", str(cohort_path), *runs, "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["runs"]["robocasa-row"]["run"]["simulator"] == FAKE_IDENTITY
    assert report["runs"]["robocasa-row"]["run"]["embodiment_adapter"] == robocasa_row
    assert report["runs"]["libero"]["run"]["embodiment_adapter"] == libero
    assert (
        "| embodiment adapter | robocasa (domain_id 13, scene_camera robot0_agentview_left) "
        "| libero (domain_id 11, scene_orientation none) |"
    ) in (out / "report.md").read_text().splitlines()
    mixed = ["--run", store("mixed", robocasa_row, libero)]
    with pytest.raises(ValueError, match="another embodiment adapter"):
        REPORT_SCRIPT.main(["--cohort", str(cohort_path), *mixed, "--out", str(tmp_path / "mixed-report")])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
