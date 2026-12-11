"""Paired command sensitivity through check_command_following.py, on primitives built on the fake halo-libero server and
a tiny Ministral 3 command expert: an expert that reads the span puts two commands' features, velocities, chunks and
simulated runs apart, one blind to it puts them nowhere apart at any level, and the preregistered report the check
writes without primitives is the same bytes beside the sensitivity."""

import json
import math
from itertools import groupby

import pytest
import torch

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.libero_primitives import primitive_states
from halo.robotics.datasets.splits import read_split, write_split_manifests
from halo.robotics.evaluation.command_following import COMMAND_SWAPS
from halo.robotics.policies.libero_flow_families import resolve_libero_flow_family
from halo.robotics.policies.vlm_conditioning.commands import CommandConditioningAdapter
from tests.common.libero_primitives import build_fake_primitives
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO_FAKE
from tests.common.tiny_vlm_backbones import blind_to_spans, save_tiny_command_flow_expert

FOLLOWING = load_script_module("scripts/robocasa/check_command_following.py")
# The keys of the report the check wrote before the sensitivity, in their order.
PREREGISTERED_KEYS = [
    "model",
    "fingerprints",
    "manifests",
    "subgoal_report",
    "excluded_demonstrations",
    "windows",
    "settings",
    "bars_sha256",
    "alignment",
    "swaps",
    "passed",
]


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    """The check's report without primitives and with them offline, and the sensitivity it reports beside the fake of
    an expert that reads the span and of the same expert blind to it."""
    root = tmp_path_factory.mktemp("sensitivity")
    expert = save_tiny_command_flow_expert(root / "expert", "mistral3", command_features=True)
    bars = {name: {"min_response": 0.0, "max_true_rate": 1.0} for name in COMMAND_SWAPS}
    (root / "bars.json").write_text(json.dumps(bars))
    with pytest.MonkeyPatch.context() as monkeypatch, LIBERO_FAKE.running("--success-at", "0") as url:
        manifests = build_fake_primitives(
            root,
            url,
            monkeypatch,
            "--starts-per-task",
            "1",
            "--reach-states-per-task",
            "0",
            "--carry-states-per-task",
            "1",
            "--max-command-steps",
            "28",
        )
        # One validation demonstration keeps the greedy span decodes of the alignment metrics few.
        store = TrajectoryStore(root / "store")
        first = next(read_split(store, manifests["validation"])).trajectory_id
        write_split_manifests(store, {"validation": [first]}, root / "one", metadata={})
        flags = [
            "--model",
            str(expert),
            "--store",
            str(store.root),
            "--manifest",
            str(root / "one" / "validation.json"),
        ]
        flags += ["--no-exclude-flagged", "--bars", str(root / "bars.json"), "--decision-stride", "30"]
        flags += ["--device", "cpu"]
        primitives = ["--primitive-store", str(root / "primitives" / "store")]
        primitives += ["--primitive-manifest", str(manifests["primitives"])]
        assert FOLLOWING.main([*flags, "--out", str(root / "plain")]) == 0
        assert FOLLOWING.main([*flags, *primitives, "--out", str(root / "offline")]) == 0
        args = FOLLOWING.parse_args([*flags, *primitives, "--sim-endpoints", url, "--out", str(root / "unused")])
        family = resolve_libero_flow_family(expert)
        policy, _ = family.load(expert, device="cpu")
        physical_rows = []
        observe = family.observations(policy, device="cpu")

        def record(rows):
            physical_rows.extend(row for row in rows if "actions" not in row)
            return observe(rows)

        with monkeypatch.context() as patch:
            patch.setattr(family, "observations", lambda *args, **kwargs: record)
            reading = FOLLOWING._sensitivity(args, family, policy)
        monkeypatch.setattr(CommandConditioningAdapter, "encode", blind_to_spans(CommandConditioningAdapter.encode))
        args.sim_endpoints = ""
        numeric = FOLLOWING._sensitivity(args, family, policy)
        args.sim_endpoints = url
        with torch.no_grad():
            policy.expert.command_proj[-1].weight.zero_()
        blind = FOLLOWING._sensitivity(args, family, policy)
        primitive_store = TrajectoryStore(args.primitive_store)
        groups = list(primitive_states(list(read_split(primitive_store, manifests["primitives"]))).values())
        ids = [groups[0][0].trajectory_id, *(t.trajectory_id for t in groups[1])]
        write_split_manifests(primitive_store, {"validation": ids}, root / "mixed", metadata={})
        args.primitive_manifest = [root / "mixed/validation.json"]
        mixed = FOLLOWING._sensitivity(args, family, policy)
        write_split_manifests(primitive_store, {"validation": ids[:1]}, root / "single", metadata={})
        args.primitive_manifest = [root / "single/validation.json"]
        with pytest.raises(ValueError, match="at least two commands"):
            FOLLOWING._sensitivity(args, family, policy)
    plain, offline = ((root / name / "report.json").read_text() for name in ("plain", "offline"))
    return {
        "plain": plain,
        "offline": offline,
        "reading": reading,
        "numeric": numeric,
        "blind": blind,
        "mixed": mixed,
        "mixed_pairs": math.comb(len(groups[1]), 2),
        "physical_rows": physical_rows,
        "chunk_size": policy.config.chunk_size,
    }


def test_sensitivity_measures_only_the_paired_states_and_reports_the_skipped_singleton(reports):
    mixed = reports["mixed"]
    json.dumps(mixed, allow_nan=False)
    for measured in (mixed, mixed["physical"]):
        assert measured["states"] == measured["unpaired_states"] == 1
        assert measured["pairs"] == reports["mixed_pairs"] > 0


def test_physical_decisions_carry_the_restored_pose_and_steps_since_issue(reports):
    rows = reports["physical_rows"]
    assert any(row["command_state"] != row["state"] for row in rows)
    for _, group in groupby(rows, key=lambda row: tuple(row["span_ids"])):
        decisions = list(group)
        assert all(row["command_state"] == decisions[0]["state"] for row in decisions)
        assert [row["command_steps"] for row in decisions] == [
            i * reports["chunk_size"] for i in range(len(decisions))
        ]


def test_the_preregistered_report_is_the_same_bytes_beside_the_sensitivity(reports):
    """Without primitives the report holds what it held before the sensitivity, and with them it adds the sensitivity
    after every one of those, which keep their bytes; with no simulator the physical level is left out."""
    plain, offline = json.loads(reports["plain"]), json.loads(reports["offline"])
    assert list(plain) == PREREGISTERED_KEYS and list(offline) == [*PREREGISTERED_KEYS, "sensitivity"]
    assert offline.pop("sensitivity")["physical"] is None
    assert json.dumps(offline, indent=1) == reports["plain"]


def test_every_level_is_zero_for_an_expert_blind_to_the_command_and_not_for_one_that_reads_it(reports):
    """Reading the span, two commands on one state differ in the features the expert attends to, in its velocity at
    one noise and time, in the chunk it denoises and in where the simulated arm goes. Blind to it, the expert attends
    to the prompt alone, which a command never changes: every distance is exactly 0, and every command's chunk and run
    follow it as much as another command's do, but for rounding."""
    reading, blind = reports["reading"], reports["blind"]
    numeric = reports["numeric"]
    assert numeric["feature"]["distance"] == 0.0
    assert numeric["feature"]["command_projection_distance"] > 0.0 == blind["feature"]["command_projection_distance"]
    assert numeric["velocity"]["distance"] > 0.0
    assert reading["states"] == blind["states"] >= 2 and reading["pairs"] == blind["pairs"] > 0
    for level in ("feature", "velocity", "action"):
        assert reading[level]["distance"] > 0.0 == blind[level]["distance"], level
    assert reading["physical"]["displacement_distance_m"] > 0.0
    assert blind["physical"]["displacement_distance_m"] == blind["physical"]["turn_distance_deg"] == 0.0
    for agreement in (blind["action"]["agreement"], blind["physical"]["agreement"]):
        assert agreement and all(math.isclose(v["own"], v["paired"], abs_tol=1e-12) for v in agreement.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
