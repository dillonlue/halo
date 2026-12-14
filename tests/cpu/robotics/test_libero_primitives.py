"""LIBERO's primitive command dataset built on the fake halo-libero server: each state's primitives start from one
observation and differ in their actions, which are the executor's, and opposite moves keep each other; only completed
runs inside the demonstrated workspace and the Panda's joint margin are kept; and a primitive's rows carry its command
from its first step without sampling it, as the command family labels them."""

import json
from collections import Counter

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from halo.robotics.artifacts import TrajectoryStore, canonical_json
from halo.robotics.datasets.action_windows import build_split_windows
from halo.robotics.datasets.libero_primitives import (
    OPPOSITE_KINDS,
    ExecutedCommand,
    Workspace,
    build_primitive_commands,
    primitive_segment,
    primitive_states,
    resolve_infeasibility,
    select_balanced_primitives,
    select_training_primitives,
)
from halo.robotics.datasets.splits import read_split
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertConfig
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES
from halo.robotics.policies.libero_flow_family import build_libero_flow_expert_config
from halo.robotics.policies.libero_tool_commands import ToolCommand, render_tool_command_ids
from halo.robotics.policies.libero_tool_executor import ToolCommandExecution
from halo.robotics.schema import RobotObservation, to_json_dict
from tests.common.libero_primitives import CHUNK, build_fake_primitives
from tests.common.simulator_servers import LIBERO_FAKE
from tests.common.tiny_vlm_backbones import save_tiny_vlm_backbone

FAMILY = LIBERO_FLOW_FAMILIES["vlm_command"]
# The fake moves 0.01 a unit of action, so a move completes in about 22 steps; its rotation never settles.
STEP_CAP = 40
_INSTRUCTION = "pick up the milk and place it in the basket"


@pytest.fixture
def built(tmp_path, monkeypatch):
    """Two seeded starts and two replayed carry states, their primitives built on the fake."""
    with LIBERO_FAKE.running("--success-at", "0") as url:
        manifests = build_fake_primitives(
            tmp_path,
            url,
            monkeypatch,
            "--starts-per-task",
            "2",
            "--reach-states-per-task",
            "0",
            "--carry-states-per-task",
            "2",
            "--max-command-steps",
            str(STEP_CAP),
        )
    report = json.loads((tmp_path / "primitives" / "report.json").read_text())
    return TrajectoryStore(tmp_path / "primitives" / "store"), manifests, report


def test_a_state_s_primitives_share_its_observation_and_differ_in_their_executor_actions(built):
    """Every primitive of a state starts from the observation its snapshot restores, bit for bit, and runs its own
    command: no two of a state's primitives share their actions, a move's first action points its way along its axis,
    and the executor replayed on the recorded observations chooses the recorded actions, ending where the record
    does. A state keeps no gripper switch but the one that changes the gripper in force: a carry holds it closed, a
    start open."""
    store, manifests, report = built
    groups = primitive_states(list(read_split(store, manifests["primitives"])))
    assert report["states"]["restored"] == 4 and len(groups) >= 2
    assert {group[0].provenance["primitive"]["start"]["kind"] for group in groups.values()} == {"start", "carry"}
    for key, group in groups.items():
        starts = {canonical_json(to_json_dict(t.transitions[0].observation)) for t in group}
        assert len(starts) == 1, key
        assert len({tuple(t.transitions[s].executed_action for s in range(len(t.transitions))) for t in group}) == len(
            group
        )
        in_force = group[0].provenance["primitive"]["start"]["gripper_command"]
        assert in_force == (1.0 if key.split("/")[2] == "carry" else -1.0)
        assert {t.provenance["primitive"]["kind"] for t in group} & {"open", "close"} <= (
            {"open"} if in_force > 0 else {"close"}
        )
        for trajectory in group:
            record = trajectory.provenance["primitive"]
            command = primitive_segment(trajectory).command
            assert command == ToolCommand(**record["command"]) and record["outcome"] == "completed"
            if record["kind"].startswith("move_"):
                axis = "xyz".index(record["kind"][-1])
                assert np.sign(trajectory.transitions[0].executed_action[axis]) == (
                    1 if record["kind"][-2] == "+" else -1
                )
            observations = [t.observation for t in trajectory.transitions] + [trajectory.final_observation]
            execution = ToolCommandExecution(
                command, observations[0].state, gripper_command=in_force, chunk_steps=CHUNK, max_steps=STEP_CAP
            )
            replayed = [execution.next_action(observation) for observation in observations]
            assert replayed[:-1] == [t.executed_action for t in trajectory.transitions] and replayed[-1] is None


def test_the_build_drops_every_infeasible_run_and_keeps_moves_beside_their_opposites(built):
    """On the fake, whose rotation never settles, every turn reaches its step cap and is dropped with the reason; the
    store holds exactly the kept primitives, each completed, every move beside the one the other way from its state."""
    store, manifests, report = built
    trajectories = list(read_split(store, manifests["primitives"]))
    assert report["infeasible"]["by_reason"].get("step_cap", 0) >= 8
    assert report["infeasible"]["by_kind"]["turn_+z"] == report["run"]["by_kind"]["turn_+z"]
    assert len(trajectories) == report["kept"]["primitives"] == len(store.trajectory_ids()) > 0
    assert all(t.provenance["primitive"]["outcome"] == "completed" for t in trajectories)
    for group in primitive_states(trajectories).values():
        kinds = {t.provenance["primitive"]["kind"] for t in group}
        assert all(OPPOSITE_KINDS[kind] in kinds for kind in kinds if kind in OPPOSITE_KINDS)


def _executed(positions, *, joints=(0.0, -0.5, 0.0, -2.0, 0.0, 2.0, 0.5), outcome="completed"):
    observations = tuple(
        RobotObservation(
            t,
            (),
            {"robot0_eef_pos": tuple(position), "robot0_joint_pos": tuple(joints)},
            _INSTRUCTION,
        )
        for t, position in enumerate(positions)
    )
    return ExecutedCommand(
        observations, ((0.0,) * 7,) * (len(positions) - 1), (False,) * (len(positions) - 1), outcome
    )


@pytest.mark.parametrize(
    ("executed", "reason"),
    [
        pytest.param(_executed([(0, 0, 0.5), (0.1, 0, 0.5)]), None, id="feasible"),
        pytest.param(_executed([(0, 0, 0.5), (0.1, 0, 0.5)], outcome="step_cap"), "step_cap", id="step-cap"),
        pytest.param(_executed([(0, 0, 0.5)], outcome=None), "episode_ended", id="episode-ended"),
        pytest.param(_executed([(0, 0, 0.5), (0, 0, 0.05)]), "workspace", id="into-the-table"),
        pytest.param(_executed([(0, 0, 0.5), (0.4, 0, 0.5)]), "workspace", id="out-of-reach"),
        pytest.param(
            _executed([(0, 0, 0.5)], joints=(0.0, -0.5, 0.0, -0.1, 0.0, 2.0, 0.5)), "joint_limit", id="joint-limit"
        ),
    ],
)
def test_a_run_is_refused_unless_it_completes_inside_the_workspace_and_the_joint_margin(executed, reason):
    workspace = Workspace(low=(-0.2, -0.3, 0.1), high=(0.3, 0.3, 1.0))
    assert resolve_infeasibility(executed, workspace) == reason


def test_balance_keeps_a_move_or_turn_only_beside_its_opposite_and_every_gripper_switch():
    feasible = [("a", "move_+x"), ("a", "move_-x"), ("a", "move_+y"), ("a", "turn_-z"), ("a", "close"), ("b", "open")]
    assert select_balanced_primitives(feasible) == [("a", "close"), ("a", "move_+x"), ("a", "move_-x"), ("b", "open")]


def test_training_selection_balances_command_types_and_directions_over_shared_states():
    # There are surplus closes and translations; four states lack one side of their turn or a gripper.
    kinds = {str(i): {*OPPOSITE_KINDS, "open" if i < 6 else "close"} for i in range(18)}
    for i in (6, 7):
        kinds[str(i)].remove("turn_-z")
    for i in (8, 9):
        kinds[str(i)].remove("close")
    feasible = [(s, k) for s, ks in kinds.items() for k in ks]
    kept = select_training_primitives(feasible, seed=42)
    assert kept == select_training_primitives(reversed(feasible), seed=42)
    assert kept != select_training_primitives(feasible, seed=43)
    assert set(kept) <= set(feasible)
    assert Counter(k for _, k in kept) == {
        **{f"move_{sign}{axis}": 2 for sign in "+-" for axis in "xyz"},
        "turn_+z": 6,
        "turn_-z": 6,
        "open": 6,
        "close": 6,
    }
    for state in {s for s, _ in kept}:
        chosen = {k for s, k in kept if s == state}
        assert len(chosen) == 3 and len(chosen & {"open", "close"}) == 1
        assert all(OPPOSITE_KINDS[k] in chosen for k in chosen if k in OPPOSITE_KINDS)


def test_each_state_runs_both_ways_along_every_axis_each_size_equally_and_the_one_meaningful_gripper_switch():
    """Over four states, each move size falls on each axis once; both directions of an axis move the same length, a
    turn is about world z alone, and the gripper switch is the one that changes the gripper in force."""
    sizes = {axis: [] for axis in "xyz"}
    for index in range(4):
        commands = build_primitive_commands(_INSTRUCTION, gripper_command=1.0 if index % 2 else -1.0, index=index)
        assert set(commands) - set(OPPOSITE_KINDS) == ({"open"} if index % 2 else {"close"})
        for axis in "xyz":
            plus, minus = (commands[f"move_{sign}{axis}"].arguments["eef_position_delta"] for sign in "+-")
            assert plus == [-value for value in minus] and sum(value != 0 for value in plus) == 1
            sizes[axis].append(max(plus))
        turn = Rotation.from_euler("xyz", commands["turn_+z"].arguments["eef_rotation_delta_deg"], degrees=True)
        assert np.allclose(turn.as_rotvec()[:2], 0) and turn.as_rotvec()[2] > 0
    assert {axis: sorted(values) for axis, values in sizes.items()} == {
        axis: [0.02, 0.04, 0.06, 0.08] for axis in "xyz"
    }


def test_a_primitive_s_rows_carry_its_command_from_the_first_step_and_none_samples_it(built, tmp_path):
    """The command family's rows of the primitives' windows: each carries the span its primitive's command renders to,
    under the phase the primitive acts in, every one carried, and the first step of each primitive is among them."""
    store, manifests, _ = built
    backbone = save_tiny_vlm_backbone(tmp_path / "backbone", "mistral3")
    config = build_libero_flow_expert_config(CommandFlowExpertConfig, {"chunk_size": CHUNK, "hidden_size": 32})
    demonstrations = TrajectoryStore(tmp_path / "store")
    policy = FAMILY.build_policy(
        str(backbone),
        config,
        revision=None,
        attn_implementation="eager",
        dtype=torch.float32,
        device="cpu",
        demonstrations=read_split(demonstrations, manifests["train"]),
    )
    windows = build_split_windows(
        store, {"train": manifests["primitives"]}, policy_class=FAMILY.binding_class, chunk_len=CHUNK
    )["train"]
    rows = FAMILY.window_rows(policy, store, windows, stride=3)
    kept = [window for window in windows if window.step_index % 3 == 0]
    assert len(rows) == len(kept) and not any(row["span_sampled"] for row in rows)
    for window, row in zip(kept, rows, strict=True):
        segment = primitive_segment(store.read(window.trajectory_id))
        span = render_tool_command_ids(policy.adapter.processor, segment.command, chat_template_kwargs={})
        assert (row["span_ids"], row["phase"]) == (list(span), segment.phase)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
