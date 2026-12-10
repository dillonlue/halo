"""A LIBERO demonstration's steps take their subgoal phase from the first gripper event one chunk ahead, carry while
closed, place after the last release and reach otherwise; each phase segment carries one command (the gripper call, or
the segment's world-frame displacement and a turn past 5 degrees) that its first decision samples; the checker flags a
close that holds or lifts nothing and a span past the bound, and draws each segment's first frames."""

import dataclasses
import json
import math
from typing import get_args
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.libero_demonstrations import LIBERO_BENCHMARK_TASKS, LIBERO_ENV_HORIZON, benchmark_language
from halo.robotics.datasets.libero_subgoals import (
    SINGLE_GRASP_PATTERN,
    SUBGOAL_REASONING,
    SubgoalPhase,
    build_subgoal_label_report,
    gripper_events,
    label_subgoal_phases,
    subgoal_reasoning,
    window_commands,
)
from halo.robotics.datasets.splits import write_split_manifests
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_CAMERAS, LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA
from halo.robotics.policies.libero_tool_commands import (
    LIBERO_TOOL_COMMAND_MAX_TOKENS,
    ToolCommand,
    render_tool_command_ids,
)
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.schema import EpisodeSpec, RobotObservation, RobotTrajectory, RobotTransition, Termination
from tests.common.models import MINISTRAL_3_3B, NESO_4B, PINNED_REVISIONS
from tests.common.repo import load_script_module
from tests.common.tokenizers import load_cached_processor

_CHECK = load_script_module("scripts/before_training/check_libero_subgoals.py")
_LOOKAHEAD = 4
_FRAME_SHAPE = (6, 8, 3)
_TASK = LIBERO_BENCHMARK_TASKS["libero_object"][7]
# One grasp: open 20 steps, closed 24, open 12; the close at step 20 and the open at step 44.
_ONE_GRASP = [-1] * 20 + [1] * 24 + [-1] * 12
_HELD_GAPS = [0.078] * 20 + [0.03] * 24 + [0.078] * 12
_LIFTING_HEIGHTS = [0.1] * 20 + [0.1 + 0.01 * k for k in range(24)] + [0.33] * 12


def _pointing_down(yaw_deg):
    """The rotation vector of a gripper pointing down (half a turn about x), then turned ``yaw_deg`` about world z."""
    half = math.radians(yaw_deg) / 2
    return (math.pi * math.cos(half), math.pi * math.sin(half), 0.0)


def _demonstration(
    images, trajectory_id, commands, *, gaps=None, heights=None, positions=None, yaws=None, rotations=None
):
    """A LIBERO demonstration of the milk task commanding the gripper ``commands``, the fingers ``gaps`` apart, the end
    effector at ``positions`` (or at ``heights`` above the origin), pointing down turned ``yaws`` degrees or at the
    rotation vectors ``rotations``; step t's scene frame holds the value t and its wrist frame 255 - t."""
    length = len(commands)
    gaps = gaps or [0.078] * length
    positions = positions or [(0.0, 0.0, height) for height in heights or [0.1] * length]
    rotations = rotations or [_pointing_down(yaw) for yaw in yaws or [0.0] * length]
    transitions = tuple(
        RobotTransition(
            step_index=t,
            observation=RobotObservation(
                step_index=t,
                images=(
                    images.put(np.full(_FRAME_SHAPE, t, dtype=np.uint8), LIBERO_SCENE_CAMERA),
                    images.put(np.full(_FRAME_SHAPE, 255 - t, dtype=np.uint8), LIBERO_WRIST_CAMERA),
                ),
                state={
                    "robot0_eef_pos": tuple(positions[t]),
                    "robot0_eef_axis_angle": rotations[t],
                    "robot0_gripper_qpos": (gaps[t] / 2, -gaps[t] / 2),
                },
                instruction=benchmark_language(_TASK),
            ),
            executed_action=(0.1, 0.0, -0.1, 0.0, 0.0, 0.0, float(commands[t])),
            success=t == length - 1,
            reward_terms={"task_success": float(t == length - 1)},
        )
        for t in range(length)
    )
    episode = EpisodeSpec(
        episode_id=trajectory_id,
        task=_TASK,
        scene_split="libero_object",
        seed=None,
        horizon=LIBERO_ENV_HORIZON,
        cameras=LIBERO_CAMERAS,
        image_height=_FRAME_SHAPE[0],
        image_width=_FRAME_SHAPE[1],
        scene={"suite": "libero_object", "task_id": 7, "init_state_id": None},
    )
    return RobotTrajectory(
        trajectory_id=trajectory_id,
        source="demonstration",
        episode=episode,
        action_spec=LIBERO_ACTION_SPEC,
        transitions=transitions,
        final_observation=None,
        termination=Termination(reason="demonstration_end", step_index=length - 1),
        success=True,
    )


def _steps(*runs):
    return tuple(phase for phase, start, stop in runs for _ in range(start, stop))


@pytest.mark.parametrize(
    ("commands", "runs"),
    [
        pytest.param(
            _ONE_GRASP,
            [("reach", 0, 17), ("grasp", 17, 21), ("carry", 21, 41), ("place", 41, 56)],
            id="one-grasp",
        ),
        pytest.param(
            [-1] * 10 + [1] * 6 + [-1] * 10 + [1] * 10 + [-1] * 6,
            [
                ("reach", 0, 7),
                ("grasp", 7, 11),
                ("carry", 11, 13),
                ("place", 13, 17),
                ("reach", 17, 23),
                ("grasp", 23, 27),
                ("carry", 27, 33),
                ("place", 33, 42),
            ],
            id="re-grasp",
        ),
        pytest.param([-1] * 10 + [1] * 10, [("reach", 0, 7), ("grasp", 7, 11), ("carry", 11, 20)], id="ends-closed"),
        pytest.param(
            [-1] * 10 + [1] * 6 + [-1] * 10 + [1] * 10,
            [
                ("reach", 0, 7),
                ("grasp", 7, 11),
                ("carry", 11, 13),
                ("place", 13, 17),
                ("reach", 17, 23),
                ("grasp", 23, 27),
                ("carry", 27, 36),
            ],
            id="re-grasp-ending-closed",
        ),
        pytest.param(
            [-1] * 4 + [1] * 8 + [-1] * 4,
            [("reach", 0, 1), ("grasp", 1, 5), ("carry", 5, 9), ("place", 9, 16)],
            id="close-one-past-the-first-chunk",
        ),
        pytest.param(
            [-1] * 6 + [1] * 9 + [-1],
            [("reach", 0, 3), ("grasp", 3, 7), ("carry", 7, 12), ("place", 12, 16)],
            id="open-on-the-last-step",
        ),
        pytest.param(
            [-1] * 6 + [1] * 2 + [-1] * 6,
            [("reach", 0, 3), ("grasp", 3, 7), ("place", 7, 14)],
            id="close-and-open-in-one-chunk",
        ),
    ],
)
def test_a_step_takes_its_phase_from_the_first_gripper_event_one_chunk_ahead(tmp_path, commands, runs):
    trajectory = _demonstration(TrajectoryStore(tmp_path).images, "demo", commands)
    phases = label_subgoal_phases(gripper_events(trajectory), lookahead=_LOOKAHEAD)
    assert phases == _steps(*runs)
    segments = build_subgoal_label_report(trajectory, lookahead=_LOOKAHEAD).segments
    assert [(s.phase, s.start, s.stop) for s in segments] == [tuple(run) for run in runs]


def test_gripper_events_list_the_switches_and_the_pattern(tmp_path):
    commands = [-1] * 10 + [1] * 6 + [-1] * 10 + [1] * 10 + [-1] * 6
    events = gripper_events(_demonstration(TrajectoryStore(tmp_path).images, "demo", commands))
    assert (events.closes, events.opens) == ((10, 26), (16, 36))
    assert events.pattern == (-1, 1, -1, 1, -1)
    started_closed = gripper_events(_demonstration(TrajectoryStore(tmp_path).images, "closed", [1] * 5 + [-1] * 5))
    assert (started_closed.closes, started_closed.opens, started_closed.pattern) == ((), (5,), (1, -1))


def test_gripper_events_refuse_another_action_spec_or_a_gripper_off_plus_minus_one(tmp_path):
    images = TrajectoryStore(tmp_path).images
    with pytest.raises(ValueError, match=r"commands the gripper \[0\.5\]"):
        gripper_events(_demonstration(images, "half", [-1, 0.5, 1]))
    other = dataclasses.replace(
        _demonstration(images, "other", [-1, 1]), action_spec=dataclasses.replace(LIBERO_ACTION_SPEC, name="arm_v2")
    )
    with pytest.raises(ValueError, match="acts under arm_v2"):
        gripper_events(other)
    with pytest.raises(ValueError, match="at least one step"):
        label_subgoal_phases(gripper_events(_demonstration(images, "demo", [-1, 1])), lookahead=0)


def test_each_segment_commands_its_gripper_call_or_its_world_frame_displacement(tmp_path):
    """Reach turns 4 degrees, under the threshold, and carry 10; the last segment moves to the last recorded step."""
    positions = [(0.01 * t, -0.005 * t, height) for t, height in enumerate(_LIFTING_HEIGHTS)]
    yaws = [0.0] * 10 + [4.0] * 20 + [14.0] * 26
    trajectory = _demonstration(TrajectoryStore(tmp_path).images, "demo", _ONE_GRASP, positions=positions, yaws=yaws)
    reach, grasp, carry, place = build_subgoal_label_report(trajectory, lookahead=_LOOKAHEAD).segments
    assert reach.command == ToolCommand(
        "The milk is the target; reaching it first.", "move_by", {"eef_position_delta": [0.17, -0.085, 0.0]}
    )
    assert grasp.command == ToolCommand("The gripper is at the milk; closing it.", "set_gripper", {"gripper": "close"})
    assert carry.command.reasoning == "The milk is held; carrying it to the basket."
    assert carry.command.arguments["eef_position_delta"] == pytest.approx([0.2, -0.1, 0.2], abs=1e-12)
    assert carry.command.arguments["eef_rotation_delta_deg"] == pytest.approx([0.0, 0.0, 10.0], abs=1e-12)
    assert place.command == ToolCommand(
        "The milk is over the basket; opening the gripper.", "set_gripper", {"gripper": "open"}
    )
    (closed,) = build_subgoal_label_report(
        _demonstration(TrajectoryStore(tmp_path).images, "closed", [-1] * 10 + [1] * 10, positions=positions[:20]),
        lookahead=_LOOKAHEAD,
    ).segments[2:]
    assert closed.command.arguments == {"eef_position_delta": [0.08, -0.04, 0.0]}


@pytest.mark.parametrize(("degrees", "turns"), [(5.0, False), (5.01, True)])
def test_a_move_turns_only_past_five_degrees(tmp_path, degrees, turns):
    """A turn about z from no rotation computes to exactly 5.0 degrees, which does not pass the threshold."""
    rotations = [(0.0, 0.0, 0.0)] * 10 + [(0.0, 0.0, math.radians(degrees))] * 46
    trajectory = _demonstration(TrajectoryStore(tmp_path).images, "demo", _ONE_GRASP, rotations=rotations)
    reach = build_subgoal_label_report(trajectory, lookahead=_LOOKAHEAD).segments[0]
    assert ("eef_rotation_delta_deg" in reach.command.arguments) is turns


def test_a_window_follows_its_segment_s_command_and_only_the_first_samples_it(tmp_path):
    report = build_subgoal_label_report(
        _demonstration(TrajectoryStore(tmp_path).images, "demo", _ONE_GRASP), lookahead=_LOOKAHEAD
    )
    reach, _, carry, place = (segment.command for segment in report.segments)
    # Stride 8: no decision falls in the grasp segment, steps 17 to 20.
    labels = window_commands(report.segments, range(0, 56, 8))
    assert labels == (
        (reach, True),
        (reach, False),
        (reach, False),
        (carry, True),
        (carry, False),
        (carry, False),
        (place, True),
    )
    with pytest.raises(ValueError, match="increasing"):
        window_commands(report.segments, [8, 8])
    with pytest.raises(ValueError, match="lies in no segment"):
        window_commands(report.segments, [56])


def test_every_libero_object_and_spatial_instruction_fills_each_phase_s_reasoning():
    spatial_top_drawer = benchmark_language(LIBERO_BENCHMARK_TASKS["libero_spatial"][4])
    assert subgoal_reasoning("grasp", spatial_top_drawer) == (
        "The gripper is at the black bowl in the top drawer of the wooden cabinet; closing it."
    )
    assert subgoal_reasoning("carry", spatial_top_drawer) == "The black bowl is held; carrying it to the plate."
    soup = benchmark_language(LIBERO_BENCHMARK_TASKS["libero_object"][0])
    assert subgoal_reasoning("place", soup) == "The alphabet soup is over the basket; opening the gripper."
    for suite, tasks in LIBERO_BENCHMARK_TASKS.items():
        for task in tasks:
            instruction = benchmark_language(task)
            whole_object = instruction.removeprefix("pick up the ").split(" and place it")[0]
            assert subgoal_reasoning("reach", instruction) == f"The {whole_object} is the target; reaching it first."
            head = "black bowl" if suite == "libero_spatial" else whole_object
            target = "plate" if suite == "libero_spatial" else "basket"
            assert subgoal_reasoning("carry", instruction) == f"The {head} is held; carrying it to the {target}."
    assert set(SUBGOAL_REASONING) == set(get_args(SubgoalPhase))
    with pytest.raises(ValueError, match="is no 'pick up the <object>"):
        subgoal_reasoning("reach", "open the middle drawer of the cabinet")


@pytest.mark.parametrize(
    ("model", "model_type", "longest"), [(MINISTRAL_3_3B, "mistral3", 87), (NESO_4B, "qwen3_5", 110)]
)
def test_the_longest_label_any_task_can_get_fits_the_span_bound(model, model_type, longest):
    """The longest reasoning with all six numbers at their widest; Neso-4B's template spends a token per digit."""
    processor = load_cached_processor(model, revision=PINNED_REVISIONS[model])
    kwargs = dict(VLM_CONDITIONING_FAMILIES[model_type].chat_template_kwargs)
    widest = {"eef_position_delta": [-0.1234] * 3, "eef_rotation_delta_deg": [-179.99] * 3}
    spans = [
        len(render_tool_command_ids(processor, ToolCommand(reasoning, "move_by", widest), chat_template_kwargs=kwargs))
        for tasks in LIBERO_BENCHMARK_TASKS.values()
        for task in tasks
        for reasoning in (subgoal_reasoning(phase, benchmark_language(task)) for phase in ("reach", "carry"))
    ]
    assert max(spans) == longest <= LIBERO_TOOL_COMMAND_MAX_TOKENS


def test_a_held_lifted_single_grasp_passes_and_a_quick_re_grasp_is_flagged(tmp_path):
    images = TrajectoryStore(tmp_path).images
    good = build_subgoal_label_report(
        _demonstration(images, "good", _ONE_GRASP, gaps=_HELD_GAPS, heights=_LIFTING_HEIGHTS), lookahead=_LOOKAHEAD
    )
    assert good.pattern == SINGLE_GRASP_PATTERN and good.problems == ()
    (grasp,) = good.grasps
    assert (grasp.close_step, grasp.closed_steps, grasp.holding_gap) == (20, 24, pytest.approx(0.03))
    assert grasp.rise == pytest.approx(0.23)
    # A close let go after 6 steps, then a second close at step 26 held and lifted for 20.
    regrasp = _demonstration(
        images,
        "regrasp",
        [-1] * 10 + [1] * 6 + [-1] * 10 + [1] * 20 + [-1] * 6,
        gaps=[0.078] * 26 + [0.03] * 20 + [0.078] * 6,
        heights=[0.1] * 26 + [0.1 + 0.01 * k for k in range(20)] + [0.29] * 6,
    )
    assert build_subgoal_label_report(regrasp, lookahead=_LOOKAHEAD).problems == (
        "gripper pattern (-1, 1, -1, 1, -1)",
        "the close at step 10 stays closed 6 steps, fewer than the 15 the holding check waits",
        "the close at step 10 lifts the end effector 0.0000 m before its release, below 0.02 m",
        "the carry at steps 11 to 12 is shorter than one 4-step chunk",
    )


def test_the_checker_flags_a_grasp_that_closed_on_nothing_and_a_carry_that_never_lifts(tmp_path, capsys):
    processor_spec = f"{MINISTRAL_3_3B}@{PINNED_REVISIONS[MINISTRAL_3_3B]}"
    load_cached_processor(MINISTRAL_3_3B, revision=PINNED_REVISIONS[MINISTRAL_3_3B])
    store = TrajectoryStore(tmp_path / "store")
    empty_gaps = [0.078] * 20 + [0.00235] * 24 + [0.078] * 12
    demonstrations = [
        _demonstration(store.images, "held", _ONE_GRASP, gaps=_HELD_GAPS, heights=_LIFTING_HEIGHTS),
        _demonstration(store.images, "empty", _ONE_GRASP, gaps=empty_gaps, heights=_LIFTING_HEIGHTS),
        _demonstration(store.images, "flat", _ONE_GRASP, gaps=_HELD_GAPS),
    ]
    for trajectory in demonstrations:
        store.write(trajectory)
    metadata = {"dataset": {"suite": "libero_object"}}
    write_split_manifests(store, {"train": ["empty", "flat", "held"]}, tmp_path / "manifests", metadata=metadata)
    out = tmp_path / "out"

    def argv(out):
        flags = ["--store", str(store.root), "--out", str(out), "--lookahead", str(_LOOKAHEAD), "--sample", "1"]
        return [str(tmp_path / "manifests" / "train.json"), *flags, "--processor", processor_spec]

    assert _CHECK.main(argv(out)) == 0

    checked = json.loads((out / "report.json").read_text())["manifests"]["libero_object/train"]
    assert checked["demonstrations"] == 3 and sorted(checked["labels"]) == ["empty", "flat", "held"]
    assert checked["flagged"] == ["empty", "flat"]
    assert checked["patterns"] == {"-1 +1 -1": 3}
    assert (checked["holding"]["empty"], checked["lift"]["flat"]) == (1, 1)
    assert checked["phases"]["grasp"]["commands"] == {"set_gripper close": 3}
    assert checked["phases"]["reach"]["commands"] == {"move_by": 3}
    spans = checked["spans"][processor_spec]
    # Twelve segments; the held and empty demonstrations write the same four commands, the flat one another carry.
    assert (spans["spans"], spans["distinct"]) == (12, 5)
    problems = {trajectory_id: record["problems"] for trajectory_id, record in checked["labels"].items()}
    assert problems == {
        "held": [],
        "empty": [
            "the close at step 20 leaves the fingers 0.0024 m apart 15 steps later, at most 0.003 m: closed on nothing"
        ],
        "flat": ["the close at step 20 lifts the end effector 0.0000 m before its release, below 0.02 m"],
    }
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["flagged"] == ["empty", "flat"]

    sheets = out / "contact_sheets" / "libero_object" / "train"
    assert sorted(p.name for p in (sheets / "flagged").iterdir()) == ["empty.png", "flat.png"]
    assert len(list((sheets / "sampled").iterdir())) == 1
    # The segments start at steps 0, 17, 21 and 41, and the last column shows the last step, 55.
    sheet = np.asarray(Image.open(sheets / "flagged" / "flat.png"))
    height, width = _FRAME_SHAPE[:2]
    for column, step in enumerate((0, 17, 21, 41, 55)):
        cell = np.s_[column * width : (column + 1) * width]
        assert (sheet[-2 * height : -height, cell] == step).all()
        assert (sheet[-height:, cell] == 255 - step).all()

    assert spans["tokens"]["max"] > 30
    with mock.patch.object(_CHECK, "LIBERO_TOOL_COMMAND_MAX_TOKENS", 30):
        assert _CHECK.main(argv(tmp_path / "out-bound")) == 1
    with pytest.raises(SystemExit, match="pins no revision"):
        _CHECK.main([*argv(tmp_path / "out-unpinned")[:-1], MINISTRAL_3_3B])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
