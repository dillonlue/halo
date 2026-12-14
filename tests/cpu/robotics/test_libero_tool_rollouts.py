"""A tool-call policy on native LIBERO through the episode runner, against the fake halo-libero server: a real
demonstration's segment commands, sampled as spans, each run closed loop as one decision that records its span, every
action its execution sent and how the execution ended; a span that writes no command LIBERO runs ends the episode
invalid; a teacher's collection stores each successful episode as it finishes and reports its success rate; and the
runner refuses a cut controlled decision before any worker call, and an empty one."""

import asyncio
import itertools
import json

import numpy as np
import pytest

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.datasets.libero_teacher import build_teacher_rows
from halo.robotics.datasets.splits import write_split_manifests
from halo.robotics.libero import LIBERO_BACKEND, LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA, lerobot_libero_state
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.flow_expert.conditioning import COMMAND_FEATURES_INPUT, SPAN_SAMPLED_INPUT
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES
from halo.robotics.policies.libero_policy import build_libero_embodiment
from halo.robotics.policies.libero_tool_commands import (
    LIBERO_TOOL_COMMAND_MAX_TOKENS,
    ToolCommand,
    find_tool_command,
    render_tool_command_ids,
)
from halo.robotics.policies.libero_tool_executor import LIBERO_TOOL_EXECUTOR, ToolCommandExecution
from halo.robotics.policies.libero_tool_policy import LiberoToolCommandPolicy
from halo.robotics.policies.policy_base import StepControllerBase
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts, collect_teacher_trajectories
from halo.robotics.rollouts.policy_workers import PolicyWorkerBase
from halo.robotics.simulation.client import SimulatorError
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool
from tests.common.models import MINISTRAL_3_3B, PINNED_REVISIONS
from tests.common.repo import REPO_ROOT
from tests.common.simulator_servers import LIBERO
from tests.common.tiny_vlm_backbones import tiny_command_flow_policy
from tests.common.tokenizers import load_cached_processor

_DEMONSTRATION = json.loads((REPO_ROOT / "tests/common/libero_spatial_segment_commands.json").read_text())[
    "demonstrations"
][0]
_COMMANDS = [ToolCommand(**segment["command"]) for segment in _DEMONSTRATION["segments"]]
_CHUNK_STEPS, _MAX_COMMAND_STEPS = 8, 48
_SYNTAX = TOOL_CALL_SYNTAXES["mistral3"]
# The fake's --success-at that never succeeds.
_NEVER = 0


@pytest.fixture(scope="module")
def processor():
    return load_cached_processor(MINISTRAL_3_3B, revision=PINNED_REVISIONS[MINISTRAL_3_3B])


class _LabelWorker(PolicyWorkerBase):
    """Answers each decision with the next of ``commands`` (in order, then again), rendered as Ministral 3's span, at
    log-probability 0: a script's span is certain."""

    def __init__(self, processor, commands):
        super().__init__(policy_version=3)
        kwargs = dict(VLM_CONDITIONING_FAMILIES["mistral3"].chat_template_kwargs)
        self.spans = itertools.cycle(
            [render_tool_command_ids(processor, command, chat_template_kwargs=kwargs) for command in commands]
        )

    def act_batch(self, payloads, sampling, keys=None):
        spans = [next(self.spans) for _ in payloads]
        return [{"span_ids": list(span), "token_logprobs": [0.0] * len(span)} for span in spans]


def _policy(processor, store):
    return LiberoToolCommandPolicy(
        "label-teacher",
        store.images,
        processor,
        _SYNTAX,
        embodiment_adapter=build_libero_embodiment([("scene", LIBERO_SCENE_CAMERA), ("wrist", LIBERO_WRIST_CAMERA)]),
        chunk_steps=_CHUNK_STEPS,
        max_command_steps=_MAX_COMMAND_STEPS,
    )


def _collect(images, specs, policy, worker, *, success_at, settings=None, collect=collect_rollouts, **kwargs):
    """Runs ``specs`` with ``collect`` on fake LIBERO servers that store frames in ``images`` and succeed at step
    ``success_at``."""

    async def main():
        launch = LIBERO.launch(success_at=success_at)
        async with SimulatorWorkerPool(images, backend=LIBERO_BACKEND, launch=launch) as pool:
            try:
                return await collect(pool, specs, policy, worker, settings or RolloutSettings(), **kwargs)
            finally:
                await worker.close()

    return asyncio.run(main())


def test_each_command_runs_closed_loop_as_one_decision_holding_its_span_and_actions(processor, tmp_path):
    """The demonstration's reach, grasp, carry and place, each one decision: its output holds the span, which reads
    back as the command, and exactly the actions its steps executed, at most the step cap; replaying the execution on
    the recorded observations chooses the same actions, so the record is the executor's. The gripper channel is the
    command in force: closed from the grasp until the place opens it."""
    store = TrajectoryStore(tmp_path / "store")
    policy, worker = _policy(processor, store), _LabelWorker(processor, _COMMANDS)
    [trajectory] = _collect(
        store.images, [LIBERO.episode(horizon=4 * _MAX_COMMAND_STEPS)], policy, worker, success_at=_NEVER
    )
    store.write(trajectory)
    trajectory = store.read(trajectory.trajectory_id)
    assert trajectory.termination.reason == "horizon"
    assert trajectory.provenance["embodiment_adapter"]["tool_executor"] == {
        "rule": LIBERO_TOOL_EXECUTOR,
        "chunk_steps": _CHUNK_STEPS,
        "max_command_steps": _MAX_COMMAND_STEPS,
    }
    assert len(trajectory.decisions) > len(_COMMANDS)
    in_force, outcomes = -1.0, []
    observations = [*(t.observation for t in trajectory.transitions), trajectory.final_observation]
    for decision, command in zip(trajectory.decisions, itertools.cycle(_COMMANDS), strict=False):
        steps = trajectory.transitions[decision.step_index : decision.step_index + decision.executed_steps]
        output = decision.output
        assert output.valid and output.policy_version == 3
        assert find_tool_command(processor, output.token_ids, _SYNTAX) == command
        assert output.token_logprobs == (0.0,) * len(output.token_ids) and output.text.endswith("</s>")
        assert 1 <= len(steps) <= _MAX_COMMAND_STEPS and {t.decision_index for t in steps} == {decision.decision_index}
        assert output.action_chunk == tuple(t.executed_action for t in steps)
        execution = ToolCommandExecution(
            command,
            steps[0].observation.state,
            gripper_command=in_force,
            chunk_steps=_CHUNK_STEPS,
            max_steps=_MAX_COMMAND_STEPS,
        )
        assert tuple(execution.next_action(t.observation) for t in steps) == output.action_chunk
        ended = decision.step_index + len(steps) == len(trajectory.transitions)
        assert ended or execution.next_action(observations[decision.step_index + len(steps)]) is None
        outcomes.append({"decision_index": decision.decision_index, "outcome": None if ended else execution.outcome})
        if command.name == "set_gripper":
            in_force = 1.0 if command.arguments["gripper"] == "close" else -1.0
        assert {action[6] for action in output.action_chunk} == {in_force}
    assert trajectory.provenance["step_controller_outcomes"] == outcomes
    assert {"completed", "step_cap"} <= {row["outcome"] for row in outcomes}


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        pytest.param(
            ToolCommand("Back to the start.", "move_to", {"eef_position": [0.45, 0.0, 0.25]}),
            "records no robot base position",
            id="move-to",
        ),
        pytest.param("I will reach the bowl first.", "writes no reasoning sentence and single", id="no-call"),
    ],
)
def test_a_span_libero_cannot_run_ends_the_episode_invalid_with_its_tokens(processor, tmp_path, answer, error):
    store = TrajectoryStore(tmp_path / "store")
    worker = _LabelWorker(processor, _COMMANDS[:1])
    if isinstance(answer, str):
        bad = [*processor.tokenizer(answer, add_special_tokens=False)["input_ids"], processor.tokenizer.eos_token_id]
    else:
        kwargs = dict(VLM_CONDITIONING_FAMILIES["mistral3"].chat_template_kwargs)
        bad = list(render_tool_command_ids(processor, answer, chat_template_kwargs=kwargs))
    worker.spans = iter([next(worker.spans), bad])
    [trajectory] = _collect(
        store.images, [LIBERO.episode(horizon=200)], _policy(processor, store), worker, success_at=_NEVER
    )
    first, refused = trajectory.decisions
    assert first.output.valid and first.executed_steps >= 1
    assert not refused.output.valid and error in refused.output.error and refused.executed_steps == 0
    assert refused.output.token_ids == tuple(bad) and refused.output.action_chunk == ()
    assert trajectory.termination.reason == "invalid_action" and not trajectory.success
    assert len(trajectory.transitions) == first.executed_steps


def test_the_teacher_collection_stores_its_successful_episodes_alone(processor, tmp_path):
    """The fake succeeds at step 30: the 20-step episode fails at its horizon, and only the 60-step one, which
    succeeds, reaches the store; both are returned, with a success rate of one in two."""
    store = TrajectoryStore(tmp_path / "store")
    specs = [LIBERO.episode(seed=0, horizon=20), LIBERO.episode(seed=1, horizon=60)]
    collection = _collect(
        store.images,
        specs,
        _policy(processor, store),
        _LabelWorker(processor, _COMMANDS),
        success_at=30,
        collect=collect_teacher_trajectories,
        store=store,
    )
    failed, succeeded = collection.trajectories
    assert not failed.success and failed.termination.reason == "horizon"
    assert succeeded.success and len(succeeded.transitions) == 30 and collection.success_rate == 0.5
    assert [trajectory.trajectory_id for trajectory in store] == [succeeded.trajectory_id]
    assert store.read(succeeded.trajectory_id) == succeeded


def test_the_teacher_collection_stores_a_success_as_it_finishes(processor, tmp_path):
    """One episode at a time: the first succeeds and is stored before the second, of a task the simulator does not
    serve, fails the whole collection."""
    store = TrajectoryStore(tmp_path / "store")
    specs = [LIBERO.episode(seed=0, horizon=60), LIBERO.episode(seed=1, horizon=60, task="no_such_task")]
    with pytest.raises(SimulatorError, match="no_such_task"):
        _collect(
            store.images,
            specs,
            _policy(processor, store),
            _LabelWorker(processor, _COMMANDS),
            success_at=30,
            collect=collect_teacher_trajectories,
            store=store,
            max_in_flight=1,
        )
    [stored] = list(store)
    assert stored.success and stored.episode.episode_id == specs[0].episode_id


def test_teacher_rows_end_at_the_command_boundary_and_skip_capped_commands(processor, tmp_path):
    store = TrajectoryStore(tmp_path / "store")
    commands = [
        ToolCommand("Stay here.", "move_by", {"eef_position_delta": [0, 0, 0]}),
        ToolCommand("Move far.", "move_by", {"eef_position_delta": [2, 0, 0]}),
        ToolCommand("Grasp.", "set_gripper", {"gripper": "close"}),
    ]
    collection = _collect(
        store.images,
        [LIBERO.episode(horizon=80, image_width=16, image_height=16)],
        _policy(processor, store),
        _LabelWorker(processor, commands),
        success_at=58,
        collect=collect_teacher_trajectories,
        store=store,
    )
    [trajectory] = collection.trajectories
    assert [record["outcome"] for record in trajectory.provenance["step_controller_outcomes"]] == [
        "completed",
        "step_cap",
        None,
    ]
    write_split_manifests(store, {"train": [trajectory.trajectory_id]}, tmp_path, metadata={})
    policy = tiny_command_flow_policy(
        "mistral3", max_span_tokens=LIBERO_TOOL_COMMAND_MAX_TOKENS, command_features=True
    )
    chunk = policy.config.chunk_size
    rows = build_teacher_rows(store, tmp_path / "train.json", policy.adapter, chunk_len=chunk, stride=1)
    first, _, final = trajectory.decisions
    expected = [(d, offset) for d in (first, final) for offset in range(d.executed_steps)]
    for row, (decision, offset) in zip(rows, expected, strict=True):
        steps = trajectory.transitions[decision.step_index : decision.step_index + decision.executed_steps]
        actions = [t.executed_action for t in steps[offset : offset + chunk]]
        assert row["span_ids"] == list(decision.output.token_ids)
        assert row["command_steps"] == offset
        assert row["state"] == lerobot_libero_state(steps[offset].observation.state).tolist()
        assert row["command_state"] == lerobot_libero_state(steps[0].observation.state).tolist()
        assert row["target_mask"] == [i < len(actions) for i in range(chunk)]
        np.testing.assert_array_equal(row["actions"][: len(actions)], actions)
        assert not np.any(row["actions"][len(actions) :])
    batch = LIBERO_FLOW_FAMILIES["vlm_command"].collator(policy)([rows[first.executed_steps - 1], rows[-1]])
    assert not batch[SPAN_SAMPLED_INPUT].any()
    assert batch["target_mask"].sum(dim=1).tolist() == [1, 1]
    assert batch[COMMAND_FEATURES_INPUT][0].ne(batch[COMMAND_FEATURES_INPUT][1]).any()


class _NoStepController(StepControllerBase):
    def next_action(self, observation):
        return None


def test_the_runner_refuses_a_cut_or_empty_controlled_decision(processor, tmp_path):
    """A step controller chooses how many actions run, so executed_steps is refused before any worker call; one that
    chooses none would decide again from the same observation forever. A cap within one chunk is refused too."""
    store = TrajectoryStore(tmp_path / "store")
    worker = _LabelWorker(processor, _COMMANDS)
    with pytest.raises(ValueError, match="executed_steps 8 would cut them"):
        _collect(
            store.images,
            [LIBERO.episode(horizon=20)],
            _policy(processor, store),
            worker,
            success_at=_NEVER,
            settings=RolloutSettings(executed_steps=8),
        )
    assert worker.decisions_answered == 0 and list(store) == []
    with pytest.raises(ValueError, match="caps a command at 8 steps, within one 8-step chunk"):
        LiberoToolCommandPolicy(
            "capped", store.images, processor, _SYNTAX, embodiment_adapter={}, chunk_steps=8, max_command_steps=8
        )

    class _Stalled(LiberoToolCommandPolicy):
        def build_step_controller(self, prepared, raw, context):
            return _NoStepController()

    stalled = _Stalled(
        "stalled", store.images, processor, _SYNTAX, embodiment_adapter={}, chunk_steps=8, max_command_steps=16
    )
    with pytest.raises(ValueError, match="_NoStepController chose no action for decision 0"):
        _collect(
            store.images, [LIBERO.episode(horizon=20)], stalled, _LabelWorker(processor, _COMMANDS), success_at=_NEVER
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
