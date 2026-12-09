"""The pieces RL rests on: reward terms read the trajectory and ignore feedback, a decision's context rebuilds from the
trajectory to the input and prompt ids the policy saw, every sampled decision is scored, the chat worker records the
distribution the trainer rescores, GEM-4 rescores its own samples exactly, the unclipped normalization recovers a
sample that left [-1, 1], and a GEM-4 store holds the bounds its rollouts were normalized with."""

import dataclasses
import hashlib
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from halo.robotics.artifacts import ImageStore, TensorStore, TrajectoryStore
from halo.robotics.policies.chat_policy import ChatPolicy, ChatPromptFormat
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.normalization import BoundsQ99, denormalize, normalize
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.rl.episode_rewards import episode_reward
from halo.robotics.rl.recorded_likelihoods import (
    chat_token_logprobs,
    decision_context,
    prepare_recorded,
    sampled_decisions,
)
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC, ROBOCASA_STATE_KEYS, ROBOCASA_STATE_LAYOUT
from halo.robotics.rollouts.policy_loading import GEM4_BOUNDS_FILE, read_gem4_bounds, write_gem4_bounds
from halo.robotics.rollouts.policy_workers import ChatModelWorker
from halo.robotics.schema import (
    FeedbackEvent,
    PolicyDecision,
    PolicyOutput,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    Termination,
)
from tests.common.gem4_policy import tiny_gem4_config, tiny_gem4_inputs
from tests.common.repo import load_script_module
from tests.common.robot_episodes import (
    CAMERAS,
    build_episode_spec,
    build_flow_rollout,
    build_policy_rollout,
    digest_of,
)
from tests.common.tiny_models import CONTENT_ONLY_CHAT_TEMPLATE, word_level_tokenizer

# More words than transformers' default top_k of 50, so a truncated draw shows in the recorded log-probabilities.
_WORDS = [f"w{i}" for i in range(100)]
_PROMPT = {"messages": [{"role": "user", "content": "w3 w14 w15 w92"}], "tools": None}


@pytest.fixture
def rollout(tmp_path):
    return build_policy_rollout(ImageStore(tmp_path), steps=4, chunk=2, success=True)


def test_reward_terms_read_the_trajectory(rollout):
    assert episode_reward(rollout, {"task_success": 1.0}) == 1.0
    assert episode_reward(rollout, {"valid_outputs": 2.0}) == 2.0
    assert episode_reward(rollout, {"actions_in_bounds": 1.0}) == 1.0
    with pytest.raises(ValueError, match="unknown reward terms"):
        episode_reward(rollout, {"distance": 1.0})


def test_smoothness_penalizes_jerky_actions(rollout):
    steps = list(rollout.transitions)
    still = tuple(dataclasses.replace(t, executed_action=(0.1, 0.0, 0.0, 0.0)) for t in steps)
    jerky = tuple(dataclasses.replace(t, executed_action=((-1.0) ** i, 0.0, 0.0, 0.0)) for i, t in enumerate(steps))
    assert episode_reward(dataclasses.replace(rollout, transitions=still), {"action_smoothness": 1.0}) == 0.0
    assert episode_reward(dataclasses.replace(rollout, transitions=jerky), {"action_smoothness": 1.0}) == -0.5


def test_actions_out_of_bounds_lower_the_in_bounds_term(rollout):
    decision = rollout.decisions[0]
    wild = dataclasses.replace(decision.output, action_chunk=((1.5, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)))
    changed = dataclasses.replace(
        rollout, decisions=(dataclasses.replace(decision, output=wild), *rollout.decisions[1:])
    )
    assert episode_reward(changed, {"actions_in_bounds": 1.0}) == pytest.approx(15 / 16)


def test_feedback_is_not_a_reward(rollout):
    extra = FeedbackEvent(1, "rule", "no_progress", "move", "rule:x", 3, (3,), privileged=False)
    more_feedback = dataclasses.replace(rollout, feedback=(*rollout.feedback, extra))
    weights = {"task_success": 1.0, "valid_outputs": 1.0, "actions_in_bounds": 1.0}
    assert episode_reward(more_feedback, weights) == episode_reward(rollout, weights)


class DigestOfContext(RobotPolicyBase):
    """A policy whose input digest is the hash of what it is shown, as a real policy's is; it shows the latest
    correction, as a chat policy does. Rescoring never interprets an answer."""

    policy_id = "digest"
    feedback_shown = 1

    def prepare(self, context):
        shown = "|".join(o.images[0].digest for o in context.observations) + "|" + context.instruction
        shown += "|" + "|".join(f.text for f in context.feedback) + f"|{len(context.previous_outputs)}"
        return PreparedDecision(digest=hashlib.sha256(shown.encode()).hexdigest(), payload={})

    def interpret(self, prepared, raw, *, policy_version, sampling):
        raise NotImplementedError


class RendersPromptIds(DigestOfContext):
    """Renders the prompt ids every decision of the test rollout recorded, as a chat policy's processor does."""

    def prepare(self, context):
        return dataclasses.replace(super().prepare(context), prompt_token_ids=(1, 2, 3, 4))


def _recorded_by(policy, rollout):
    decisions = []
    for decision in rollout.decisions:
        digest = policy.prepare(decision_context(rollout, decision, history=0, policy_class=type(policy))).digest
        decisions.append(dataclasses.replace(decision, conditioning_digest=digest))
    return dataclasses.replace(rollout, decisions=tuple(decisions))


def test_a_decision_context_rebuilds_to_the_recorded_input(rollout):
    policy = DigestOfContext()
    recorded = _recorded_by(policy, rollout)
    second = recorded.decisions[1]
    context = decision_context(recorded, second, history=0, policy_class=DigestOfContext)
    assert context.observations[-1].step_index == second.step_index
    assert len(context.previous_outputs) == 1 and [f.text for f in context.feedback] == [rollout.feedback[0].text]
    prepare_recorded(policy, recorded, second)
    tampered = dataclasses.replace(second, conditioning_digest="0" * 64)
    with pytest.raises(ValueError, match="hashes to"):
        prepare_recorded(policy, recorded, tampered)


def _robocasa_observation(store: ImageStore, step: int) -> RobotObservation:
    """Frames drawn from ``step`` and every state vector a chat prompt writes, at RoboCasa's sizes."""
    rng = np.random.default_rng(step)
    return RobotObservation(
        step_index=step,
        images=tuple(store.put(rng.integers(0, 256, size=(8, 6, 3), dtype=np.uint8), camera) for camera in CAMERAS),
        state={key: tuple(rng.normal(size=n).tolist()) for key, n in ROBOCASA_STATE_LAYOUT},
        instruction="close the fridge",
    )


def _chat_rollout(policy: ChatPolicy, store: ImageStore) -> tuple[RobotTrajectory, tuple[PreparedDecision, ...]]:
    """Two decisions of ``policy`` over four steps, recorded as the rollout loop records them, with the inputs each was
    shown. The first chunk opens the gripper and ends closing it; the rollout cuts it after two actions."""
    gripper = PANDA_OMRON_ACTION_SPEC.component("gripper_close").start
    chunk = np.zeros((4, PANDA_OMRON_ACTION_SPEC.dim))
    chunk[:, gripper] = -1.0
    chunk[-1, gripper] = 1.0
    output = PolicyOutput("test", 0, tuple(map(tuple, chunk)), {"temperature": 1.0})
    observations = [_robocasa_observation(store, step) for step in range(5)]
    recorded = (
        policy.prepare(DecisionContext("close the fridge", (observations[0],))),
        policy.prepare(
            DecisionContext(
                "close the fridge", (observations[2],), previous_outputs=(output,), previous_action=tuple(chunk[1])
            )
        ),
    )
    trajectory = RobotTrajectory(
        trajectory_id="chat-rollout",
        source="policy_rollout",
        episode=build_episode_spec(),
        action_spec=PANDA_OMRON_ACTION_SPEC,
        transitions=tuple(
            RobotTransition(
                step_index=step,
                observation=observations[step],
                executed_action=tuple(chunk[step % 2]),
                success=False,
                reward_terms={"task_success": 0.0},
                decision_index=step // 2,
                chunk_offset=step % 2,
            )
            for step in range(4)
        ),
        final_observation=observations[4],
        termination=Termination(reason="horizon", step_index=3),
        success=False,
        decisions=tuple(
            PolicyDecision(index, 2 * index, prepared.digest, output, executed_steps=2)
            for index, prepared in enumerate(recorded)
        ),
        initial_state_digest=digest_of("initial-state"),
        provenance={"embodiment_adapter": policy.embodiment_adapter},
    )
    return trajectory, recorded


@pytest.mark.parametrize("action_format", ["action_tokens", "robot_tools"])
def test_a_chat_decision_rebuilds_under_the_action_that_ran_before_it(tmp_path, action_format):
    """Robot tools expand under the gripper command in force, so the rebuilt context carries the action executed just
    before the decision: the open command that ran, not the close that ends the chunk it cut. The rebuilt input hashes
    to the recorded digest in either action format."""
    store = ImageStore(tmp_path)
    policy = ChatPolicy("test", ChatPromptFormat(action_format, CAMERAS, ROBOCASA_STATE_KEYS), store)
    trajectory, recorded = _chat_rollout(policy, store)
    for decision, prepared in zip(trajectory.decisions, recorded, strict=True):
        rebuilt = prepare_recorded(policy, trajectory, decision)
        assert (rebuilt.digest, rebuilt.payload["tool_state"]) == (prepared.digest, prepared.payload["tool_state"])
    if action_format == "robot_tools":
        assert recorded[1].payload["tool_state"]["gripper_command"] == -1.0


def test_a_chat_rollout_rescores_under_the_prompt_version_it_recorded_and_no_other(tmp_path):
    """A rollout recorded before prompt versions records no embodiment adapter, which is version 1: a version 1 policy
    rebuilds its digests, and a version 2 one refuses it naming both versions, as a version 1 one refuses a version 2
    rollout."""
    store = ImageStore(tmp_path)
    policies = {
        version: ChatPolicy(
            "test", ChatPromptFormat("action_tokens", CAMERAS, ROBOCASA_STATE_KEYS, prompt_version=version), store
        )
        for version in (1, 2)
    }
    assert [policies[1].embodiment_adapter, policies[2].embodiment_adapter] == [None, {"prompt_version": 2}]
    for version, policy in policies.items():
        trajectory, recorded = _chat_rollout(policy, store)
        rebuilt = [prepare_recorded(policy, trajectory, decision).digest for decision in trajectory.decisions]
        assert rebuilt == [prepared.digest for prepared in recorded]
        other = policies[3 - version]
        with pytest.raises(
            ValueError,
            match=f"recorded under chat prompt version {version}, and this policy renders "
            f"version {3 - version}.*prompt_version={version}",
        ):
            prepare_recorded(other, trajectory, trajectory.decisions[0])
    # The versions render other prompts, so a version 1 digest never passes as a version 2 one.
    assert _chat_rollout(policies[1], store)[1][0].digest != _chat_rollout(policies[2], store)[1][0].digest


def test_a_prompt_rendered_otherwise_than_recorded_is_refused(rollout):
    """A processor or chat template changed under the same model path renders other ids from the same messages, which
    the digest cannot see."""
    policy = RendersPromptIds()
    recorded = _recorded_by(policy, rollout)
    second = recorded.decisions[1]
    assert prepare_recorded(policy, recorded, second).prompt_token_ids == second.prompt_token_ids
    with pytest.raises(ValueError, match="prompt ids"):
        prepare_recorded(policy, recorded, dataclasses.replace(second, prompt_token_ids=(1, 2, 3, 5)))


def test_a_malformed_completion_is_scored_with_the_decisions_before_it(tmp_path):
    """The completion that ended the episode as invalid_action was sampled like the others, so the penalty its
    episode earned reaches it; a decision that recorded no likelihood (decoded at temperature 0) is left out."""
    rollout = build_policy_rollout(ImageStore(tmp_path), steps=4, chunk=2, success=False)
    malformed = PolicyDecision(
        decision_index=len(rollout.decisions),
        step_index=len(rollout.transitions),
        conditioning_digest=digest_of("malformed"),
        output=PolicyOutput(
            policy_id="test-policy@0",
            policy_version=3,
            action_chunk=(),
            sampling={"temperature": 1.0},
            valid=False,
            error="no <actions> block",
            text="<act",
            token_ids=(8, 9),
            token_logprobs=(-2.0, -0.5),
        ),
        executed_steps=0,
        feedback_indices=(0,),
        prompt_token_ids=(1, 2, 3, 4),
    )
    first = rollout.decisions[0]
    greedy = dataclasses.replace(first, output=dataclasses.replace(first.output, token_ids=None, token_logprobs=None))
    failed = dataclasses.replace(
        rollout,
        decisions=(greedy, *rollout.decisions[1:], malformed),
        termination=Termination("invalid_action", len(rollout.transitions) - 1, "no <actions> block"),
    )
    scored = sampled_decisions(failed)
    assert [decision.decision_index for decision, _ in scored] == [1, 2]
    torch.testing.assert_close(scored[-1][1], torch.tensor([-2.0, -0.5]))
    assert decision_context(failed, malformed, history=0, policy_class=ChatPolicy).observations[-1] == (
        failed.final_observation
    )


def test_a_flow_decision_reads_its_densities_from_the_store_and_a_deterministic_one_is_skipped(tmp_path):
    """A flow decision's densities are tensors in the store. Without the store it raises: skipping it would score a
    store of flow rollouts as if nothing had been sampled."""
    images, tensors = ImageStore(tmp_path / "images"), TensorStore(tmp_path / "tensors")
    rollout = build_flow_rollout(images, tensors)
    with pytest.raises(ValueError, match="rollout-flow decision 0 recorded a flow_sde trace.*pass its TensorStore"):
        sampled_decisions(rollout)
    scored = sampled_decisions(rollout, tensors)
    assert [decision.decision_index for decision, _ in scored] == [0, 1]
    for decision, densities in scored:
        assert torch.equal(densities, torch.tensor(tensors.get(decision.output.flow_trace.log_densities)))
    noise_free = build_flow_rollout(images, tensors, schedule_kind="zero")
    chunk = noise_free.decisions[1].output.action_chunk
    gaussian = PolicyOutput("gem4", 3, chunk, {"temperature": 1.0}, policy_actions=chunk, action_log_probs=chunk)
    mixed = dataclasses.replace(
        noise_free, decisions=(noise_free.decisions[0], dataclasses.replace(noise_free.decisions[1], output=gaussian))
    )
    scored = sampled_decisions(mixed)
    assert [decision.decision_index for decision, _ in scored] == [1]
    torch.testing.assert_close(scored[0][1], torch.tensor(chunk, dtype=torch.float32).flatten())


class TextProcessor:
    """A text-only stand-in for a chat VLM's processor: its tokenizer's chat template renders the prompt."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template(messages, **kwargs)


@pytest.fixture
def chat_worker():
    tokenizer = word_level_tokenizer(_WORDS)
    tokenizer.chat_template = CONTENT_ONLY_CHAT_TEMPLATE
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return ChatModelWorker(LlamaForCausalLM(config).eval(), TextProcessor(tokenizer), policy_version=0)


def test_the_chat_worker_records_the_distribution_the_trainer_rescores(chat_worker):
    """transformers draws from the top 50 tokens unless told otherwise; the trainer scores the temperature-scaled
    softmax over the whole vocabulary, so the worker must sample and record that one."""
    sampling = {"temperature": 0.7, "seed": 5, "max_new_tokens": 8}
    [raw] = chat_worker.act_batch([_PROMPT], sampling)
    prepared = PreparedDecision(
        digest=digest_of("prompt"), payload=_PROMPT, prompt_token_ids=tuple(raw["prompt_token_ids"])
    )
    with torch.no_grad():
        scored = chat_token_logprobs(
            chat_worker.model, chat_worker.processor, prepared, tuple(raw["token_ids"]), sampling
        )
    torch.testing.assert_close(scored, torch.tensor(raw["token_logprobs"]), rtol=0, atol=1e-5)


def test_a_generation_config_that_reshapes_sampling_is_refused(chat_worker):
    chat_worker.model.generation_config.repetition_penalty = 1.5
    with pytest.raises(ValueError, match="generation_config"):
        chat_worker.act_batch([_PROMPT], {"temperature": 0.7, "seed": 5, "max_new_tokens": 8})


@pytest.mark.parametrize(
    ("script", "extra"),
    [
        ("check_likelihood_parity", []),
        ("rl_update_check", ["--reward", "task_success=1", "--trainable", "lm_head"]),
    ],
)
def test_the_checks_rebuild_chat_decisions_in_the_collected_format(script, extra, tmp_path):
    module = load_script_module(f"scripts/robocasa/{script}.py", f"halo_test_{script}")
    argv = ["--policy", "chat", "--model", "m", "--store", str(tmp_path), "--action-format", "robot_tools", *extra]
    with (
        mock.patch.object(module, "load_chat_policy", side_effect=RuntimeError("loaded")) as load,
        pytest.raises(RuntimeError, match="loaded"),
    ):
        module.main(argv)
    assert load.call_args.args[2].action_format == "robot_tools"


def test_gem4_rescores_its_own_samples_exactly():
    torch.manual_seed(0)
    model = Gem4Policy(tiny_gem4_config()).eval()
    inputs = tiny_gem4_inputs(model.config)
    with torch.no_grad():
        sampled = model(**inputs, sample=True, generator=torch.Generator().manual_seed(3))
        rescored = model(**inputs, actions=sampled.sampled_actions)
    torch.testing.assert_close(rescored.log_probs, sampled.log_probs, rtol=0, atol=1e-6)


def test_unclipped_normalization_inverts_denormalization_outside_the_bounds():
    bounds = BoundsQ99(q01=(-0.5, 0.0), q99=(0.5, 2.0), mask=(True, False))
    sample = torch.tensor([[1.4, 0.3], [-1.2, -0.7]])
    recovered = normalize(denormalize(sample, bounds), bounds, clip=False)
    torch.testing.assert_close(recovered, sample)
    assert normalize(denormalize(sample, bounds), bounds)[0, 0] == 1.0


def test_a_gem4_store_records_the_bounds_its_rollouts_were_normalized_with(tmp_path):
    """Bounds read from a file outside the store are written into it, where both checks read them, and a store that
    already holds other bounds is refused."""
    module = load_script_module("scripts/robocasa/collect_rollouts.py", "halo_test_collect_rollouts")
    bounds = (BoundsQ99(q01=(-1.0,), q99=(1.0,), mask=(True,)), BoundsQ99(q01=(0.0,), q99=(2.0,), mask=(True,)))
    (tmp_path / "given").mkdir()
    (tmp_path / "other").mkdir()
    store = tmp_path / "rollouts"
    store.mkdir()
    given = write_gem4_bounds(tmp_path / "given", *bounds)
    other = write_gem4_bounds(tmp_path / "other", bounds[1], bounds[0])

    def loaded(model, images, **kwargs):
        return SimpleNamespace(action_bounds=kwargs["action_bounds"], proprio_bounds=kwargs["proprio_bounds"]), None

    def collect(bounds_file):
        argv = ["--policy", "gem4", "--model", "m", "--gem4-bounds", str(bounds_file), "--store", str(store)]
        argv += ["--sim-endpoints", "http://unused"]
        args = module.parse_args(argv)
        policy_class = module._resolve_policy_class(args, module._resolve_backend(args, None))
        return module._policy(
            args, policy_class, TrajectoryStore(store), module._rollout_settings(args, None).sampling
        )

    with mock.patch.object(module, "load_gem4_policy", side_effect=loaded):
        collect(given)
        assert read_gem4_bounds(store / GEM4_BOUNDS_FILE) == bounds
        with pytest.raises(SystemExit, match="other bounds"):
            collect(other)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
