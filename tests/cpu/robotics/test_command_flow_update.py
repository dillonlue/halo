"""The joint update of a command flow expert on native LIBERO, on tiny Ministral 3 and Neso-4B towers whose spans are
forced: robot_policy_rl.py updates their rollouts at ratio 1 and rollout gap 0 per branch and moves every part of the
policy, each decision counts the units its kind sampled of the branches scored, the joint gradient is the sum of its
branches', a token-only, an expert-only flow and a backbone-only update train what their scope and branches reach, the
update refuses what it cannot train before any weight loads, and check_joint_gradients.py passes and fails a detached
branch. Joint GRPO raises the commanded-reaching toy's reward and command accuracy, and negated advantages lower them."""

import asyncio
import contextlib
import dataclasses
import io
import json
import shutil
import sys
from pathlib import Path
from typing import get_args
from unittest import mock

import pytest
import torch

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.configs.robotics import RobotPolicyRLScriptArguments, RobotScoredBranch
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.artifacts import TensorStore, TrajectoryStore
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.conditioning import CommandFlowConditioning
from halo.robotics.policies.libero_flow_families import LIBERO_FLOW_FAMILIES
from halo.robotics.policies.libero_tool_commands import ToolCommand, render_tool_command_ids
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.rl.command_flow_evaluation import CommandFlowSdeEvaluator
from halo.robotics.rl.command_flow_update_rows import CommandFlowUpdateCollator, command_flow_update_rows
from halo.robotics.rl.outer_targets import attach_group_advantages
from halo.robotics.rl.recorded_likelihoods import recorded_sampling
from halo.robotics.rl.rollout_groups import group_rollouts
from halo.robotics.rl.trainable_scope import apply_trainable_scope
from halo.robotics.rollouts.episode_runner import RolloutSettings, collect_rollouts
from halo.robotics.rollouts.policy_loading import load_libero_command_flow_expert
from halo.robotics.rollouts.policy_workers import (
    CommandFlowSampling,
    build_command_flow_sampling,
    resolve_command_flow_sampling,
)
from halo.trainers.continuous_policy.objective import clipped_policy_objective
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer
from halo.trainers.grpo.objective.advantages import group_relative_advantages
from tests.common.commanded_reaching import (
    SPAN_TOKENS,
    CommandedReachingPolicy,
    CommandedReachingRobotPolicy,
    collect_commanded_rollouts,
    commanded_observations,
    commanded_returns,
    recorded_commanded_reward,
    warm_start_commanded_motor,
)
from tests.common.repo import load_script_module
from tests.common.simulator_servers import LIBERO
from tests.common.target_reaching import reaching_fingerprints
from tests.common.tiny_vlm_backbones import (
    force_command_span,
    save_tiny_command_flow_expert,
    save_tiny_vlm_flow_expert,
)

UPDATE = load_script_module("scripts/training/robot_policy_rl.py")
CHECK = load_script_module("scripts/robocasa/check_joint_gradients.py")
FAMILY = LIBERO_FLOW_FAMILIES["vlm_command"]
POLICIES = {"mistral3": "ministral", "qwen3_5": "neso"}
SDE = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
TEMPERATURE = 0.7
# The worker's rows per forward, which the update batches as.
ROWS = 2
GROUP = 2
MOVE_TO = ToolCommand("Moving above the bowl.", "move_to", {"eef_position": [0.45, 0.0, 0.25]})
RECIPE = """\
action_expert: command_flow_expert
model_name_or_path: set-by-the-test
rollout_store: set-by-the-test
reward_weights:
  action_smoothness: 1.0
advantage_estimator: group
loss_reduction: fixed
branch_clip_epsilons:
  command: [0.2, 0.28]
  flow: [0.2, 0.28]
per_device_train_batch_size: 2
gradient_accumulation_steps: 16
num_train_epochs: 1
learning_rate: 1.0e-3
lr_scheduler_type: constant
save_strategy: "no"
logging_steps: 1
use_cpu: true
bf16: false
dataloader_pin_memory: false
report_to: none
"""


def _span(policy, command: ToolCommand | None) -> list[int]:
    """The ids ``command`` renders to through the policy's own processor and chat template, or the terminator alone,
    a span that parses to no command."""
    if command is None:
        return [policy.adapter.span_terminator_id]
    family = VLM_CONDITIONING_FAMILIES[policy.adapter.model_type]
    return list(
        render_tool_command_ids(
            policy.adapter.processor, command, chat_template_kwargs=dict(family.chat_template_kwargs)
        )
    )


def _forcing_load(command: ToolCommand | None):
    """``FAMILY.load`` with every loaded policy's spans forced to ``command``'s, as the worker that sampled them was."""
    load = FAMILY.load

    def forced(*args, **kwargs):
        policy, directory = load(*args, **kwargs)
        force_command_span(policy, _span(policy, command), TEMPERATURE)
        return policy, directory

    return forced


def _collect(expert: Path, store: TrajectoryStore, *, seed: int, load=None, max_tokens: int | None = None) -> None:
    """A group of :data:`GROUP` members of one four-step episode on the fake server, which never succeeds, through a
    worker of :data:`ROWS` rows that ``load`` loads, the family's own unless given, and spans of at most
    ``max_tokens``, the adapter's bound unless given; commands run at most two steps."""
    with mock.patch.object(FAMILY, "load", load or FAMILY.load):
        binding, worker = load_libero_command_flow_expert(
            expert, store.images, store.tensors, device="cpu", max_batch=ROWS, seed=seed
        )
    bound = max_tokens or worker.model.adapter.max_span_tokens
    sampling = build_command_flow_sampling(SDE, temperature=TEMPERATURE, max_tokens=bound)
    episode = LIBERO.episode(seed=seed, horizon=4, image_height=32, image_width=32)

    async def run():
        async with LIBERO.pool(store.root / "images", launch=LIBERO.launch(num_workers=2, success_at=0)) as pool:
            try:
                return await collect_rollouts(
                    pool, [episode] * GROUP, binding, worker, RolloutSettings(sampling=sampling, executed_steps=1)
                )
            finally:
                await worker.close()

    for trajectory in asyncio.run(run()):
        store.write(trajectory)


@dataclasses.dataclass(frozen=True)
class _Collected:
    """A tiny command expert and the stores of its rollouts: ``store``, a group whose spans parse to a move_to, each
    episode planning, carrying, planning and carrying; ``unparsed``, a group whose spans are the terminator alone and
    parse to nothing, each ending at its first decision; ``drawn``, a group whose three-token spans were drawn from the
    policy's own softmax, each ending at its first decision too."""

    model_type: str
    expert: Path
    store: Path
    unparsed: Path
    drawn: Path


@pytest.fixture(scope="module", params=sorted(POLICIES))
def collected(request, tmp_path_factory) -> _Collected:
    root = tmp_path_factory.mktemp(request.param)
    expert = save_tiny_command_flow_expert(root, request.param, max_command_steps=2)
    _collect(expert, TrajectoryStore(root / "store"), seed=2, load=_forcing_load(MOVE_TO))
    _collect(expert, TrajectoryStore(root / "unparsed"), seed=3, load=_forcing_load(None))
    _collect(expert, TrajectoryStore(root / "drawn"), seed=4, max_tokens=3)
    return _Collected(request.param, expert, root / "store", root / "unparsed", root / "drawn")


def _loaded(expert: Path):
    """The expert as the update loads it, every parameter trained, its spans forced to :data:`MOVE_TO`'s as the
    worker's were."""
    policy, _ = _forcing_load(MOVE_TO)(expert, device="cpu")
    apply_trainable_scope(policy, "full")
    return policy


def _rows(root: Path, expert: Path, policy) -> list[dict]:
    """The update rows of every decision in the store at ``root``, bound as the update binds them."""
    store = TrajectoryStore(root)
    binding = FAMILY.binding(str(expert), policy, expert, store.images, store.tensors)
    return [row for t in store for row in command_flow_update_rows(t, store.tensors, binding, policy_version=0)]


def _evaluator(root: Path, expert: Path, policy) -> CommandFlowSdeEvaluator:
    store = TrajectoryStore(root)
    binding = FAMILY.binding(str(expert), policy, expert, store.images, store.tensors)
    return CommandFlowSdeEvaluator(resolve_command_flow_sampling(recorded_sampling(list(store))), binding.fingerprints)


def _one_of_each(collected: _Collected, policy) -> tuple[dict, dict, dict]:
    """The first planning, motor and unparsed decision's rows."""
    rows = _rows(collected.store, collected.expert, policy) + _rows(collected.unparsed, collected.expert, policy)
    kinds = {}
    for row in rows:
        kinds.setdefault((row["span_sampled"], row["has_path"]), row)
    return kinds[True, True], kinds[False, True], kinds[True, False]


def _update(argv: list[str], *patches) -> dict:
    """robot_policy_rl.py's main in this process on ``argv`` under ``patches``; the trainer's log history."""
    history = {}
    run_trainer = UPDATE.run_trainer

    def recording(trainer, *args, **kwargs):
        run_trainer(trainer, *args, **kwargs)
        history["log"] = trainer.state.log_history

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(sys, "argv", ["robot_policy_rl.py", *argv]))
        stack.enter_context(mock.patch("halo.entrypoints.script.install_log_tee"))
        stack.enter_context(mock.patch.object(UPDATE, "run_trainer", recording))
        for patch in patches:
            stack.enter_context(patch)
        UPDATE.main()
    return history


def _argv(
    tmp_path: Path,
    model_type: str,
    expert: Path,
    store: Path,
    *overrides: str,
    scored_branches: list[str] | None = None,
) -> list[str]:
    """The update's arguments on the recipe, with ``scored_branches``, a YAML-only field, written into it when given."""
    recipe = tmp_path / "joint-grpo.yaml"
    branches = "" if scored_branches is None else f"scored_branches: {scored_branches}\n"
    recipe.write_text(f"policy: {POLICIES[model_type]}\n{RECIPE}{branches}")
    paths = [f"--model_name_or_path={expert}", f"--rollout_store={store}", f"--output_dir={tmp_path / 'update'}"]
    return [str(recipe), *paths, *overrides]


def _moved_groups(before, after) -> set[str]:
    names = {id(p): name for name, p in before.named_parameters()}
    return {
        group
        for group, members in CHECK.parameter_groups(before).items()
        if any(not torch.equal(p, after.get_parameter(names[id(p)])) for p in members)
    }


def test_rollouts_update_at_ratio_1_per_branch_and_move_every_part_of_the_policy(collected, tmp_path):
    """The first step scores every span token and transition at exactly its recorded log-density, per branch, and the
    export moves the vision tower, the layers below and at or above the read layer, the embeddings and the expert;
    the family loads it with its backbone."""
    model_type, expert = collected.model_type, collected.expert
    history = _update(
        _argv(tmp_path, model_type, expert, collected.store), mock.patch.object(FAMILY, "load", _forcing_load(MOVE_TO))
    )
    first = history["log"][0]
    for branch in CommandFlowSdeEvaluator.BRANCHES:
        assert first[f"ratio/{branch}"] == 1.0 and first[f"rollout_gap/{branch}"] == 0.0, (branch, first)
    assert first["ratio"] == 1.0 and first["skipped_step"] == 0.0
    start, _ = FAMILY.load(expert, device="cpu")
    updated, _ = FAMILY.load(tmp_path / "update" / "checkpoint-1", device="cpu")
    assert _moved_groups(start, updated) == set(CHECK.GROUPS)


def test_each_decision_counts_the_units_its_kind_sampled(collected):
    """A planning decision counts its span's tokens and every transition, a motor decision its transitions alone, a
    span that parsed to no command its tokens alone, and a padding row nothing; row_units agrees, and each unit is
    labeled by its branch, and another level is refused. A decision whose processor renders other prompt ids than it
    recorded is refused, so are a decision of another record, one sampled under the zero schedule and one of another
    policy version, and the record keeps the span a motor decision carries: dropping command_from is refused."""
    policy = _loaded(collected.expert)
    planning, motor, unparsed = _one_of_each(collected, policy)
    assert planning["span_ids"] == motor["span_ids"] == _span(policy, MOVE_TO)
    assert unparsed["span_ids"] == _span(policy, None)
    rows = [planning, motor, unparsed]
    batch = CommandFlowUpdateCollator(FAMILY.observations(policy, device="cpu"), decisions_per_batch=4)(rows)
    evaluator = _evaluator(collected.store, collected.expert, policy)
    with torch.no_grad():
        evaluation = evaluator.evaluate(policy, batch, level="factor", with_values=False)
    slots, steps = policy.adapter.max_span_tokens, SDE.num_steps
    tokens, transitions = evaluation.term_mask[:, :slots, 0], evaluation.term_mask[:, slots:, 0]
    assert tokens.sum(1).tolist() == [len(planning["span_ids"]), 0, 1, 0]
    assert tokens[0, : len(planning["span_ids"])].all()
    assert transitions.sum(1).tolist() == [steps, steps, 0, 0]
    assert torch.equal(evaluation.term_mask, evaluator.term_mask(batch, "factor"))
    units = evaluation.term_mask[..., 0].sum(1).tolist()
    assert [evaluator.row_units(row, "factor") for row in rows] == units[:3]
    assert evaluation.unit_branch.tolist() == [[0] * slots + [1] * steps] * 4
    for level in ("transition", "path"):
        with pytest.raises(ValueError, match=f"level 'factor', not '{level}'"):
            evaluator.row_units(planning, level)
        with pytest.raises(ValueError, match=f"level 'factor', not '{level}'"):
            evaluator.term_mask(batch, level)
    store = TrajectoryStore(collected.unparsed)
    (trajectory, *_) = list(store)
    (decision,) = trajectory.decisions
    binding = FAMILY.binding(str(collected.expert), policy, collected.expert, store.images, store.tensors)
    ids = decision.prompt_token_ids
    reworded = dataclasses.replace(decision, prompt_token_ids=(*ids[:-1], ids[-1] + 1))
    with pytest.raises(ValueError, match="renders other prompt ids than the rollout recorded"):
        command_flow_update_rows(
            dataclasses.replace(trajectory, decisions=(reworded,)), store.tensors, binding, policy_version=0
        )
    untraced = dataclasses.replace(decision.output, token_ids=None, token_logprobs=None, text=None)
    deterministic = dataclasses.replace(trajectory, decisions=(dataclasses.replace(decision, output=untraced),))
    with pytest.raises(ValueError, match="recorded a deterministic trace: a command flow update scores"):
        command_flow_update_rows(deterministic, store.tensors, binding, policy_version=0)
    zero = build_command_flow_sampling(
        FlowSdeSchedule(kind="zero", scale=0.0, num_steps=SDE.num_steps),
        temperature=TEMPERATURE,
        max_tokens=policy.adapter.max_span_tokens,
    )
    unscored = dataclasses.replace(decision, output=dataclasses.replace(decision.output, sampling=zero))
    with pytest.raises(ValueError, match="sampled its path under the 'zero' schedule"):
        command_flow_update_rows(
            dataclasses.replace(trajectory, decisions=(unscored,)), store.tensors, binding, policy_version=0
        )
    with pytest.raises(ValueError, match="was sampled by policy version 0, not 1"):
        command_flow_update_rows(trajectory, store.tensors, binding, policy_version=1)
    trajectory = next(iter(TrajectoryStore(collected.store)))
    dropped = [dataclasses.replace(d, command_from=None) for d in trajectory.decisions]
    with pytest.raises(ValueError, match="names no command in command_from"):
        dataclasses.replace(trajectory, decisions=tuple(dropped))


def test_scored_branches_leave_the_other_branch_s_units_out(collected):
    """An evaluator scoring one branch counts that branch's units as the joint one does and none of the other's, in
    its evaluation, its term mask and its row units; one naming no branch, a branch twice or another branch is
    refused. A recipe's branches are the evaluator's, and its parse refuses the same."""
    policy = _loaded(collected.expert)
    rows = list(_one_of_each(collected, policy))
    batch = CommandFlowUpdateCollator(FAMILY.observations(policy, device="cpu"), decisions_per_batch=4)(rows)
    joint = _evaluator(collected.store, collected.expert, policy)
    slots, steps = policy.adapter.max_span_tokens, SDE.num_steps
    units = {"command": slice(None, slots), "flow": slice(slots, None)}
    counted = {"command": [len(rows[0]["span_ids"]), 0, 1], "flow": [steps, steps, 0]}
    for scored, other in (("command", "flow"), ("flow", "command")):
        evaluator = CommandFlowSdeEvaluator(joint.sampling, joint.fingerprints, (scored,))
        mask = evaluator.term_mask(batch, "factor")
        assert torch.equal(mask[:, units[scored]], joint.term_mask(batch, "factor")[:, units[scored]])
        assert not mask[:, units[other]].any()
        with torch.no_grad():
            assert torch.equal(evaluator.evaluate(policy, batch, level="factor", with_values=False).term_mask, mask)
        assert [evaluator.row_units(row, "factor") for row in rows] == counted[scored]
        assert evaluator.snapshot_settings()["scored_branches"] == [scored]
    assert get_args(RobotScoredBranch) == CommandFlowSdeEvaluator.BRANCHES
    assert RobotPolicyRLScriptArguments().scored_branches == list(CommandFlowSdeEvaluator.BRANCHES)
    for named in ((), ("flow", "flow"), ("tokens",)):
        with pytest.raises(ValueError, match="scores some of its BRANCHES"):
            CommandFlowSdeEvaluator(joint.sampling, joint.fingerprints, named)
        with pytest.raises(ValueError, match="scored_branches"):
            RobotPolicyRLScriptArguments(scored_branches=list(named))


def test_a_drawn_span_scores_at_its_recorded_log_probabilities_bit_for_bit(collected):
    """Spans drawn from the policy's own softmax at the sampling temperature score, at the worker's batch shape, at
    exactly the log-probabilities the worker recorded, far from 0; scoring them at another temperature is refused."""
    policy, _ = FAMILY.load(collected.expert, device="cpu")
    apply_trainable_scope(policy, "full")
    rows = _rows(collected.drawn, collected.expert, policy)
    assert len(rows) == ROWS and not any(row["has_path"] for row in rows)
    batch = CommandFlowUpdateCollator(FAMILY.observations(policy, device="cpu"), decisions_per_batch=ROWS)(rows)
    evaluator = _evaluator(collected.drawn, collected.expert, policy)
    evaluation = evaluator.evaluate(policy.train(), batch, level="factor", with_values=False)
    counted = evaluation.term_mask
    assert int(counted.sum()) == 3 * ROWS
    assert torch.equal(evaluation.log_probs[counted], evaluation.behavior_log_probs[counted])
    assert bool((evaluation.behavior_log_probs[counted] < -1).all())
    other = CommandFlowSdeEvaluator(dataclasses.replace(evaluator.sampling, temperature=1.0), evaluator.fingerprints)
    with pytest.raises(ValueError, match=rf"drew their spans at temperatures \[{TEMPERATURE}\]"):
        other.evaluate(policy, batch, level="factor", with_values=False)


def _retaining_input_grads(policy) -> list[torch.Tensor]:
    """The input embeddings of every backbone forward from now on, each keeping its gradient."""
    embedded = []

    def keep(_module, _args, output):
        output.retain_grad()
        embedded.append(output)

    policy.backbone.get_input_embeddings().register_forward_hook(keep)
    return embedded


def test_the_joint_gradient_is_the_sum_of_its_branches_and_a_motor_row_reaches_its_span(collected):
    """Through the trainer's objective, the joint policy sum's gradient on every parameter equals the token sum's plus
    the transition sum's, and on the layers past the read layer, which only the tokens reach, it is the token sum's;
    a motor decision's transitions alone send a gradient into the input positions of the span it carries and samples
    no token of."""
    policy = _loaded(collected.expert)
    planning, motor, _ = _one_of_each(collected, policy)
    rows = attach_group_advantages([[planning, motor]], torch.tensor([0.7]))
    batch = CommandFlowUpdateCollator(FAMILY.observations(policy, device="cpu"))(rows)
    embedded = _retaining_input_grads(policy)
    evaluator = _evaluator(collected.store, collected.expert, policy)
    evaluation = evaluator.evaluate(policy.train(), batch, level="factor", with_values=False)
    evaluation = dataclasses.replace(evaluation, old_log_probs=evaluation.behavior_log_probs)
    args = ContinuousPolicyConfig(output_dir="unused", use_cpu=True, report_to="none")
    parameters = [p for p in policy.parameters() if p.requires_grad]

    def gradient(branch: int | None, real: list[bool] = (True, True)) -> list[torch.Tensor]:
        mask = evaluation.term_mask & torch.tensor(real)[:, None, None]
        if branch is not None:
            mask = mask & (evaluation.unit_branch == branch)[..., None]
        objective = clipped_policy_objective(
            dataclasses.replace(evaluation, term_mask=mask), batch, args, CommandFlowSdeEvaluator.BRANCHES
        )
        grads = torch.autograd.grad(objective.policy_sum, parameters, retain_graph=True, allow_unused=True)
        return [torch.zeros_like(p) if g is None else g for p, g in zip(parameters, grads, strict=True)]

    joint, tokens, flow = gradient(None), gradient(0), gradient(1)
    summed = torch.cat([(t + f).flatten() for t, f in zip(tokens, flow, strict=True)])
    total = torch.cat([g.flatten() for g in joint])
    # Equal up to the order backward accumulates the two branches' contributions in.
    assert (summed - total).norm() <= 1e-6 * total.norm()
    past_read = {id(p) for p in CHECK.parameter_groups(policy)["layers_from_read"]}
    token_only = [(t, j) for p, t, j in zip(parameters, tokens, joint, strict=True) if id(p) in past_read]
    assert all(bool(t.any()) for t, _ in token_only)
    for token_grad, joint_grad in token_only:
        torch.testing.assert_close(joint_grad, token_grad, rtol=1e-5, atol=0)
    gradient(1, [False, True])
    start = int(batch["observations"]["attention_mask"][1].sum())
    carried = embedded[0].grad[1, start : start + len(_span(policy, MOVE_TO))]
    assert bool((carried.abs().sum(-1) > 0).all())


@pytest.mark.parametrize(
    ("scope", "branches", "moved"),
    [
        ("full", ["command"], set(CHECK.REACHED["command"])),
        ("action_expert", ["flow"], {"expert"}),
        ("backbone", ["command", "flow"], set(CHECK.GROUPS) - {"expert"}),
    ],
    ids=["token-only", "flow-only-expert", "backbone"],
)
def test_an_ablation_trains_what_its_scope_and_branches_reach(collected, tmp_path, scope, branches, moved):
    """A token-only update of the whole policy leaves the expert as it was, a flow-only update of the expert scores no
    token unit and leaves the backbone, and a backbone update of both branches trains the VLM alone. The trainer gets
    the decisions holding a scored unit alone, each first step scores its branches at ratio 1 and rollout gap 0, and no
    step logs a branch it does not score."""
    argv = _argv(
        tmp_path,
        collected.model_type,
        collected.expert,
        collected.store,
        f"--trainable_scope={scope}",
        scored_branches=branches,
    )
    handed, trainer_init = [], UPDATE.ContinuousPolicyTrainer.__init__

    def recording_init(self, *args, **kwargs):
        handed.extend(kwargs["train_dataset"])
        trainer_init(self, *args, **kwargs)

    history = _update(
        argv,
        mock.patch.object(FAMILY, "load", _forcing_load(MOVE_TO)),
        mock.patch.object(UPDATE.ContinuousPolicyTrainer, "__init__", recording_init),
    )
    decisions = [d.output for t in TrajectoryStore(collected.store) for d in t.decisions]
    holding = [("command" in branches and o.token_ids) or ("flow" in branches and o.flow_trace) for o in decisions]
    assert len(handed) == sum(map(bool, holding))
    logged = {key.removeprefix("ratio/") for entry in history["log"] for key in entry if key.startswith("ratio/")}
    assert logged == set(branches)
    first = history["log"][0]
    for branch in branches:
        assert first[f"ratio/{branch}"] == 1.0 and first[f"rollout_gap/{branch}"] == 0.0, (branch, first)
    start, _ = FAMILY.load(collected.expert, device="cpu")
    updated, _ = FAMILY.load(tmp_path / "update" / "checkpoint-1", device="cpu")
    assert _moved_groups(start, updated) == moved


@pytest.mark.parametrize("branches", [["command", "flow"], ["command"]], ids=["joint", "token-only"])
def test_the_update_refuses_span_tokens_scored_over_a_frozen_backbone_before_loading(collected, tmp_path, branches):
    unloaded = mock.patch.object(FAMILY, "load", side_effect=AssertionError("the policy was loaded"))
    argv = _argv(
        tmp_path,
        collected.model_type,
        collected.expert,
        collected.store,
        "--trainable_scope=action_expert",
        scored_branches=branches,
    )
    with pytest.raises(ValueError, match=r"freezes the backbone, .* Set scored_branches: \[flow\] under it"):
        _update(argv, unloaded)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (("--advantage_estimator=value",), "a critic that pools every feature position"),
        (("--kl_coef=0.1", "--reference_model_name_or_path=reference"), "no closed-form KL to a reference"),
        (("--bf16=true",), "Set bf16: false and bf16_optimizer: false"),
        (("--bf16_optimizer=true",), "Set bf16: false and bf16_optimizer: false"),
        (
            ("--action_expert=flow_expert",),
            "holds a 'vlm_command' flow expert, and action_expert 'flow_expert' trains the 'vlm' family's",
        ),
    ],
    ids=["ppo", "kl", "bf16", "bf16-optimizer", "command-expert-as-plain"],
)
def test_the_update_refuses_what_it_cannot_train_before_loading(collected, tmp_path, overrides, match):
    unloaded = [
        mock.patch.object(family, "load", side_effect=AssertionError("the policy was loaded"))
        for family in LIBERO_FLOW_FAMILIES.values()
    ]
    argv = _argv(tmp_path, collected.model_type, collected.expert, collected.store, *overrides)
    with pytest.raises(ValueError, match=match):
        _update(argv, *unloaded)


def _merged_store(root: Path, *stores: Path) -> Path:
    """One store at ``root`` holding the trajectories, frames and tensors of ``stores``."""
    for store in stores:
        shutil.copytree(store, root, dirs_exist_ok=True)
    return root


def test_the_update_refuses_another_backbone_and_a_store_of_two_settings_before_loading(collected, tmp_path):
    """The expert's record names its backbone, and the store's decisions their sampling settings, so a policy set to
    the other backbone and a store mixing two span bounds stop the update before the expert loads."""
    unloaded = mock.patch.object(FAMILY, "load", side_effect=AssertionError("the policy was loaded"))
    other = next(policy for model_type, policy in POLICIES.items() if model_type != collected.model_type)
    argv = _argv(tmp_path, collected.model_type, collected.expert, collected.store, f"--policy={other}")
    with pytest.raises(ValueError, match=f"sits on a '{collected.model_type}' one: set policy to its model"):
        _update(argv, unloaded)
    mixed = _merged_store(tmp_path / "mixed", collected.store, collected.drawn)
    argv = _argv(tmp_path, collected.model_type, collected.expert, mixed)
    with pytest.raises(ValueError, match="sampled under 2 settings .* one Flow-SDE schedule and span temperature"):
        _update(argv, unloaded)


def test_the_update_refuses_a_plain_flow_expert_before_loading(collected, tmp_path):
    plain = save_tiny_vlm_flow_expert(tmp_path / "plain", collected.model_type)
    unloaded = mock.patch.object(FAMILY, "load", side_effect=AssertionError("the policy was loaded"))
    with pytest.raises(ValueError, match="holds a 'vlm' flow expert, and action_expert 'command_flow_expert' trains"):
        _update(_argv(tmp_path, collected.model_type, plain, collected.store), unloaded)


def _checked(flags: list[str]) -> tuple[int, dict]:
    """check_joint_gradients.py's exit code on ``flags`` and the receipt it printed."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = CHECK.main(flags)
    return code, json.loads(output.getvalue())


def _without_carried_spans(rows_of):
    def dropped(*args, **kwargs):
        return [row if row["span_sampled"] else {**row, "span_ids": []} for row in rows_of(*args, **kwargs)]

    return dropped


def test_check_joint_gradients_passes_and_fails_what_breaks_the_update(collected, monkeypatch):
    """On a planning and a motor decision, scored at the worker's two rows, every unit sits at its recorded
    log-density, the joint gradient is the sum of the branches' and each reaches its groups, a motor decision through
    its carried span too. It fails, naming the cause, on tokens scored at another temperature, on a branch detached
    and on a motor decision that carries no span."""
    flags = ["--model", str(collected.expert), "--store", str(collected.store), "--decisions", "2", "--device", "cpu"]
    monkeypatch.setattr(FAMILY, "load", _forcing_load(MOVE_TO))
    code, receipt = _checked(flags)
    assert code == 0 and not receipt["failures"], receipt["failures"]
    assert receipt["decisions"] == {"planning": 1, "motor": 1, "invalid": 0}
    assert receipt["gaps"] == {"command": 0.0, "flow": 0.0}
    assert receipt["norms"]["flow_motor"]["layers_below_read"] > 0
    scored = CommandFlowConditioning.span_log_probs
    broken = {
        "command: a unit scores": ("span_log_probs", lambda self, t: scored(self, 3 * t)),
        "vision: the command gradient does not reach it": ("span_log_probs", lambda self, t: scored(self, t).detach()),
    }
    for failure, (name, replacement) in broken.items():
        with monkeypatch.context() as patch:
            patch.setattr(CommandFlowConditioning, name, replacement)
            code, receipt = _checked(flags)
        assert code == 1 and any(line.startswith(failure) for line in receipt["failures"]), receipt["failures"]
    monkeypatch.setattr(CHECK, "command_flow_update_rows", _without_carried_spans(CHECK.command_flow_update_rows))
    code, receipt = _checked(flags)
    assert code == 1 and "1 motor decision(s) send no flow gradient" in " ".join(receipt["failures"])


def _toy_trainer(policy: CommandedReachingPolicy, root: Path, version: int, *, sign: float = 1.0, groups: int = 8):
    """One joint GRPO round of the commanded-reaching toy at the policy's current weights: ``groups`` groups of 8
    rollouts from the round's own seeds, each rollout's rows at its group-relative advantage times ``sign``, scored by
    CommandFlowSdeEvaluator through ContinuousPolicyTrainer for two epochs of 32 decisions a step under loss_reduction:
    fixed."""
    tensors = TensorStore(root / "tensors")
    seeds, generator = list(range(8 * version, 8 * version + groups)), torch.Generator().manual_seed(version)
    rollouts = collect_commanded_rollouts(policy, seeds, 8, SDE, tensors, policy_version=version, generator=generator)
    grouped = [trajectory for members in group_rollouts(rollouts) for trajectory in members]
    rewards = torch.tensor([recorded_commanded_reward(trajectory) for trajectory in grouped])
    advantages = sign * group_relative_advantages(rewards, 8, "group", already_gathered=True)
    binding = CommandedReachingRobotPolicy()
    rows = [command_flow_update_rows(t, tensors, binding, policy_version=version) for t in grouped]
    config = ContinuousPolicyConfig(
        output_dir=str(root / "run"),
        use_cpu=True,
        bf16=False,
        per_device_train_batch_size=32,
        num_train_epochs=2,
        learning_rate=3e-4,
        lr_scheduler_type="constant",
        loss_reduction="fixed",
        save_strategy="no",
        logging_steps=1,
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        seed=0,
    )
    return ContinuousPolicyTrainer(
        model=policy,
        args=config,
        train_dataset=attach_group_advantages(rows, advantages),
        data_collator=CommandFlowUpdateCollator(commanded_observations, decisions_per_batch=32),
        parallelism_config=ParallelismConfig(),
        evaluator=CommandFlowSdeEvaluator(CommandFlowSampling(SDE, 1.0, SPAN_TOKENS), reaching_fingerprints(policy)),
    )


def test_the_commanded_toy_carries_its_command_and_scores_both_branches_at_ratio_1(tmp_path):
    """A toy rollout's second decision re-encodes the token its first one drew and counts its transitions alone, and
    the first step, at the 32 rows the rollouts were sampled at, scores every token and transition at exactly its
    recorded log-density."""
    trainer = _toy_trainer(CommandedReachingPolicy(seed=0), tmp_path, 0, groups=4)
    planning, motor = trainer.train_dataset[:2]
    assert planning["span_sampled"] and not motor["span_sampled"]
    assert motor["span_ids"] == planning["span_ids"] and len(planning["span_ids"]) == SPAN_TOKENS
    units = [trainer.evaluator.row_units(row, "factor") for row in (planning, motor)]
    assert units == [SPAN_TOKENS + SDE.num_steps, SDE.num_steps]
    trainer.train()
    first = trainer.state.log_history[0]
    for branch in CommandFlowSdeEvaluator.BRANCHES:
        assert first[f"ratio/{branch}"] == 1.0 and first[f"rollout_gap/{branch}"] == 0.0, (branch, first)


@pytest.mark.parametrize(("sign", "rounds"), [(1.0, 40), (-1.0, 15)], ids=["advantages", "negated"])
def test_joint_grpo_raises_the_commanded_toy_s_reward_and_command_accuracy(tmp_path, sign, rounds):
    """From a warm start whose motor follows its command and whose command head names either target alike, following
    the advantages for 40 rounds must raise the expected reward on held-out episodes by 0.25 and the probability that
    the command names the bit's target by 0.15; 15 rounds of negated advantages must lower them by 0.2 and 0.05."""
    policy, held_out = CommandedReachingPolicy(seed=0), list(range(10_000, 10_016))
    warm_start_commanded_motor(policy, 200, seed=0)
    reward, accuracy = commanded_returns(policy, held_out, 64, SDE, seed=123)
    for version in range(rounds):
        _toy_trainer(policy, tmp_path / f"round-{version}", version, sign=sign).train()
    after = commanded_returns(policy, held_out, 64, SDE, seed=123)
    if sign > 0:
        assert after[0] > reward + 0.25 and after[1] > accuracy + 0.15, (reward, accuracy, after)
    else:
        assert after[0] < reward - 0.2 and after[1] < accuracy - 0.05, (reward, accuracy, after)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
