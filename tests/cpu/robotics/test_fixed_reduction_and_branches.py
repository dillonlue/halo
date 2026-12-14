"""The continuous-policy update's ``loss_reduction: fixed`` and its per-branch clip ranges and metrics, on a toy whose
every unit is one trained log-density: ``fixed`` weighs a unit 1/D at every step whatever the step's unit count, a
branch's metrics are the pooled ones over its units and its units clip at its range, the default update keeps its
pinned losses, gradients and metrics, a resume under another reduction raises, and two gloo ranks update as one rank
accumulating twice."""

import dataclasses
import datetime
import os
import pickle
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel, TrainerCallback

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.distributed import fsdp, mesh
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.rl.policy_evaluation import PolicyEvaluation, PolicyEvaluatorBase
from halo.trainers.continuous_policy.objective import clipped_policy_objective
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config

# Unit slots per decision; a row counts the first ``units`` of them.
UNITS = 3
BRANCHES = ("token", "transition")
# The per-branch metrics, each logged as <metric>/<branch>.
BRANCH_METRICS = ("ratio", "clip_fraction", "approx_kl", "refused_units", "rollout_gap")
PG_TIMEOUT = datetime.timedelta(seconds=180)
# The trainer's step bookkeeping, which the golden below leaves out.
_STEP_BOOKKEEPING = ("learning_rate", "epoch", "step", "parallelism/dp_size")
# What _default_update steps and logs under the default reduction, from an evaluator that labels no branch: a golden,
# since the default must compute exactly this whatever the other reductions and branches do. Held to 1e-6 rather than
# bit for bit, so another CPU's vectorized sums and exps pass.
_DEFAULT_GRADIENTS = [
    [
        [-0.09877576678991318, 0.0, -0.12064499408006668],
        [0.11603081971406937, 0.07398451864719391, 0.0],
        [-0.047817111015319824, 0.0, 0.0],
        [0.11051709949970245, 0.0, 0.13498589396476746],
    ],
    [
        [-0.10384011268615723, 0.0, -0.126830592751503],
        [0.11037193238735199, 0.07037624716758728, 0.0],
        [-0.0502687431871891, 0.0, 0.0],
        [0.10512711107730865, 0.0, 0.12840254604816437],
    ],
]
_DEFAULT_LOGGED = [
    {
        "loss": 0.08828042447566986,
        "grad_norm": 0.27562734484672546,
        "advantage": 0.02500002086162567,
        "approx_kl": 0.032326764427125454,
        "clip_fraction": 0.22500000149011612,
        "ess_fraction": 0.9415990710258484,
        "log_ratio_p01": -0.318000003695488,
        "log_ratio_p50": -0.03749999962747097,
        "log_ratio_p99": 0.34400002658367157,
        "policy_loss": 0.1419316977262497,
        "ratio": 1.03982675075531,
        "refused_units": 0.0,
        "rollout_gap": 0.2224999964237213,
        "skipped_step": 0.0,
    },
    {
        "loss": 0.05333834886550903,
        "grad_norm": 0.2721569836139679,
        "advantage": 0.025000035762786865,
        "approx_kl": 0.025000587105751038,
        "clip_fraction": 0.22500000149011612,
        "ess_fraction": 0.95546555519104,
        "log_ratio_p01": -0.2927500158548355,
        "log_ratio_p50": -0.012500004842877388,
        "log_ratio_p99": 0.29350001364946365,
        "policy_loss": -0.05120685696601868,
        "ratio": 1.0262506008148193,
        "refused_units": 0.0,
        "rollout_gap": 0.2199999913573265,
        "skipped_step": 0.0,
    },
]


class _UnitPolicyConfig(PreTrainedConfig):
    model_type = "unit_policy"

    rows: int = 1


class _UnitPolicy(PreTrainedModel):
    """Each row's units score at trained log-densities of their own, 0 at the start, so a unit's gradient is the weight
    the loss puts on its log-density. A ``PreTrainedModel``, so a trainer checkpoints it."""

    config_class = _UnitPolicyConfig
    base_model_prefix = "unit_policy"

    def __init__(self, rows: int):
        super().__init__(_UnitPolicyConfig(rows=rows))
        self.log_densities = nn.Parameter(torch.zeros(rows, UNITS))
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Draws nothing: every log-density starts at 0."""

    def forward(self, row_index: torch.Tensor) -> torch.Tensor:
        return self.log_densities[row_index]


def _collate(rows: list[dict]) -> dict[str, torch.Tensor]:
    """The rows stacked; a row counts its first ``units`` slots."""
    batch = {
        "row_index": torch.tensor([row["row_index"] for row in rows]),
        "unit_mask": torch.arange(UNITS) < torch.tensor([row["units"] for row in rows])[:, None],
        "rollout_log_probs": torch.tensor([row["rollout_log_probs"] for row in rows]),
        "unit_branch": torch.tensor([row["unit_branch"] for row in rows]),
        "advantages": torch.tensor([row["advantages"] for row in rows]),
        "decision_mask": torch.ones(len(rows), dtype=torch.bool),
    }
    if "old_log_probs" in rows[0]:
        batch["old_log_probs"] = torch.tensor([row["old_log_probs"] for row in rows])
    return batch


class _UnitEvaluator(PolicyEvaluatorBase):
    """One unit of one term per counted slot, scored at the policy's log-density for it."""

    LOGPROB_LEVELS = ("unit",)
    TERM = "unit"
    FROZEN_FIELDS = ("old_log_probs",)
    UNREAD_SETTINGS = ()

    def evaluate(self, model, batch, *, level, with_values):
        old = batch.get("old_log_probs")
        return PolicyEvaluation(
            log_probs=model(batch["row_index"])[..., None],
            behavior_log_probs=batch["rollout_log_probs"][..., None],
            term_mask=self.term_mask(batch, level),
            decision_mask=self.decision_mask(batch),
            old_log_probs=None if old is None else old[..., None],
        )

    def score_before_update(self, model, batch, *, level, with_values):
        evaluation = self.evaluate(model, batch, level=level, with_values=with_values)
        scored = evaluation.log_probs.detach()[..., 0].cpu()
        return evaluation, [{"old_log_probs": log_probs.tolist()} for log_probs in scored]

    def state_values(self, model, batch):
        raise ValueError("_UnitPolicy has no critic")

    def term_mask(self, batch, level):
        return batch["unit_mask"][..., None]

    def decision_mask(self, batch):
        return batch["decision_mask"]

    def row_units(self, row, level):
        return row["units"]

    def snapshot_settings(self):
        return {}


class _BranchedUnitEvaluator(_UnitEvaluator):
    """Labels each unit with the branch its row names for it."""

    BRANCHES = BRANCHES

    def evaluate(self, model, batch, *, level, with_values):
        evaluation = super().evaluate(model, batch, level=level, with_values=with_values)
        return dataclasses.replace(evaluation, unit_branch=batch["unit_branch"])


class _UnlabeledBranchedEvaluator(_UnitEvaluator):
    """Declares branches and labels no unit."""

    BRANCHES = BRANCHES


class _StepGradients(TrainerCallback):
    """Each step's gradient of the log-densities, as the optimizer is about to read it."""

    def __init__(self):
        self.steps: list[torch.Tensor] = []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        self.steps.append(model.log_densities.grad.clone())


def _rows(units: list[int], advantages: list[float], behavior: list[list[float]] | None = None) -> list[dict]:
    """One row per decision; its first unit is a ``token`` unit and the rest are ``transition`` units."""
    return [
        {
            "row_index": index,
            "units": count,
            "rollout_log_probs": behavior[index] if behavior else [0.0] * UNITS,
            "unit_branch": [0] + [1] * (UNITS - 1),
            "advantages": advantage,
        }
        for index, (count, advantage) in enumerate(zip(units, advantages, strict=True))
    ]


def _config(root: Path, **overrides) -> ContinuousPolicyConfig:
    settings = {
        "output_dir": str(root / "run"),
        "use_cpu": True,
        "bf16": False,
        "per_device_train_batch_size": 2,
        "max_steps": 2,
        "logging_steps": 1,
        "learning_rate": 0.05,
        "lr_scheduler_type": "constant",
        "max_grad_norm": 0.0,
        "save_strategy": "no",
        "dataloader_num_workers": 0,
        "report_to": "none",
        "disable_tqdm": True,
        "seed": 0,
    }
    return ContinuousPolicyConfig(**(settings | overrides))


def _trainer(rows, config, evaluator=None, *, parallelism=None, callbacks=()) -> ContinuousPolicyTrainer:
    return ContinuousPolicyTrainer(
        model=_UnitPolicy(len(rows)),
        args=config,
        train_dataset=rows,
        data_collator=_collate,
        parallelism_config=parallelism or ParallelismConfig(),
        evaluator=evaluator or _UnitEvaluator(),
        callbacks=list(callbacks),
    )


def _losses(history: list[dict]) -> list[dict]:
    return [entry for entry in history if "loss" in entry]


@pytest.mark.parametrize("reduction", ["fixed", "decision"])
def test_fixed_weighs_each_unit_over_the_full_steps_decisions_whatever_its_unit_count(tmp_path, reduction):
    """Two steps of two decisions, which hold 5 and 2 or 4 and 3 units between them, every ratio 1 and every advantage
    1: under fixed every counted unit's gradient is -1/D at both steps, D = 2 decisions x 1 micro-batch x 1 rank; under
    decision it is -1/U_s, the step's own unit count."""
    rows = _rows([3, 2, 1, 1], [1.0] * 4)
    counted = torch.arange(UNITS) < torch.tensor([row["units"] for row in rows])[:, None]
    gradients = _StepGradients()
    _trainer(rows, _config(tmp_path, loss_reduction=reduction), callbacks=[gradients]).train()
    unit_counts = []
    for gradient in gradients.steps:
        stepped = gradient.ne(0).any(-1)
        assert int(stepped.sum()) == 2
        units = counted & stepped[:, None]
        unit_counts.append(int(units.sum()))
        weight = 1 / 2 if reduction == "fixed" else 1 / unit_counts[-1]
        torch.testing.assert_close(gradient, torch.where(units, -weight, 0.0), rtol=1e-6, atol=0)
    assert len(unit_counts) == 2 and unit_counts[0] != unit_counts[1]


def test_a_short_last_step_divides_by_a_full_steps_decisions_under_fixed(tmp_path):
    """Three one-decision micro-batches, two accumulated per step: the epoch's second step holds one micro-batch of
    one decision, and its units still weigh -1/2, D = 1 decision x 2 micro-batches x 1 rank, as the first step's do."""
    rows = _rows([2, 1, 3], [1.0] * 3)
    gradients = _StepGradients()
    config = _config(tmp_path, loss_reduction="fixed", per_device_train_batch_size=1, gradient_accumulation_steps=2)
    _trainer(rows, config, callbacks=[gradients]).train()
    first, last = gradients.steps
    assert int(first.ne(0).any(-1).sum()) == 2 and int(last.ne(0).any(-1).sum()) == 1
    for gradient in (first, last):
        torch.testing.assert_close(gradient[gradient.ne(0)], torch.full((int(gradient.ne(0).sum()),), -0.5))


def _labeled_evaluation() -> tuple[PolicyEvaluation, dict[str, torch.Tensor]]:
    """Three decisions: ratios that clip at 0.1 and not at 0.3, one unit past a max_log_ratio of 1, a gap between the
    behavior and the trainer's scores, and a decision whose units are all transitions."""
    log_probs = torch.tensor([[0.12, 0.12, -0.25], [-0.14, 1.5, 0.05], [0.2, -0.2, 0.0]])[..., None].requires_grad_()
    behavior = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.01, -0.02, 0.0]])[..., None]
    old = torch.tensor([[0.02, 0.0, 0.0], [0.0, 0.0, 0.0], [0.03, 0.0, 0.0]])[..., None]
    term_mask = torch.tensor([[True, True, True], [True, True, False], [True, True, False]])[..., None]
    labels = torch.tensor([[0, 1, 1], [0, 1, 1], [1, 1, 1]])
    evaluation = PolicyEvaluation(
        log_probs=log_probs,
        behavior_log_probs=behavior,
        term_mask=term_mask,
        decision_mask=torch.ones(3, dtype=torch.bool),
        old_log_probs=old,
        unit_branch=labels,
    )
    return evaluation, {"advantages": torch.tensor([1.0, -1.0, 0.5])}


def _by_key(groups) -> dict[str, tuple[torch.Tensor, int]]:
    return {key: (value, weight) for metrics, weight in groups for key, value in metrics.items()}


def test_each_branchs_metrics_are_the_pooled_metrics_over_its_units_alone(tmp_path):
    """The labeled evaluation's per-branch metrics equal what the pooled metrics read when its term mask counts only
    that branch's units; each group weighs 1 where the micro-batch holds such a unit of the branch, else 0."""
    evaluation, targets = _labeled_evaluation()
    config = _config(tmp_path, max_log_ratio=1.0, branch_clip_epsilons={"token": [0.1, 0.1]})
    branches = _by_key(clipped_policy_objective(evaluation, targets, config, BRANCHES).branch_metrics)
    assert sorted(branches) == sorted(f"{metric}/{branch}" for metric in BRANCH_METRICS for branch in BRANCHES)
    for index, branch in enumerate(BRANCHES):
        member = evaluation.unit_branch == index
        alone = clipped_policy_objective(
            dataclasses.replace(evaluation, term_mask=evaluation.term_mask & member[..., None]),
            targets,
            config,
            BRANCHES,
        )
        pooled = alone.metrics | alone.usable_metrics
        for metric in BRANCH_METRICS:
            assert torch.equal(branches[f"{metric}/{branch}"][0], pooled[metric]), (metric, branch)
        assert branches[f"ratio/{branch}"][1] == alone.usable_weight == 1
        assert branches[f"rollout_gap/{branch}"][1] == 1
    assert float(branches["refused_units/transition"][0]) == 1 and float(branches["refused_units/token"][0]) == 0
    assert float(branches["clip_fraction/token"][0]) > 0 and float(branches["rollout_gap/token"][0]) > 0
    transitions_only = dataclasses.replace(
        evaluation, term_mask=evaluation.term_mask & (evaluation.unit_branch == 1)[..., None]
    )
    absent = _by_key(clipped_policy_objective(transitions_only, targets, config, BRANCHES).branch_metrics)
    assert {key: weight for key, (_, weight) in absent.items() if key.endswith("/token")} == dict.fromkeys(
        (f"{metric}/token" for metric in BRANCH_METRICS), 0
    )


def test_labels_alone_change_neither_the_loss_nor_the_pooled_metrics(tmp_path):
    """Without branch_clip_epsilons every branch clips at clip_epsilon_low/high, so labeling the units changes nothing
    the unlabeled objective computes."""
    evaluation, targets = _labeled_evaluation()
    config = _config(tmp_path, max_log_ratio=1.0)
    labeled = clipped_policy_objective(evaluation, targets, config, BRANCHES)
    plain = clipped_policy_objective(dataclasses.replace(evaluation, unit_branch=None), targets, config)
    assert plain.branch_metrics == ()
    assert torch.equal(labeled.policy_sum, plain.policy_sum) and torch.equal(labeled.counts, plain.counts)
    for got, want in ((labeled.metrics, plain.metrics), (labeled.usable_metrics, plain.usable_metrics)):
        assert got.keys() == want.keys() and all(torch.equal(got[key], want[key]) for key in want)
    (first,), (second,) = (torch.autograd.grad(parts.policy_sum, evaluation.log_probs) for parts in (labeled, plain))
    assert torch.equal(first, second)


@pytest.mark.parametrize(
    ("epsilons", "flat_token", "flat_transition"),
    [
        ({"token": [0.1, 0.1]}, [True, True], [False, False]),
        ({"transition": [0.1, 0.1]}, [False, False], [True, True]),
        # Asymmetric: the token range is [0.9, 1.3], so only the ratio under 0.9 clips.
        ({"token": [0.1, 0.3]}, [False, True], [False, False]),
    ],
)
def test_token_units_clip_at_their_branchs_range_and_an_unnamed_branch_at_the_default(
    tmp_path, epsilons, flat_token, flat_transition
):
    """A ratio of 1.15 under a positive advantage and one of 0.85 under a negative one, on a token unit and a
    transition unit each: a unit clips at its branch's [low, high] from branch_clip_epsilons, or at
    clip_epsilon_low/high = 0.3 where its branch is not named, and a clipped unit carries no gradient."""
    ratios = torch.tensor([[1.15, 1.15], [0.85, 0.85]])
    log_probs = ratios.log()[..., None].requires_grad_()
    evaluation = PolicyEvaluation(
        log_probs=log_probs,
        behavior_log_probs=torch.zeros(2, 2, 1),
        term_mask=torch.ones(2, 2, 1, dtype=torch.bool),
        decision_mask=torch.ones(2, dtype=torch.bool),
        old_log_probs=torch.zeros(2, 2, 1),
        unit_branch=torch.tensor([[0, 1], [0, 1]]),
    )
    advantages = torch.tensor([1.0, -1.0])
    config = _config(tmp_path, clip_epsilon_low=0.3, clip_epsilon_high=0.3, branch_clip_epsilons=epsilons)
    parts = clipped_policy_objective(evaluation, {"advantages": advantages}, config, BRANCHES)
    (gradient,) = torch.autograd.grad(parts.policy_sum, log_probs)
    flat = torch.tensor([flat_token, flat_transition]).T
    carried = -advantages[:, None] * torch.tensor([[1.15, 1.15], [0.85, 0.85]])
    torch.testing.assert_close(gradient[..., 0], torch.where(flat, 0.0, carried), rtol=1e-6, atol=0)
    branches = _by_key(parts.branch_metrics)
    for branch, expected in zip(BRANCHES, (flat_token, flat_transition), strict=True):
        assert float(branches[f"clip_fraction/{branch}"][0]) == sum(expected) / 2


def test_the_trainer_logs_each_branch_beside_the_pooled_metrics_and_refuses_what_branches_do_not_fit(tmp_path):
    """A labeling evaluator's steps log every <metric>/<branch> and the pooled metrics an unlabeled run logs; a
    branch_clip_epsilons key no evaluator branch carries, unlabeled evaluations from an evaluator declaring branches,
    and malformed labels or epsilons are refused. Every row holds both branches, so every step logs both."""
    rows = _rows([3, 2, 2, 3], [1.0, -0.5, 0.25, -1.0])
    logged = []
    for name, evaluator in (("labeled", _BranchedUnitEvaluator()), ("plain", _UnitEvaluator())):
        trainer = _trainer(rows, _config(tmp_path, output_dir=str(tmp_path / name)), evaluator)
        trainer.train()
        logged.append(_losses(trainer.state.log_history))
    for labeled, plain in zip(*logged, strict=True):
        branch_keys = {f"{metric}/{branch}" for metric in BRANCH_METRICS for branch in BRANCHES}
        assert labeled.keys() - plain.keys() == branch_keys
        assert {key: labeled[key] for key in plain} == plain
    with pytest.raises(
        ValueError, match=r"branch_clip_epsilons names \['tokens'\].*BRANCHES \['token', 'transition'\]"
    ):
        _trainer(rows, _config(tmp_path, branch_clip_epsilons={"tokens": [0.1, 0.1]}), _BranchedUnitEvaluator())
    with pytest.raises(ValueError, match=r"branch_clip_epsilons names \['token'\].*BRANCHES \[\]"):
        _trainer(rows, _config(tmp_path, branch_clip_epsilons={"token": [0.1, 0.1]}))
    with pytest.raises(ValueError, match="sets PolicyEvaluation.unit_branch on every evaluation"):
        _trainer(
            rows, _config(tmp_path, output_dir=str(tmp_path / "unlabeled")), _UnlabeledBranchedEvaluator()
        ).train()
    evaluation, targets = _labeled_evaluation()
    with pytest.raises(ValueError, match=r"holds ids \[0, 1\].*take 0 to 0"):
        clipped_policy_objective(evaluation, targets, _config(tmp_path), ("token",))
    with pytest.raises(ValueError, match="one that declares none sets it on none"):
        clipped_policy_objective(evaluation, targets, _config(tmp_path))
    for wrong in (evaluation.unit_branch.int(), evaluation.unit_branch[:, :2]):
        with pytest.raises(ValueError, match=r"unit_branch must be int64 \[3, 3\]"):
            dataclasses.replace(evaluation, unit_branch=wrong)
    for epsilons, message in (([0.1], "must be \\[low, high\\]"), ([1.0, 0.2], "in \\(0, 1\\)"), ([0.1, 0], "> 0")):
        with pytest.raises(ValueError, match=message):
            _config(tmp_path, branch_clip_epsilons={"token": epsilons})


def _default_update(root: Path) -> tuple[list[torch.Tensor], list[dict]]:
    """Two steps of two micro-batches over four rows of 3, 2, 1 and 3 units, under the behavior denominator at
    recorded densities up to 0.4 nats off the starting policy's, so ratios clip at both ends from the first step."""
    behavior = [[0.3, -0.25, 0.1], [-0.4, 0.05, 0.0], [0.15, 0.0, 0.0], [-0.1, 0.35, -0.3]]
    rows = _rows([3, 2, 1, 3], [1.2, -0.7, 0.5, -0.9], behavior)
    gradients = _StepGradients()
    config = _config(root, gradient_accumulation_steps=2, behavior_gap_tolerance=0.5)
    trainer = _trainer(rows, config, callbacks=[gradients])
    trainer.train()
    return gradients.steps, _losses(trainer.state.log_history)


def test_the_default_reduction_keeps_its_pinned_losses_gradients_and_metrics(tmp_path):
    gradients, logged = _default_update(tmp_path)
    pinned = [{key: value for key, value in entry.items() if key not in _STEP_BOOKKEEPING} for entry in logged]
    assert [entry.keys() for entry in pinned] == [entry.keys() for entry in _DEFAULT_LOGGED]
    for got, want in zip(pinned, _DEFAULT_LOGGED, strict=True):
        assert got == pytest.approx(want, rel=1e-6, abs=1e-9)
    torch.testing.assert_close(torch.stack(gradients), torch.tensor(_DEFAULT_GRADIENTS), rtol=1e-6, atol=1e-9)


def test_a_resume_under_another_loss_reduction_is_refused(tmp_path):
    """The behavior snapshot records loss_reduction: a run under fixed resumes under fixed and not under decision."""
    rows = _rows([3, 2, 1, 1], [1.0, -0.5, 0.25, -1.0])
    settings = {"max_steps": 1, "save_strategy": "steps", "save_steps": 1}
    _trainer(rows, _config(tmp_path, loss_reduction="fixed", **settings)).train()
    checkpoint = str(tmp_path / "run" / "checkpoint-1")
    again = _config(
        tmp_path, output_dir=str(tmp_path / "again"), loss_reduction="fixed", **(settings | {"max_steps": 2})
    )
    _trainer([dict(row) for row in rows], again).train(resume_from_checkpoint=checkpoint)
    other = _config(tmp_path, output_dir=str(tmp_path / "other"), loss_reduction="decision", **settings)
    with pytest.raises(ValueError, match="does not fit this run.*'loss_reduction': 'fixed'"):
        _trainer([dict(row) for row in rows], other).train(resume_from_checkpoint=checkpoint)


def _dp_worker(rank: int, root: str, world: int, accumulation: int, reduction: str) -> None:
    """One rank of a ``world``-rank FSDP2 update of 2 steps of 2-decision micro-batches, ``accumulation`` of them per
    step on each rank; writes the logged steps."""
    rows = _rows([3, 2, 1, 1], [1.0, -0.5, 0.25, -1.0])
    config = _config(Path(root), gradient_accumulation_steps=accumulation, loss_reduction=reduction)
    with patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")):
        parallelism = make_parallelism_config(world_size=world, gpus_per_node=world, rank=rank)
        trainer = _trainer(rows, config, parallelism=parallelism)
    trainer.train()
    with open(os.path.join(root, f"rank{rank}.pkl"), "wb") as handle:
        pickle.dump(_losses(trainer.state.log_history), handle)


def _dp_run(root: Path, world: int, accumulation: int, reduction: str = "fixed") -> list[dict]:
    root.mkdir()
    run_gloo_ranks(_dp_worker, world, str(root), world, accumulation, reduction, pg_timeout=PG_TIMEOUT)
    return pickle.loads((root / "rank0.pkl").read_bytes())


def test_two_gloo_ranks_under_fixed_update_as_one_rank_accumulating_twice(tmp_path):
    """Each step holds all four decisions, 7 units, and every first-step ratio is 1, so its loss is -sum(A_d U_d)/D,
    D = 2 decisions x 2 micro-batches x 1 rank or x 1 micro-batch x 2 ranks; decision divides by the 7 units."""
    single = _dp_run(tmp_path / "dp1", 1, accumulation=2)
    pair = _dp_run(tmp_path / "dp2", 2, accumulation=1)
    decision = _dp_run(tmp_path / "decision", 2, accumulation=1, reduction="decision")
    advantage_units = 1.0 * 3 - 0.5 * 2 + 0.25 * 1 - 1.0 * 1
    assert single[0]["loss"] == pytest.approx(-advantage_units / 4, rel=1e-6)
    assert decision[0]["loss"] == pytest.approx(-advantage_units / 7, rel=1e-6)
    for one, two in zip(single, pair, strict=True):
        assert two["loss"] == pytest.approx(one["loss"], rel=1e-6, abs=1e-9)
        assert two["grad_norm"] == pytest.approx(one["grad_norm"], rel=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
