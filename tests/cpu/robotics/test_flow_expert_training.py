"""The flow expert's supervised training on a tiny backbone: on a bimodal toy it learns both modes and their mass,
sampled with the deterministic ``zero`` schedule, where an MSE regression head on the same features predicts their
mean; and Halo's SFT trainer trains it in each mode the SFT path's own knobs select (a frozen backbone, LoRA on the
backbone through PEFT, a full fine-tune), lowers the flow-matching loss and saves a checkpoint that reloads, while the
flags it adds under Liger are refused."""

import math

import pytest
import torch
from safetensors.torch import load_file
from torch import nn
from trl import SFTConfig

from halo.configs.script_arguments import CommonScriptArguments, ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.robotics.policies.distributions.flow_sde import sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.flow_expert_backbone import (
    TINY_BACKBONE_LORA_TARGETS,
    TINY_STATE_DIM,
    TinyAdapter,
    TinyBackbone,
    tiny_flow_expert_config,
    tiny_flow_expert_policy,
)
from tests.common.tiny_models import word_level_tokenizer

# Two instructions, each a pair of opposite modes ±m: the second's positive mode holds three quarters of the mass.
TASKS = torch.tensor([2, 3])
MODES = torch.tensor([[0.8, 0.8], [0.6, -0.6]])
POSITIVE_MASS = torch.tensor([0.5, 0.75])
DEMONSTRATION_STD = 0.05
# A sample counts as on a mode when every step of its chunk lies this close to it.
MODE_RADIUS = 0.25
NATIVE = FlowSdeSchedule("zero", 0.0, 10)


def _toy_batch(size: int, generator: torch.Generator) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Observations of random instructions, their task indices and demonstrated chunks ``[size, 2, 2]``, each chunk
    one of its task's modes plus a little noise."""
    which = torch.randint(0, len(TASKS), (size,), generator=generator)
    input_ids = torch.stack([TASKS[which], torch.full((size,), 4), torch.full((size,), 5), torch.zeros(size)], 1)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[:, -1] = 0
    sign = torch.where(torch.rand(size, generator=generator) < POSITIVE_MASS[which], 1.0, -1.0)
    actions = (sign[:, None] * MODES[which])[:, None, :] + DEMONSTRATION_STD * torch.randn(
        size, 2, 2, generator=generator
    )
    observations = {
        "input_ids": input_ids.long(),
        "attention_mask": attention_mask.long(),
        "state": torch.randn(size, TINY_STATE_DIM, generator=generator),
    }
    return observations, which, actions


def _task_observations(task: int, size: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[task, 4, 5, 0]] * size),
        "attention_mask": torch.tensor([[1, 1, 1, 0]] * size),
        "state": torch.randn(size, TINY_STATE_DIM, generator=generator),
    }


def _mode_shares(chunks: torch.Tensor, mode: torch.Tensor) -> tuple[float, float]:
    """The share of chunks on either mode ±``mode``, and the positive mode's share of those."""
    to_positive = (chunks - mode).norm(dim=-1).amax(dim=-1)
    to_negative = (chunks + mode).norm(dim=-1).amax(dim=-1)
    on_mode = torch.minimum(to_positive, to_negative) < MODE_RADIUS
    positive = (on_mode & (to_positive < to_negative)).sum()
    return float(on_mode.float().mean()), float(positive / on_mode.sum().clamp_min(1))


def test_the_expert_learns_both_modes_where_a_regression_head_predicts_their_mean():
    """Measured with these seeds: the flow puts 94% and 96% of its samples on a mode, with positive shares 0.51 and
    0.78 against 0.5 and 0.75; the regression head puts none on a mode."""
    policy = tiny_flow_expert_policy(seed=0)
    policy.backbone.requires_grad_(False)
    with torch.random.fork_rng():
        torch.manual_seed(1)
        regression = nn.Sequential(
            nn.Linear(policy.adapter.feature_dim + TINY_STATE_DIM, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )

    def regress(observations):
        with torch.no_grad():
            conditioning = policy.encode_observation(observations)
        kept = conditioning.feature_mask[..., None].float()
        pooled = (conditioning.features * kept).sum(dim=1) / kept.sum(dim=1)
        return regression(torch.cat([pooled, conditioning.proprio], dim=1)).view(-1, 2, 2)

    flow_optimizer = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=3e-3)
    regression_optimizer = torch.optim.Adam(regression.parameters(), lr=3e-3)
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    for _ in range(800):
        observations, _, actions = _toy_batch(256, generator)
        loss = policy(**observations, actions=actions, target_mask=torch.ones(256, 2, dtype=torch.bool)).loss
        flow_optimizer.zero_grad()
        loss.backward()
        flow_optimizer.step()
        regression_loss = (regress(observations) - actions).square().mean()
        regression_optimizer.zero_grad()
        regression_loss.backward()
        regression_optimizer.step()

    for task, mode, mass in zip(TASKS.tolist(), MODES, POSITIVE_MASS.tolist(), strict=True):
        observations = _task_observations(task, 2000, generator)
        with torch.no_grad():
            conditioning = policy.encode_observation(observations)
            trace = sample_flow_trace(
                lambda x, tau, c=conditioning: policy.velocity(x, tau, c),
                NATIVE,
                torch.randn(2000, 2, 2, generator=generator),
            )
            predicted = regress(observations)
        on_mode, positive = _mode_shares(trace.states[:, -1], mode)
        assert on_mode > 0.9, (task, on_mode)
        assert abs(positive - mass) < 0.06, (task, positive, mass)
        regression_on_mode, _ = _mode_shares(predicted, mode)
        assert regression_on_mode < 0.01, (task, regression_on_mode)
        mean = (2 * mass - 1) * mode
        assert (predicted.mean(dim=(0, 1)) - mean).norm() < 0.1, (task, predicted.mean(dim=(0, 1)), mean)


class _Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _collate(rows):
    batch = {name: torch.tensor([row[name] for row in rows]) for name in ("input_ids", "attention_mask")}
    batch["state"] = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    batch["actions"] = torch.tensor([row["actions"] for row in rows], dtype=torch.float32)
    batch["target_mask"] = torch.tensor([row["target_mask"] for row in rows], dtype=torch.bool)
    return batch


def _toy_rows(size: int) -> _Rows:
    """Demonstration rows as a collator reads them, the last step of every fourth chunk past its episode's end."""
    observations, _, actions = _toy_batch(size, torch.Generator().manual_seed(1))
    target_mask = torch.ones(size, 2, dtype=torch.bool)
    target_mask[::4, 1] = False
    actions[::4, 1] = 0.0
    return _Rows(
        [
            {
                **{name: tensor[row].tolist() for name, tensor in observations.items()},
                "actions": actions[row].tolist(),
                "target_mask": target_mask[row].tolist(),
            }
            for row in range(size)
        ]
    )


def _fixed_draw_loss(policy: FlowExpertPolicy, batch: dict) -> float:
    """The loss at one fixed noise and time draw, so two evaluations differ only by the weights."""
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(7)
        return float(policy(**batch).loss)


def _sft_trainer(policy: FlowExpertPolicy, rows: _Rows, tmp_path, *, peft_config=None, **overrides):
    """Halo's SFT trainer over ``rows`` on CPU, with the settings the policy needs and ``overrides`` on top. The global
    RNG is seeded first, so PEFT's adapter draws do not depend on what ran before."""
    fields = {
        "output_dir": str(tmp_path / "run"),
        "use_cpu": True,
        "bf16": False,
        "gradient_checkpointing": False,
        "per_device_train_batch_size": 16,
        "max_steps": 40,
        "logging_steps": 10,
        "learning_rate": 1e-2,
        "lr_scheduler_type": "constant",
        "save_strategy": "steps",
        "save_steps": 40,
        "use_liger_kernel": False,
        "remove_unused_columns": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "label_names": ["actions"],
        "dataloader_num_workers": 0,
        "report_to": "none",
        "disable_tqdm": True,
        "seed": 0,
    }
    torch.manual_seed(0)
    return DistributedSFTTrainer(
        model=policy,
        args=SFTConfig(**{**fields, **overrides}),
        train_dataset=rows,
        eval_dataset=rows,
        processing_class=word_level_tokenizer(),
        data_collator=_collate,
        peft_config=peft_config,
        parallelism_config=ParallelismConfig(),
    )


@pytest.mark.parametrize("mode", ["frozen", "lora", "full"])
def test_halos_sft_trainer_trains_the_policy_in_each_backbone_mode(mode, tmp_path):
    """The SFT path's own knobs pick the mode: ``freeze_layers_patterns`` freezes the backbone, ``use_peft`` with the
    backbone's projections as targets and the expert in ``lora_modules_to_save`` adapts it through PEFT's plain
    ``PeftModel`` (no task type: PEFT's causal-LM model wraps a generating forward), and neither trains it whole."""
    policy = tiny_flow_expert_policy(seed=0)
    args = CommonScriptArguments(dataset="unused", freeze_layers_patterns=["backbone.*"] if mode == "frozen" else None)
    model_config = ModelArguments(
        use_peft=mode == "lora",
        lora_task_type=None,
        lora_target_modules=TINY_BACKBONE_LORA_TARGETS,
        lora_modules_to_save=["expert"],
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
    )
    peft_config = configure_adapter_training(args, policy, model_config, expected_task_type=None)
    rows = _toy_rows(64)
    batch = _collate(rows.rows)
    before = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
    loss_before = _fixed_draw_loss(policy, batch)
    trainer = _sft_trainer(policy, rows, tmp_path, peft_config=peft_config)
    trainer.train()
    assert all(math.isfinite(entry["loss"]) for entry in trainer.state.log_history if "loss" in entry)
    assert math.isfinite(trainer.evaluate()["eval_loss"])
    assert _fixed_draw_loss(policy, batch) < 0.8 * loss_before

    changed = {
        name
        for name, parameter in policy.named_parameters()
        if name in before and not torch.equal(parameter, before[name])
    }
    backbone = {name for name in before if name.startswith("backbone.")}
    if mode == "full":
        assert backbone <= changed
    else:
        assert not backbone & changed, "the backbone's own weights stay as loaded"
    if mode == "lora":
        adapters = [name for name, parameter in policy.named_parameters() if "lora_" in name]
        assert adapters and all(name.startswith("backbone.") for name in adapters)
        assert all(
            not torch.equal(parameter, torch.zeros_like(parameter))
            for name, parameter in policy.named_parameters()
            if "lora_B" in name
        )
        trained_expert = {
            name
            for name, parameter in policy.named_parameters()
            if name.startswith("expert.modules_to_save.") and parameter.requires_grad
        }
        assert trained_expert
    else:
        assert {name for name in before if name.startswith("expert.")} <= changed

    if mode == "frozen":
        saved = load_file(tmp_path / "run" / "checkpoint-40" / "model.safetensors")
        reloaded = FlowExpertPolicy(tiny_flow_expert_config(), TinyBackbone(24), TinyAdapter(24))
        reloaded.load_state_dict(saved)
        with torch.no_grad():
            assert _fixed_draw_loss(reloaded, batch) == _fixed_draw_loss(policy, batch)


def test_the_sft_trainers_liger_flags_are_refused_before_they_reach_the_adapter(tmp_path):
    """Under Halo's default ``use_liger_kernel: true`` the trainer adds boolean flags to every forward's inputs; the
    policy refuses them by name instead of handing them to the adapter as observations."""
    policy = tiny_flow_expert_policy(seed=0)
    policy.backbone.requires_grad_(False)
    trainer = _sft_trainer(policy, _toy_rows(16), tmp_path, use_liger_kernel=True, max_steps=1)
    with pytest.raises(ValueError, match=r"\['return_token_accuracy', 'skip_logits', 'use_token_scaling'\]"):
        trainer.train()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
