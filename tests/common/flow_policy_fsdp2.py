"""One rank of a tiny flow policy's Flow-SDE GRPO update through ContinuousPolicyTrainer under torchrun, for the GPU
check that one GPU and two train alike: rollouts sampled through the trainer's own wrapped module at the update's
micro-batch shape, two full-batch steps, and the dtypes the wrapped forward received the velocity's inputs in. Under
``bf16`` the whole policy is bf16 and trains in bf16; under ``frozen_trunk`` the trunk is frozen in bf16 and the
action expert with its projections trains in fp32 under fp32 AdamW. Run as ``torchrun -m tests.common.flow_policy_fsdp2
--policy {smolvla,flow_expert} --precision {bf16,frozen_trunk} --out DIR``; global rank 0 writes
``DIR/world{N}.json``."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import torch

from halo.configs.continuous_policy import ContinuousPolicyConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.robotics.policies.distributions.flow_sde import sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.smolvla.model import SmolVLAPolicy
from halo.robotics.rl.flow_evaluation import FlowSdeEvaluator
from halo.robotics.rl.flow_update_rows import FlowUpdateCollator
from halo.robotics.schema import PolicyFingerprints
from halo.runtime.ranks import is_global_main_process
from halo.trainers.continuous_policy.trainer import ContinuousPolicyTrainer
from tests.common.flow_expert_backbone import tiny_flow_expert_policy, tiny_observations
from tests.common.smolvla_policy import tiny_smolvla_config, tiny_smolvla_inputs

SCHEDULE = FlowSdeSchedule("sqrt_tau", 0.4, 4)
# Eight decisions in micro-batches of four: one rank accumulates two, two ranks take one each.
ROWS, MICRO = 8, 4
FINGERPRINTS = PolicyFingerprints(checkpoint="a" * 64, processor="b" * 64, normalization="c" * 64)
# SmolVLA's trunk, as lerobot freezes it: the vision tower, its connector, the token embedding and the text layers.
SMOLVLA_TRUNK = ("vision_model", "connector", "embed_tokens", "text_layers")


def _policy(name: str, precision: str) -> tuple[torch.nn.Module, dict[str, torch.Tensor], tuple[int, int]]:
    """The tiny policy at ``precision``, one observation per decision, and its noisy chunk's shape."""
    if name == "smolvla":
        with torch.random.fork_rng():
            torch.manual_seed(0)
            policy = SmolVLAPolicy(tiny_smolvla_config())
        observations = tiny_smolvla_inputs(policy.config, batch=ROWS)
        chunk = (policy.config.chunk_size, policy.config.max_action_dim)
        trunk = [getattr(policy, module) for module in SMOLVLA_TRUNK]
    else:
        policy = tiny_flow_expert_policy(seed=0)
        observations = tiny_observations([task % 8 for task in range(ROWS)])
        chunk = (policy.config.chunk_size, policy.config.action_dim)
        trunk = [policy.backbone]
    if precision == "bf16":
        return policy.to(torch.bfloat16), observations, chunk
    for module in trunk:
        module.to(torch.bfloat16).requires_grad_(False)
    return policy, observations, chunk


def _rows(observations: dict[str, torch.Tensor]) -> list[dict]:
    """One row per decision before sampling: its observation tensors and an advantage of either sign."""
    return [
        {
            **{key: value[index] for key, value in observations.items()},
            "advantages": 1.0 if index % 2 else -0.5,
            "trajectory_index": index,
            "executed_steps": 1,
            "decisions_to_end": 0,
        }
        for index in range(ROWS)
    ]


def _sample(trainer: ContinuousPolicyTrainer, rows: list[dict], chunk: tuple[int, int]) -> None:
    """Every rank samples every row's path through the wrapped policy at the update's micro-batch shape, in its
    training mode and context, and records it on the row."""
    model, device = trainer.model, trainer.args.device
    generator = torch.Generator(device=device).manual_seed(1)
    collate = trainer.data_collator
    for start in range(0, ROWS, MICRO):
        batch = rows[start : start + MICRO]
        observations = {key: value.to(device) for key, value in collate.build_observations(batch).items()}
        noise = torch.randn(MICRO, *chunk, generator=generator, device=device)
        with torch.no_grad(), trainer.compute_loss_context_manager():
            conditioning = model.encode_observation(observations)
            trace = sample_flow_trace(lambda x, tau: model.velocity(x, tau, conditioning), SCHEDULE, noise, generator)
        for offset, row in enumerate(batch):
            row |= {
                "flow_states": trace.states[offset].cpu(),
                "flow_times": trace.times.cpu(),
                "flow_diffusion": trace.diffusion.cpu(),
                "rollout_log_probs": trace.log_densities[offset].cpu(),
                "schedule_fingerprint": SCHEDULE.fingerprint,
                "policy_fingerprints": FINGERPRINTS,
            }


def _stacked(keys: tuple[str, ...], rows: list[dict]) -> dict[str, torch.Tensor]:
    """The policy's observation tensors for ``rows``: each of ``keys`` stacked."""
    return {key: torch.stack([row[key] for row in rows]) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("smolvla", "flow_expert"), required=True)
    parser.add_argument("--precision", choices=("bf16", "frozen_trunk"), required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    policy, observations, chunk = _policy(args.policy, args.precision)
    rows = _rows(observations)
    config = ContinuousPolicyConfig(
        output_dir=str(Path(args.out) / f"run-{world}"),
        bf16=args.precision == "bf16",
        # A CPU dry run of one rank; the GPU test always has CUDA.
        use_cpu=not torch.cuda.is_available(),
        optim="adamw_torch",
        per_device_train_batch_size=MICRO,
        gradient_accumulation_steps=ROWS // (MICRO * world),
        max_steps=2,
        logging_steps=1,
        learning_rate=1e-4,
        lr_scheduler_type="constant",
        save_strategy="no",
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        seed=0,
    )
    trainer = ContinuousPolicyTrainer(
        model=policy,
        args=config,
        train_dataset=rows,
        data_collator=FlowUpdateCollator(partial(_stacked, tuple(observations)), decisions_per_batch=MICRO),
        parallelism_config=ParallelismConfig(),
        evaluator=FlowSdeEvaluator(SCHEDULE, FINGERPRINTS),
    )
    _sample(trainer, rows, chunk)
    received = set()

    def record(_module, _args, kwargs):
        received.update(str(kwargs[name].dtype) for name in ("noisy_actions", "timesteps") if name in kwargs)

    trainer.model.register_forward_pre_hook(record, with_kwargs=True)
    trainer.train()
    if is_global_main_process():
        result = {
            "wrapped": type(trainer.model).__name__,
            "trainable_dtypes": sorted({str(p.dtype) for p in trainer.model.parameters() if p.requires_grad}),
            "optimizer": type(
                trainer.optimizer.optimizer if hasattr(trainer.optimizer, "optimizer") else trainer.optimizer
            ).__name__,
            "received": sorted(received),
            "history": [entry for entry in trainer.state.log_history if "loss" in entry],
            "rollout_log_probs": [row["rollout_log_probs"].tolist() for row in rows],
        }
        (Path(args.out) / f"world{world}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
