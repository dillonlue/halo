"""A LIBERO flow SFT run's expert snapshots held to the expert it trained: a callback recording the expert's weights
after every optimizer step, and the check that each ``expert-<step>`` holds the family's files alone and loads through
the family as the weights recorded at its step."""

from collections.abc import Collection, Mapping
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import TrainerCallback

from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.robotics.policies.flow_expert.checkpoints import FLOW_EXPERT_RECORD_FILE, FLOW_HEADS_FILE
from halo.robotics.policies.libero_flow_family import LiberoFlowFamilyBase
from halo.runtime.dtensor import full_cpu_tensor


class ExpertWeightRecorder(TrainerCallback):
    """COLLECTIVE under an FSDP2 wrap. The trained policy's whole expert weights after every optimizer step, by
    step."""

    def __init__(self):
        self.by_step: dict[int, dict[str, torch.Tensor]] = {}

    def on_step_end(self, args, state, control, model=None, **kwargs):
        reshard_fsdp2_modules(model)
        self.by_step[state.global_step] = {
            name: full_cpu_tensor(tensor).clone() for name, tensor in model.expert.state_dict().items()
        }


def record_expert_weights(script, monkeypatch: pytest.MonkeyPatch) -> ExpertWeightRecorder:
    """A recorder appended to the callbacks ``script``, libero_flow_sft.py's module, hands its trainer."""
    recorder = ExpertWeightRecorder()
    build = script.configure_balancing_and_build_callbacks
    monkeypatch.setattr(
        script, "configure_balancing_and_build_callbacks", lambda *args, **kwargs: [*build(*args, **kwargs), recorder]
    )
    return recorder


def assert_expert_snapshots(
    family: LiberoFlowFamilyBase,
    output_dir: Path,
    by_step: Mapping[int, Mapping[str, torch.Tensor]],
    steps: Collection[int],
) -> None:
    """``output_dir`` holds an ``expert-<step>`` for each of ``steps`` and no other. Each holds the weights file, the
    expert's config, the record and the model card alone, no backbone weight, and loads through ``family`` as the
    expert ``by_step`` recorded at its step, which moved from each recorded neighbouring step's."""
    assert sorted(path.name for path in output_dir.glob("expert-*")) == sorted(f"expert-{step}" for step in steps)
    for step in steps:
        directory = output_dir / f"expert-{step}"
        files = sorted(path.name for path in directory.iterdir())
        assert files == sorted((FLOW_HEADS_FILE, "config.json", FLOW_EXPERT_RECORD_FILE, "README.md")), files
        assert not any(name.startswith("backbone.") for name in load_file(directory / FLOW_HEADS_FILE))
        loaded = family.load(directory, device="cpu")[0].expert.state_dict()
        held = by_step[step]
        assert loaded.keys() == held.keys()
        for name, tensor in loaded.items():
            assert torch.equal(tensor, held[name]), (step, name)
        for neighbour in (step - 1, step + 1):
            if neighbour in by_step:
                assert any(not torch.equal(held[name], by_step[neighbour][name]) for name in held), (step, neighbour)
