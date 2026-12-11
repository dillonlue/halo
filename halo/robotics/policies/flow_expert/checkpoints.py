"""A flow expert saved apart from its backbone: every weight outside the backbone in one file at the one dtype they
hold, the expert's config, and the record its family writes of what conditioned it. A family reads the record back
under its own format, and loads the weights only once the record it rebuilds over the backbone at hand matches it. A
training run may also save it every so many steps beside its trainer checkpoints."""

import json
import logging
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import TrainerCallback

from halo.checkpoint.config_export import save_model_config
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.runtime.consensus import barrier_on_exit
from halo.runtime.dtensor import gather_full_tensors
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Every weight outside the backbone: the expert's, and the value head's when the policy has one.
FLOW_HEADS_FILE = "flow_heads.safetensors"
# The JSON record a family saves beside its expert; its ``format`` names the family.
FLOW_EXPERT_RECORD_FILE = "conditioning.json"


def _is_flow_head(name: str) -> bool:
    return not name.startswith("backbone.")


def flow_heads_dtype(policy: FlowExpertPolicy) -> str:
    """The one dtype every parameter outside the backbone holds, as a record names it; raises on a mix, which no load
    could rebuild."""
    dtypes = {parameter.dtype for name, parameter in policy.named_parameters() if _is_flow_head(name)}
    if len(dtypes) != 1:
        raise ValueError(
            f"a flow expert's weights outside the backbone hold several dtypes, {sorted(map(str, dtypes))}"
        )
    return str(dtypes.pop()).removeprefix("torch.")


def save_flow_expert(
    policy: FlowExpertPolicy, directory: str | Path, build_record: Callable[[], Mapping[str, Any]]
) -> Path:
    """COLLECTIVE under an FSDP2 wrap, every rank calling it. Writes every weight outside the backbone (the expert's
    and any value head's) at their dtype, the expert's config and the record ``build_record`` returns as
    :data:`FLOW_EXPERT_RECORD_FILE` into ``directory``, and returns it. ``build_record`` runs on every rank once the
    policy is resharded and its weights gathered, so it may read parameters and run collectives."""
    reshard_fsdp2_modules(policy)
    save_rank = is_fs_save_rank()
    heads = gather_full_tensors(
        ((name, tensor) for name, tensor in policy.state_dict().items() if _is_flow_head(name)), retain=save_rank
    )
    record = build_record()
    directory = Path(directory)
    with barrier_on_exit(f"Writing the flow expert to {directory}"):
        if save_rank:
            directory.mkdir(parents=True, exist_ok=True)
            save_file({name: tensor.contiguous() for name, tensor in heads.items()}, directory / FLOW_HEADS_FILE)
            save_model_config(policy, str(directory))
            (directory / FLOW_EXPERT_RECORD_FILE).write_text(json.dumps(record, indent=1, sort_keys=True))
    return directory


class FlowExpertSnapshotCallback(TrainerCallback):
    """COLLECTIVE under an FSDP2 wrap, on every rank at the same step. Every ``every`` optimizer steps, saves the
    expert into ``<output_dir>/expert-<step>`` through ``save``, the family's save of the policy the run makes at its
    end, which takes the directory and returns it."""

    def __init__(self, save: Callable[[Path], Path], every: int):
        self.save = save
        self.every = every

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0:
            directory = self.save(Path(args.output_dir) / f"expert-{state.global_step}")
            if is_global_main_process():
                logger.info("Saved the flow expert at step %d to %s", state.global_step, directory)


def read_flow_expert_record(directory: str | Path, record_format: str) -> dict[str, Any]:
    """The record saved beside the expert in ``directory``; raises when its ``format`` is not ``record_format``."""
    path = Path(directory) / FLOW_EXPERT_RECORD_FILE
    record = json.loads(path.read_text())
    if record.get("format") != record_format:
        raise ValueError(f"{path} is not a {record_format} record")
    return record


def differing_record_keys(
    saved: Mapping[str, Any], rebuilt: Mapping[str, Any], *, nested: Collection[str] = ()
) -> list[str]:
    """The keys whose values differ between ``saved``, a record as read back, and ``rebuilt``, the one the backbone at
    hand would write, after a JSON round trip so tuples compare as the lists a record holds: sorted, then each key of
    ``nested`` compared entry by entry and named ``<key>.<entry>``."""
    rebuilt = json.loads(json.dumps(rebuilt))
    differing = [
        key
        for key in sorted(saved.keys() | rebuilt.keys())
        if key not in nested and saved.get(key) != rebuilt.get(key)
    ]
    for key in nested:
        inner, rebuilt_inner = saved.get(key, {}), rebuilt.get(key, {})
        differing += [
            f"{key}.{entry}"
            for entry in sorted(inner.keys() | rebuilt_inner.keys())
            if inner.get(entry) != rebuilt_inner.get(entry)
        ]
    return differing


def load_flow_heads(
    policy: FlowExpertPolicy, directory: str | Path, dtype: torch.dtype, *, kept: nn.Module | None = None
) -> FlowExpertPolicy:
    """``policy`` with :data:`FLOW_HEADS_FILE` from ``directory`` loaded into every module outside its backbone, each
    moved to the backbone's device at ``dtype``; ``kept``, a submodule of the policy the file was saved without, keeps
    the weights it was built with. Raises, naming the keys, when the file's weights are not exactly the policy's
    outside the backbone and ``kept``."""
    path = Path(directory) / FLOW_HEADS_FILE
    weights = load_file(path)
    expected = {name for name in policy.state_dict() if _is_flow_head(name)}
    if kept is not None:
        prefix = next(name for name, module in policy.named_modules() if module is kept)
        expected -= {f"{prefix}.{name}" for name in kept.state_dict()}
    if weights.keys() != expected:
        raise ValueError(
            f"{path} holds {sorted(weights.keys() - expected)} beyond and lacks {sorted(expected - weights.keys())} "
            "of the policy its config rebuilds"
        )
    device = next(policy.backbone.parameters()).device
    for name, module in policy.named_children():
        if name != "backbone":
            module.to(device=device, dtype=dtype)
    policy.load_state_dict(weights, strict=False)
    # The worker and the update both load through here, so each computes at the pinned fp32 precision.
    configure_float32_matmul_precision()
    return policy
