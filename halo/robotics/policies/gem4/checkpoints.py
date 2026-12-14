"""GEM-4-VLA checkpoints for RoboCasa: the release, grown by RoboCasa's domain row on load, or a fine-tune, local or a
Hub repo at a pinned revision, that holds the row, carries the q01/q99 bounds it normalized with in its config and
saves its tokenizer beside its weights."""

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from halo.config_validation import differs_from_default
from halo.robotics.policies.gem4.config import Gem4Config
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.release import (
    GEMMA_REPO,
    GEMMA_REVISION,
    LiberoRelease,
    load_release,
    load_saved_policy,
    read_release_meta,
)
from halo.robotics.policies.gem4.robocasa import PANDA_OMRON_EXTRA_ACTION_DIM, ROBOCASA_NUM_DOMAINS
from halo.robotics.policies.normalization import BoundsQ99


def is_gem4_release(checkpoint: str) -> bool:
    """Whether ``checkpoint`` is the release's own directory (``meta.json`` and ``model.pt``)."""
    return all((Path(checkpoint) / name).is_file() for name in ("meta.json", "model.pt"))


def resolve_gem4_release_dir(name: str, revision: str | None) -> str:
    """The release directory ``name`` names: itself when it holds ``meta.json`` beside ``model.pt``, else the Hub
    snapshot of that repo at ``revision``."""
    return name if is_gem4_release(name) else snapshot_download(name, revision=revision)


def gem4_bounds_blocks(action_bounds: BoundsQ99, proprio_bounds: BoundsQ99) -> dict:
    """The ``action`` and ``proprio`` blocks a rollout store's bounds file and ``Gem4Config.robocasa_bounds`` hold."""
    return {"action": asdict(action_bounds), "proprio": asdict(proprio_bounds)}


def gem4_bounds_from_blocks(blocks: dict) -> tuple[BoundsQ99, BoundsQ99]:
    """``(action_bounds, proprio_bounds)`` from the blocks :func:`gem4_bounds_blocks` writes."""
    return tuple(BoundsQ99.from_stats_block(blocks[name]) for name in ("action", "proprio"))


def resolve_gem4_revision(model_config, *, from_checkpoint: bool) -> str | None:
    """The revision a training script loads its GEM-4 weights at: a ``model_revision`` off its default pins a Hub
    fine-tune's commit, and a policy loading from its resume checkpoint reads a local directory, which has none."""
    if from_checkpoint or not differs_from_default(model_config, "model_revision"):
        return None
    return model_config.model_revision


def _reject_local_revision(checkpoint: str, revision: str | None) -> None:
    """A revision picks a commit of a Hub repo; a local directory, the release's included, loads as it is."""
    if revision is not None and Path(checkpoint).is_dir():
        raise ValueError(
            f"revision {revision!r} names a Hub commit, and {checkpoint} is a local directory, which loads as it is; "
            "drop model_revision, or load the fine-tune by its Hub id"
        )


def load_robocasa_gem4(
    checkpoint: str,
    *,
    device: str,
    dtype: torch.dtype,
    revision: str | None = None,
    growth_seed: int = 0,
    attn_implementation: str | None = None,
) -> Gem4Policy:
    """The release grown here, or a fine-tune as saved, a Hub one at ``revision``; a local directory refuses a
    revision. The grown parts (the RoboCasa row, the extra decoder, the log standard deviations) start from
    ``growth_seed``, so every process builds the same policy. ``attn_implementation`` unset keeps transformers' default
    for both towers."""
    _reject_local_revision(checkpoint, revision)
    if is_gem4_release(checkpoint):
        devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(growth_seed)
            model, _ = load_release(
                checkpoint,
                extra_action_dim=PANDA_OMRON_EXTRA_ACTION_DIM,
                dtype=dtype,
                device=device,
                attn_implementation=attn_implementation,
            )
            model.resize_domains(ROBOCASA_NUM_DOMAINS)
    else:
        model = load_saved_policy(
            checkpoint, revision=revision, dtype=dtype, device=device, attn_implementation=attn_implementation
        )
    if model.config.num_domains != ROBOCASA_NUM_DOMAINS:
        raise ValueError(
            f"{checkpoint} has {model.config.num_domains} domains; RoboCasa's row needs {ROBOCASA_NUM_DOMAINS}"
        )
    return model


def libero_release_block(release: LiberoRelease) -> dict:
    """``release`` as ``Gem4Config.libero_release`` holds it: its suite, domain row and statistics blocks."""
    return {
        "suite": release.suite,
        "domain_id": release.domain_id,
        **gem4_bounds_blocks(release.action_bounds, release.proprio_bounds),
    }


def resolve_native_libero_release(checkpoint: str) -> LiberoRelease:
    """The LIBERO release a native-LIBERO GEM-4 ``checkpoint`` runs as, read before any weight loads: a release
    directory's ``meta.json``, or the ``libero_release`` a saved policy's config carries. Raises for a directory that
    is neither, and for a saved policy whose config carries none, which no longer says which row and statistics it runs
    on."""
    if is_gem4_release(checkpoint):
        return LiberoRelease.from_meta(read_release_meta(checkpoint))
    if not (Path(checkpoint) / "config.json").is_file():
        raise ValueError(
            f"{checkpoint} is neither a LIBERO release directory (meta.json beside model.pt) nor a saved GEM-4 policy "
            "(config.json beside its weights)"
        )
    block = Gem4Config.from_pretrained(checkpoint).libero_release
    if block is None:
        raise ValueError(
            f"{checkpoint} is a saved GEM-4 policy whose config carries no libero_release, so nothing names the LIBERO "
            "release, row and statistics it runs on: give a LIBERO release directory, or a policy saved after "
            "load_native_libero_gem4 loaded it"
        )
    action_bounds, proprio_bounds = gem4_bounds_from_blocks(block)
    return LiberoRelease(
        suite=block["suite"], domain_id=block["domain_id"], action_bounds=action_bounds, proprio_bounds=proprio_bounds
    )


def load_native_libero_gem4(
    checkpoint: str,
    *,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str | Mapping[str, str] | None = None,
) -> tuple[Gem4Policy, LiberoRelease]:
    """A LIBERO release as released, or a policy saved after an update of one, cast whole to ``dtype`` under
    ``attn_implementation`` (one kernel, or one per tower), and the release it runs as
    (:func:`resolve_native_libero_release`, checked before any weight loads). A release's config is given its
    ``libero_release``, so every save of the policy carries it."""
    release = resolve_native_libero_release(checkpoint)
    if is_gem4_release(checkpoint):
        model, _ = load_release(checkpoint, dtype=dtype, device=device, attn_implementation=attn_implementation)
        model.config.libero_release = libero_release_block(release)
    else:
        model = load_saved_policy(checkpoint, dtype=dtype, device=device, attn_implementation=attn_implementation)
    return model, release


def load_gem4_tokenizer(checkpoint: str, revision: str | None = None) -> PreTrainedTokenizerBase:
    """Gemma-4's tokenizer for the release, which ships none; a fine-tune's own, which it must hold, a Hub one at
    ``revision``. A local directory refuses a revision."""
    _reject_local_revision(checkpoint, revision)
    if is_gem4_release(checkpoint):
        return AutoTokenizer.from_pretrained(GEMMA_REPO, revision=GEMMA_REVISION)
    return AutoTokenizer.from_pretrained(checkpoint, revision=revision)
