"""GEM-4-VLA's flow-matching action path beside its regression head: the shared flow expert conditioned on a LIBERO
release's own Gemma states, optionally joined by its pretrained action head's output, over the frozen release. The
backbone reads the state under the release's statistics, as it trained; the expert reads the state, and denoises
actions, under the bounds of its training demonstrations. A trained expert saves apart from the release, with the
record of what conditioned it, and loads back only over the same release."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from halo.robotics.artifacts import canonical_json, file_sha256, sha256_hex
from halo.robotics.policies.fingerprints import tokenizer_state
from halo.robotics.policies.flow_expert.checkpoints import (
    differing_record_keys,
    flow_heads_dtype,
    load_flow_heads,
    read_flow_expert_record,
    save_flow_expert,
)
from halo.robotics.policies.flow_expert.conditioning import ConditioningAdapterBase, FlowConditioning
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.gem4.config import Gem4Config
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.native_libero import build_gem4_libero_batch
from halo.robotics.policies.gem4.release import LiberoRelease
from halo.robotics.policies.normalization import BoundsQ99, denormalize, normalize

# The observation entry holding the state under the expert's bounds; ``proprio`` holds it under the release's, for
# the backbone.
EXPERT_PROPRIO_INPUT = "expert_proprio"
# GEM-4's forward inputs that encode a decision.
_BACKBONE_INPUTS = ("scene_image", "wrist_image", "input_ids", "attention_mask", "proprio", "domain_id")
# Bumped when the conditioning record changes meaning, so an older record is refused instead of misread.
CONDITIONING_FORMAT = "halo-gem4-flow-expert/1"


class Gem4ConditioningAdapter(ConditioningAdapterBase):
    """A LIBERO ``release``'s side of a flow-expert policy, on the release's own domain row. ``encode`` runs the vision
    tower, projectors and Gemma once and hands over Gemma's ``feature_layer`` state (0 the embedding output) at the
    soft prompt, scene, prompt, wrist, proprio and action-query positions, the padded prompt positions masked as the
    action head masks them; ``action_head_features`` appends the pretrained head's output, one token per chunk step.
    Every token is scaled to unit RMS in fp32, as each Gemma layer reads the stream, and handed over in the backbone's
    dtype: the release's per-token RMS spans five orders of magnitude at the embedding output. ``proprio_bounds``
    normalize the 8-D state into the expert's proprioception and ``action_bounds`` map actions to its targets and back,
    while the backbone reads the state under the release's statistics."""

    def __init__(
        self,
        backbone_config: Gem4Config,
        tokenizer: PreTrainedTokenizerBase,
        release: LiberoRelease,
        *,
        feature_layer: int,
        action_head_features: bool,
        proprio_bounds: BoundsQ99,
        action_bounds: BoundsQ99,
    ):
        layers = backbone_config.text_config.num_hidden_layers
        if not 0 <= feature_layer < layers or not 0 <= release.domain_id < backbone_config.num_domains:
            raise ValueError(
                f"Gem4ConditioningAdapter reads a Gemma hidden state in [0, {layers}), below the final norm, on a "
                f"domain row in [0, {backbone_config.num_domains}); got feature_layer {feature_layer} and domain "
                f"{release.domain_id}"
            )
        self.feature_dim = backbone_config.hidden_size
        self.proprio_dim = len(proprio_bounds.q01)
        self.tokenizer = tokenizer
        self.release = release
        self.prompt_max_len = backbone_config.prompt_max_len
        self.feature_layer = feature_layer
        self.action_head_features = action_head_features
        self.proprio_bounds = proprio_bounds
        self.action_bounds = action_bounds
        self.rms_norm_eps = backbone_config.text_config.rms_norm_eps
        head_layers = backbone_config.head_layer_indices if action_head_features else ()
        self.hidden_state_indices = tuple(sorted({feature_layer, *head_layers}))

    def encode(self, backbone: Gem4Policy, observations: Mapping[str, torch.Tensor]) -> FlowConditioning:
        """The conditioning of :func:`build_gem4_flow_observations`' tensors. Raises on other entries and on a row of
        another domain than the release's; the check reads the domains to the host."""
        expected = {*_BACKBONE_INPUTS, EXPERT_PROPRIO_INPUT}
        if set(observations) != expected:
            raise ValueError(
                f"Gem4ConditioningAdapter.encode takes {sorted(expected)}, got {sorted(observations)}: build them "
                "with build_gem4_flow_observations"
            )
        if not bool((observations["domain_id"] == self.release.domain_id).all()):
            raise ValueError(
                f"Gem4ConditioningAdapter runs the release on its domain row {self.release.domain_id}, got domain_id "
                f"{observations['domain_id'].tolist()}"
            )
        inputs = {name: observations[name] for name in _BACKBONE_INPUTS}
        for name in ("scene_image", "wrist_image"):
            inputs[name] = inputs[name].to(backbone.dtype)
        sequence = backbone.encode_sequence(**inputs, hidden_state_indices=self.hidden_state_indices)
        layout = sequence.layout
        hidden = sequence.hidden_states[self.feature_layer]
        mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        mask[:, layout.prompt] = inputs["attention_mask"].bool()
        read = slice(layout.soft_prompt.start, layout.action.stop)
        features, feature_mask = [hidden[:, read]], [mask[:, read]]
        if self.action_head_features:
            head = backbone.action_head_states(sequence, perturb=False, contiguous_states=True)
            features.append(head)
            feature_mask.append(torch.ones(head.shape[:2], dtype=torch.bool, device=head.device))
        joined = torch.cat(features, dim=1).float()
        return FlowConditioning(
            features=F.rms_norm(joined, (joined.shape[-1],), eps=self.rms_norm_eps).to(hidden.dtype),
            feature_mask=torch.cat(feature_mask, dim=1),
            proprio=observations[EXPERT_PROPRIO_INPUT].float(),
        )

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Demonstrated actions ``[..., 7]`` as the expert's fp32 targets, under the bounds :meth:`decode_actions`
        inverts."""
        return normalize(actions.float(), self.action_bounds)

    def decode_actions(self, normalized_actions: torch.Tensor) -> torch.Tensor:
        return denormalize(normalized_actions.float(), self.action_bounds)

    def to_json_dict(self) -> dict[str, Any]:
        """Everything the expert trained under besides the release's weights: the release's suite, domain row and
        statistics, which the backbone reads the state under; the read layer and width and whether the head's output
        joins; the sha256 of the tokenizer's state; and the expert's own bounds."""
        return {
            "release_suite": self.release.suite,
            "domain_id": self.release.domain_id,
            "release_proprio_bounds": asdict(self.release.proprio_bounds),
            "release_action_bounds": asdict(self.release.action_bounds),
            "feature_layer": self.feature_layer,
            "feature_dim": self.feature_dim,
            "action_head_features": self.action_head_features,
            "tokenizer_sha256": sha256_hex(canonical_json(tokenizer_state(self.tokenizer))),
            "proprio_bounds": asdict(self.proprio_bounds),
            "action_bounds": asdict(self.action_bounds),
        }


def build_gem4_flow_observations(
    adapter: Gem4ConditioningAdapter, rows: Sequence[Mapping[str, Any]], *, device: str | torch.device
) -> dict[str, torch.Tensor]:
    """The adapter's observation tensors on ``device`` for rows that each hold a
    :class:`~halo.robotics.policies.libero_policy.LiberoPolicyBase` payload: GEM-4's inputs as the native binding
    builds them, the state among them under the release's statistics, and the state under the expert's bounds.
    Training rows and the inference worker build them alike."""
    observations = build_gem4_libero_batch(adapter.tokenizer, rows, adapter.prompt_max_len, release=adapter.release)
    states = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    observations[EXPERT_PROPRIO_INPUT] = normalize(states, adapter.proprio_bounds)
    return {name: tensor.to(device) for name, tensor in observations.items()}


def build_gem4_flow_policy(
    backbone: Gem4Policy, adapter: Gem4ConditioningAdapter, config: FlowExpertConfig
) -> FlowExpertPolicy:
    """``backbone`` behind a fresh expert drawn in fp32 from the global RNG on the backbone's device. The backbone's
    own forward stays the regression and Gaussian path, untouched, so the policy holds both action paths. Raises for an
    expert of another chunk than the release's."""
    chunk = (backbone.config.action_chunk_len, backbone.config.action_dim)
    if backbone.config.extra_action_dim or (config.chunk_size, config.action_dim) != chunk:
        raise ValueError(
            f"the GEM-4 flow expert denoises the release's own {chunk[0]}x{chunk[1]} chunk, got a "
            f"{config.chunk_size}x{config.action_dim} expert over a backbone with extra_action_dim "
            f"{backbone.config.extra_action_dim}"
        )
    with torch.device(backbone.device):
        return FlowExpertPolicy(config, backbone, adapter)


def gem4_release_identity(release_dir: str | Path, *, name: str, revision: str | None) -> dict[str, Any]:
    """The release a GEM-4 flow expert conditions on, as its record names it: ``name`` and ``revision`` as given, and
    the sha256 of the release directory's ``model.pt``."""
    return {"name": name, "revision": revision, "model_sha256": file_sha256(Path(release_dir) / "model.pt")}


def _record(
    adapter: Gem4ConditioningAdapter, backbone: Gem4Policy, release: Mapping[str, Any], heads_dtype: str
) -> dict[str, Any]:
    config = backbone.config
    return {
        "format": CONDITIONING_FORMAT,
        **adapter.to_json_dict(),
        **({"prompt_max_len": adapter.prompt_max_len} if hasattr(backbone, "prompt_max_len_override") else {}),
        "release": dict(release),
        "backbone_dtype": str(backbone.dtype).removeprefix("torch."),
        "backbone_attn_implementation": {
            "text": config.text_config._attn_implementation,
            "vision": config.vision_config._attn_implementation,
        },
        "flow_heads_dtype": heads_dtype,
    }


def save_gem4_flow_expert(policy: FlowExpertPolicy, directory: str | Path, *, release: Mapping[str, Any]) -> Path:
    """COLLECTIVE under an FSDP2 wrap, every rank calling it. Saves the expert, and any value head, as every flow
    family does, with the record of the adapter's :meth:`~Gem4ConditioningAdapter.to_json_dict`, ``release`` (from
    :func:`gem4_release_identity`), the dtype and attention the release loaded with and the heads' dtype. Raises for
    another adapter and when a backbone parameter trains, since the expert alone then does not rebuild the policy over
    the release."""
    if not isinstance(policy.adapter, Gem4ConditioningAdapter):
        raise ValueError(f"save_gem4_flow_expert saves a Gem4ConditioningAdapter's expert, got {type(policy.adapter)}")
    if any(parameter.requires_grad for parameter in policy.backbone.parameters()):
        raise ValueError(
            "save_gem4_flow_expert saves the expert alone, which rebuilds the policy only over the release as "
            "released; this policy's backbone trains"
        )
    return save_flow_expert(
        policy, directory, lambda: _record(policy.adapter, policy.backbone, release, flow_heads_dtype(policy))
    )


def load_gem4_flow_expert(
    directory: str | Path,
    backbone: Gem4Policy,
    tokenizer: PreTrainedTokenizerBase,
    release: LiberoRelease,
    release_identity: Mapping[str, Any],
) -> FlowExpertPolicy:
    """The policy :func:`save_gem4_flow_expert` wrote, over ``backbone`` (the release ``release_identity`` names,
    loaded as released) and ``tokenizer``: the adapter takes the saved read layer and bounds, and the expert and value
    head their saved dtype, on the backbone's device. Raises, naming the keys, when the release, its suite, row or
    statistics, the tokenizer or the backbone's dtype or attention differ from the record's, and when the saved weights
    are not exactly the rebuilt policy's outside the backbone."""
    record = read_flow_expert_record(directory, CONDITIONING_FORMAT)
    if "prompt_max_len" in record:
        limit = record["prompt_max_len"]
        if type(limit) is not int or limit < 1:
            raise ValueError(f"Invalid prompt_max_len in {directory}: {limit!r}")
        backbone.prompt_max_len_override = limit
        backbone.config.prompt_max_len = limit
    adapter = Gem4ConditioningAdapter(
        backbone.config,
        tokenizer,
        release,
        feature_layer=record["feature_layer"],
        action_head_features=record["action_head_features"],
        proprio_bounds=BoundsQ99.from_stats_block(record["proprio_bounds"]),
        action_bounds=BoundsQ99.from_stats_block(record["action_bounds"]),
    )
    rebuilt = _record(adapter, backbone, release_identity, record["flow_heads_dtype"])
    differing = differing_record_keys(record, rebuilt, nested=("release",))
    if differing:
        saved = record["release"]
        raise ValueError(
            f"load_gem4_flow_expert: this release and tokenizer would condition the expert in {directory} otherwise "
            f"than it trained, in {differing}: load {saved['name']}@{saved['revision']} as released, at "
            f"{record['backbone_dtype']} under {record['backbone_attn_implementation']}"
        )
    policy = FlowExpertPolicy(FlowExpertConfig.from_pretrained(directory), backbone, adapter)
    return load_flow_heads(policy, directory, getattr(torch, record["flow_heads_dtype"]))
