"""Policy plus inference worker for each supported model, from a Hub id or a checkpoint directory: Qwen3.5 and
Ministral 3 as chat policies, GEM-4-VLA from its release (grown by RoboCasa's domain), a fine-tuned checkpoint, or a
LIBERO release run as trained on native LIBERO or through the LIBERO adapter, and SmolVLA and the VLM flow experts,
command-writing ones among them, on native LIBERO."""

import functools
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from halo.model_loading.dtype import cast_parameters_to_run_dtype
from halo.model_loading.finalization import finalize_loaded_model
from halo.robotics.artifacts import ImageStore, TensorStore
from halo.robotics.frames import FrameOrientation
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES, ChatPolicy, ChatPromptFormat, ChatPromptVersion
from halo.robotics.policies.flow_expert.checkpoints import read_flow_expert_record
from halo.robotics.policies.gem4.checkpoints import (
    gem4_bounds_blocks,
    gem4_bounds_from_blocks,
    is_gem4_release,
    load_gem4_tokenizer,
    load_native_libero_gem4,
    load_robocasa_gem4,
)
from halo.robotics.policies.gem4.libero import Gem4LiberoPolicy
from halo.robotics.policies.gem4.native_libero import Gem4NativeLiberoPolicy, build_gem4_libero_batch
from halo.robotics.policies.gem4.provenance import gem4_fingerprints
from halo.robotics.policies.gem4.release import LiberoRelease, load_release, read_release_meta
from halo.robotics.policies.gem4.robot_policy import GEM4_SCENE_CAMERA, Gem4RobotPolicy
from halo.robotics.policies.libero_flow_families import is_command_flow_family, resolve_libero_flow_family
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase
from halo.robotics.policies.libero_tool_executor import PHASE1_GRASP_LIFT_M
from halo.robotics.policies.libero_tool_policy import LiberoToolCommandPolicy
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.policies.smolvla.libero import (
    SmolVLALiberoPolicy,
    build_libero_fingerprints,
    build_libero_observations,
    smolvla_numerics,
)
from halo.robotics.policies.smolvla.model import SmolVLAPolicy
from halo.robotics.policies.smolvla.release import load_smolvla_checkpoint, load_smolvla_tokenizer
from halo.robotics.policies.vlm_conditioning.libero import libero_flow_embodiment, vlm_flow_libero_fingerprints
from halo.robotics.robocasa import ROBOCASA_STATE_KEYS
from halo.robotics.rollouts.policy_workers import (
    ChatModelWorker,
    CommandFlowModelWorker,
    CommandSpanModelWorker,
    FlowModelWorker,
    Gem4ModelWorker,
)

# Written into a rollout store: the bounds its GEM-4 decisions were normalized with.
GEM4_BOUNDS_FILE = "robocasa_bounds.json"
# Written beside a chat SFT dataset, and kept in the run directory of a checkpoint trained on it: the prompt format.
CHAT_PROMPT_RECORD_FILE = "robocasa_prompt.json"
# How long a flow policy's worker waits to fill a batch. A SmolVLA decision takes about 0.27 s on an H200 whatever its
# batch up to 8, so waiting for the other episodes' simulator steps, tens of milliseconds, costs less than a forward of
# its own.
FLOW_BATCH_WINDOW_S = 0.1
# The rows of a command flow worker's forwards, the micro-batch its update scores them at: fewer than a frozen-backbone
# expert's 8, as that update also holds the backbone's activations for its backward.
COMMAND_FLOW_MAX_BATCH = 4


def resolve_chat_prompt_version(model_name: str, requested: ChatPromptVersion | None) -> ChatPromptVersion:
    """The prompt version a chat checkpoint acts under. A local checkpoint's is the one its
    :data:`CHAT_PROMPT_RECORD_FILE` records, in its directory or the run directory above it; a record without the field
    is version 1, as every one written before versions were. Raises when ``requested`` differs from the record, and
    when a local checkpoint records none and ``requested`` does not name its version: checkpoints fine-tuned before
    versions were recorded were trained on version 1, so a default could show one a prompt it never saw. A Hub release
    is a base model and takes ``requested`` or the default."""
    path = Path(model_name)
    if not path.is_dir():
        return ChatPromptFormat.prompt_version if requested is None else requested
    record = next(
        (d / CHAT_PROMPT_RECORD_FILE for d in (path, path.parent) if (d / CHAT_PROMPT_RECORD_FILE).is_file()), None
    )
    if record is None:
        if requested is None:
            raise ValueError(
                f"{model_name} records no chat prompt version ({CHAT_PROMPT_RECORD_FILE} in it or its run directory). "
                "A checkpoint fine-tuned before prompt versions were recorded was trained on version 1: name its "
                "version with --prompt-version (prompt_version in the environment's kwargs), or copy the SFT "
                f"dataset's {CHAT_PROMPT_RECORD_FILE} into the run directory"
            )
        return requested
    recorded = json.loads(record.read_text())["prompt"].get("prompt_version", 1)
    if requested is not None and requested != recorded:
        raise ValueError(
            f"{model_name} was fine-tuned on chat prompt version {recorded} ({record}), and this run asks for "
            f"version {requested}: the checkpoint would read a prompt it never saw. Drop the requested version, or "
            "use a checkpoint trained on it"
        )
    return recorded


def load_chat_policy(
    model_name: str,
    revision: str | None,
    prompt: ChatPromptFormat,
    images: ImageStore,
    *,
    device: str,
    policy_version: int = 0,
) -> tuple[ChatPolicy, ChatModelWorker]:
    model = AutoModelForImageTextToText.from_pretrained(
        model_name, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    cast_parameters_to_run_dtype(model, torch.bfloat16)
    finalize_loaded_model(model)
    processor = AutoProcessor.from_pretrained(model_name, revision=revision)
    family = model.config.model_type
    if family not in TOOL_CALL_SYNTAXES:
        raise ValueError(f"{model_name} is a {family!r} model; chat policies cover {sorted(TOOL_CALL_SYNTAXES)}")
    policy = ChatPolicy(
        f"{model_name}@{revision}", prompt, images, tool_call_syntax=TOOL_CALL_SYNTAXES[family], processor=processor
    )
    return policy, ChatModelWorker(model, processor, policy_version=policy_version)


def write_gem4_bounds(directory: Path, action_bounds: BoundsQ99, proprio_bounds: BoundsQ99) -> Path:
    path = Path(directory) / GEM4_BOUNDS_FILE
    path.write_text(json.dumps(gem4_bounds_blocks(action_bounds, proprio_bounds), indent=1))
    return path


def read_gem4_bounds(path: Path) -> tuple[BoundsQ99, BoundsQ99]:
    return gem4_bounds_from_blocks(json.loads(Path(path).read_text()))


def load_gem4_policy(
    checkpoint: str,
    images: ImageStore,
    *,
    device: str,
    revision: str | None = None,
    action_bounds: BoundsQ99 | None = None,
    proprio_bounds: BoundsQ99 | None = None,
    scene_camera: str = GEM4_SCENE_CAMERA,
    policy_version: int = 0,
    max_batch: int = 8,
    growth_seed: int = 0,
    fp32_action_decoder: bool = False,
    action_std: float | None = None,
) -> tuple[Gem4RobotPolicy, Gem4ModelWorker]:
    """A fine-tuned checkpoint, a Hub one at ``revision``, normalizes with the bounds its config carries; the release
    carries none, so it takes ``action_bounds`` and ``proprio_bounds``. Bounds passed beside carried ones must equal
    them. ``fp32_action_decoder`` turns the checkpoint's fp32 action decoders on, and ``action_std`` sets the standard
    deviation every action dimension samples at, None keeping the checkpoint's; the policy records the fingerprints of
    what it loaded on every sampled output."""
    if (action_bounds is None) != (proprio_bounds is None):
        raise ValueError("load_gem4_policy takes action_bounds and proprio_bounds together, or neither")
    model = load_robocasa_gem4(
        checkpoint, device=device, dtype=torch.bfloat16, revision=revision, growth_seed=growth_seed
    )
    if action_std is not None:
        model.set_action_std(action_std)
    given = None if action_bounds is None else (action_bounds, proprio_bounds)
    carried = model.config.robocasa_bounds
    if carried is not None:
        carried = gem4_bounds_from_blocks(carried)
        if given is not None and given != carried:
            raise ValueError(
                f"{checkpoint} was trained with other bounds than the ones passed; drop the explicit bounds to use "
                "the checkpoint's own"
            )
    bounds = carried or given
    if bounds is None:
        raise ValueError(f"{checkpoint} carries no RoboCasa bounds; pass action_bounds and proprio_bounds")
    if fp32_action_decoder:
        model.config.fp32_action_decoder = True
    tokenizer = load_gem4_tokenizer(checkpoint, revision=revision)
    policy = Gem4RobotPolicy(
        f"gem4:{checkpoint}",
        images,
        action_bounds=bounds[0],
        proprio_bounds=bounds[1],
        scene_camera=scene_camera,
        fingerprints=gem4_fingerprints(model, tokenizer, *bounds),
    )
    return policy, Gem4ModelWorker(model, tokenizer, policy_version=policy_version, max_batch=max_batch)


def _read_libero_release(release_dir: str) -> LiberoRelease:
    """What the LIBERO release in ``release_dir`` fixes, read from its ``meta.json`` before any weight loads. Raises
    for anything but a release's own directory, since a fine-tune no longer is the policy LIBERO trained."""
    if not is_gem4_release(release_dir):
        raise ValueError(
            f"a LIBERO release runs as it was trained; {release_dir} is not a release directory (meta.json beside "
            "model.pt)"
        )
    return LiberoRelease.from_meta(read_release_meta(release_dir))


def load_gem4_libero_policy(
    release_dir: str,
    images: ImageStore,
    *,
    device: str,
    scene_orientation: FrameOrientation,
    scene_camera: str = GEM4_SCENE_CAMERA,
    policy_version: int = 0,
    max_batch: int = 8,
) -> tuple[Gem4LiberoPolicy, Gem4ModelWorker]:
    """The LIBERO-Object release through the LIBERO adapter, on the domain row and statistics its ``meta.json``
    names. Raises, before any weight loads, for anything but a release's own directory and for a release of another
    LIBERO suite."""
    release = _read_libero_release(release_dir)
    policy = Gem4LiberoPolicy(
        f"gem4:{release_dir}", images, release=release, scene_orientation=scene_orientation, scene_camera=scene_camera
    )
    # The release as released, with its 13 domain rows and no extra decoder.
    model, _ = load_release(release_dir, dtype=torch.bfloat16, device=device)
    worker = Gem4ModelWorker(
        model, load_gem4_tokenizer(release_dir), policy_version=policy_version, max_batch=max_batch
    )
    return policy, worker


def load_gem4_native_libero_policy(
    checkpoint: str,
    images: ImageStore,
    *,
    device: str,
    policy_version: int = 0,
    max_batch: int = 8,
    fp32_action_decoder: bool = False,
    action_std: float | None = None,
) -> tuple[Gem4NativeLiberoPolicy, Gem4ModelWorker]:
    """A LIBERO release of any suite on native LIBERO, or a policy saved after an update of one, on the domain row and
    statistics the release's ``meta.json`` names or the saved config carries (:func:`load_native_libero_gem4`), its
    worker building the model's inputs from LIBERO's shared payload, every sampling forward at ``max_batch`` rows.
    ``fp32_action_decoder`` turns the fp32 action decoders on, and ``action_std`` sets the standard deviation every
    action dimension samples at, None keeping the checkpoint's; the policy records the fingerprints of what it loaded
    on every sampled output. Raises, before any weight loads, for a saved policy that carries no LIBERO release and for
    a release trained on other cameras, state or actions than one LIBERO suite's."""
    model, release = load_native_libero_gem4(checkpoint, device=device)
    worker = Gem4ModelWorker(
        model,
        load_gem4_tokenizer(checkpoint),
        policy_version=policy_version,
        max_batch=max_batch,
        build_batch=functools.partial(build_gem4_libero_batch, release=release),
    )
    if action_std is not None:
        worker.model.set_action_std(action_std)
    if fp32_action_decoder:
        worker.model.config.fp32_action_decoder = True
    fingerprints = gem4_fingerprints(worker.model, worker.tokenizer, release.action_bounds, release.proprio_bounds)
    return Gem4NativeLiberoPolicy(f"gem4:{checkpoint}", images, release=release, fingerprints=fingerprints), worker


def build_smolvla_libero_policy(
    model: str, smolvla: SmolVLAPolicy, checkpoint: Path, images: ImageStore, tensors: TensorStore
) -> SmolVLALiberoPolicy:
    """The LIBERO binding of the SmolVLA a rollout named ``model``, whose files ``checkpoint`` holds: a decision's
    digest names the policy by that name, so an update rebuilds the binding a rollout used from the same name."""
    config = smolvla.config
    return SmolVLALiberoPolicy(
        f"smolvla:{model}", images, tensors, config=config, fingerprints=build_libero_fingerprints(config, checkpoint)
    )


def build_smolvla_observations(smolvla: SmolVLAPolicy, *, device: str):
    """What turns prepared LIBERO payloads into ``smolvla``'s observation tensors on ``device``, for its worker and its
    update alike."""
    return functools.partial(build_libero_observations, load_smolvla_tokenizer(), smolvla.config, device=device)


def load_smolvla_libero_policy(
    model: str,
    images: ImageStore,
    tensors: TensorStore,
    *,
    device: str,
    revision: str | None = None,
    policy_version: int = 0,
    max_batch: int = 8,
    seed: int = 0,
) -> tuple[SmolVLALiberoPolicy, FlowModelWorker]:
    """SmolVLA on native LIBERO: the release by its Hub id or directory, or a saved policy, at its stored dtypes. The
    policy records each decision's path in ``tensors`` with the fingerprints of the files it loaded. The worker runs
    every forward on ``max_batch`` rows, which each rollout records with the rest of :func:`smolvla_numerics`, and
    seeds each decision's noise from ``seed`` and the decision's key."""
    smolvla, checkpoint = load_smolvla_checkpoint(model, revision=revision, device=device)
    policy = build_smolvla_libero_policy(model, smolvla, checkpoint, images, tensors)
    worker = FlowModelWorker(
        smolvla,
        build_smolvla_observations(smolvla, device=device),
        latent_shape=policy.latent_shape,
        describe_numerics=functools.partial(smolvla_numerics, smolvla),
        policy_version=policy_version,
        seed=seed,
        max_batch=max_batch,
        batch_window_s=FLOW_BATCH_WINDOW_S,
    )
    return policy, worker


def load_libero_flow_expert(
    expert: str | Path,
    images: ImageStore,
    tensors: TensorStore,
    *,
    device: str,
    policy_version: int = 0,
    max_batch: int = 8,
    seed: int = 0,
) -> tuple[LiberoFlowPolicyBase, FlowModelWorker]:
    """A saved flow expert of any LIBERO flow family on native LIBERO, from the directory its family saved it to and
    over the backbone its record names. The binding records each decision's path in ``tensors`` with the fingerprints
    of the files it loaded. The worker builds every forward's inputs as the family's training collator does, on
    ``max_batch`` rows, which each rollout records with the rest of the family's numerics, and seeds each decision's
    noise from ``seed`` and the decision's key."""
    family = resolve_libero_flow_family(expert)
    if is_command_flow_family(family):
        raise ValueError(
            f"{expert} holds a {family.name!r} expert, whose decisions sample a command span before the flow: load it "
            "with load_libero_command_flow_expert"
        )
    model, checkpoint_dir = family.load(expert, device=device)
    policy = family.binding(expert, model, checkpoint_dir, images, tensors)
    worker = FlowModelWorker(
        model,
        family.observations(model, device=device),
        latent_shape=policy.latent_shape,
        describe_numerics=functools.partial(family.numerics, model),
        policy_version=policy_version,
        seed=seed,
        max_batch=max_batch,
        batch_window_s=FLOW_BATCH_WINDOW_S,
    )
    return policy, worker


def _load_libero_command_model(expert: str | Path, device: str):
    family = resolve_libero_flow_family(expert)
    if not is_command_flow_family(family):
        raise ValueError(
            f"{expert} holds a {family.name!r} expert, which samples no command span: load it with "
            "load_libero_flow_expert"
        )
    model, checkpoint_dir = family.load(expert, device=device)
    return family, model, checkpoint_dir


def load_libero_command_teacher(
    expert: str | Path,
    images: ImageStore,
    *,
    device: str,
    policy_version: int = 0,
    max_batch: int = COMMAND_FLOW_MAX_BATCH,
    seed: int = 0,
) -> tuple[LiberoToolCommandPolicy, CommandSpanModelWorker]:
    """Load a Phase-1 command VLM and its saved processor to issue commands to the native LIBERO executor."""
    family, model, checkpoint_dir = _load_libero_command_model(expert, device)
    record = read_flow_expert_record(checkpoint_dir, family.record_format)
    policy = LiberoToolCommandPolicy(
        f"command_teacher:{expert}",
        images,
        model.adapter.processor,
        TOOL_CALL_SYNTAXES[model.adapter.model_type],
        embodiment_adapter=libero_flow_embodiment(model.adapter.prompt),
        chunk_steps=model.config.chunk_size,
        max_command_steps=model.config.max_command_steps,
        grasp_lift_m=PHASE1_GRASP_LIFT_M,
        fingerprints=vlm_flow_libero_fingerprints(checkpoint_dir, record),
    )
    worker = CommandSpanModelWorker(
        model,
        family.observations(model, device=device),
        describe_numerics=functools.partial(family.numerics, model),
        policy_version=policy_version,
        seed=seed,
        max_batch=max_batch,
        batch_window_s=FLOW_BATCH_WINDOW_S,
    )
    return policy, worker


def load_libero_command_flow_expert(
    expert: str | Path,
    images: ImageStore,
    tensors: TensorStore,
    *,
    device: str,
    policy_version: int = 0,
    max_batch: int = COMMAND_FLOW_MAX_BATCH,
    seed: int = 0,
) -> tuple[LiberoFlowPolicyBase, CommandFlowModelWorker]:
    """A saved command flow expert on native LIBERO, from the directory its family saved it to and over the backbone
    its record names. The binding records each decision's span and path, the path in ``tensors``, with the
    fingerprints of the files it loaded. The worker builds every forward's inputs as the family's training collator
    does, on ``max_batch`` rows, which each rollout records with the rest of the family's numerics, reads each span in
    the family's tool-call syntax and seeds each decision's tokens and noise from ``seed`` and the decision's key.
    Raises for an expert of a family whose decisions sample no command."""
    family, model, checkpoint_dir = _load_libero_command_model(expert, device)
    policy = family.binding(expert, model, checkpoint_dir, images, tensors)
    worker = CommandFlowModelWorker(
        model,
        family.observations(model, device=device),
        tool_call_syntax=TOOL_CALL_SYNTAXES[model.adapter.model_type],
        build_command_features=family.command_feature_rows(model),
        latent_shape=policy.latent_shape,
        describe_numerics=functools.partial(family.numerics, model),
        policy_version=policy_version,
        seed=seed,
        max_batch=max_batch,
        batch_window_s=FLOW_BATCH_WINDOW_S,
    )
    return policy, worker


def demonstration_arrays(trajectories) -> tuple[np.ndarray, np.ndarray]:
    """Every executed action ``[N, 12]`` and the 16-D state before it ``[N, 16]``, across ``trajectories``."""
    actions, states = [], []
    for trajectory in trajectories:
        for transition in trajectory.transitions:
            actions.append(transition.executed_action)
            state = transition.observation.state
            states.append([v for key in ROBOCASA_STATE_KEYS for v in state[key]])
    return np.asarray(actions, dtype=np.float64), np.asarray(states, dtype=np.float64)
