#!/usr/bin/env python
"""Run closed-loop RoboCasa365 or native LIBERO episodes with one policy and store them as policy_rollout trajectories.

Runs on the simulator a frozen ``--cohort`` was frozen against, or the one serving ``--scene-split`` for seeded
``--task`` episodes: halo-robocasa for RoboCasa's splits, halo-libero for LIBERO's suites. Launches ``--sim-workers``
of its servers with ``--sim-python`` (the simulator environment's interpreter), loads the policy's binding to that
simulator on ``--device`` (chat and GEM-4 on RoboCasa; SmolVLA, saved flow experts and GEM-4's LIBERO releases on
LIBERO), and writes each episode to ``--store``. Prints one JSON line per episode and a summary with success, throughput,
the corrections issued and the decisions shown one, and for a command flow expert how often its spans parse and how long
its commands run."""

import argparse
import asyncio
import dataclasses
import json
import time
from collections import Counter
from pathlib import Path
from typing import get_args

from halo.robotics.artifacts import ImageStore, TrajectoryStore
from halo.robotics.datasets.splits import read_split, write_split_manifests
from halo.robotics.evaluation.cohorts import EvaluationCohort, read_cohort
from halo.robotics.feedback.feedback_workers import (
    FeedbackTrigger,
    ModelFeedbackWorker,
    OracleFeedbackWorker,
    RuleFeedbackWorker,
    build_feedback_hook,
)
from halo.robotics.frames import FrameOrientation
from halo.robotics.libero import LIBERO_BACKEND, LIBERO_CAMERAS, LIBERO_FRAME_ORIENTATION, LIBERO_SCENE_CAMERA
from halo.robotics.policies.chat_policy import ChatPolicy, ChatPromptFormat, ChatPromptVersion
from halo.robotics.policies.flow_expert.checkpoints import read_flow_expert_record
from halo.robotics.policies.gem4.checkpoints import is_gem4_release, resolve_native_libero_release
from halo.robotics.policies.gem4.libero import Gem4LiberoPolicy
from halo.robotics.policies.gem4.native_libero import GEM4_LIBERO_CAMERA_FOR, Gem4NativeLiberoPolicy
from halo.robotics.policies.gem4.robocasa import robocasa_bounds
from halo.robotics.policies.gem4.robot_policy import GEM4_SCENE_CAMERA, GEM4_WRIST_CAMERA, Gem4RobotPolicy
from halo.robotics.policies.libero_flow_families import is_command_flow_family, resolve_libero_flow_family
from halo.robotics.policies.libero_tool_policy import LiberoToolCommandPolicy
from halo.robotics.policies.policy_base import RobotPolicyBase
from halo.robotics.policies.smolvla.libero import SmolVLALiberoPolicy
from halo.robotics.policies.smolvla.release import get_native_num_steps, resolve_smolvla_checkpoint
from halo.robotics.robocasa import ROBOCASA_BACKEND, ROBOCASA_CAMERAS, ROBOCASA_STATE_KEYS
from halo.robotics.rollouts.episode_runner import (
    RolloutSettings,
    collect_rollouts,
    collect_teacher_trajectories,
    reject_unread_feedback,
)
from halo.robotics.rollouts.policy_loading import (
    GEM4_BOUNDS_FILE,
    demonstration_arrays,
    load_chat_policy,
    load_gem4_libero_policy,
    load_gem4_native_libero_policy,
    load_gem4_policy,
    load_libero_command_flow_expert,
    load_libero_command_teacher,
    load_libero_flow_expert,
    load_smolvla_libero_policy,
    read_gem4_bounds,
    resolve_chat_prompt_version,
    write_gem4_bounds,
)
from halo.robotics.rollouts.policy_workers import (
    COMMAND_SAMPLING,
    FLOW_SCHEDULE_SAMPLING,
    build_command_flow_sampling,
    build_flow_sampling,
    resolve_command_flow_sampling,
    resolve_command_span_settings,
    resolve_flow_schedule,
)
from halo.robotics.schema import EpisodeSpec
from halo.robotics.simulation.backend import SimulatorBackend
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool, build_simulator_pool
from scripts.cli_arguments import SIMULATOR_BACKENDS, add_flow_schedule_args, resolve_flow_schedule_args

# The flow-matching policies, each on native LIBERO: SmolVLA's release, a saved expert of any LIBERO flow family whose
# decisions sample no command, and one of a family whose decisions write a command span first.
_LIBERO_FLOW_POLICIES = ("smolvla", "flow_expert", "command_flow_expert")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--policy",
        required=True,
        choices=["chat", "gem4", "command_teacher", *_LIBERO_FLOW_POLICIES],
        help="policy kind",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Hub id or checkpoint directory (GEM-4: release dir or checkpoint; SmolVLA: the release or a saved "
        "policy; flow_expert, command_flow_expert and command_teacher: the saved LIBERO expert directory)",
    )
    parser.add_argument("--revision", default=None, help="Hub revision of --model")
    parser.add_argument(
        "--action-format",
        default="action_tokens",
        choices=["action_tokens", "robot_tools"],
        help="chat policies: answer format",
    )
    parser.add_argument(
        "--prompt-version",
        type=int,
        default=None,
        choices=get_args(ChatPromptVersion),
        help="chat policies: how a decision's text parts are separated; the checkpoint's recorded version when given "
        "none, which a differing one raises against, and the default for a Hub release",
    )
    parser.add_argument(
        "--gem4-bounds", type=Path, default=None, help="GEM-4 release: robocasa_bounds.json to normalize with"
    )
    parser.add_argument("--bounds-store", type=Path, default=None, help="GEM-4 release: store to compute bounds from")
    parser.add_argument(
        "--bounds-manifest", type=Path, default=None, help="GEM-4 release: split manifest to compute bounds from"
    )
    parser.add_argument(
        "--gem4-adapter",
        default=None,
        choices=["robocasa", "libero"],
        help="GEM-4 on RoboCasa: its own domain row (robocasa, the default), or the LIBERO-Object release on PandaOmron "
        "(libero). On LIBERO a release runs natively and takes no adapter",
    )
    parser.add_argument(
        "--gem4-scene-orientation",
        default=None,
        choices=get_args(FrameOrientation),
        help=f"LIBERO adapter: how the scene frame is turned (default {LIBERO_FRAME_ORIENTATION}, upstream's)",
    )
    parser.add_argument("--gem4-scene-camera", default=None, help=f"GEM-4: scene camera (default {GEM4_SCENE_CAMERA})")
    parser.add_argument(
        "--gem4-batch-size",
        type=int,
        default=None,
        help="GEM-4: rows of every sampling forward, the update's per_device_train_batch_size (default 8)",
    )
    parser.add_argument(
        "--gem4-fp32-action-decoder",
        action="store_true",
        help="GEM-4: run the action decoders in fp32, which the update then runs too",
    )
    parser.add_argument(
        "--gem4-action-std",
        type=float,
        default=None,
        help="GEM-4 at temperature 1: the exploration standard deviation every action dimension samples at, recorded "
        "with each decision (default: the checkpoint's own)",
    )
    simulators = parser.add_mutually_exclusive_group(required=True)
    simulators.add_argument(
        "--sim-python",
        default=None,
        help="interpreter of the simulator environment to launch: halo-libero for a LIBERO cohort or suite, else "
        "halo-robocasa",
    )
    simulators.add_argument(
        "--sim-endpoints", default="", help="comma-separated URLs of running servers, instead of launching"
    )
    parser.add_argument("--original-flow-noise", action="store_true", help="Replay Gemma flow-decision/1 draws")
    parser.add_argument("--reset-sequences", type=Path, help="Unscored cohort resets before specific starts")
    parser.add_argument("--sim-workers", type=int, default=1, help="simulator servers to launch (default 1)")
    parser.add_argument(
        "--sim-gpus",
        default="",
        help="comma-separated CUDA device ids the launched simulator servers render on, one per worker in turn",
    )
    parser.add_argument(
        "--cohort", type=Path, default=None, help="frozen evaluation cohort to run instead of --task episodes"
    )
    parser.add_argument("--task", default=None, help="task, e.g. RoboCasa's CloseFridge or a LIBERO suite's")
    parser.add_argument(
        "--scene-split",
        default="target",
        choices=[split for backend in SIMULATOR_BACKENDS.values() for split in backend.scene_splits],
        help="scene split: RoboCasa's (default target), or a LIBERO suite",
    )
    parser.add_argument("--episodes", type=int, default=1, help="episodes to run (default 1)")
    parser.add_argument(
        "--group-size",
        type=int,
        default=1,
        help="rollouts per episode spec: a GRPO group sharing its start (default 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed of the first --task episode, later ones adding 1 (default 0), and of a flow policy's noise: each "
        "decision's draw follows from it and the decision's episode, rollout and index, so a rerun under one seed "
        "repeats the collection",
    )
    parser.add_argument("--horizon", type=int, default=None, help="steps before an episode stops (with --task)")
    parser.add_argument("--image-size", type=int, default=256, help="square frame size (default 256, the datasets')")
    parser.add_argument(
        "--executed-steps", type=int, default=None, help="actions run per decision (default: all, or the cohort's)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="chat and GEM-4: sampling temperature; 0 decodes the mode, and GEM-4 samples its Gaussian at 1 and takes "
        "nothing else (default: the cohort's, else RolloutSettings')",
    )
    add_flow_schedule_args(parser)
    parser.add_argument(
        "--command-temperature",
        type=float,
        default=None,
        help="command span temperature (command_flow_expert default 1.0, command_teacher default 0 for greedy)",
    )
    parser.add_argument(
        "--command-max-tokens",
        type=int,
        default=None,
        help="tokens a command span may take, its terminator included (default: the span bound "
        "the expert's record holds)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="chat policies: completion budget (8 actions of 12 bins take ~290)",
    )
    parser.add_argument("--device", default="cuda", help="device of the policy (default cuda)")
    parser.add_argument(
        "--policy-version",
        type=int,
        default=0,
        help="version recorded with every output, the policy update a round's weights came from (default 0)",
    )
    parser.add_argument("--store", type=Path, required=True, help="trajectory store to write the rollouts into")
    parser.add_argument(
        "--feedback",
        default="none",
        choices=["none", "rule", "oracle", "self"],
        help="corrective feedback mode (none)",
    )
    parser.add_argument("--feedback-every", type=int, default=1, help="ask the feedback worker every N decisions (1)")
    parser.add_argument("--feedback-max", type=int, default=3, help="corrections per episode at most (3)")
    parser.add_argument(
        "--feedback-stalled-holding",
        action="store_true",
        help="--feedback rule: also tell a gripper closed on something, with the arm stopped, to release it",
    )
    return parser.parse_args(argv)


def _resolve_backend(args: argparse.Namespace, cohort: EvaluationCohort | None) -> SimulatorBackend:
    """The simulator the run acts in: the one whose server a cohort's identity names, else the one serving
    ``--scene-split``."""
    if cohort is None:
        return next(backend for backend in SIMULATOR_BACKENDS.values() if args.scene_split in backend.scene_splits)
    named = [backend for backend in SIMULATOR_BACKENDS.values() if backend.server_name in cohort.simulator]
    if len(named) != 1:
        raise SystemExit(
            f"cohort {cohort.name!r} was frozen against {sorted(cohort.simulator)}, which names "
            f"{[backend.server_name for backend in named] or 'none'} of the simulators "
            f"{[backend.server_name for backend in SIMULATOR_BACKENDS.values()]}; freeze it with build_cohort.py"
        )
    return named[0]


def _resolve_policy_class(args: argparse.Namespace, backend: SimulatorBackend) -> type[RobotPolicyBase]:
    """The class binding the flags' policy to ``backend``, known before any model loads; ``_load_policy`` builds that
    class. Of the policy's bindings it is the one emitting the action vector ``backend`` executes: chat's on RoboCasa,
    SmolVLA's and a saved flow expert's (its family's, read from its record) on LIBERO, and GEM-4's on either, natively
    on LIBERO and through ``--gem4-adapter`` on RoboCasa. Exits for a policy with no binding there, for
    ``--gem4-adapter`` on LIBERO, and for a saved expert whose family samples a command under ``--policy flow_expert``
    or none under ``--policy command_flow_expert``."""
    if args.policy in ("flow_expert", "command_flow_expert", "command_teacher"):
        try:
            family = resolve_libero_flow_family(args.model)
        except ValueError as error:
            raise SystemExit(f"--policy {args.policy} --model {args.model}: {error}") from None
        if is_command_flow_family(family) != (args.policy != "flow_expert"):
            other = "flow_expert" if args.policy != "flow_expert" else "command_flow_expert"
            raise SystemExit(
                f"--model {args.model} holds a {family.name!r} expert, whose decisions sample "
                f"{'a command span and ' if is_command_flow_family(family) else ''}a flow path: give --policy {other}"
            )
        bindings = (LiberoToolCommandPolicy if args.policy == "command_teacher" else family.binding_class,)
    else:
        gem4_on_robocasa = Gem4LiberoPolicy if args.gem4_adapter == "libero" else Gem4RobotPolicy
        bindings = {
            "chat": (ChatPolicy,),
            "smolvla": (SmolVLALiberoPolicy,),
            "gem4": (Gem4NativeLiberoPolicy, gem4_on_robocasa),
        }[args.policy]
    bound = [policy_class for policy_class in bindings if policy_class.action_spec == backend.action_spec]
    if not bound:
        raise SystemExit(
            f"--policy {args.policy} has no binding to {backend.server_name}, which executes "
            f"{backend.action_spec.name}; run it on another cohort or --scene-split"
        )
    if bound[0] is Gem4NativeLiberoPolicy and args.gem4_adapter is not None:
        raise SystemExit(
            f"--gem4-adapter {args.gem4_adapter} picks how GEM-4 reads RoboCasa's PandaOmron; on LIBERO a LIBERO "
            "release runs natively, as it was fine-tuned. Drop --gem4-adapter"
        )
    return bound[0]


def _resolve_gem4_cameras(args: argparse.Namespace, policy_class: type[RobotPolicyBase]) -> tuple[str, str]:
    """The scene and wrist cameras a GEM-4 binding reads: LIBERO's on LIBERO, else ``--gem4-scene-camera`` or GEM-4's
    scene camera beside its wrist camera."""
    if policy_class is Gem4NativeLiberoPolicy:
        return GEM4_LIBERO_CAMERA_FOR["scene_image"], GEM4_LIBERO_CAMERA_FOR["wrist_image"]
    return args.gem4_scene_camera or GEM4_SCENE_CAMERA, GEM4_WRIST_CAMERA


def _reject_store_of_another_adapter(store: TrajectoryStore, policy) -> None:
    """Raises when ``store`` holds rollouts recorded through another embodiment adapter than ``policy``'s: a store
    is one run, which reads the robot one way."""
    others = [
        t.trajectory_id
        for t in store
        if t.source == "policy_rollout" and (t.provenance or {}).get("embodiment_adapter") != policy.embodiment_adapter
    ]
    if others:
        raise SystemExit(
            f"{store.root} holds rollouts {others[:5]} recorded through another embodiment adapter than this run's "
            f"{policy.embodiment_adapter}; collect into another --store"
        )


def _save_store_bounds(args: argparse.Namespace, policy) -> None:
    """Writes ``policy``'s bounds into the store, which must hold no rollouts normalized with others."""
    bounds = (policy.action_bounds, policy.proprio_bounds)
    recorded = args.store / GEM4_BOUNDS_FILE
    if recorded.is_file() and read_gem4_bounds(recorded) != bounds:
        raise SystemExit(f"{args.store} holds rollouts normalized with other bounds; collect into another --store")
    write_gem4_bounds(args.store, *bounds)


def _load_policy(
    args: argparse.Namespace, policy_class: type[RobotPolicyBase], store: TrajectoryStore, sampling: dict
):
    if policy_class is ChatPolicy:
        prompt = ChatPromptFormat(
            args.action_format,
            ROBOCASA_CAMERAS,
            ROBOCASA_STATE_KEYS,
            prompt_version=resolve_chat_prompt_version(args.model, args.prompt_version),
        )
        return load_chat_policy(
            args.model, args.revision, prompt, store.images, device=args.device, policy_version=args.policy_version
        )
    if policy_class is SmolVLALiberoPolicy:
        return load_smolvla_libero_policy(
            args.model,
            store.images,
            store.tensors,
            device=args.device,
            revision=args.revision,
            policy_version=args.policy_version,
            seed=args.seed,
        )
    if args.policy == "command_flow_expert":
        return load_libero_command_flow_expert(
            args.model,
            store.images,
            store.tensors,
            device=args.device,
            policy_version=args.policy_version,
            seed=args.seed,
        )
    if policy_class is LiberoToolCommandPolicy:
        return load_libero_command_teacher(
            args.model, store.images, device=args.device, policy_version=args.policy_version, seed=args.seed or 0
        )
    if args.policy == "flow_expert":
        return load_libero_flow_expert(
            args.model,
            store.images,
            store.tensors,
            device=args.device,
            policy_version=args.policy_version,
            seed=args.seed,
        )
    if policy_class is Gem4NativeLiberoPolicy:
        return load_gem4_native_libero_policy(
            args.model,
            store.images,
            device=args.device,
            policy_version=args.policy_version,
            fp32_action_decoder=args.gem4_fp32_action_decoder,
            action_std=sampling.get("action_std"),
            **({} if args.gem4_batch_size is None else {"max_batch": args.gem4_batch_size}),
        )
    if policy_class is Gem4LiberoPolicy:
        return load_gem4_libero_policy(
            args.model,
            store.images,
            device=args.device,
            scene_orientation=args.gem4_scene_orientation or LIBERO_FRAME_ORIENTATION,
            scene_camera=_resolve_gem4_cameras(args, policy_class)[0],
            policy_version=args.policy_version,
        )
    if (args.bounds_store is None) != (args.bounds_manifest is None):
        raise SystemExit("--bounds-store and --bounds-manifest go together")
    action_bounds = proprio_bounds = None
    if args.gem4_bounds is not None:
        action_bounds, proprio_bounds = read_gem4_bounds(args.gem4_bounds)
    elif args.bounds_store is not None:
        action_bounds, proprio_bounds = robocasa_bounds(
            *demonstration_arrays(read_split(TrajectoryStore(args.bounds_store), args.bounds_manifest))
        )
    elif is_gem4_release(args.model):
        raise SystemExit(
            "the GEM-4 release carries no bounds: give --gem4-bounds, or --bounds-store with --bounds-manifest"
        )
    return load_gem4_policy(
        args.model,
        store.images,
        revision=args.revision,
        action_bounds=action_bounds,
        proprio_bounds=proprio_bounds,
        device=args.device,
        scene_camera=_resolve_gem4_cameras(args, policy_class)[0],
        policy_version=args.policy_version,
        fp32_action_decoder=args.gem4_fp32_action_decoder,
        action_std=sampling.get("action_std"),
        **({} if args.gem4_batch_size is None else {"max_batch": args.gem4_batch_size}),
    )


def _policy(args: argparse.Namespace, policy_class: type[RobotPolicyBase], store: TrajectoryStore, sampling: dict):
    """The policy of ``policy_class`` and its worker, sampling at the exploration standard deviation ``sampling``
    names, once the store holds no rollouts of another embodiment adapter; a GEM-4 policy's bounds are written into
    it."""
    policy, worker = _load_policy(args, policy_class, store, sampling)
    _reject_store_of_another_adapter(store, policy)
    if args.policy == "gem4":
        _save_store_bounds(args, policy)
    return policy, worker


def _reject_gem4_flags(
    args: argparse.Namespace,
    policy_class: type[RobotPolicyBase],
    specs: list[EpisodeSpec],
    settings: RolloutSettings,
) -> None:
    """Raises, before any model loads, for GEM-4 flags this run cannot honour: adapter and camera flags off GEM-4,
    sampling-forward flags off GEM-4's RoboCasa row and native LIBERO, the orientation flag off the LIBERO adapter, a
    LIBERO release (on LIBERO or through the adapter) beside bounds, a checkpoint other than the release (or on LIBERO
    a policy saved from one) or a revision,
    sampling through the adapter, a temperature other than 0 or 1, an exploration std off temperature 1, and a camera
    some episode does not render."""
    libero_release = policy_class in (Gem4LiberoPolicy, Gem4NativeLiberoPolicy)
    if args.policy != "gem4" and args.gem4_adapter is not None:
        raise SystemExit("--gem4-adapter chooses how a GEM-4 policy reads the robot; give --policy gem4")
    sampling_flags = args.gem4_batch_size is not None or args.gem4_fp32_action_decoder or args.gem4_action_std
    if policy_class not in (Gem4RobotPolicy, Gem4NativeLiberoPolicy) and sampling_flags:
        raise SystemExit(
            "--gem4-batch-size, --gem4-fp32-action-decoder and --gem4-action-std set how a GEM-4 policy samples on "
            "RoboCasa's row or native LIBERO; give --policy gem4 there, without --gem4-adapter libero"
        )
    if policy_class not in (Gem4RobotPolicy, Gem4LiberoPolicy) and args.gem4_scene_camera is not None:
        raise SystemExit(
            "--gem4-scene-camera picks the RoboCasa camera a GEM-4 policy reads as its scene; give --policy gem4 on "
            f"RoboCasa (on LIBERO it reads {LIBERO_SCENE_CAMERA}, the camera its release was trained on)"
        )
    if args.gem4_scene_orientation is not None and policy_class is not Gem4LiberoPolicy:
        raise SystemExit("--gem4-scene-orientation turns the LIBERO adapter's scene frame; give --gem4-adapter libero")
    if args.policy != "gem4":
        return
    if libero_release:
        given = [
            flag
            for flag, value in (
                ("--gem4-bounds", args.gem4_bounds),
                ("--bounds-store", args.bounds_store),
                ("--bounds-manifest", args.bounds_manifest),
            )
            if value is not None
        ]
        if given:
            raise SystemExit(
                f"a LIBERO release normalizes with its own LIBERO statistics ({policy_class.__name__}); drop "
                f"{', '.join(given)}"
            )
        if policy_class is Gem4NativeLiberoPolicy:
            try:
                resolve_native_libero_release(args.model)
            except ValueError as error:
                raise SystemExit(str(error)) from error
        elif not is_gem4_release(args.model):
            raise SystemExit(
                f"{policy_class.__name__} runs a LIBERO release as LIBERO trained it; {args.model} is not the "
                "release's directory (meta.json beside model.pt)"
            )
        if args.revision is not None:
            raise SystemExit(
                f"{policy_class.__name__} loads the directory {args.model} as it is, and --revision names a Hub "
                "commit; drop --revision"
            )
        if policy_class is Gem4LiberoPolicy and settings.sampling.get("temperature", 0.0) > 0:
            raise SystemExit(
                f"the LIBERO adapter decodes the release's mean chunk; this run samples at {settings.sampling}. Give "
                "--temperature 0, or a cohort frozen at temperature 0."
            )
    temperature = settings.sampling.get("temperature", 0.0)
    if temperature not in (0, 1):
        raise SystemExit(
            f"GEM-4 decodes its mean chunk at temperature 0 and samples its Gaussian at 1; {temperature} would scale "
            "neither. Give --temperature 0 or 1, and set the spread with --gem4-action-std."
        )
    action_std = settings.sampling.get("action_std")
    if action_std is not None and (temperature != 1 or not action_std > 0):
        raise SystemExit(f"--gem4-action-std {action_std} needs --temperature 1 and a standard deviation above 0")
    for camera in _resolve_gem4_cameras(args, policy_class):
        unseen = [spec.episode_id for spec in specs if camera not in spec.cameras]
        if unseen:
            raise SystemExit(f"episodes {unseen[:5]} do not render {camera}; the GEM-4 policy reads it")


def _reject_flow_flags(args: argparse.Namespace, specs: list[EpisodeSpec]) -> None:
    """Raises, before any model loads, for a flow schedule given to a chat or GEM-4 policy, span settings given to
    another policy than a command flow expert, and what a flow policy's run cannot honour: GEM-4's bounds, a
    temperature, no --seed, a --revision of a saved flow expert, whose record names its backbone's, and an episode that
    does not render a LIBERO camera."""
    if args.policy not in ("command_flow_expert", "command_teacher") and (
        args.command_temperature is not None or args.command_max_tokens is not None
    ):
        raise SystemExit(
            "--command-temperature and --command-max-tokens configure span sampling; give "
            "--policy command_flow_expert or command_teacher"
        )
    if args.policy not in _LIBERO_FLOW_POLICIES:
        if any(value is not None for value in (args.flow_schedule, args.flow_scale, args.flow_steps)):
            raise SystemExit(
                f"--flow-schedule names a flow-matching policy's sampler; give --policy one of "
                f"{sorted(_LIBERO_FLOW_POLICIES)}"
            )
        if args.policy != "command_teacher":
            return
    if args.policy != "command_teacher" and args.seed is None:
        raise SystemExit(
            f"--policy {args.policy} draws each decision's noise from --seed; give the seed an evaluation repeats under, "
            "and each RL collection its own"
        )
    if args.policy != "smolvla" and args.revision is not None:
        raise SystemExit(
            f"--policy {args.policy} loads the backbone revision its expert's record names; drop --revision"
        )
    given = [
        flag
        for flag, value in (
            ("--temperature", args.temperature),
            ("--gem4-bounds", args.gem4_bounds),
            ("--bounds-store", args.bounds_store),
            ("--bounds-manifest", args.bounds_manifest),
        )
        if value is not None
    ]
    if given:
        sampler = "only command spans" if args.policy == "command_teacher" else "under --flow-schedule"
        raise SystemExit(
            f"--policy {args.policy} samples {sampler} and normalizes with its own statistics; drop {', '.join(given)}"
        )
    for camera in LIBERO_CAMERAS:
        unseen = [spec.episode_id for spec in specs if camera not in spec.cameras]
        if unseen:
            raise SystemExit(f"episodes {unseen[:5]} do not render {camera}; a policy on native LIBERO reads it")


def _reject_feedback_flags(
    args: argparse.Namespace, policy_class: type[RobotPolicyBase], backend: SimulatorBackend
) -> None:
    """Exits, before any model loads, for ``--feedback-stalled-holding`` off ``--feedback rule``, a mode reading
    RoboCasa's state or cameras on another simulator, and a mode whose corrections ``policy_class`` would not read."""
    if args.feedback_stalled_holding and args.feedback != "rule":
        raise SystemExit("--feedback-stalled-holding adds a detector to the rule worker; give --feedback rule")
    if args.feedback == "none":
        return
    if args.feedback in ("oracle", "self") and backend is not ROBOCASA_BACKEND:
        raise SystemExit(
            f"--feedback {args.feedback} reads RoboCasa's privileged offsets or cameras, which "
            f"{backend.server_name} does not serve; give --feedback rule or none"
        )
    try:
        reject_unread_feedback(policy_class)
    except ValueError:
        raise SystemExit(
            f"--feedback {args.feedback}: the policy these flags load, {policy_class.__name__}, writes no correction "
            "into the model's input, so its rollouts would record corrections the model never saw. Give --feedback "
            "none, or a policy that shows feedback, such as --policy chat."
        ) from None


def _native_num_steps(args: argparse.Namespace) -> int | None:
    """The step count of SmolVLA's native sampler, read from the checkpoint's config before any weight loads, where
    --flow-steps leaves it to the policy; None otherwise."""
    if args.policy != "smolvla" or args.flow_schedule is None or args.flow_steps is not None:
        return None
    try:
        return get_native_num_steps(resolve_smolvla_checkpoint(args.model, args.revision))
    except ValueError as error:
        raise SystemExit(f"--model {args.model}: {error}") from None


def _record_span_bound(args: argparse.Namespace) -> int:
    """The span bound the command flow expert's record holds, read before any model loads."""
    return read_flow_expert_record(args.model, resolve_libero_flow_family(args.model).record_format)["max_span_tokens"]


def _command_settings(args: argparse.Namespace) -> dict:
    """A command flow expert's span settings as the flags name them: --command-temperature, 1.0 by default, and
    --command-max-tokens, by default the span bound the expert's record holds."""
    return {
        "temperature": 1.0 if args.command_temperature is None else args.command_temperature,
        "max_tokens": _record_span_bound(args) if args.command_max_tokens is None else args.command_max_tokens,
    }


def _flags_sampling(args: argparse.Namespace) -> dict:
    """The sampling settings the flags name without a cohort: a flow policy's schedule, which it must be given, with a
    command flow expert's span settings, or another policy's temperature, by default RolloutSettings'."""
    if args.policy == "command_teacher":
        return {"temperature": args.command_temperature if args.command_temperature is not None else 0.0}
    if args.policy in _LIBERO_FLOW_POLICIES:
        schedule = resolve_flow_schedule_args(args, _native_num_steps(args))
        if schedule is None:
            raise SystemExit(f"--policy {args.policy} samples under --flow-schedule; give it")
        if args.policy == "command_flow_expert":
            return build_command_flow_sampling(schedule, **_command_settings(args))
        return build_flow_sampling(schedule)
    sampling = dict(RolloutSettings().sampling) if args.temperature is None else {"temperature": args.temperature}
    if args.gem4_action_std is not None:
        sampling["action_std"] = args.gem4_action_std
    return sampling


def _rollout_settings(args: argparse.Namespace, cohort: EvaluationCohort | None) -> RolloutSettings:
    """The cohort's settings, refusing a flag that asks for others; without a cohort, the flags'. A command flow
    expert takes the flags' span settings beside a cohort that freezes none. Exits when the sampling settings do not
    fit the policy: a flow policy samples under a Flow-SDE schedule alone, a command flow expert with its span
    settings, and no other policy under one."""
    if cohort is None:
        sampling = _flags_sampling(args)
        executed_steps = args.executed_steps
    else:
        frozen = cohort.settings
        schedule = resolve_flow_schedule_args(args, _native_num_steps(args))
        asked = {
            "--executed-steps": (args.executed_steps, frozen.executed_steps),
            "--temperature": (args.temperature, frozen.sampling.get("temperature")),
            "--gem4-action-std": (args.gem4_action_std, frozen.sampling.get("action_std")),
            "--flow-schedule": (
                None if schedule is None else schedule.to_json_dict(),
                frozen.sampling.get(FLOW_SCHEDULE_SAMPLING),
            ),
        }
        if COMMAND_SAMPLING in frozen.sampling:
            asked["--command-temperature"] = (
                args.command_temperature,
                frozen.sampling[COMMAND_SAMPLING]["temperature"],
            )
            asked["--command-max-tokens"] = (args.command_max_tokens, frozen.sampling[COMMAND_SAMPLING]["max_tokens"])
        elif args.policy == "command_teacher":
            asked["--command-temperature"] = (args.command_temperature, frozen.sampling.get("temperature"))
            if "max_tokens" in frozen.sampling:
                asked["--command-max-tokens"] = (args.command_max_tokens, frozen.sampling["max_tokens"])
        conflicts = [f"{flag} {given}" for flag, (given, kept) in asked.items() if given is not None and given != kept]
        if conflicts:
            raise SystemExit(
                f"cohort {cohort.name!r} freezes {frozen}; {', '.join(conflicts)} would run it otherwise. Drop the "
                "flag, or freeze another cohort with those settings."
            )
        sampling, executed_steps = dict(frozen.sampling), frozen.executed_steps
        if args.policy == "command_flow_expert" and COMMAND_SAMPLING not in sampling:
            sampling[COMMAND_SAMPLING] = _command_settings(args)
    if args.policy == "command_teacher":
        if executed_steps is not None:
            raise SystemExit("the LIBERO executor runs each teacher command to its outcome; drop --executed-steps")
        bound = _record_span_bound(args)
        sampling.setdefault("max_tokens", bound if args.command_max_tokens is None else args.command_max_tokens)
        try:
            temperature, max_tokens = resolve_command_span_settings(sampling, allow_greedy=True)
        except ValueError as error:
            raise SystemExit(f"--policy command_teacher cannot sample with {sampling}: {error}") from None
        if max_tokens > bound:
            raise SystemExit(f"--command-max-tokens {max_tokens} exceeds the checkpoint's span bound {bound}")
        if temperature and args.seed is None:
            raise SystemExit("a stochastic command_teacher seeds each decision's tokens; give --seed")
    elif args.policy in _LIBERO_FLOW_POLICIES:
        resolve = resolve_command_flow_sampling if args.policy == "command_flow_expert" else resolve_flow_schedule
        try:
            resolve(sampling)
        except ValueError as error:
            raise SystemExit(f"--policy {args.policy} cannot sample with {sampling}: {error}") from None
        if args.policy == "command_flow_expert":
            asked, bound = sampling[COMMAND_SAMPLING]["max_tokens"], _record_span_bound(args)
            if asked > bound:
                raise SystemExit(
                    f"--policy command_flow_expert draws spans of at most {asked} tokens, past the {bound} its "
                    "expert's record bounds every span at: give --command-max-tokens up to that"
                )
        if executed_steps is None:
            raise SystemExit(
                f"--policy {args.policy} runs a chunk's first --executed-steps actions; give them, or a cohort that "
                "freezes them"
            )
    elif FLOW_SCHEDULE_SAMPLING in sampling:
        raise SystemExit(f"{sampling} names a flow-matching policy's sampler; {args.policy} samples otherwise")
    if args.policy == "chat":
        sampling["max_new_tokens"] = args.max_new_tokens
    return RolloutSettings(sampling=sampling, executed_steps=executed_steps)


def _simulator_pool(
    args: argparse.Namespace, images: ImageStore, cohort: EvaluationCohort | None
) -> SimulatorWorkerPool:
    """The servers the flags name, held to the simulator a cohort was frozen against."""
    pool = build_simulator_pool(
        images,
        backend=_resolve_backend(args, cohort),
        sim_python=args.sim_python,
        endpoints=[url for url in args.sim_endpoints.split(",") if url],
        num_workers=args.sim_workers,
        gpus=tuple(int(d) for d in args.sim_gpus.split(",") if d),
        simulator_identity=None if cohort is None else cohort.simulator,
        compatible_simulator=None if cohort is None else cohort.compatible_simulator,
    )

    if args.reset_sequences is not None:
        if cohort is None or args.sim_endpoints:
            raise ValueError("--reset-sequences requires a cohort and dedicated local workers")
        pool.reset_sequences = _reset_sequences(cohort, args.reset_sequences)
    return pool


def _reset_sequences(cohort: EvaluationCohort, path: Path) -> dict[str, tuple[EpisodeSpec, ...]]:
    """Keep every start pinned to its cohort record, including unscored resets on the same worker."""
    specs = {ep.episode_id: ep for ep in cohort.episodes}
    plan = json.loads(path.read_text())
    if not isinstance(plan, dict) or not plan.keys() <= specs.keys():
        raise ValueError("Reset targets must be episode IDs in the cohort")
    result = {}
    for target, ids in plan.items():
        if not isinstance(ids, list) or not all(isinstance(key, str) and key in specs for key in ids):
            raise ValueError("Each reset sequence must be a list of episode IDs in the cohort")
        result[target] = tuple(specs[key] for key in ids)
    return result


def _episode_specs(args: argparse.Namespace, cohort: EvaluationCohort | None) -> list[EpisodeSpec]:
    """The cohort's episodes or the seeded ``--task`` ones, each repeated ``--group-size`` times."""
    backend = _resolve_backend(args, cohort)
    if cohort is not None:
        specs = list(cohort.episodes)
        splits = sorted({spec.scene_split for spec in specs} - set(backend.scene_splits))
        if splits:
            raise SystemExit(
                f"cohort {cohort.name!r} holds {splits} episodes, which {backend.server_name}, the simulator it was "
                "frozen against, does not serve"
            )
    elif args.task is None or args.horizon is None:
        raise SystemExit("give --cohort, or --task with --horizon")
    else:
        first_seed = 0 if args.seed is None else args.seed
        specs = [
            EpisodeSpec(
                episode_id=f"{args.task}-{args.scene_split}-seed{first_seed + i}",
                task=args.task,
                scene_split=args.scene_split,
                seed=first_seed + i,
                horizon=args.horizon,
                cameras=backend.default_cameras,
                image_height=args.image_size,
                image_width=args.image_size,
            )
            for i in range(args.episodes)
        ]
    return [spec for spec in specs for _ in range(args.group_size)]


async def _collect(
    args: argparse.Namespace,
    store: TrajectoryStore,
    policy,
    worker,
    cohort: EvaluationCohort | None,
    specs: list[EpisodeSpec],
    settings: RolloutSettings,
) -> tuple[list, float]:
    """The episodes and the seconds they took, each trajectory's provenance naming the feedback mode it was collected
    under and its worker's source, which an update checks against its recipe."""
    trigger = FeedbackTrigger(every_decisions=args.feedback_every, max_events=args.feedback_max)
    feedback_worker = None
    backend = _resolve_backend(args, cohort)
    if args.feedback == "rule":
        # A LIBERO gripper takes over a dozen steps to close or open, which no_progress would read as a stop.
        feedback_worker = RuleFeedbackWorker(
            position_key=backend.end_effector_position_key,
            action_spec=policy.action_spec,
            stalled_holding=args.feedback_stalled_holding,
            wait_for_gripper=backend is LIBERO_BACKEND,
        )
    elif args.feedback == "oracle":
        feedback_worker = OracleFeedbackWorker()
    elif args.feedback == "self":
        # The policy's own weights critique its frames, through the same inference worker.
        feedback_worker = ModelFeedbackWorker(
            worker, policy.policy_id, store.images, mode="self", cameras=ROBOCASA_CAMERAS
        )
    hook = None if feedback_worker is None else build_feedback_hook(feedback_worker, trigger)
    collected_under = {"mode": args.feedback, "source": None if feedback_worker is None else feedback_worker.source}
    async with _simulator_pool(args, store.images, cohort) as pool:
        started = time.monotonic()
        try:
            if args.policy == "command_teacher":
                collection = await collect_teacher_trajectories(pool, specs, policy, worker, settings, store)
                return list(collection.trajectories), time.monotonic() - started
            rollouts = await collect_rollouts(pool, specs, policy, worker, settings, feedback_hook=hook)
            elapsed = time.monotonic() - started
        finally:
            await worker.close()
    recorded = [
        dataclasses.replace(rollout, provenance={**(rollout.provenance or {}), "feedback": collected_under})
        for rollout in rollouts
    ]
    return recorded, elapsed


def _feedback_summary(trajectories: list) -> dict:
    """The corrections the episodes were given: how many were issued, by trigger, and how many decisions showed one."""
    events = [event for trajectory in trajectories for event in trajectory.feedback]
    return {
        "feedback_events": len(events),
        "feedback_triggers": dict(Counter(event.trigger for event in events)),
        "feedback_decisions": sum(bool(d.feedback_indices) for t in trajectories for d in t.decisions),
    }


def _command_summary(trajectories: list) -> dict:
    """How a command flow expert's commands went: the share of its sampled spans that parsed to a command, the parsed
    commands per episode, the chunks each ran, its own and those carrying it, and how often each re-plan reason ended
    one."""
    decisions = [decision for trajectory in trajectories for decision in trajectory.decisions]
    spans = [decision for decision in decisions if decision.output.token_ids is not None]
    commands = sum(decision.output.command is not None for decision in spans)
    carried = sum(decision.command_from is not None for decision in decisions)
    return {
        "command_valid_rate": commands / len(spans) if spans else None,
        "commands_per_episode": commands / len(trajectories),
        "chunks_per_command": (commands + carried) / commands if commands else None,
        "replan_reasons": dict(Counter(decision.replan_reason for decision in spans if decision.replan_reason)),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cohort = None if args.cohort is None else read_cohort(args.cohort)
    specs = _episode_specs(args, cohort)
    policy_class = _resolve_policy_class(args, _resolve_backend(args, cohort))
    settings = _rollout_settings(args, cohort)
    _reject_gem4_flags(args, policy_class, specs, settings)
    _reject_flow_flags(args, specs)
    _reject_feedback_flags(args, policy_class, _resolve_backend(args, cohort))
    store = TrajectoryStore(args.store)
    teacher = args.policy == "command_teacher"
    manifest_dir = store.root / "manifests"
    if teacher and (manifest_dir / "train.json").exists():
        raise SystemExit(
            f"{manifest_dir}/train.json already pins a teacher collection; give this collection its own --store"
        )
    args.store.mkdir(parents=True, exist_ok=True)
    if args.original_flow_noise and args.policy != "flow_expert":
        raise SystemExit("--original-flow-noise requires --policy flow_expert")
    policy, worker = _policy(args, policy_class, store, settings.sampling)
    if args.original_flow_noise:
        worker.original_flow_noise = True
    trajectories, elapsed = asyncio.run(_collect(args, store, policy, worker, cohort, specs, settings))
    if teacher:
        successes = [trajectory.trajectory_id for trajectory in trajectories if trajectory.success]
        write_split_manifests(store, {"train": successes}, manifest_dir, metadata={"source": "command_teacher"})
    steps = decisions = invalid = 0
    for trajectory in trajectories:
        if not teacher:
            store.write(trajectory)
        steps += len(trajectory.transitions)
        decisions += len(trajectory.decisions)
        invalid += sum(not d.output.valid for d in trajectory.decisions)
        print(
            json.dumps(
                {
                    "event": "episode",
                    "trajectory_id": trajectory.trajectory_id,
                    "success": trajectory.success,
                    "termination": trajectory.termination.reason,
                    "steps": len(trajectory.transitions),
                    "decisions": len(trajectory.decisions),
                }
            ),
            flush=True,
        )
    summary = {
        "event": "summary",
        "policy": policy.policy_id,
        "episodes": len(trajectories),
        "success_rate": sum(t.success for t in trajectories) / len(trajectories),
        "steps": steps,
        "decisions": decisions,
        "invalid_outputs": invalid,
        "seconds": round(elapsed, 1),
        "steps_per_second": round(steps / elapsed, 3),
        "decisions_per_second": round(decisions / elapsed, 3),
        "worker_batches": worker.batches_run,
        "sampling": settings.sampling,
        "executed_steps": settings.executed_steps,
        "feedback": args.feedback,
        **_feedback_summary(trajectories),
        # What the decisions were sampled with: one policy, so one entry, or none for a policy recording none.
        "fingerprints": [
            dataclasses.asdict(f)
            for f in sorted({d.output.fingerprints for t in trajectories for d in t.decisions} - {None}, key=str)
        ],
        "embodiment_adapter": policy.embodiment_adapter,
        **(_command_summary(trajectories) if args.policy == "command_flow_expert" else {}),
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
