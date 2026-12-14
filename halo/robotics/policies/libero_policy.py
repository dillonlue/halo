"""The decision every native LIBERO binding prepares through the shared conversion of ``halo/robotics/libero.py``: the
scene and wrist frames named by file and read back turned as LIBERO's datasets turned MuJoCo's render, lerobot's 8-D
state and the benchmark's instruction, hashed into one digest, and the embodiment every rollout records; a
demonstration window as a training row of that payload, and the bounds of demonstrations; and the answer of a
flow-matching binding, its chunk with the denoising path it sampled."""

import functools
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from halo.robotics.artifacts import ImageStore, TensorStore, canonical_json, sha256_hex
from halo.robotics.datasets.normalization_statistics import percentile_bounds
from halo.robotics.frames import read_stored_frame
from halo.robotics.libero import (
    LEROBOT_LIBERO_STATE_LAYOUT,
    LIBERO_ACTION_SPEC,
    LIBERO_CAMERAS,
    LIBERO_FRAME_ORIENTATION,
    lerobot_libero_state,
)
from halo.robotics.policies.demonstrated_decisions import ActionWindow
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.schema import FlowSdeTraceRecord, PolicyFingerprints, PolicyOutput, RobotTrajectory

LIBERO_POLICY_STATE_DIM = sum(size for _, size in LEROBOT_LIBERO_STATE_LAYOUT)


def read_libero_frames(rows: Sequence[Mapping[str, Any]], camera: str) -> np.ndarray:
    """The uint8 frames ``[B, H, W, 3]`` that rows holding a :class:`LiberoPolicyBase` payload name for ``camera``, one
    of ``LIBERO_CAMERAS``, each turned as LIBERO's datasets turned MuJoCo's render."""
    index = LIBERO_CAMERAS.index(camera)
    return np.stack([read_stored_frame(row["frame_paths"][index], LIBERO_FRAME_ORIENTATION) for row in rows])


def build_libero_payload(images: ImageStore, context: DecisionContext) -> dict[str, Any]:
    """The payload of a decision on LIBERO: the current frame of every camera in ``LIBERO_CAMERAS`` order by file, the
    8-D state :func:`lerobot_libero_state` builds and the instruction. Raises when a frame fails the image store's
    digest check: the payload names files a worker or a collator opens later."""
    observation = context.observations[-1]
    frames = [observation.image(camera) for camera in LIBERO_CAMERAS]
    for frame in frames:
        images.get(frame)
    return {
        "frame_paths": [str(images.path(frame)) for frame in frames],
        "state": [float(value) for value in lerobot_libero_state(observation.state)],
        "instruction": context.instruction,
    }


def build_libero_window_rows(images: ImageStore, windows: Sequence[ActionWindow]) -> list[dict[str, Any]]:
    """A training row per demonstration window, in order: its decision's LIBERO payload, its ``actions`` as recorded
    and its ``target_mask``, all plain values. The payloads are built on a thread pool, as decoding each frame for its
    digest check is most of the cost."""
    with ThreadPoolExecutor() as pool:
        payloads = pool.map(functools.partial(build_libero_payload, images), (window.context for window in windows))
        return [
            {**payload, "actions": window.actions.tolist(), "target_mask": window.target_mask.tolist()}
            for payload, window in zip(payloads, windows, strict=True)
        ]


def libero_demonstration_bounds(trajectories: Iterable[RobotTrajectory]) -> tuple[BoundsQ99, BoundsQ99]:
    """The BOUNDS_Q99 of the 8-D state and of the 7-D action over every step of ``trajectories``, every dimension
    normalized, the percentiles taken as a LIBERO split manifest records them, so one suite's train split gives its
    manifest's q01 and q99."""
    states, actions = [], []
    for trajectory in trajectories:
        for transition in trajectory.transitions:
            states.append(lerobot_libero_state(transition.observation.state).numpy())
            actions.append(transition.executed_action)
    bounds = []
    for rows in (states, actions):
        q01, q99 = percentile_bounds(np.asarray(rows), interpolation=np.float64)
        bounds.append(
            BoundsQ99(
                q01=tuple(q01.astype(np.float32).tolist()),
                q99=tuple(q99.astype(np.float32).tolist()),
                mask=(True,) * len(q01),
            )
        )
    return bounds[0], bounds[1]


def build_libero_embodiment(cameras: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """How a binding shows LIBERO to its model, as every rollout's provenance records it: the shared frame turn and
    state, and ``cameras``, pairs of the model's camera and the LIBERO camera it reads, kept in the model's order (a
    JSON object's keys are sorted when stored). Raises on a camera LIBERO does not render."""
    unknown = sorted({camera for _, camera in cameras} - set(LIBERO_CAMERAS))
    if unknown:
        raise ValueError(f"a LIBERO policy reads the cameras {list(LIBERO_CAMERAS)}; {unknown} is not one of them")
    return {
        "adapter": "native_libero",
        "cameras": [[name, camera] for name, camera in cameras],
        "frame_orientation": LIBERO_FRAME_ORIENTATION,
        "state": [name for name, _ in LEROBOT_LIBERO_STATE_LAYOUT],
    }


class LiberoPolicyBase(RobotPolicyBase):
    """A policy bound natively to LIBERO, which the rollout runs on halo-libero servers. A decision's payload names the
    current frame of every camera in ``LIBERO_CAMERAS`` order by file, once each passes the image store's digest
    check, with the 8-D state and the instruction; its digest names those frames, the state, the instruction and the
    policy. A binding reads the payload through :func:`read_libero_frames` and implements ``interpret``, decoding its
    model's output into LIBERO's 7-D actions."""

    action_spec = LIBERO_ACTION_SPEC

    def __init__(self, policy_id: str, images: ImageStore, *, embodiment_adapter: dict[str, Any]):
        self.policy_id = policy_id
        self.images = images
        self.embodiment_adapter = embodiment_adapter

    def prepare(self, context: DecisionContext) -> PreparedDecision:
        payload = build_libero_payload(self.images, context)
        conditioning = {
            "policy": self.policy_id,
            "frames": [context.observations[-1].image(camera).digest for camera in LIBERO_CAMERAS],
            "state": payload["state"],
            "instruction": payload["instruction"],
        }
        return PreparedDecision(digest=sha256_hex(canonical_json(conditioning)), payload=payload)


class LiberoFlowPolicyBase(LiberoPolicyBase):
    """A flow-matching policy on native LIBERO: the shared LIBERO payload, and an answer of the denoised chunk of
    LIBERO actions and the path a :class:`~halo.robotics.rollouts.policy_workers.FlowModelWorker` sampled over latents
    of ``latent_shape``, whose tensors go into ``tensors``; ``fingerprints`` names the files the policy samples
    with."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        tensors: TensorStore,
        *,
        embodiment_adapter: dict[str, Any],
        fingerprints: PolicyFingerprints,
        latent_shape: tuple[int, int],
    ):
        super().__init__(policy_id, images, embodiment_adapter=embodiment_adapter)
        self.tensors = tensors
        self.fingerprints = fingerprints
        self.latent_shape = latent_shape

    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput:
        """``raw`` holds the decoded chunk ``actions [chunk, 7]`` and the sampled path: ``flow_states [K + 1, chunk,
        width]``, ``flow_times``, ``flow_diffusion``, ``flow_log_densities`` (None under the ``zero`` schedule) and
        the schedule's kind and fingerprint. The chunk is recorded unclipped, as sampled; the rollout clips what it
        executes."""
        states = raw["flow_states"]
        if states.shape[1:] != self.latent_shape or raw["actions"].shape != (states.shape[1], self.action_spec.dim):
            raise ValueError(
                f"{type(self).__name__}: the worker answered a path of states {list(states.shape)} and actions "
                f"{list(raw['actions'].shape)}; the policy denoises {list(self.latent_shape)} latents into "
                f"{self.action_spec.dim}-D actions"
            )
        log_densities = raw["flow_log_densities"]
        record = FlowSdeTraceRecord(
            schedule_kind=raw["schedule_kind"],
            schedule_fingerprint=raw["schedule_fingerprint"],
            states=self.tensors.put(states),
            times=self.tensors.put(raw["flow_times"]),
            diffusion=self.tensors.put(raw["flow_diffusion"]),
            log_densities=None if log_densities is None else self.tensors.put(log_densities),
            action_dim=self.action_spec.dim,
        )
        return PolicyOutput(
            policy_id=self.policy_id,
            policy_version=policy_version,
            action_chunk=tuple(tuple(float(v) for v in row) for row in raw["actions"]),
            sampling=sampling,
            flow_trace=record,
            fingerprints=self.fingerprints,
        )
