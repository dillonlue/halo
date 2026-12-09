"""The decision every native LIBERO binding prepares through the shared conversion of ``halo/robotics/libero.py``: the
scene and wrist frames named by file and read back turned as LIBERO's datasets turned MuJoCo's render, lerobot's 8-D
state and the benchmark's instruction, hashed into one digest, and the embodiment every rollout records. A binding adds
its model's preprocessing of these and the decoding of its output into LIBERO's 7-D actions."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from halo.robotics.artifacts import ImageStore, canonical_json, sha256_hex
from halo.robotics.frames import read_stored_frame
from halo.robotics.libero import (
    LEROBOT_LIBERO_STATE_LAYOUT,
    LIBERO_ACTION_SPEC,
    LIBERO_CAMERAS,
    LIBERO_FRAME_ORIENTATION,
    lerobot_libero_state,
)
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase

LIBERO_POLICY_STATE_DIM = sum(size for _, size in LEROBOT_LIBERO_STATE_LAYOUT)


def read_libero_frames(rows: Sequence[Mapping[str, Any]], camera: str) -> np.ndarray:
    """The uint8 frames ``[B, H, W, 3]`` that rows holding a :class:`LiberoPolicyBase` payload name for ``camera``, one
    of ``LIBERO_CAMERAS``, each turned as LIBERO's datasets turned MuJoCo's render."""
    index = LIBERO_CAMERAS.index(camera)
    return np.stack([read_stored_frame(row["frame_paths"][index], LIBERO_FRAME_ORIENTATION) for row in rows])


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
        observation = context.observations[-1]
        frames = [observation.image(camera) for camera in LIBERO_CAMERAS]
        for frame in frames:
            # The payload names files the worker or a rescoring collator opens later; one replaced since raises here.
            self.images.get(frame)
        state = [float(value) for value in lerobot_libero_state(observation.state)]
        payload = {
            "frame_paths": [str(self.images.path(frame)) for frame in frames],
            "state": state,
            "instruction": context.instruction,
        }
        conditioning = {
            "policy": self.policy_id,
            "frames": [frame.digest for frame in frames],
            "state": state,
            "instruction": context.instruction,
        }
        return PreparedDecision(digest=sha256_hex(canonical_json(conditioning)), payload=payload)
