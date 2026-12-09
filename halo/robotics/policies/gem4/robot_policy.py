"""GEM-4-VLA behind :class:`RobotPolicyBase` on RoboCasa's own domain row: a decision's input is the scene and wrist
frames, named by file once each passes the image store's digest check, the 8-D proprio cut from the 16-D state and
normalized, the instruction and the domain; its output is denormalized into RoboCasa's 12-D action. A sampled chunk is
kept in the policy's normalized space too, with its log-densities."""

import hashlib
from typing import Any

import torch

from halo.robotics.artifacts import ImageStore, canonical_json
from halo.robotics.policies.gem4.normalization import BoundsQ99, denormalize, normalize
from halo.robotics.policies.gem4.robocasa import ROBOCASA_DOMAIN_ID, panda_omron_proprio
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC, ROBOCASA_STATE_KEYS
from halo.robotics.schema import PolicyFingerprints, PolicyOutput

GEM4_SCENE_CAMERA = "robot0_agentview_left"
GEM4_WRIST_CAMERA = "robot0_eye_in_hand"
# The payload entries that name frame files; every other entry enters the decision's digest.
_FRAME_KEYS = ("scene_image", "wrist_image")


def gem4_sample_record(raw: dict[str, Any], fingerprints: PolicyFingerprints | None) -> dict[str, Any]:
    """What an output keeps of a GEM-4 worker's ``raw`` answer: the normalized chunk as ``policy_actions``, and
    ``raw["log_probs"]``, its per-element log-densities when sampled, as ``action_log_probs`` beside the
    ``fingerprints`` of what sampled it: what an update rescores."""
    if raw.get("log_probs") is None:
        return {"policy_actions": tuple(tuple(float(v) for v in row) for row in raw["actions"])}
    return {
        "policy_actions": tuple(tuple(float(v) for v in row) for row in raw["actions"]),
        "action_log_probs": tuple(tuple(float(v) for v in row) for row in raw["log_probs"]),
        "fingerprints": fingerprints,
    }


class Gem4RobotPolicy(RobotPolicyBase):
    """``action_bounds`` and ``proprio_bounds`` are the q01/q99 statistics the policy was trained with, and
    ``fingerprints``, recorded on every sampled output, name the weights, processor and statistics it samples with. A
    subclass reads PandaOmron another way by overriding the proprio, the instruction, the frame conversion, the action
    mapping and what an output keeps of its sample; ``embodiment_adapter`` names the way and the cameras."""

    action_spec = PANDA_OMRON_ACTION_SPEC

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        *,
        action_bounds: BoundsQ99,
        proprio_bounds: BoundsQ99,
        scene_camera: str = GEM4_SCENE_CAMERA,
        wrist_camera: str = GEM4_WRIST_CAMERA,
        domain_id: int = ROBOCASA_DOMAIN_ID,
        fingerprints: PolicyFingerprints | None = None,
    ):
        self.policy_id = policy_id
        self.fingerprints = fingerprints
        self.images = images
        self.action_bounds = action_bounds
        self.proprio_bounds = proprio_bounds
        self.scene_camera, self.wrist_camera = scene_camera, wrist_camera
        self.domain_id = domain_id
        self.embodiment_adapter = {
            "adapter": "robocasa",
            "domain_id": domain_id,
            "scene_camera": scene_camera,
            "wrist_camera": wrist_camera,
        }

    def prepare(self, context: DecisionContext) -> PreparedDecision:
        observation = context.observations[-1]
        state = torch.tensor(
            [v for key in ROBOCASA_STATE_KEYS for v in observation.state[key]], dtype=torch.float64
        ).unsqueeze(0)
        proprio = normalize(self._proprio(state).float(), self.proprio_bounds)[0]
        scene, wrist = observation.image(self.scene_camera), observation.image(self.wrist_camera)
        for frame in (scene, wrist):
            # The payload names files the worker or a training collator opens later; one replaced since raises here.
            self.images.get(frame)
        payload = {
            "scene_image": str(self.images.path(scene)),
            "wrist_image": str(self.images.path(wrist)),
            "proprio": [float(v) for v in proprio],
            "instruction": self._instruction(context.instruction),
            "domain_id": self.domain_id,
            **self._frame_conversion(),
        }
        conditioning = {key: value for key, value in payload.items() if key not in _FRAME_KEYS}
        digest = hashlib.sha256(
            canonical_json({"policy": self.policy_id, "frames": [scene.digest, wrist.digest], **conditioning})
        ).hexdigest()
        return PreparedDecision(digest=digest, payload=payload)

    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput:
        """``raw["actions"]`` is the normalized chunk (sampled or mean). The action chunk is denormalized but not
        clipped: it records what the policy sampled, and the rollout clips what it executes."""
        kept = self._sample_record(raw, sampling)
        normalized = torch.tensor(raw["actions"], dtype=torch.float32)
        actions = self._robot_actions(denormalize(normalized, self.action_bounds))
        return PolicyOutput(
            policy_id=self.policy_id,
            policy_version=policy_version,
            action_chunk=tuple(tuple(float(v) for v in row) for row in actions.double().numpy()),
            sampling=sampling,
            **kept,
        )

    def _proprio(self, state: torch.Tensor) -> torch.Tensor:
        """The 8-D proprio, before normalization, of states ``[..., 16]``."""
        return panda_omron_proprio(state)

    def _instruction(self, instruction: str) -> str:
        """The task instruction as the policy's prompt takes it."""
        return instruction

    def _frame_conversion(self) -> dict[str, Any]:
        """Payload entries that turn or resize the stored frames before preprocessing; none on RoboCasa's row, whose
        payloads and digests carry no such entry."""
        return {}

    def _sample_record(self, raw: dict[str, Any], sampling: dict[str, Any]) -> dict[str, Any]:
        """:func:`gem4_sample_record` of ``raw`` with the policy's ``fingerprints``."""
        return gem4_sample_record(raw, self.fingerprints)

    def _robot_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """PandaOmron's actions ``[..., 12]`` for the policy's denormalized ones: on RoboCasa's row, the same."""
        return actions
