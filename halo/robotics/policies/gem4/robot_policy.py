"""GEM-4-VLA behind :class:`RobotPolicyBase`: a decision's input is the scene and wrist frames, named by file once each
passes the image store's digest check, the 8-D proprio cut from the 16-D state and normalized, the instruction and the
RoboCasa domain; its output is denormalized into RoboCasa's 12-D action. A sampled chunk is kept in the policy's
normalized space too, with its log-densities."""

import hashlib
from typing import Any

import torch

from halo.robotics.artifacts import ImageStore, canonical_json
from halo.robotics.policies.gem4.normalization import BoundsQ99, denormalize, normalize
from halo.robotics.policies.gem4.robocasa import ROBOCASA_DOMAIN_ID, panda_omron_proprio
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC, ROBOCASA_STATE_KEYS
from halo.robotics.schema import PolicyOutput


class Gem4RobotPolicy(RobotPolicyBase):
    """``action_bounds`` and ``proprio_bounds`` are the q01/q99 statistics the policy was trained with."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        *,
        action_bounds: BoundsQ99,
        proprio_bounds: BoundsQ99,
        scene_camera: str = "robot0_agentview_left",
        wrist_camera: str = "robot0_eye_in_hand",
        domain_id: int = ROBOCASA_DOMAIN_ID,
    ):
        self.policy_id = policy_id
        self.images = images
        self.action_spec = PANDA_OMRON_ACTION_SPEC
        self.action_bounds = action_bounds
        self.proprio_bounds = proprio_bounds
        self.scene_camera, self.wrist_camera = scene_camera, wrist_camera
        self.domain_id = domain_id

    def prepare(self, context: DecisionContext) -> PreparedDecision:
        observation = context.observations[-1]
        state = torch.tensor(
            [v for key in ROBOCASA_STATE_KEYS for v in observation.state[key]], dtype=torch.float64
        ).unsqueeze(0)
        proprio = normalize(panda_omron_proprio(state).float(), self.proprio_bounds)[0]
        scene, wrist = observation.image(self.scene_camera), observation.image(self.wrist_camera)
        for frame in (scene, wrist):
            # The payload names files the worker or a training collator opens later; one replaced since raises here.
            self.images.get(frame)
        payload = {
            "scene_image": str(self.images.path(scene)),
            "wrist_image": str(self.images.path(wrist)),
            "proprio": [float(v) for v in proprio],
            "instruction": context.instruction,
            "domain_id": self.domain_id,
        }
        digest = hashlib.sha256(
            canonical_json(
                {
                    "policy": self.policy_id,
                    "frames": [scene.digest, wrist.digest],
                    **{k: payload[k] for k in ("proprio", "instruction", "domain_id")},
                }
            )
        ).hexdigest()
        return PreparedDecision(digest=digest, payload=payload)

    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput:
        """``raw["actions"]`` is the normalized chunk (sampled or mean), kept as ``policy_actions``; ``raw["log_probs"]``
        its per-element log-densities when sampled. The action chunk is denormalized but not clipped: it records what
        the policy sampled, and the rollout clips what it executes."""
        normalized = torch.tensor(raw["actions"], dtype=torch.float32)
        actions = denormalize(normalized, self.action_bounds).double().numpy()
        return PolicyOutput(
            policy_id=self.policy_id,
            policy_version=policy_version,
            action_chunk=tuple(tuple(float(v) for v in row) for row in actions),
            sampling=sampling,
            policy_actions=tuple(tuple(float(v) for v in row) for row in raw["actions"]),
            action_log_probs=None
            if raw.get("log_probs") is None
            else tuple(tuple(float(v) for v in row) for row in raw["log_probs"]),
        )
