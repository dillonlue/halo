"""The released LIBERO-Object GEM-4-VLA run as it was trained, on PandaOmron held as a fixed arm: the release's own
domain row and statistics, LIBERO's 8-D proprio rebuilt in LIBERO's frames, LIBERO's instruction form, and its 7-D
action turned into PandaOmron's 12-D one with the base and torso still, behind :class:`Gem4LiberoPolicy`."""

from typing import Any

import torch

from halo.robotics.artifacts import ImageStore
from halo.robotics.frames import FrameOrientation
from halo.robotics.libero import LIBERO_FRAME_ORIENTATION, libero_actions_from_openvla
from halo.robotics.policies.gem4.processing import LIBERO_FRAME_SIZE
from halo.robotics.policies.gem4.release import LiberoRelease
from halo.robotics.policies.gem4.robocasa import (
    PANDA_OMRON_EEF_POS,
    PANDA_OMRON_EEF_QUAT,
    PANDA_OMRON_GRIPPER_QPOS,
    PANDA_OMRON_HOLD_BASE,
    quat_to_axis_angle,
    validate_panda_omron_state,
)
from halo.robotics.policies.gem4.robot_policy import GEM4_SCENE_CAMERA, Gem4RobotPolicy

# The only LIBERO suite the adapter places: its proprio offset is LIBERO-Object's floor arena.
LIBERO_OBJECT_SUITE = "libero_object"
# Where that arena puts the arm's base, unrotated: LIBERO's world-frame eef position is the base-frame one shifted by it.
LIBERO_OBJECT_BASE_POSITION = (-0.6, 0.0, 0.0)


def libero_instruction(instruction: str) -> str:
    """``instruction`` without one trailing period: LIBERO's instructions carry none, and GEM-4's prompt template
    closes the instruction with a question mark."""
    return instruction.strip().removesuffix(".")


def libero_proprio(state: torch.Tensor) -> torch.Tensor:
    """The 8-D proprio LIBERO recorded, from PandaOmron states ``[..., 16]``: the eef position in LIBERO-Object's world
    frame (the base-frame position shifted by :data:`LIBERO_OBJECT_BASE_POSITION`; the arm's base frame carries no
    rotation in either), robosuite's axis-angle of the eef quaternion, and the two finger joints."""
    validate_panda_omron_state(state)
    position = state[..., PANDA_OMRON_EEF_POS] + state.new_tensor(LIBERO_OBJECT_BASE_POSITION)
    quat = state[..., PANDA_OMRON_EEF_QUAT]
    # robosuite's mat2quat returns RoboCasa's quaternion with w >= 0; LIBERO's MuJoCo body quaternion kept x >= 0 for
    # the downward gripper (axis-angle x in 2.29..3.40 across the release's data). Same rotation, opposite sign.
    quat = torch.where(quat[..., :1] < 0, -quat, quat)
    return torch.cat([position, quat_to_axis_angle(quat), state[..., PANDA_OMRON_GRIPPER_QPOS]], dim=-1)


def libero_to_panda_omron(actions: torch.Tensor) -> torch.Tensor:
    """PandaOmron's actions ``[..., 12]`` for denormalized LIBERO actions ``[..., 7]``. The OSC deltas pass unchanged:
    both controllers scale a unit to 0.05 m and 0.5 rad, and LIBERO's world frame is its unrotated base's, the frame
    PandaOmron's arm takes deltas in. The gripper becomes a command, and the base and torso hold still."""
    libero = libero_actions_from_openvla(actions)
    hold = actions.new_tensor(PANDA_OMRON_HOLD_BASE).expand(*actions.shape[:-1], -1)
    return torch.cat([libero, hold], dim=-1)


class Gem4LiberoPolicy(Gem4RobotPolicy):
    """The LIBERO-Object ``release`` on its own domain row and statistics, shown PandaOmron as LIBERO's fixed arm:
    LIBERO's proprio and instruction, the wrist frame turned as upstream turns it and the scene frame turned to
    ``scene_orientation``, both resized to LIBERO's frame size, and the 7-D mean chunk mapped onto the 12-D action.
    Raises for a release of another suite, whose arena places the base elsewhere than the proprio assumes."""

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        *,
        release: LiberoRelease,
        scene_orientation: FrameOrientation,
        scene_camera: str = GEM4_SCENE_CAMERA,
    ):
        if release.suite != LIBERO_OBJECT_SUITE:
            raise ValueError(
                f"the LIBERO adapter rebuilds LIBERO-Object's proprio, whose arm stands in the floor arena; this "
                f"release was fine-tuned on {release.suite!r}, whose arena places the base elsewhere"
            )
        super().__init__(
            policy_id,
            images,
            action_bounds=release.action_bounds,
            proprio_bounds=release.proprio_bounds,
            scene_camera=scene_camera,
            domain_id=release.domain_id,
        )
        self.scene_orientation = scene_orientation
        self.embodiment_adapter = {
            **self.embodiment_adapter,
            "adapter": "libero",
            "scene_orientation": scene_orientation,
            "wrist_orientation": LIBERO_FRAME_ORIENTATION,
            "frame_size": LIBERO_FRAME_SIZE,
        }

    def _proprio(self, state: torch.Tensor) -> torch.Tensor:
        return libero_proprio(state)

    def _instruction(self, instruction: str) -> str:
        return libero_instruction(instruction)

    def _frame_conversion(self) -> dict[str, Any]:
        return {
            "frame_orientations": {"scene_image": self.scene_orientation, "wrist_image": LIBERO_FRAME_ORIENTATION},
            "frame_size": LIBERO_FRAME_SIZE,
        }

    def _sample_record(self, raw: dict[str, Any], sampling: dict[str, Any]) -> dict[str, Any]:
        """Nothing, at temperature 0; raises for a sampled chunk, whose log-densities are over LIBERO's 7-D action."""
        if sampling.get("temperature", 0.0) > 0:
            raise ValueError(
                "the LIBERO adapter decodes the release's mean chunk (temperature 0): a sampled chunk's "
                "log-densities are over LIBERO's 7-D action, which no RoboCasa update rescores"
            )
        return {}

    def _robot_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return libero_to_panda_omron(actions)
