# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for Halo from lerobot v0.6.0 (30da8e68): lerobot_axis_angle is LiberoProcessorStep._quat2axisangle from
# src/lerobot/processor/env_processor.py, and libero_state follows that step's state concatenation. The arithmetic and
# its fp32 order are unchanged.
"""Native LIBERO's fixed facts on Halo's side: the 7-D OSC_POSE action vector its Panda executes, the cameras and
state vectors an episode records, the end-effector pose and finger gap read from them, the scene entries that name an
episode, and the simulator backend; and the conversion every policy trained on LIBERO's datasets reads an observation
through: camera roles, frame turn, lerobot's 8-D state and the datasets' gripper conventions. The GEM-4 LIBERO adapter
(``policies/gem4/libero.py``) runs LIBERO's actions on RoboCasa instead."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from halo.robotics.frames import FrameOrientation
from halo.robotics.schema import ActionComponent, ActionSpec
from halo.robotics.simulation.backend import SimulatorBackend

# The camera each role names; a binding maps its model's camera slots onto the roles.
LIBERO_SCENE_CAMERA = "agentview"
LIBERO_WRIST_CAMERA = "robot0_eye_in_hand"
LIBERO_CAMERAS = (LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA)
# LIBERO's datasets and the policies trained on them read MuJoCo's bottom-up render rotated 180 degrees: a stored frame
# mirrored.
LIBERO_FRAME_ORIENTATION: FrameOrientation = "mirror"
# The proprio LIBERO's policies read: each vector and its size, in order. The eef pose is in the world frame, the
# quaternion xyzw.
LIBERO_STATE_LAYOUT = (
    ("robot0_eef_pos", 3),
    ("robot0_eef_quat", 4),
    ("robot0_gripper_qpos", 2),
    ("robot0_joint_pos", 7),
)
LIBERO_STATE_KEYS = tuple(key for key, _ in LIBERO_STATE_LAYOUT)
# A started episode's suite, its task's index in LIBERO's benchmark order and the recorded init state it set.
LIBERO_SCENE_IDS = ("suite", "task_id", "init_state_id")
# robosuite 1.4's controller and gripper, in action order.
LIBERO_ACTION_PARTS = ("OSC_POSE", "PandaGripper")

# What LIBERO's Panda executes: OSC position and axis-angle rotation deltas in the world frame (its base is
# unrotated), each unit scaled to 0.05 m and 0.5 rad, then the gripper, -1 opening and +1 closing.
LIBERO_ACTION_SPEC = ActionSpec(
    name="libero_panda_osc_pose_v1",
    dim=7,
    components=(
        ActionComponent(name="end_effector_position", start=0, stop=3, frame="world", scale=0.05, unit="m"),
        ActionComponent(name="end_effector_rotation", start=3, stop=6, frame="world", scale=0.5, unit="rad"),
        ActionComponent(name="gripper_close", start=6, stop=7, frame="none", scale=1.0, unit="sign"),
    ),
    low=(-1.0,) * 7,
    high=(1.0,) * 7,
    control_frequency_hz=20.0,
)
LIBERO_GRIPPER_INDEX = LIBERO_ACTION_SPEC.component("gripper_close").start
# The gripper command in force at step 0: the server's settle steps open the gripper (halo-libero's SETTLE_ACTION).
LIBERO_SETTLED_GRIPPER_COMMAND = -1.0

# The state lerobot's LIBERO datasets and environment hand a policy: the world-frame eef position, the axis-angle of the
# eef quaternion and the two finger joints, each vector and its size, in order.
LEROBOT_LIBERO_STATE_LAYOUT = (("robot0_eef_pos", 3), ("robot0_eef_axis_angle", 3), ("robot0_gripper_qpos", 2))

LIBERO_FOUR_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

LIBERO_BACKEND = SimulatorBackend(
    server_name="halo-libero",
    serve_module="halo_libero.serve",
    action_spec=LIBERO_ACTION_SPEC,
    action_parts=LIBERO_ACTION_PARTS,
    default_cameras=LIBERO_CAMERAS,
    state_keys=LIBERO_STATE_KEYS,
    scene_ids=LIBERO_SCENE_IDS,
    scene_splits=(*LIBERO_FOUR_SUITES, "libero_90"),
    end_effector_position_key="robot0_eef_pos",
)


@dataclass(frozen=True)
class EndEffectorPose:
    """A world-frame end-effector pose: ``position`` in metres and ``rotation``, the orientation."""

    position: np.ndarray
    rotation: Rotation


def read_end_effector_pose(state: Mapping[str, Sequence[float]]) -> EndEffectorPose:
    """The pose a native LIBERO observation's state records: ``robot0_eef_pos`` and the xyzw quaternion
    ``robot0_eef_quat``, read as a unit quaternion. Raises, naming them, on vectors the state lacks."""
    missing = [key for key in ("robot0_eef_pos", "robot0_eef_quat") if key not in state]
    if missing:
        raise ValueError(f"read_end_effector_pose reads robot0_eef_pos and robot0_eef_quat; {missing} missing")
    return EndEffectorPose(
        np.asarray(state["robot0_eef_pos"], dtype=np.float64), Rotation.from_quat(state["robot0_eef_quat"])
    )


def read_gripper_gap(state: Mapping[str, Sequence[float]]) -> float:
    """The finger joints' separation ``robot0_gripper_qpos[0] - [1]`` in metres, a native observation's or a
    demonstration's."""
    fingers = state["robot0_gripper_qpos"]
    return float(fingers[0]) - float(fingers[1])


def lerobot_axis_angle(quat: torch.Tensor) -> torch.Tensor:
    """lerobot's axis-angle of xyzw quaternions ``[B, 4]``, in fp32 whatever their dtype: ``w`` clamped to [-1, 1], the
    angle ``2·acos(w)`` (so a negative ``w`` gives an angle past π), and zero where ``√(1 - w²)`` is at most 1e-10."""
    if quat.dim() != 2 or quat.shape[1] != 4:
        raise ValueError(f"lerobot_axis_angle takes [B, 4] quaternions, got {tuple(quat.shape)}")
    quat = quat.to(dtype=torch.float32)
    w = quat[:, 3].clamp(-1.0, 1.0)
    den = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))
    result = torch.zeros((quat.shape[0], 3), device=quat.device)
    mask = den > 1e-10
    if mask.any():
        angle = 2.0 * torch.acos(w[mask])
        axis = quat[mask, :3] / den[mask].unsqueeze(1)
        result[mask] = axis * angle.unsqueeze(1)
    return result


def lerobot_libero_state(state: Mapping[str, Sequence[float]]) -> torch.Tensor:
    """The fp32 ``[8]`` state of one observation's state vectors in ``LEROBOT_LIBERO_STATE_LAYOUT``, as lerobot's LIBERO
    environment hands it to a policy: the world-frame eef position, :func:`lerobot_axis_angle` of its xyzw quaternion
    and the two finger joints. A LeRobot demonstration records the axis-angle in the quaternion's place, which is read
    as recorded. Raises, naming them, on vectors the observation lacks."""
    from_quaternion = "robot0_eef_quat" in state or "robot0_eef_axis_angle" not in state
    rotation_key = "robot0_eef_quat" if from_quaternion else "robot0_eef_axis_angle"
    missing = [key for key in ("robot0_eef_pos", rotation_key, "robot0_gripper_qpos") if key not in state]
    if missing:
        raise ValueError(
            f"lerobot_libero_state reads robot0_eef_pos, robot0_eef_quat (a demonstration's robot0_eef_axis_angle) "
            f"and robot0_gripper_qpos; this observation records {sorted(state)}, without {missing}"
        )
    position = torch.tensor(state["robot0_eef_pos"], dtype=torch.float64)
    fingers = torch.tensor(state["robot0_gripper_qpos"], dtype=torch.float64)
    rotation = torch.tensor(state[rotation_key], dtype=torch.float64)
    if position.shape != (3,) or fingers.shape != (2,) or rotation.shape != ((4,) if from_quaternion else (3,)):
        raise ValueError(
            f"lerobot_libero_state takes a 3-D eef position, a quaternion of 4 or an axis-angle of 3, and 2 finger "
            f"joints, got {tuple(position.shape)}, {rotation_key} {tuple(rotation.shape)} and {tuple(fingers.shape)}"
        )
    axis_angle = lerobot_axis_angle(rotation[None])[0] if from_quaternion else rotation.float()
    return torch.cat([position.float(), axis_angle, fingers.float()])


def libero_gripper_command(gripper: torch.Tensor) -> torch.Tensor:
    """LIBERO's gripper command for a gripper in OpenVLA's convention (1 open, 0 closed), as OpenVLA's and GEM-4's
    LIBERO evaluations binarize it: -1 opens above 0.5, and +1 closes at or below it."""
    return torch.where(gripper > 0.5, -torch.ones_like(gripper), torch.ones_like(gripper))


def libero_actions_from_openvla(actions: torch.Tensor) -> torch.Tensor:
    """LIBERO's actions ``[..., 7]`` for actions in OpenVLA's convention: the arm deltas unchanged and the gripper
    turned into :func:`libero_gripper_command`."""
    if actions.shape[-1] != LIBERO_ACTION_SPEC.dim:
        raise ValueError(
            f"libero_actions_from_openvla takes {LIBERO_ACTION_SPEC.dim}-D actions, got {actions.shape[-1]}"
        )
    return torch.cat(
        [actions[..., :LIBERO_GRIPPER_INDEX], libero_gripper_command(actions[..., LIBERO_GRIPPER_INDEX:])], dim=-1
    )


def openvla_actions_from_libero(actions: np.ndarray) -> np.ndarray:
    """LIBERO's actions ``[N, 7]`` with the gripper in OpenVLA's convention, ``1 - clip(g, 0, 1)`` (1 open, 0 closed),
    the form OpenVLA's LIBERO datasets and the statistics of the releases trained on them hold."""
    converted = actions.copy()
    converted[:, LIBERO_GRIPPER_INDEX] = 1.0 - np.clip(converted[:, LIBERO_GRIPPER_INDEX], 0.0, 1.0)
    return converted
