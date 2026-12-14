"""RoboCasa's PandaOmron as a GEM-4-VLA domain: its row, its 12-D action read as the arm decoder's 7 dimensions plus the
extra decoder's 5, the values of those 5 that keep it a fixed arm, and its 16-D state cut to the 8-D proprio, LIBERO's
layout, that the proprio projector takes."""

import itertools

import numpy as np
import torch

from halo.robotics.policies.gem4.normalization import compute_bounds_q99
from halo.robotics.policies.normalization import BoundsQ99
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC, ROBOCASA_STATE_LAYOUT

# The domain row RoboCasa takes once the release's 13 are grown by one.
ROBOCASA_DOMAIN_ID = 13
ROBOCASA_NUM_DOMAINS = ROBOCASA_DOMAIN_ID + 1
# The arm decoder emits PandaOmron's dimensions through the gripper (eef_pos, eef_axis_angle, gripper: LIBERO's 7, in
# its order), the extra decoder the rest (base motion, torso, control mode); concatenated, they are the env's action.
PANDA_OMRON_EXTRA_ACTION_DIM = PANDA_OMRON_ACTION_SPEC.dim - PANDA_OMRON_ACTION_SPEC.component("gripper_close").stop
# The BOUNDS_Q99 mask: the binary commands (gripper, control mode) pass through unnormalized, as LIBERO's gripper does.
PANDA_OMRON_ACTION_NORMALIZED = tuple(
    component.unit != "sign"
    for component in PANDA_OMRON_ACTION_SPEC.components
    for _ in range(component.start, component.stop)
)
# The state vector is ROBOCASA_STATE_LAYOUT's vectors concatenated in order.
PANDA_OMRON_STATE_DIM = sum(size for _, size in ROBOCASA_STATE_LAYOUT)
_STATE_SLICES = {
    key: slice(end - size, end)
    for (key, size), end in zip(
        ROBOCASA_STATE_LAYOUT, itertools.accumulate(size for _, size in ROBOCASA_STATE_LAYOUT), strict=True
    )
}
# The eef pose is relative to the mobile base's centre site, which carries the arm's base frame unrotated.
PANDA_OMRON_EEF_POS = _STATE_SLICES["robot0_base_to_eef_pos"]
PANDA_OMRON_EEF_QUAT = _STATE_SLICES["robot0_base_to_eef_quat"]
PANDA_OMRON_GRIPPER_QPOS = _STATE_SLICES["robot0_gripper_qpos"]
# The extra dimensions that hold the base and torso still: zero base velocity (forward, side, yaw), a zero torso delta,
# and arm mode (-1), in which the arm's goal follows its achieved pose as a fixed arm's does.
PANDA_OMRON_HOLD_BASE = (0.0, 0.0, 0.0, 0.0, -1.0)


def quat_to_axis_angle(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """robosuite's ``quat2axisangle`` over ``[..., 4]`` xyzw quaternions: ``w`` clipped to [-1, 1], and a zero vector
    where the rotation angle vanishes."""
    w = quat_xyzw[..., 3].clamp(-1.0, 1.0)
    den = torch.sqrt(1.0 - w * w)
    scale = torch.where(
        den > 0, 2.0 * torch.acos(w) / den.clamp_min(torch.finfo(den.dtype).tiny), torch.zeros_like(den)
    )
    return quat_xyzw[..., :3] * scale.unsqueeze(-1)


def validate_panda_omron_state(state: torch.Tensor) -> None:
    """Raises unless ``state`` holds PandaOmron's 16-D state in its last dimension."""
    if state.shape[-1] != PANDA_OMRON_STATE_DIM:
        raise ValueError(f"a PandaOmron state is {PANDA_OMRON_STATE_DIM}-D, got {state.shape[-1]}")


def panda_omron_proprio(state: torch.Tensor) -> torch.Tensor:
    """The 8-D proprio ``[eef_pos_rel, axis_angle(eef_quat_rel), gripper_qpos]`` of PandaOmron states
    ``[..., 16]``: LIBERO's layout (eef position, axis-angle, two finger joints), the input width of the release's
    proprio projector. RoboCasa's row of that projector starts random, so it learns this mapping from RoboCasa data.
    The eef pose is relative to the mobile base, the frame the arm acts in; base pose is left out, as LIBERO's fixed
    base has none."""
    validate_panda_omron_state(state)
    return torch.cat(
        [
            state[..., PANDA_OMRON_EEF_POS],
            quat_to_axis_angle(state[..., PANDA_OMRON_EEF_QUAT]),
            state[..., PANDA_OMRON_GRIPPER_QPOS],
        ],
        dim=-1,
    )


def robocasa_bounds(actions: np.ndarray, states: np.ndarray) -> tuple[BoundsQ99, BoundsQ99]:
    """The q01/q99 bounds of RoboCasa demonstrations for GEM-4: actions ``[N, 12]`` with gripper and mode passed
    through, and the 8-D proprio cut from states ``[N, 16]``."""
    proprio = panda_omron_proprio(torch.as_tensor(states, dtype=torch.float64)).numpy()
    return compute_bounds_q99(actions, PANDA_OMRON_ACTION_NORMALIZED), compute_bounds_q99(proprio)
