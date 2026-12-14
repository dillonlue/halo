"""Hand-built LIBERO-Object demonstrations of the milk task for the subgoal-label tests: the gripper commands, finger
gaps, end-effector positions and turns each step records, and the frames each step shows."""

import math

import numpy as np

from halo.robotics.artifacts import ImageStore
from halo.robotics.datasets.libero_demonstrations import LIBERO_BENCHMARK_TASKS, LIBERO_ENV_HORIZON, benchmark_language
from halo.robotics.libero import LIBERO_ACTION_SPEC, LIBERO_CAMERAS, LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA
from halo.robotics.schema import EpisodeSpec, RobotObservation, RobotTrajectory, RobotTransition, Termination

SUBGOAL_FRAME_SHAPE = (6, 8, 3)
SUBGOAL_TASK = LIBERO_BENCHMARK_TASKS["libero_object"][7]
# A finger gap's travel per step toward the command it follows: open 0.078 m, closed on the object 0.03 m, in 5 steps.
GAP_STEP_M = 0.0096


def ramped_gaps(commands):
    """Each step's finger gap, moving GAP_STEP_M a step toward 0.078 m after an open command and 0.03 m after a close,
    so a switch at step t settles at t + 5."""
    gaps = [0.078 if commands[0] == -1 else 0.03]
    for command in commands[:-1]:
        target = 0.078 if command == -1 else 0.03
        gaps.append(gaps[-1] + float(np.clip(target - gaps[-1], -GAP_STEP_M, GAP_STEP_M)))
    return gaps


def pointing_down(yaw_deg):
    """The rotation vector of a gripper pointing down (half a turn about x), then turned ``yaw_deg`` about world z."""
    half = math.radians(yaw_deg) / 2
    return (math.pi * math.cos(half), math.pi * math.sin(half), 0.0)


def subgoal_demonstration(
    images: ImageStore,
    trajectory_id,
    commands,
    *,
    gaps=None,
    heights=None,
    positions=None,
    yaws=None,
    rotations=None,
    frame_shape=SUBGOAL_FRAME_SHAPE,
):
    """A LIBERO demonstration of the milk task commanding the gripper ``commands``, the fingers ``gaps`` apart, the end
    effector at ``positions`` (or at ``heights`` above the origin), pointing down turned ``yaws`` degrees or at the
    rotation vectors ``rotations``; step t's scene frame holds the value t and its wrist frame 255 - t."""
    length = len(commands)
    gaps = gaps or ramped_gaps(commands)
    positions = positions or [(0.0, 0.0, height) for height in heights or [0.1] * length]
    rotations = rotations or [pointing_down(yaw) for yaw in yaws or [0.0] * length]
    transitions = tuple(
        RobotTransition(
            step_index=t,
            observation=RobotObservation(
                step_index=t,
                images=(
                    images.put(np.full(frame_shape, t, dtype=np.uint8), LIBERO_SCENE_CAMERA),
                    images.put(np.full(frame_shape, 255 - t, dtype=np.uint8), LIBERO_WRIST_CAMERA),
                ),
                state={
                    "robot0_eef_pos": tuple(positions[t]),
                    "robot0_eef_axis_angle": rotations[t],
                    "robot0_gripper_qpos": (gaps[t] / 2, -gaps[t] / 2),
                },
                instruction=benchmark_language(SUBGOAL_TASK),
            ),
            executed_action=(0.1, 0.0, -0.1, 0.0, 0.0, 0.0, float(commands[t])),
            success=t == length - 1,
            reward_terms={"task_success": float(t == length - 1)},
        )
        for t in range(length)
    )
    episode = EpisodeSpec(
        episode_id=trajectory_id,
        task=SUBGOAL_TASK,
        scene_split="libero_object",
        seed=None,
        horizon=LIBERO_ENV_HORIZON,
        cameras=LIBERO_CAMERAS,
        image_height=SUBGOAL_FRAME_SHAPE[0],
        image_width=SUBGOAL_FRAME_SHAPE[1],
        scene={"suite": "libero_object", "task_id": 7, "init_state_id": None},
    )
    return RobotTrajectory(
        trajectory_id=trajectory_id,
        source="demonstration",
        episode=episode,
        action_spec=LIBERO_ACTION_SPEC,
        transitions=transitions,
        final_observation=None,
        termination=Termination(reason="demonstration_end", step_index=length - 1),
        success=True,
    )
