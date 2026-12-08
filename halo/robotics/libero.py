"""Native LIBERO's fixed facts on Halo's side: the 7-D OSC_POSE action vector its Panda executes, the cameras and
state vectors an episode records, the scene entries that name an episode, and the simulator backend that serves
them. The GEM-4 LIBERO adapter (``policies/gem4/libero.py``) runs LIBERO's actions on RoboCasa instead."""

from halo.robotics.schema import ActionComponent, ActionSpec
from halo.robotics.simulation.backend import SimulatorBackend

LIBERO_CAMERAS = ("agentview", "robot0_eye_in_hand")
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

LIBERO_BACKEND = SimulatorBackend(
    server_name="halo-libero",
    serve_module="halo_libero.serve",
    action_spec=LIBERO_ACTION_SPEC,
    action_parts=LIBERO_ACTION_PARTS,
    default_cameras=LIBERO_CAMERAS,
    state_keys=LIBERO_STATE_KEYS,
    scene_ids=LIBERO_SCENE_IDS,
    scene_splits=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
)
