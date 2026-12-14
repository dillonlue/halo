"""LIBERO's entries in the simulator server's protocol: the name the server reports, the suites a request may name
as its scene split, the state vectors a request without ``state_keys`` gets, and each suite's step budget."""

from halo_simulator_server.protocol import ServerBackend

# The proprio LIBERO's policies read: eef position (world frame), eef quaternion (xyzw), finger joints, arm joints.
DEFAULT_STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")
# OpenVLA's four evaluation budgets and LeRobot's budget for LIBERO-90, whose longest training demo is 373 steps.
SUITE_HORIZONS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
LIBERO_SUITES = tuple(SUITE_HORIZONS)
LIBERO_SERVER = ServerBackend(
    name="halo-libero", scene_splits=LIBERO_SUITES, default_state_keys=DEFAULT_STATE_KEYS, serves_replay=True
)
