"""LIBERO's entries in the simulator server's protocol: the name the server reports, the suites a request may name
as its scene split, the state vectors a request without ``state_keys`` gets, and each suite's step budget."""

from halo_simulator_server.protocol import ServerBackend

# The proprio LIBERO's policies read: eef position (world frame), eef quaternion (xyzw), finger joints, arm joints.
DEFAULT_STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")
# Policy steps after the settle steps, as OpenVLA's run_libero_eval.py sets them: each suite's longest training
# demonstration (193, 254, 270 and 505 steps) plus a margin. LIBERO itself records no per-task budget.
SUITE_HORIZONS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
LIBERO_SUITES = tuple(SUITE_HORIZONS)
# A LIBERO demonstration starts from the model file it was recorded in, which the server does not load.
LIBERO_SERVER = ServerBackend(
    name="halo-libero", scene_splits=LIBERO_SUITES, default_state_keys=DEFAULT_STATE_KEYS, serves_replay=False
)
