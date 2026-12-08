"""RoboCasa's entries in the simulator server's protocol: the name the server reports, the scene splits a request may
name, and the PandaOmron state vectors a request without ``state_keys`` gets."""

from halo_simulator_server.protocol import ServerBackend

ROBOCASA_SCENE_SPLITS = ("pretrain", "target", "all")
# RoboCasa's PandaOmron observation vectors, the 16-D state its LeRobot datasets record, in that order.
DEFAULT_STATE_KEYS = (
    "robot0_base_pos",
    "robot0_base_quat",
    "robot0_base_to_eef_pos",
    "robot0_base_to_eef_quat",
    "robot0_gripper_qpos",
)
ROBOCASA_SERVER = ServerBackend(
    name="halo-robocasa", scene_splits=ROBOCASA_SCENE_SPLITS, default_state_keys=DEFAULT_STATE_KEYS, serves_replay=True
)
