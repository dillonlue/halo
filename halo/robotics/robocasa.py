"""RoboCasa365's fixed facts on Halo's side: the PandaOmron action vector, the default cameras and state vectors, the
scene entries that name a kitchen, and the check that a simulator server executes exactly that action vector."""

from halo.robotics.schema import ActionComponent, ActionSpec
from halo.robotics.simulation.client import SimulatorActionSpace

ROBOCASA_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
# The 16-D state RoboCasa's datasets record: each vector and its size, in order; quaternions are xyzw.
ROBOCASA_STATE_LAYOUT = (
    ("robot0_base_pos", 3),
    ("robot0_base_quat", 4),
    ("robot0_base_to_eef_pos", 3),
    ("robot0_base_to_eef_quat", 4),
    ("robot0_gripper_qpos", 2),
)
ROBOCASA_STATE_KEYS = tuple(key for key, _ in ROBOCASA_STATE_LAYOUT)
# The ep_meta entries that name a kitchen: the layout and the style a seed resolves to.
ROBOCASA_SCENE_IDS = ("layout_id", "style_id")
# The composite controller's parts in action order, plus the trailing base/arm mode dimension.
ROBOCASA_ACTION_PARTS = ("right", "right_gripper", "base", "torso", "mode")

# Env order, the order RoboCasa executes (robosuite's PandaOmron composite controller inside a kitchen). Scales are
# the controller's output per unit of input: OSC position and axis-angle deltas, the Omron base actuator ranges, the
# torso joint delta.
PANDA_OMRON_ACTION_SPEC = ActionSpec(
    name="robocasa_panda_omron_v1",
    dim=12,
    components=(
        ActionComponent(name="end_effector_position", start=0, stop=3, frame="robot_base", scale=0.05, unit="m"),
        ActionComponent(name="end_effector_rotation", start=3, stop=6, frame="robot_base", scale=0.5, unit="rad"),
        ActionComponent(name="gripper_close", start=6, stop=7, frame="none", scale=1.0, unit="sign"),
        ActionComponent(name="base_translation", start=7, stop=9, frame="robot_base", scale=1.0, unit="m/s"),
        ActionComponent(name="base_yaw", start=9, stop=10, frame="robot_base", scale=1.5, unit="rad/s"),
        ActionComponent(name="torso", start=10, stop=11, frame="joint", scale=0.05, unit="m"),
        ActionComponent(name="control_mode", start=11, stop=12, frame="none", scale=1.0, unit="sign"),
    ),
    low=(-1.0,) * 12,
    high=(1.0,) * 12,
    control_frequency_hz=20.0,
)


def verify_simulator_action_space(action_space: SimulatorActionSpace) -> None:
    """Raises when a server's live action space differs from :data:`PANDA_OMRON_ACTION_SPEC` in size, bounds, part
    order or control frequency, which would make every recorded action mean something else."""
    expected = (
        PANDA_OMRON_ACTION_SPEC.dim,
        PANDA_OMRON_ACTION_SPEC.low,
        PANDA_OMRON_ACTION_SPEC.high,
        ROBOCASA_ACTION_PARTS,
        PANDA_OMRON_ACTION_SPEC.control_frequency_hz,
    )
    live = (
        action_space.dim,
        tuple(action_space.low),
        tuple(action_space.high),
        tuple(action_space.parts),
        action_space.control_frequency_hz,
    )
    if live != expected:
        raise RuntimeError(
            f"the simulator executes actions as (dim, low, high, parts, Hz) {live}, but Halo records them as "
            f"{expected}; rebuild the halo-robocasa environment from this commit's packages/halo-robocasa/uv.lock"
        )
