"""The numbers a LIBERO tool command hands a flow expert beside its tokens: the tool, the end-effector pose the command
was issued at and the target it resolves to, what remains of the move from the current pose, the gripper it commands
and the steps run since it was issued. One fp32 vector per decision, a pure function of the parsed command and the 8-D
states two payloads carry, so training rows, rollouts and replayed decisions compute it alike."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Self

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from halo.robotics.libero import LEROBOT_LIBERO_STATE_LAYOUT, EndEffectorPose
from halo.robotics.policies.libero_tool_commands import LIBERO_ROBOT_TOOLS, ToolCommand
from halo.robotics.policies.libero_tool_executor import resolve_gripper_command, resolve_move_by_target
from halo.robotics.policies.normalization import BoundsQ99, normalize

# Names the vector's layout in a record; bumped when a part, its order or its meaning changes.
LIBERO_COMMAND_FEATURES_VERSION = "halo-libero-command-features/1"
LIBERO_TOOL_NAMES = tuple(tool["function"]["name"] for tool in LIBERO_ROBOT_TOOLS)
# The vector's parts in order, each a name and its width. An orientation is its rotation matrix's first two columns, a
# representation without the jump a rotation vector takes at pi, where LIBERO's downward gripper sits.
LIBERO_COMMAND_FEATURE_LAYOUT = (
    ("tool", len(LIBERO_TOOL_NAMES)),
    ("issued_position", 3),
    ("issued_orientation", 6),
    ("target_position", 3),
    ("target_orientation", 6),
    ("remaining_translation", 3),
    ("remaining_rotation", 3),
    ("gripper", 1),
    ("elapsed_steps", 1),
)
LIBERO_COMMAND_FEATURE_DIM = sum(width for _, width in LIBERO_COMMAND_FEATURE_LAYOUT)
# The divisors of the remaining translation and rotation unless an expert's record names others.
COMMAND_TRANSLATION_SCALE_M = 0.1
COMMAND_ROTATION_SCALE_RAD = 0.5
# The record entries naming the layout, beside the scales.
_LAYOUT_KEYS = ("version", "layout", "tools")


def _slices(layout: Sequence[tuple[str, int]]) -> Mapping[str, slice]:
    """Each part of ``layout``, pairs of a name and its width in order, by name: where it lies in the vector."""
    bounds = np.cumsum([0, *(width for _, width in layout)]).tolist()
    return MappingProxyType(
        {name: slice(start, stop) for (name, _), start, stop in zip(layout, bounds[:-1], bounds[1:], strict=True)}
    )


# Where each part of the command features, and each vector of the 8-D payload state, lies.
LIBERO_COMMAND_FEATURE_PARTS = _slices(LIBERO_COMMAND_FEATURE_LAYOUT)
_STATE = _slices(LEROBOT_LIBERO_STATE_LAYOUT)


def _layout_record() -> dict[str, Any]:
    return {
        "version": LIBERO_COMMAND_FEATURES_VERSION,
        "layout": [[name, width] for name, width in LIBERO_COMMAND_FEATURE_LAYOUT],
        "tools": list(LIBERO_TOOL_NAMES),
    }


@dataclass(frozen=True)
class LiberoCommandFeatureScales:
    """How the vector's parts are scaled: the elapsed steps divided by ``max_steps``, the command's step cap, so a
    command at its cap reads 1; the remaining translation by ``translation_m`` and the remaining rotation's rotation
    vector by ``rotation_rad``. Positions map onto [-1, 1] at the state bounds' 1st and 99th percentiles, unclipped;
    orientations, the tool and the gripper stay as they are."""

    max_steps: int
    translation_m: float = COMMAND_TRANSLATION_SCALE_M
    rotation_rad: float = COMMAND_ROTATION_SCALE_RAD

    def __post_init__(self):
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError(f"LiberoCommandFeatureScales.max_steps must be an int from 1, got {self.max_steps!r}")
        for name in ("translation_m", "rotation_rad"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not (np.isfinite(value) and value > 0):
                raise ValueError(f"LiberoCommandFeatureScales.{name} must be a finite number above 0, got {value!r}")

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> Self:
        """The scales :meth:`to_json_dict` wrote; raises on a record of another layout, its version, parts or tool
        order, whose numbers this code would read otherwise."""
        layout = {key: data.get(key) for key in _LAYOUT_KEYS}
        if layout != _layout_record():
            raise ValueError(
                f"the record's command features are laid out as {layout}, and this code builds {_layout_record()}; "
                "load the expert with the code it was trained with"
            )
        return cls(**{key: value for key, value in data.items() if key not in _LAYOUT_KEYS})

    def to_json_dict(self) -> dict[str, Any]:
        """The layout (its version, parts and tool order) and the scales, as an expert's record holds them."""
        return {**_layout_record(), **asdict(self)}


def _pose(state: Sequence[float]) -> EndEffectorPose:
    """The pose an 8-D LIBERO payload state records: its eef position and the rotation its axis-angle names."""
    values = np.asarray(state, dtype=np.float64)
    rotation = Rotation.from_rotvec(values[_STATE["robot0_eef_axis_angle"]])
    return EndEffectorPose(values[_STATE["robot0_eef_pos"]], rotation)


def _orientation(rotation: Rotation) -> np.ndarray:
    return rotation.as_matrix()[:, :2].T.reshape(-1)


def _scaled_position(position: np.ndarray, state_bounds: BoundsQ99) -> np.ndarray:
    """``position`` mapped as the 8-D ``state_bounds`` map the eef position, unclipped."""
    kept = _STATE["robot0_eef_pos"]
    bounds = BoundsQ99(q01=state_bounds.q01[kept], q99=state_bounds.q99[kept], mask=state_bounds.mask[kept])
    return normalize(torch.from_numpy(position), bounds, clip=False).numpy()


def build_libero_command_features(
    command: ToolCommand | None,
    issued_state: Sequence[float],
    current_state: Sequence[float],
    *,
    elapsed_steps: int,
    state_bounds: BoundsQ99,
    scales: LiberoCommandFeatureScales,
) -> torch.Tensor:
    """The fp32 ``[LIBERO_COMMAND_FEATURE_DIM]`` vector of ``command``, issued at the 8-D payload state
    ``issued_state`` (lerobot's layout) and acted on at ``current_state``, ``elapsed_steps`` executed steps later, in
    :data:`LIBERO_COMMAND_FEATURE_LAYOUT`'s order: the tool one-hot, the issuing pose, the target pose, the target's
    position less the current one, the turn from the current orientation to the target's as a world-frame rotation
    vector, the gripper (+1 close, -1 open, 0 none) and the elapsed steps. Only a ``move_by`` resolves a target
    (:func:`resolve_move_by_target`); for another tool the target and remaining parts are 0, and with no command, as
    on a decision yet to draw its span, every part is. ``state_bounds`` are the 8-D state's, whose eef-position
    dimensions scale every position. Computed in fp64 and rounded once, so equal inputs give equal bits. Raises on
    negative ``elapsed_steps`` and on a command whose numbers pass fp32's range."""
    if elapsed_steps < 0:
        raise ValueError(f"build_libero_command_features: a command runs from its issue, got {elapsed_steps} steps")
    parts = {name: np.zeros(width) for name, width in LIBERO_COMMAND_FEATURE_LAYOUT}
    if command is not None:
        issued, current = _pose(issued_state), _pose(current_state)
        parts["tool"][LIBERO_TOOL_NAMES.index(command.name)] = 1.0
        parts["issued_position"] = _scaled_position(issued.position, state_bounds)
        parts["issued_orientation"] = _orientation(issued.rotation)
        if command.name == "move_by":
            target = resolve_move_by_target(command, issued)
            parts["target_position"] = _scaled_position(target.position, state_bounds)
            parts["target_orientation"] = _orientation(target.rotation)
            parts["remaining_translation"] = (target.position - current.position) / scales.translation_m
            parts["remaining_rotation"] = (target.rotation * current.rotation.inv()).as_rotvec() / scales.rotation_rad
        if command.name == "set_gripper":
            parts["gripper"][0] = resolve_gripper_command(command)
        parts["elapsed_steps"][0] = elapsed_steps / scales.max_steps
    vector = torch.from_numpy(np.concatenate([parts[name] for name, _ in LIBERO_COMMAND_FEATURE_LAYOUT])).float()
    if not bool(vector.isfinite().all()):
        raise ValueError(
            f"build_libero_command_features: {command} gives numbers past fp32's range, which would turn the "
            "expert's velocity and every transition's density into NaN"
        )
    return vector
