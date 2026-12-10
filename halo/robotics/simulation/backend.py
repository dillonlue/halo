"""What Halo knows about a simulator backend before any server answers: the name its server reports, how to launch
one, the action vector it executes and the observations it is asked for; and the check, run on every started
session, that a live server executes exactly that action vector."""

from dataclasses import dataclass

from halo.robotics.schema import ActionSpec


@dataclass(frozen=True)
class SimulatorActionSpace:
    dim: int
    low: tuple[float, ...]
    high: tuple[float, ...]
    parts: tuple[str, ...]
    control_frequency_hz: float


@dataclass(frozen=True)
class SimulatorBackend:
    """One simulator backend. ``server_name`` is the name its server reports and ``serve_module`` the module its
    environment runs with ``python -m``; ``action_spec`` and ``action_parts`` are the action vector a live server must
    report. ``state_keys`` are asked for on every start, ``default_cameras`` render unless a run asks for others,
    ``scene_splits`` are the splits a spec may name and ``scene_ids`` the entries of a started scene that name it.
    ``end_effector_position_key`` is the state vector holding the end effector's position, in the frame the action
    vector's position deltas move it in."""

    server_name: str
    serve_module: str
    action_spec: ActionSpec
    action_parts: tuple[str, ...]
    default_cameras: tuple[str, ...]
    state_keys: tuple[str, ...]
    scene_ids: tuple[str, ...]
    scene_splits: tuple[str, ...]
    end_effector_position_key: str


def verify_action_space(backend: SimulatorBackend, live: SimulatorActionSpace) -> None:
    """Raises when a server's live action space differs from ``backend``'s action spec and controller parts in size,
    bounds, part order or control frequency, which would make every recorded action mean something else."""
    expected = backend.action_spec
    want = (expected.dim, expected.low, expected.high, backend.action_parts, expected.control_frequency_hz)
    got = (live.dim, tuple(live.low), tuple(live.high), tuple(live.parts), live.control_frequency_hz)
    if got != want:
        raise RuntimeError(
            f"the simulator executes actions as (dim, low, high, parts, Hz) {got}, but Halo records them as {want} "
            f"({expected.name}); serve the {backend.server_name} package built from this commit's lock"
        )
