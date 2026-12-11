"""Paired command sensitivity of a command flow expert on held-out primitive states, where one observation appears under
several commands: how far apart two commands put the expert's conditioning features, its velocity at one noise and
time, and the chunks it denoises from one noise; whether each chunk points the way its own command does rather than
another's; and, run closed loop in the simulator from the restored state, where each command takes the arm."""

import functools
import itertools
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from halo.robotics.evaluation.command_following import denoise_chunks
from halo.robotics.libero import (
    LIBERO_ACTION_SPEC,
    LIBERO_GRIPPER_INDEX,
    lerobot_libero_state,
    read_end_effector_pose,
    read_gripper_gap,
)
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertPolicy
from halo.robotics.policies.flow_expert.conditioning import FlowConditioning
from halo.robotics.policies.libero_policy import build_libero_payload
from halo.robotics.policies.libero_tool_commands import ToolCommand, resolve_tool_turn
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.schema import EpisodeSpec, RobotObservation
from halo.robotics.simulation.worker_pool import SimulatorWorkerPool

# The flow time the velocity is compared at: pure noise, where every denoising chain starts whatever its command.
VELOCITY_TIME = 1.0
_POSITION = LIBERO_ACTION_SPEC.component("end_effector_position")
_ROTATION = LIBERO_ACTION_SPEC.component("end_effector_rotation")

CommandKind = Literal["move", "turn", "gripper"]
# Builds a policy's observation tensors from rows holding a command decision's payload and carried span.
ObservationBuilder = Callable[[Sequence[Mapping[str, Any]]], dict[str, torch.Tensor]]


@dataclass(frozen=True)
class PhysicalState:
    """A held-out primitive state the simulator restores: ``spec`` starts a session of its task beside ``scene`` from
    ``snapshot``, and each of ``spans`` (one command each, as ``commands`` reads them) runs ``chunks`` chunks from
    it."""

    spec: EpisodeSpec
    snapshot: np.ndarray
    spans: tuple[tuple[int, ...], ...]
    commands: tuple[ToolCommand, ...]
    chunks: int


def resolve_command_direction(command: ToolCommand) -> tuple[CommandKind, np.ndarray]:
    """What ``command`` asks of the arm: a ``move`` by its position delta, a ``turn`` (a ``move_by`` with no
    displacement) by its world-frame rotation vector, or the ``gripper`` sign, +1 closing."""
    if command.name == "set_gripper":
        return "gripper", np.array(1.0 if command.arguments["gripper"] == "close" else -1.0)
    delta = np.asarray(command.arguments["eef_position_delta"], dtype=np.float64)
    if np.linalg.norm(delta) > 0:
        return "move", delta
    return "turn", resolve_tool_turn(command).as_rotvec()


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def chunk_agreement(chunk: np.ndarray, command: ToolCommand) -> tuple[CommandKind, float]:
    """How a decoded chunk ``[T, 7]`` in LIBERO's units follows ``command``: for a move or a turn, the cosine of its
    summed position or rotation deltas with the command's; for the gripper, the share of its actions commanding the
    gripper the command's way."""
    kind, direction = resolve_command_direction(command)
    if kind == "gripper":
        return kind, float(np.mean(np.sign(chunk[:, LIBERO_GRIPPER_INDEX]) == direction))
    component = _POSITION if kind == "move" else _ROTATION
    return kind, _cosine(chunk[:, component.start : component.stop].sum(axis=0), direction)


def execution_agreement(
    start: RobotObservation, end: RobotObservation, command: ToolCommand
) -> tuple[CommandKind, float]:
    """How the arm's motion from ``start`` to ``end`` follows ``command``: for a move or a turn, the cosine of the
    end effector's displacement or world-frame turn with the command's; for the gripper, 1 when the finger gap
    moved the command's way and 0 otherwise."""
    kind, direction = resolve_command_direction(command)
    if kind == "gripper":
        change = read_gripper_gap(end.state) - read_gripper_gap(start.state)
        return kind, float(np.sign(change) == -direction)
    before, after = read_end_effector_pose(start.state), read_end_effector_pose(end.state)
    if kind == "move":
        return kind, _cosine(after.position - before.position, direction)
    return kind, _cosine((after.rotation * before.rotation.inv()).as_rotvec(), direction)


def _pair_distances(values: torch.Tensor) -> list[float]:
    """The distance of each unordered pair of rows of ``values``, relative to their mean norm."""
    flat = values.flatten(1).double().cpu()
    norms = flat.norm(dim=1)
    return [
        float((flat[i] - flat[j]).norm() / max(float(norms[i] + norms[j]) / 2, 1e-12))
        for i, j in itertools.combinations(range(len(flat)), 2)
    ]


def _attended_features(conditioning: FlowConditioning) -> torch.Tensor:
    """The mean of each row's features over the positions its expert attends to, ``[B, feature_dim]``."""
    mask = conditioning.feature_mask[..., None].to(conditioning.features.dtype)
    return (conditioning.features * mask).sum(dim=1) / mask.sum(dim=1)


def _paired_indices(counts: Iterable[tuple[int, int]]) -> list[int]:
    indices = []
    for index, (observations, commands) in enumerate(counts):
        if observations != commands:
            raise ValueError(f"Sensitivity state {index} has {observations} inputs for {commands} commands.")
        if commands >= 2:
            indices.append(index)
    if not indices:
        raise ValueError("Command sensitivity needs at least two commands from the same state.")
    return indices


class _Agreements:
    """Each command's agreement with its own output (``own``) beside its mean agreement with the other commands'
    outputs at its state (``paired``), by the command's kind, so both weigh every command once."""

    def __init__(self):
        self.own: defaultdict[str, list[float]] = defaultdict(list)
        self.paired: defaultdict[str, list[float]] = defaultdict(list)

    def add(
        self,
        commands: Sequence[ToolCommand],
        outputs: Sequence[Any],
        agreement: Callable[[Any, ToolCommand], tuple[str, float]],
    ) -> None:
        """Adds one state of two commands or more, whose command ``i`` gave ``outputs[i]``: ``agreement(output,
        command)`` is how an output follows a command."""
        for i, command in enumerate(commands):
            kind, own = agreement(outputs[i], command)
            self.own[kind].append(own)
            self.paired[kind].append(
                float(np.mean([agreement(output, command)[1] for j, output in enumerate(outputs) if j != i]))
            )

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            kind: {"own": float(np.mean(self.own[kind])), "paired": float(np.mean(self.paired[kind]))}
            for kind in sorted(self.own)
        }


@torch.no_grad()
def paired_command_sensitivity(
    policy: CommandFlowExpertPolicy,
    states: Sequence[Sequence[Mapping[str, Any]]],
    commands: Sequence[Sequence[ToolCommand]],
    build_observations: ObservationBuilder,
    *,
    flow_steps: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Over ``states``, each the rows of one observation under each of its ``commands`` (one per row, its span
    carried), encoded as one batch: the mean over every pair of commands at a state of the distance, relative to the
    pair's mean norm, between the features the expert attends to (averaged over its attended positions), between its
    velocities at one noise per state and :data:`VELOCITY_TIME`, and between the chunks the ``zero`` schedule
    denoises over ``flow_steps`` Euler steps from one noise per state; and, by command kind, how each command's own
    chunk follows it (:func:`chunk_agreement`) beside how the other commands' chunks at its state do. Noise comes from
    ``seed``. Counts states with fewer than two commands in ``unpaired_states``, raising if no pair remains."""
    paired = _paired_indices((len(rows), len(cmds)) for rows, cmds in zip(states, commands, strict=True))
    generator = torch.Generator().manual_seed(seed)
    shape = (policy.config.chunk_size, policy.config.action_dim)
    schedule = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=flow_steps)
    features, projections, velocities, actions, agreements = [], [], [], [], _Agreements()
    for index in paired:
        rows, state_commands = states[index], commands[index]
        noise = torch.randn(shape, generator=generator).expand(len(rows), *shape).contiguous()
        conditioning, chunks = denoise_chunks(policy, build_observations(rows), noise, schedule)
        features += _pair_distances(_attended_features(conditioning))
        if conditioning.command_features is not None:
            projections += _pair_distances(policy.expert.project_command_features(conditioning.command_features))
        times = torch.full((len(rows),), VELOCITY_TIME, device=policy.device)
        velocities += _pair_distances(policy.velocity(noise.to(policy.device), times, conditioning))
        actions += _pair_distances(chunks)
        agreements.add(state_commands, chunks.double().numpy(), chunk_agreement)
    return {
        "states": len(paired),
        "unpaired_states": len(states) - len(paired),
        "pairs": len(features),
        "feature": {
            "distance": float(np.mean(features)),
            **({"command_projection_distance": float(np.mean(projections))} if projections else {}),
        },
        "velocity": {"distance": float(np.mean(velocities)), "time": VELOCITY_TIME},
        "action": {"distance": float(np.mean(actions)), "agreement": agreements.summary()},
    }


async def physical_command_sensitivity(
    policy: CommandFlowExpertPolicy,
    pool: SimulatorWorkerPool,
    states: Sequence[PhysicalState],
    build_observations: ObservationBuilder,
    *,
    flow_steps: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Each command of each of ``states`` run closed loop on ``pool``'s simulator from the restored state: ``chunks``
    decisions, each the ``zero`` schedule's chunk over ``flow_steps`` Euler steps on the current observation under the
    command's carried span, from noise drawn from ``seed`` once per state and decision, so every command at a state
    denoises from the same draws, and every action of it executed, clipped to LIBERO's bounds as a rollout clips it. Reports the mean over every pair of commands at a
    state of the distance between their end effectors' displacements (metres) and between their turns (degrees), and,
    by command kind, how each command's own run follows it (:func:`execution_agreement`) beside how the other commands'
    runs at its state do. Counts states with fewer than two commands in ``unpaired_states``, raising if no pair
    remains."""
    paired = _paired_indices((len(state.spans), len(state.commands)) for state in states)
    generator = torch.Generator().manual_seed(seed)
    shape = (policy.config.chunk_size, policy.config.action_dim)
    schedule = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=flow_steps)
    displacements, turns, agreements = [], [], _Agreements()
    for index in paired:
        state = states[index]
        noises = [torch.randn((1, *shape), generator=generator) for _ in range(state.chunks)]

        async def play(client, session, state=state, noises=noises):
            ends = []
            for span in state.spans:
                issued = await client.restore(session, state.snapshot, 0)
                command_state = lerobot_libero_state(issued.state).tolist()
                current = issued
                for noise in noises:
                    payload = build_libero_payload(pool.images, DecisionContext(current.instruction, (current,)))
                    row = {
                        **payload,
                        "span_ids": list(span),
                        "span_sampled": False,
                        "command_state": command_state,
                        "command_steps": current.step_index - issued.step_index,
                    }
                    _, chunk = denoise_chunks(policy, build_observations([row]), noise, schedule)
                    executed = np.clip(chunk[0].double().numpy(), LIBERO_ACTION_SPEC.low, LIBERO_ACTION_SPEC.high)
                    batch = await client.step(session, executed, request_id=uuid.uuid4().hex, policy_version=None)
                    current = batch.steps[-1].observation
                    if batch.done:
                        break
                ends.append(current)
            return session.observation, ends

        start, ends = await pool.run_episode(state.spec, play, initial_state=state.snapshot)
        poses = [read_end_effector_pose(end.state) for end in ends]
        displacements += [
            float(np.linalg.norm(poses[i].position - poses[j].position))
            for i, j in itertools.combinations(range(len(poses)), 2)
        ]
        turns += [
            float(np.degrees((poses[i].rotation * poses[j].rotation.inv()).magnitude()))
            for i, j in itertools.combinations(range(len(poses)), 2)
        ]
        agreements.add(state.commands, ends, functools.partial(execution_agreement, start))
    return {
        "states": len(paired),
        "unpaired_states": len(states) - len(paired),
        "pairs": len(displacements),
        "displacement_distance_m": float(np.mean(displacements)),
        "turn_distance_deg": float(np.mean(turns)),
        "agreement": agreements.summary(),
    }
