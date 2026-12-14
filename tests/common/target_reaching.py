"""A continuous-control toy with a known optimum for flow-policy RL tests: a point on the plane that must end on a
target, a small flow policy behind the velocity interface ``evaluate_flow_rows`` calls, and its episodes recorded as
schema 1.3 policy rollouts, every Flow-SDE path in a tensor store, grouped by start as ``group_rollouts`` needs."""

import hashlib

import torch
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel

from halo.robotics.artifacts import TensorStore, canonical_json, sha256_hex
from halo.robotics.policies.distributions.flow_sde import sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.policy_base import PreparedDecision, RobotPolicyBase
from halo.robotics.schema import (
    ActionComponent,
    ActionSpec,
    EpisodeSpec,
    FlowSdeTraceRecord,
    PolicyDecision,
    PolicyFingerprints,
    PolicyOutput,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    Termination,
)

# Each step moves the point by STEP_SCALE times the clipped action; an episode runs HORIZON steps in chunks of CHUNK.
STEP_SCALE = 0.25
HORIZON = 4
CHUNK = 2
ACTION_DIM = 2
# Targets lie in [-TARGET_RANGE, TARGET_RANGE]^2, which a constant action of at most 0.75 reaches from the origin.
TARGET_RANGE = 0.75
# An episode succeeds when it ends this close to its target.
SUCCESS_RADIUS = 0.1
REACHING_ACTION_SPEC = ActionSpec(
    name="reaching_2d",
    dim=ACTION_DIM,
    components=(ActionComponent("displacement", 0, ACTION_DIM, "plane", STEP_SCALE, "m"),),
    low=(-1.0,) * ACTION_DIM,
    high=(1.0,) * ACTION_DIM,
    control_frequency_hz=10.0,
)
REACHING_PROVENANCE = {"simulator": {"name": "target-reaching", "version": 1}, "settings": {"history": 0}}


def reaching_targets(seeds: list[int]) -> torch.Tensor:
    """fp64 ``[len(seeds), 2]``: the target each episode seed draws."""
    return torch.stack(
        [
            (torch.rand(ACTION_DIM, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) * 2 - 1)
            * TARGET_RANGE
            for seed in seeds
        ]
    )


def optimal_reaching_actions(targets: torch.Tensor) -> torch.Tensor:
    """``[B, HORIZON, 2]``: the constant action that ends every episode on its target, reward 0, the most any earns."""
    return (targets / (STEP_SCALE * HORIZON))[:, None, :].expand(-1, HORIZON, -1)


def run_reaching(targets: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """fp64 ``[B, HORIZON + 1, 2]``: the positions from the origin under ``actions [B, HORIZON, 2]``, each clipped to
    the action space before it moves the point."""
    moves = STEP_SCALE * actions.double().clamp(-1.0, 1.0)
    return torch.cat([torch.zeros_like(targets)[:, None], moves.cumsum(dim=1)], dim=1)


def reaching_reward(final_positions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Minus the squared distance from the final position to the target, ``[B]``."""
    return -(final_positions - targets).square().sum(dim=-1)


class Fp32InputVelocityNet(nn.Sequential):
    """The velocity MLP of a policy whose forward takes the noisy chunk and its times in fp32 whatever its weights'
    dtype, so Halo's FSDP2 wrap leaves its forward-input cast off."""

    _fp32_interlayer_residual = True


class ReachingFlowConfig(PreTrainedConfig):
    """Every MLP layer of the toy policy is ``hidden`` wide; ``fp32_inputs`` makes its velocity MLP a
    :class:`Fp32InputVelocityNet`."""

    model_type = "reaching_flow"

    hidden: int = 64
    fp32_inputs: bool = False


class ReachingFlowPolicy(PreTrainedModel):
    """The conditioning is an MLP of the state (position, then target); the velocity an MLP of the flattened noisy chunk
    ``[B, CHUNK, ACTION_DIM]``, its time features and the conditioning; the critic an MLP of the conditioning alone.
    Each method is one call of the module, which computes in its parameters' dtype and returns fp32. A
    ``PreTrainedModel``, so a trainer checkpoints it; its weights are drawn from ``seed``."""

    config_class = ReachingFlowConfig
    base_model_prefix = "reaching_flow"

    def __init__(self, seed: int, hidden: int = 64, *, fp32_inputs: bool = False):
        super().__init__(ReachingFlowConfig(hidden=hidden, fp32_inputs=fp32_inputs))
        velocity_net = Fp32InputVelocityNet if fp32_inputs else nn.Sequential
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.encoder = nn.Sequential(nn.Linear(2 * ACTION_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            self.velocity_net = velocity_net(
                nn.Linear(CHUNK * ACTION_DIM + 3 + hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, CHUNK * ACTION_DIM),
            )
            self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Draws nothing: the constructor drew every weight from its seed."""

    def forward(self, state=None, noisy_actions=None, timesteps=None, conditioning=None, value=False):
        dtype = self.encoder[0].weight.dtype
        if state is not None:
            return self.encoder(state.to(dtype))
        if value:
            return self.value_head(conditioning.to(dtype)).squeeze(-1).float()
        tau = timesteps[:, None]
        features = torch.cat(
            [
                noisy_actions.flatten(1),
                tau,
                torch.sin(torch.pi * tau),
                torch.cos(torch.pi * tau),
                conditioning.float(),
            ],
            dim=1,
        )
        return self.velocity_net(features.to(dtype)).float().view_as(noisy_actions)

    def encode_observation(self, observations):
        return self(state=observations["state"])

    def velocity(self, noisy_actions, timesteps, conditioning):
        return self(noisy_actions=noisy_actions, timesteps=timesteps, conditioning=conditioning)

    def state_values(self, conditioning):
        return self(conditioning=conditioning, value=True)


def reaching_fingerprints(policy: nn.Module) -> PolicyFingerprints:
    """The checkpoint fingerprint hashes the weights' bytes; the toy has no processor or normalization to change."""
    weights = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        weights.update(name.encode() + tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return PolicyFingerprints(
        checkpoint=weights.hexdigest(),
        processor=sha256_hex(b"reaching-state-v1"),
        normalization=sha256_hex(b"identity"),
    )


def _state_payload(observation: RobotObservation) -> dict[str, list[float]]:
    return {"state": [*observation.state["position"], *observation.state["target"]]}


class ReachingRobotPolicy(RobotPolicyBase):
    """The toy's adapter: a decision's input is the current position and target, and its digest hashes them."""

    policy_id = "reaching-flow"
    action_spec = REACHING_ACTION_SPEC

    def prepare(self, context):
        payload = _state_payload(context.observations[-1])
        return PreparedDecision(digest=sha256_hex(canonical_json(payload)), payload=payload)

    def interpret(self, prepared, raw, *, policy_version, sampling):
        raise NotImplementedError("collect_reaching_rollouts records the toy's outputs itself")


def reaching_observations(rows) -> dict[str, torch.Tensor]:
    """The policy's observation tensors for update rows: their payloads' states, fp32 ``[N, 4]``."""
    return {"state": torch.tensor([row["state"] for row in rows], dtype=torch.float32)}


def _observation(step: int, position: torch.Tensor, target: torch.Tensor) -> RobotObservation:
    return RobotObservation(
        step_index=step,
        images=(),
        state={"position": tuple(position.tolist()), "target": tuple(target.tolist())},
        instruction="reach the target",
    )


def _episode(seed: int, target: torch.Tensor) -> tuple[EpisodeSpec, str]:
    spec = EpisodeSpec(
        episode_id=f"reach-{seed:05d}",
        task="ReachTarget",
        scene_split="toy",
        seed=seed,
        horizon=HORIZON,
        cameras=("overhead",),
        image_height=1,
        image_width=1,
    )
    return spec, sha256_hex(canonical_json({"seed": seed, "target": target.tolist()}))


def sample_reaching(
    policy: ReachingFlowPolicy, targets: torch.Tensor, schedule: FlowSdeSchedule, generator: torch.Generator
) -> tuple[torch.Tensor, list]:
    """Runs one episode per target from the origin, without gradient: the positions ``[B, HORIZON + 1, 2]`` and each
    decision's batched ``FlowSdeTrace``, whose final states are the chunk the point executes."""
    actions, traces = torch.zeros(len(targets), 0, ACTION_DIM, dtype=torch.float64), []
    for _ in range(HORIZON // CHUNK):
        state = torch.cat([run_reaching(targets, actions)[:, -1], targets], dim=1).float()
        with torch.no_grad():
            conditioning = policy.encode_observation({"state": state})
            noise = torch.randn(len(targets), CHUNK, ACTION_DIM, generator=generator)
            trace = sample_flow_trace(
                lambda x, tau, c=conditioning: policy.velocity(x, tau, c), schedule, noise, generator
            )
        traces.append(trace)
        actions = torch.cat([actions, trace.states[:, -1].double()], dim=1)
    return run_reaching(targets, actions), traces


def expected_reaching_reward(
    policy: ReachingFlowPolicy, seeds: list[int], samples: int, schedule: FlowSdeSchedule, seed: int
) -> float:
    """The policy's mean reward over ``samples`` episodes per seed, drawn from ``seed``."""
    targets = reaching_targets(seeds).repeat_interleave(samples, dim=0)
    positions, _ = sample_reaching(policy, targets, schedule, torch.Generator().manual_seed(seed))
    return float(reaching_reward(positions[:, -1], targets).mean())


def collect_reaching_rollouts(
    policy: ReachingFlowPolicy,
    seeds: list[int],
    group_size: int,
    schedule: FlowSdeSchedule,
    tensors: TensorStore,
    *,
    policy_version: int,
    generator: torch.Generator,
    numerics: dict | None = None,
) -> list[RobotTrajectory]:
    """``group_size`` rollouts per seed, sampled together and recorded as schema 1.3 policy rollouts: each decision's
    path, grid and behavior log-densities put in ``tensors``, its input digest as :class:`ReachingRobotPolicy` builds
    it, the policy's current fingerprints, and the sampler's ``numerics`` as the provenance's ``inference`` when
    given. A step records its squared distance to the target."""
    targets = reaching_targets(seeds).repeat_interleave(group_size, dim=0)
    positions, traces = sample_reaching(policy, targets, schedule, generator)
    fingerprints, adapter = reaching_fingerprints(policy), ReachingRobotPolicy()
    times, diffusion = (tensors.put(tensor.numpy()) for tensor in (traces[0].times, traces[0].diffusion))
    rollouts = []
    for row, target in enumerate(targets):
        spec, start_digest = _episode(seeds[row // group_size], target)
        observations = [_observation(step, positions[row, step], target) for step in range(HORIZON + 1)]
        decisions, transitions = [], []
        for index, trace in enumerate(traces):
            step = index * CHUNK
            chunk = trace.states[row, -1].double()
            record = FlowSdeTraceRecord(
                schedule_kind=schedule.kind,
                schedule_fingerprint=schedule.fingerprint,
                states=tensors.put(trace.states[row].numpy()),
                times=times,
                diffusion=diffusion,
                log_densities=tensors.put(trace.log_densities[row].numpy()),
                action_dim=ACTION_DIM,
            )
            output = PolicyOutput(
                policy_id=adapter.policy_id,
                policy_version=policy_version,
                action_chunk=tuple(tuple(action) for action in chunk.tolist()),
                sampling=schedule.to_json_dict(),
                flow_trace=record,
                fingerprints=fingerprints,
            )
            digest = sha256_hex(canonical_json(_state_payload(observations[step])))
            decisions.append(PolicyDecision(index, step, digest, output, executed_steps=CHUNK))
            for offset, action in enumerate(chunk.clamp(-1.0, 1.0).tolist()):
                after = float((positions[row, step + offset + 1] - target).square().sum())
                last = step + offset == HORIZON - 1
                transitions.append(
                    RobotTransition(
                        step_index=step + offset,
                        observation=observations[step + offset],
                        executed_action=tuple(action),
                        success=last and after < SUCCESS_RADIUS**2,
                        reward_terms={"squared_distance": after},
                        decision_index=index,
                        chunk_offset=offset,
                    )
                )
        success = transitions[-1].success
        rollouts.append(
            RobotTrajectory(
                trajectory_id=f"{spec.episode_id}-v{policy_version}-{row % group_size:03d}",
                source="policy_rollout",
                episode=spec,
                action_spec=REACHING_ACTION_SPEC,
                transitions=tuple(transitions),
                final_observation=observations[HORIZON],
                termination=Termination("success" if success else "horizon", HORIZON - 1),
                success=success,
                decisions=tuple(decisions),
                initial_state_digest=start_digest,
                provenance=REACHING_PROVENANCE | ({} if numerics is None else {"inference": numerics}),
            )
        )
    return rollouts


def recorded_reaching_reward(trajectory: RobotTrajectory) -> float:
    """The reward a recorded rollout earned: minus its final squared distance to the target."""
    return -trajectory.transitions[-1].reward_terms["squared_distance"]
