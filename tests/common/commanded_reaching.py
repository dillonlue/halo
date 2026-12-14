"""A hierarchical toy for joint token-and-flow RL tests: a point on the plane that must end on whichever of two targets
a bit names, a small policy that writes a one-token command naming a target and samples a Flow-SDE path under it, and
its episodes recorded as schema 1.4 command flow rollouts, each path in a tensor store, which carry the command of their
first decision into their second, grouped by start as ``group_rollouts`` needs."""

import dataclasses

import torch
from torch import nn
from transformers import PreTrainedConfig, PreTrainedModel

from halo.robotics.artifacts import TensorStore, canonical_json, sha256_hex
from halo.robotics.policies.distributions.flow_sde import sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.conditioning import (
    SPAN_IDS_INPUT,
    SPAN_LENGTHS_INPUT,
    SPAN_SAMPLED_INPUT,
    CommandFlowConditioning,
)
from halo.robotics.policies.flow_expert.objective import flow_matching_loss
from halo.robotics.policies.policy_base import PreparedDecision, RobotPolicyBase
from halo.robotics.rollouts.policy_workers import build_command_flow_sampling
from halo.robotics.schema import (
    EpisodeSpec,
    FlowSdeTraceRecord,
    PolicyDecision,
    PolicyOutput,
    RobotObservation,
    RobotTrajectory,
    RobotTransition,
    Termination,
)
from tests.common.target_reaching import (
    ACTION_DIM,
    CHUNK,
    HORIZON,
    REACHING_ACTION_SPEC,
    REACHING_PROVENANCE,
    STEP_SCALE,
    reaching_fingerprints,
    reaching_reward,
    run_reaching,
)

# The span vocabulary: a command names the left or the right target, and the terminator always follows it.
LEFT, RIGHT, END = 0, 1, 2
COMMAND_WORDS = ("left", "right")
SPAN_TOKENS = 2


def commanded_episodes(seeds: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """fp64 ``targets [len(seeds), 2, 2]``, the left target at x in [-0.75, -0.25] and the right at x in [0.25,
    0.75], both at y in [-0.75, 0.75], drawn from each episode seed, and the int64 ``named [len(seeds)]`` target, the
    seed's parity, so consecutive seeds name both sides alike."""
    draws = torch.stack(
        [torch.rand(4, generator=torch.Generator().manual_seed(s), dtype=torch.float64) for s in seeds]
    )
    x = torch.stack([-0.25 - 0.5 * draws[:, 0], 0.25 + 0.5 * draws[:, 1]], dim=1)
    return torch.stack([x, draws[:, 2:4] * 1.5 - 0.75], dim=-1), torch.tensor(seeds) % 2


def _states(positions: torch.Tensor, targets: torch.Tensor, named: torch.Tensor) -> torch.Tensor:
    """fp32 ``[B, 7]``: the point's position, both targets and the named one's index."""
    return torch.cat([positions, targets.flatten(1), named[:, None].double()], dim=1).float()


def _observations(states: torch.Tensor, spans: torch.Tensor, lengths: torch.Tensor, sampled: bool) -> dict:
    return {
        "state": states,
        SPAN_IDS_INPUT: spans,
        SPAN_LENGTHS_INPUT: lengths,
        SPAN_SAMPLED_INPUT: torch.full((len(states),), sampled),
    }


class CommandedReachingConfig(PreTrainedConfig):
    """Every layer of the toy policy is ``hidden`` wide."""

    model_type = "commanded_reaching"

    hidden: int = 64


class CommandedReachingPolicy(PreTrainedModel):
    """A shared trunk embeds the point's position with each target. The command head scores each target from its
    embedding and whether the bit names it, one scorer for both, so no side is preferred but through the bit, and span
    slot 0 draws ``left`` or ``right`` by those scores; slot 1 admits only the terminator. Each span position's feature
    is the named target's embedding plus the token's, and the velocity, an MLP of the noisy chunk ``[B, CHUNK,
    ACTION_DIM]``, its time features and the mean feature over the span, never sees the bit: the motor reaches the
    target its command names. Each method is one call of the module; weights are drawn from ``seed``."""

    config_class = CommandedReachingConfig
    base_model_prefix = "commanded_reaching"

    def __init__(self, seed: int, hidden: int = CommandedReachingConfig.hidden):
        super().__init__(CommandedReachingConfig(hidden=hidden))
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.trunk = nn.Sequential(nn.Linear(2 * ACTION_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            self.command_head = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, 1))
            self.token_embedding = nn.Embedding(END + 1, hidden)
            self.velocity_net = nn.Sequential(
                nn.Linear(CHUNK * ACTION_DIM + 3 + hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, CHUNK * ACTION_DIM),
            )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        """Draws nothing: the constructor drew every weight from its seed."""

    def forward(self, observations=None, noisy_actions=None, timesteps=None, conditioning=None):
        if observations is not None:
            return self._encode(observations)
        tau = timesteps[:, None]
        readout = conditioning.features[:, 1:].mean(1)
        inputs = torch.cat([noisy_actions.flatten(1), tau, torch.sin(torch.pi * tau), torch.cos(torch.pi * tau)], 1)
        return self.velocity_net(torch.cat([inputs, readout], dim=1)).view_as(noisy_actions)

    def _encode(self, observations) -> CommandFlowConditioning:
        state, spans, lengths = observations["state"], observations[SPAN_IDS_INPUT], observations[SPAN_LENGTHS_INPUT]
        rows = len(state)
        positions, targets = state[:, :ACTION_DIM], state[:, ACTION_DIM : 3 * ACTION_DIM].view(rows, 2, ACTION_DIM)
        embedded = self.trunk(torch.cat([positions[:, None].expand(-1, 2, -1), targets], dim=-1))
        flags = torch.stack([1 - state[:, -1], state[:, -1]], dim=1)[..., None] * 2 - 1
        command = self.command_head(torch.cat([embedded, flags], dim=-1)).squeeze(-1)
        blocked = torch.full((rows, 1), -torch.inf)
        terminator = torch.tensor([-torch.inf, -torch.inf, 0.0]).expand(rows, -1)
        span_logits = torch.stack([torch.cat([command, blocked], dim=1), terminator], dim=1)
        span_mask = torch.arange(SPAN_TOKENS)[None] < lengths[:, None]
        named = embedded[torch.arange(rows), spans[:, 0].clamp(max=RIGHT)]
        features = torch.cat([embedded.mean(1, keepdim=True), named[:, None] + self.token_embedding(spans)], dim=1)
        return CommandFlowConditioning(
            features=features,
            feature_mask=torch.cat([torch.ones(rows, 1, dtype=torch.bool), span_mask], dim=1),
            proprio=positions,
            span_ids=spans,
            span_mask=span_mask,
            span_logits=span_logits.float(),
            span_sampled=observations[SPAN_SAMPLED_INPUT],
        )

    def encode_observation(self, observations):
        return self(observations=observations)

    def velocity(self, noisy_actions, timesteps, conditioning):
        return self(noisy_actions=noisy_actions, timesteps=timesteps, conditioning=conditioning)


def warm_start_commanded_motor(policy: CommandedReachingPolicy, steps: int, seed: int) -> None:
    """Fits the velocity by flow matching, ``steps`` Adam steps of 256 decisions, to the constant action that ends an
    episode on whichever target a random command names, from the origin or halfway there, as command-conditioned SFT
    fits a motor to its labels: the motor then follows its command, and the command head, which flow matching never
    reads, stays at its draw."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    full = torch.full((256,), SPAN_TOKENS)
    for _ in range(steps):
        targets, named = commanded_episodes(torch.randint(0, 2**31, (256,), generator=generator).tolist())
        command = torch.randint(LEFT, RIGHT + 1, (256,), generator=generator)
        action = targets[torch.arange(256), command] / (STEP_SCALE * HORIZON)
        halfway = torch.randint(0, 2, (256, 1), generator=generator) * STEP_SCALE * CHUNK * action
        spans = torch.stack([command, torch.full_like(command, END)], dim=1)
        conditioning = policy.encode_observation(_observations(_states(halfway, targets, named), spans, full, False))
        chunk = action[:, None].expand(-1, CHUNK, -1).float()
        loss = flow_matching_loss(
            lambda x, tau: policy.velocity(x, tau, conditioning),
            chunk,
            torch.ones(256, CHUNK, dtype=torch.bool),
            generator,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def _payload(observation: RobotObservation, span: list[int] | None) -> dict:
    state = observation.state
    return {"state": [*state["position"], *state["targets"], *state["named"]], "span_ids": span}


def _digest(payload: dict, command_from: int | None) -> str:
    return sha256_hex(canonical_json({**payload, "command_from": command_from}))


class CommandedReachingRobotPolicy(RobotPolicyBase):
    """The toy's binding: a decision's input is the position, both targets and the bit, with the span it carries. The
    first decision of an episode plans, and every later one carries the first one's command."""

    policy_id = "commanded-reaching"
    action_spec = REACHING_ACTION_SPEC

    def prepare(self, context):
        command_from = 0 if context.previous_outputs else None
        span = None if command_from is None else list(context.previous_outputs[command_from].token_ids)
        payload = _payload(context.observations[-1], span)
        return PreparedDecision(digest=_digest(payload, command_from), payload=payload, command_from=command_from)

    def interpret(self, prepared, raw, *, policy_version, sampling):
        raise NotImplementedError("collect_commanded_rollouts records the toy's outputs itself")


def commanded_observations(rows) -> dict[str, torch.Tensor]:
    """The policy's observation tensors for update rows: their payloads' states, fp32 ``[N, 7]``, and the spans they
    carry, marked sampled by none."""
    spans = [row["span_ids"] or [] for row in rows]
    padded = torch.tensor([span + [0] * (SPAN_TOKENS - len(span)) for span in spans], dtype=torch.long)
    states = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    return _observations(states, padded, torch.tensor([len(span) for span in spans]), sampled=False)


def _sample_command(policy, states: torch.Tensor, temperature: float, generator: torch.Generator):
    """One span per row, drawn slot by slot from encodes of the span so far, each token from the softmax
    ``sample_span`` draws it from: its ids and each token's fp32 log-probability, both ``[B, SPAN_TOKENS]``."""
    spans = torch.zeros(len(states), SPAN_TOKENS, dtype=torch.long)
    log_probs = torch.zeros(len(states), SPAN_TOKENS)
    for slot in range(SPAN_TOKENS):
        lengths = torch.full((len(states),), slot)
        step = policy.encode_observation(_observations(states, spans, lengths, sampled=False))
        step = step.tempered_log_probs(temperature)[:, slot]
        drawn = torch.multinomial(step.exp(), 1, generator=generator).squeeze(1)
        spans[:, slot], log_probs[:, slot] = drawn, step.gather(1, drawn[:, None]).squeeze(1)
    return spans, log_probs


def sample_commanded(
    policy: CommandedReachingPolicy,
    targets: torch.Tensor,
    named: torch.Tensor,
    schedule: FlowSdeSchedule,
    temperature: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list]:
    """Runs one episode per row from the origin without gradient: the positions ``[B, HORIZON + 1, 2]``, each row's
    span and its log-probabilities, drawn at the first decision and carried into the second, and each decision's
    batched ``FlowSdeTrace``, whose final states are the chunk the point executes."""
    actions, traces = torch.zeros(len(targets), 0, ACTION_DIM, dtype=torch.float64), []
    full = torch.full((len(targets),), SPAN_TOKENS)
    with torch.no_grad():
        for decision in range(HORIZON // CHUNK):
            states = _states(run_reaching(targets[:, 0], actions)[:, -1], targets, named)
            if decision == 0:
                spans, log_probs = _sample_command(policy, states, temperature, generator)
            conditioning = policy.encode_observation(_observations(states, spans, full, sampled=decision == 0))
            noise = torch.randn(len(targets), CHUNK, ACTION_DIM, generator=generator)
            trace = sample_flow_trace(
                lambda x, tau, c=conditioning: policy.velocity(x, tau, c), schedule, noise, generator
            )
            traces.append(trace)
            actions = torch.cat([actions, trace.states[:, -1].double()], dim=1)
    return run_reaching(targets[:, 0], actions), spans, log_probs, traces


def commanded_returns(
    policy: CommandedReachingPolicy, seeds: list[int], samples: int, schedule: FlowSdeSchedule, seed: int
) -> tuple[float, float]:
    """The policy's mean reward over ``samples`` episodes per seed, drawn from ``seed`` at temperature 1, and the mean
    probability that its first decision names the target the bit names."""
    targets, named = (tensor.repeat_interleave(samples, dim=0) for tensor in commanded_episodes(seeds))
    positions, _, _, _ = sample_commanded(policy, targets, named, schedule, 1.0, torch.Generator().manual_seed(seed))
    reward = reaching_reward(positions[:, -1], targets[torch.arange(len(named)), named])
    start = _states(torch.zeros(len(named), ACTION_DIM, dtype=torch.float64), targets, named)
    spans, lengths = torch.zeros(len(named), SPAN_TOKENS, dtype=torch.long), torch.zeros(len(named), dtype=torch.long)
    with torch.no_grad():
        step = policy.encode_observation(_observations(start, spans, lengths, sampled=False))
        accuracy = step.tempered_log_probs(1.0)[torch.arange(len(named)), 0, named].exp()
    return float(reward.mean()), float(accuracy.mean())


def _observation(step: int, position: torch.Tensor, targets: torch.Tensor, named: int) -> RobotObservation:
    state = {"position": tuple(position.tolist()), "targets": tuple(targets.flatten().tolist()), "named": (named,)}
    return RobotObservation(step_index=step, images=(), state=state, instruction="reach the named target")


def collect_commanded_rollouts(
    policy: CommandedReachingPolicy,
    seeds: list[int],
    group_size: int,
    schedule: FlowSdeSchedule,
    tensors: TensorStore,
    *,
    policy_version: int,
    generator: torch.Generator,
    temperature: float = 1.0,
) -> list[RobotTrajectory]:
    """``group_size`` rollouts per seed, sampled together and recorded as schema 1.4 command flow rollouts: the first
    decision's span with its token log-probabilities, the command it names and its path; the second decision's path
    under the span it carries; each path, grid and behavior log-densities put in ``tensors``, each input digest as
    :class:`CommandedReachingRobotPolicy` builds it, and the policy's current fingerprints. A step records its squared
    distance to the named target."""
    targets, named = (tensor.repeat_interleave(group_size, dim=0) for tensor in commanded_episodes(seeds))
    positions, spans, log_probs, traces = sample_commanded(policy, targets, named, schedule, temperature, generator)
    fingerprints = reaching_fingerprints(policy)
    sampling = build_command_flow_sampling(schedule, temperature=temperature, max_tokens=SPAN_TOKENS)
    times, diffusion = (tensors.put(tensor.numpy()) for tensor in (traces[0].times, traces[0].diffusion))
    rollouts = []
    for row in range(len(targets)):
        seed, goal = seeds[row // group_size], int(named[row])
        spec = EpisodeSpec(
            episode_id=f"commanded-{seed:05d}",
            task="ReachNamedTarget",
            scene_split="toy",
            seed=seed,
            horizon=HORIZON,
            cameras=("overhead",),
            image_height=1,
            image_width=1,
        )
        observations = [_observation(step, positions[row, step], targets[row], goal) for step in range(HORIZON + 1)]
        span, word = spans[row].tolist(), COMMAND_WORDS[int(spans[row, 0])]
        decisions, transitions = [], []
        for index, trace in enumerate(traces):
            step, chunk = index * CHUNK, trace.states[row, -1].double()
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
                policy_id=CommandedReachingRobotPolicy.policy_id,
                policy_version=policy_version,
                action_chunk=tuple(tuple(action) for action in chunk.tolist()),
                sampling=sampling,
                flow_trace=record,
                fingerprints=fingerprints,
            )
            command_from = None if index == 0 else 0
            if index == 0:
                output = dataclasses.replace(
                    output,
                    text=word,
                    token_ids=tuple(span),
                    token_logprobs=tuple(log_probs[row].tolist()),
                    command={"reasoning": "", "name": word, "arguments": {}},
                )
            digest = _digest(_payload(observations[step], None if index == 0 else span), command_from)
            decisions.append(PolicyDecision(index, step, digest, output, CHUNK, command_from=command_from))
            for offset, action in enumerate(chunk.clamp(-1.0, 1.0).tolist()):
                after = float((positions[row, step + offset + 1] - targets[row, goal]).square().sum())
                transitions.append(
                    RobotTransition(
                        step_index=step + offset,
                        observation=observations[step + offset],
                        executed_action=tuple(action),
                        success=False,
                        reward_terms={"squared_distance": after},
                        decision_index=index,
                        chunk_offset=offset,
                    )
                )
        rollouts.append(
            RobotTrajectory(
                trajectory_id=f"{spec.episode_id}-v{policy_version}-{row % group_size:03d}",
                source="policy_rollout",
                episode=spec,
                action_spec=REACHING_ACTION_SPEC,
                transitions=tuple(transitions),
                final_observation=observations[HORIZON],
                termination=Termination("horizon", HORIZON - 1),
                success=False,
                decisions=tuple(decisions),
                initial_state_digest=sha256_hex(canonical_json({"seed": seed, "targets": targets[row].tolist()})),
                provenance=REACHING_PROVENANCE,
            )
        )
    return rollouts


def recorded_commanded_reward(trajectory: RobotTrajectory) -> float:
    """The reward a recorded rollout earned: minus its final squared distance to the named target."""
    return -trajectory.transitions[-1].reward_terms["squared_distance"]
