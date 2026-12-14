"""The flow expert behind the FlowPolicy interface, on a tiny backbone: both flow policies declare the protocol's
calls; the flow-matching objective regresses ``ε - a`` at ``x_τ = (1-τ)a + τε`` with SmolVLA's times over the kept
steps alone, held to velocities built from the inputs the expert received; the expert reads the backbone's width, every
unmasked feature, the state and the time as given; for every flow policy builder (the tiny backbone, Ministral 3 and
Neso-4B), the ``zero`` schedule replays a hand-written Euler loop, a stochastic trace rescores to ratio 1 directly and
through ``evaluate_flow_rows``, and fp32 times and noisy actions survive Halo's bf16 FSDP2 wrap; a frozen backbone
encodes without grad and keeps its weights; and malformed calls raise."""

import inspect
import math

import pytest
import torch

from halo.distributed.fsdp import (
    IdentityParamSet,
    _should_cast_forward_inputs,
    apply_fsdp2_per_layer,
    mixed_precision_policy,
)
from halo.robotics.artifacts import sha256_hex
from halo.robotics.policies.distributions.flow_sde import path_log_ratio, rescore_flow_trace, sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert import model as flow_expert_model
from halo.robotics.policies.flow_expert.conditioning import FlowConditioning
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.flow_expert.objective import flow_matching_loss, sample_flow_times
from halo.robotics.policies.flow_policy import FlowPolicy
from halo.robotics.policies.smolvla.model import SmolVLAPolicy
from halo.robotics.rl.flow_evaluation import evaluate_flow_rows
from halo.robotics.schema import PolicyFingerprints
from tests.common.distributed import one_rank_gloo_mesh
from tests.common.flow_expert_backbone import (
    ACTION_OFFSET,
    ACTION_SCALE,
    TINY_STATE_DIM,
    TinyBackbone,
    tiny_flow_expert_policy,
    tiny_noisy_actions,
    tiny_observations,
)
from tests.common.flow_policy_cases import FLOW_POLICY_CASES, FlowPolicyCase

STOCHASTIC = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=10)
NATIVE = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=10)
TASKS = [2, 3, 2]
# The decisions each flow policy case's observations hold.
CONTRACT_ROWS = 3


@pytest.fixture
def policy() -> FlowExpertPolicy:
    return tiny_flow_expert_policy(seed=0).eval()


def _velocity(policy, observations, actions, tau: float = 0.7) -> torch.Tensor:
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        return policy.velocity(actions, torch.full((actions.shape[0],), tau), conditioning)


@pytest.mark.parametrize("policy_class", [SmolVLAPolicy, FlowExpertPolicy])
def test_each_flow_policy_declares_the_protocols_calls(policy_class):
    calls = [name for name, member in vars(FlowPolicy).items() if inspect.isfunction(member) and name[0] != "_"]
    assert calls == ["encode_observation", "velocity", "decode_actions"]
    for name in calls:
        expected = list(inspect.signature(getattr(FlowPolicy, name)).parameters)
        assert list(inspect.signature(getattr(policy_class, name)).parameters) == expected, (policy_class, name)


def _recording_velocity(record: dict, velocity_of):
    """A velocity function that records the state and time it is given and returns ``velocity_of(x, tau)``."""

    def velocity(x, tau):
        record.update(x=x, tau=tau)
        return velocity_of(x, tau)

    return velocity


def test_the_objective_regresses_noise_minus_action_on_the_interpolated_path():
    """Solving the path ``x = (1-τ)a + τε`` for ε at the time the velocity was handed must give standard normal noise,
    and the velocity ``(x - a)/τ`` that implies, exactly ``ε - a``, must score a loss of 0. A swapped target sign, a
    reversed time or a path built at another time than the one handed over breaks one of the two."""
    generator = torch.Generator().manual_seed(0)
    actions = torch.randn(4096, 2, 3, generator=generator) * 0.5 + 0.3
    kept = torch.ones(4096, 2, dtype=torch.bool)
    record = {}
    flow_matching_loss(_recording_velocity(record, lambda x, tau: torch.zeros_like(x)), actions, kept, generator)
    tau = record["tau"][:, None, None]
    noise = (record["x"] - (1 - tau) * actions) / tau
    assert abs(float(noise.mean())) < 0.02 and abs(float(noise.std()) - 1) < 0.02
    oracle = flow_matching_loss(
        _recording_velocity({}, lambda x, tau: (x - actions) / tau[:, None, None]), actions, kept, generator
    )
    assert float(oracle) < 1e-8
    zero = flow_matching_loss(
        _recording_velocity(record, lambda x, tau: torch.zeros_like(x)), actions, kept, generator
    )
    tau = record["tau"][:, None, None]
    target = (record["x"] - actions) / tau
    assert torch.allclose(zero, target.square().mean(), rtol=1e-5)


def test_flow_times_follow_smolvlas_beta():
    """``0.001 + 0.999·u`` with ``u ~ Beta(1.5, 1)``, whose CDF is ``u^1.5``: most times sit at the noisy end."""
    times = sample_flow_times(200_000, device=torch.device("cpu"), generator=torch.Generator().manual_seed(0))
    assert times.dtype == torch.float32 and float(times.min()) >= 0.001 and float(times.max()) <= 1.0
    for u in (0.1, 0.3, 0.5, 0.7, 0.9):
        empirical = float((times <= 0.001 + 0.999 * u).float().mean())
        assert abs(empirical - u**1.5) < 0.005, (u, empirical)


def test_the_objective_averages_over_the_kept_steps_alone():
    """A velocity off the oracle by 1 on step 0 alone scores 1/2 when both steps count and 1 when the mask keeps step 0
    alone; a dropped step's content, however large or non-finite, changes nothing, even through a velocity that reads
    every step, as the expert's attention does."""
    actions = torch.randn(8, 2, 3, generator=torch.Generator().manual_seed(0))
    both = torch.ones(8, 2, dtype=torch.bool)
    first = both.clone()
    first[:, 1] = False

    def off_on_step_zero(kept):
        def velocity(x, tau):
            exact = (x - torch.where(kept[..., None], actions, 0.0)) / tau[:, None, None]
            return exact + torch.tensor([1.0, 0.0])[None, :, None]

        return velocity

    for kept, expected in ((both, 0.5), (first, 1.0)):
        loss = flow_matching_loss(off_on_step_zero(kept), actions, kept, torch.Generator().manual_seed(1))
        assert math.isclose(float(loss), expected, abs_tol=1e-4), (kept, loss)
    corrupted = actions.clone()
    corrupted[:, 1] = torch.tensor([float("nan"), float("inf"), 1e6])
    scores = []
    for targets in (actions, corrupted):
        with torch.random.fork_rng():
            torch.manual_seed(3)
            scores.append(flow_matching_loss(lambda x, tau: x.flip(1), targets, first))
    assert torch.isfinite(scores[1]) and torch.equal(scores[0], scores[1])


@pytest.mark.parametrize("feature_dim", [16, 40])
def test_the_expert_projects_the_width_the_adapter_declares(feature_dim):
    policy = tiny_flow_expert_policy(feature_dim=feature_dim)
    assert policy.expert.feature_proj.in_features == feature_dim
    assert policy.expert.proprio_proj.in_features == TINY_STATE_DIM
    velocity = _velocity(policy, tiny_observations(TASKS), tiny_noisy_actions(policy.config, len(TASKS)))
    assert velocity.shape == (len(TASKS), policy.config.chunk_size, policy.config.action_dim)


@pytest.mark.parametrize(
    ("name", "change", "row", "moves"),
    [
        ("instruction token", lambda o: o["input_ids"][1, 0].add_(1), 1, True),
        ("state", lambda o: o["state"][1, 0].add_(1.0), 1, True),
        ("padded instruction token", lambda o: o["input_ids"][0, 2].add_(2), 0, False),
    ],
)
def test_each_observation_input_reaches_the_velocity_and_padding_does_not(policy, name, change, row, moves):
    actions = tiny_noisy_actions(policy.config, len(TASKS))
    observations = tiny_observations(TASKS)
    base = _velocity(policy, observations, actions)
    change(observations)
    changed = _velocity(policy, observations, actions)
    others = [index for index in range(len(TASKS)) if index != row]
    assert torch.equal(base[others], changed[others])
    assert (not torch.equal(base[row], changed[row])) == moves, name


def test_the_velocity_reads_tau_as_given(policy, monkeypatch):
    """The time embedding receives each row's τ unchanged in fp32, and the velocity changes with it."""
    times = []
    embed = flow_expert_model.sinusoidal_time_embedding
    monkeypatch.setattr(flow_expert_model, "sinusoidal_time_embedding", lambda t, *a: times.append(t) or embed(t, *a))
    observations, actions = tiny_observations(TASKS), tiny_noisy_actions(policy.config, len(TASKS))
    tau = torch.tensor([0.9, 0.5, 0.1])
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        early = policy.velocity(actions, tau, conditioning)
        late = policy.velocity(actions, 1 - tau, conditioning)
    assert torch.equal(times[0], tau) and times[0].dtype == torch.float32
    assert not torch.equal(early, late)


@pytest.fixture(params=sorted(FLOW_POLICY_CASES))
def flow_case(request) -> FlowPolicyCase:
    """Each flow-expert policy builder; the Flow-SDE contract below holds for every one."""
    return FLOW_POLICY_CASES[request.param]


def test_the_zero_schedule_replays_a_hand_written_euler_loop(flow_case, tmp_path):
    policy = flow_case.build().eval()
    observations = flow_case.observations(policy, tmp_path, 0)
    noise = tiny_noisy_actions(policy.config, CONTRACT_ROWS, seed=3)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        trace = sample_flow_trace(lambda x, t: policy.velocity(x, t, conditioning), NATIVE, noise)
        dt, x = -1.0 / NATIVE.num_steps, noise
        for step in range(NATIVE.num_steps):
            assert torch.equal(trace.states[:, step], x), step
            time = torch.full((x.shape[0],), 1.0 + step * dt)
            x = x + dt * policy.velocity(x, time, conditioning)
    assert torch.equal(trace.states[:, -1], x)
    assert trace.log_densities is None


def test_a_sampled_trace_rescores_to_ratio_one(flow_case, tmp_path):
    policy = flow_case.build().eval()
    observations = flow_case.observations(policy, tmp_path, 0)
    noise = tiny_noisy_actions(policy.config, CONTRACT_ROWS, seed=4)
    with torch.no_grad():
        sampled = policy.encode_observation(observations)
        trace = sample_flow_trace(
            lambda x, t: policy.velocity(x, t, sampled), STOCHASTIC, noise, torch.Generator().manual_seed(0)
        )
        fresh = policy.encode_observation(observations)
        assert torch.equal(
            rescore_flow_trace(lambda x, t: policy.velocity(x, t, fresh), trace, STOCHASTIC).log_densities,
            trace.log_densities,
        )
        other = policy.encode_observation(flow_case.observations(policy, tmp_path, 1))
        moved = rescore_flow_trace(lambda x, t: policy.velocity(x, t, other), trace, STOCHASTIC).log_densities
    assert not torch.equal(moved, trace.log_densities)
    conditioning = policy.encode_observation(observations)
    rescored = rescore_flow_trace(lambda x, t: policy.velocity(x, t, conditioning), trace, STOCHASTIC).log_densities
    assert torch.equal(path_log_ratio(rescored, trace.log_densities), torch.zeros(CONTRACT_ROWS))
    rescored.sum().backward()
    for parameter in (flow_case.backbone_input(policy), policy.expert.feature_proj.weight):
        assert parameter.grad.abs().sum() > 0
    assert policy.expert.layers[-1].mlp[2].weight.grad.abs().sum() > 0


def test_evaluate_flow_rows_scores_the_expert_at_ratio_one(flow_case, tmp_path):
    """The RL evaluator runs each call as one forward of the policy, with the velocity inputs in fp32 by keyword, and
    values each decision through the value head the policy carries."""
    policy = flow_case.build(value_head=True, value_head_widths=(16, 8)).eval()
    observations = flow_case.observations(policy, tmp_path, 0)
    noise = tiny_noisy_actions(policy.config, CONTRACT_ROWS, seed=5)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        trace = sample_flow_trace(
            lambda x, t: policy.velocity(x, t, conditioning), STOCHASTIC, noise, torch.Generator().manual_seed(1)
        )
    fingerprints = PolicyFingerprints(
        checkpoint=sha256_hex(b"tiny"), processor=sha256_hex(b"tokens"), normalization=sha256_hex(b"affine")
    )
    rows = CONTRACT_ROWS
    batch = {
        "observations": observations,
        "flow_states": trace.states,
        "flow_times": trace.times.expand(rows, -1),
        "flow_diffusion": trace.diffusion.expand(rows, -1),
        "rollout_log_probs": trace.log_densities,
        "schedule_fingerprints": [STOCHASTIC.fingerprint] * rows,
        "policy_fingerprints": [fingerprints] * rows,
        "decision_mask": torch.ones(rows, dtype=torch.bool),
    }
    evaluation = evaluate_flow_rows(policy, batch, schedule=STOCHASTIC, fingerprints=fingerprints, with_values=True)
    assert torch.equal(evaluation.log_ratios("behavior"), torch.zeros(rows, STOCHASTIC.num_steps))
    with torch.no_grad():
        assert torch.equal(evaluation.values.detach(), policy.state_values(policy.encode_observation(observations)))
    (evaluation.values.square().sum() - evaluation.log_probs.sum()).backward()
    assert policy.expert.velocity_proj.weight.grad.abs().sum() > 0
    assert policy.value_head.mlp[0].weight.grad.abs().sum() > 0


@pytest.fixture
def single_rank_mesh(tmp_path):
    with one_rank_gloo_mesh(tmp_path) as mesh:
        yield mesh


@pytest.mark.parametrize("cast_forward_inputs", [None, True], ids=["as resolved", "forced cast (control)"])
def test_a_bf16_fsdp2_wrap_hands_the_expert_fp32_times_and_noisy_actions(
    flow_case, tmp_path, single_rank_mesh, monkeypatch, cast_forward_inputs
):
    """Halo's wrap computes in bf16 and casts every forward input to it unless a layer declares an fp32 input; a bf16
    τ = 0.7 reads as 0.6992. The backbone computes in bf16 all the same."""
    policy = flow_case.build().eval()
    times, received = [], {}
    embed = flow_expert_model.sinusoidal_time_embedding
    monkeypatch.setattr(
        flow_expert_model, "sinusoidal_time_embedding", lambda time, *a: times.append(time) or embed(time, *a)
    )
    cast = _should_cast_forward_inputs(policy) if cast_forward_inputs is None else cast_forward_inputs
    assert cast == (cast_forward_inputs is not None), "the expert's layers declare an fp32 input; the wrap keeps it"
    wrap = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=cast)
    apply_fsdp2_per_layer(policy, single_rank_mesh, wrap, False, IdentityParamSet())
    policy.register_forward_pre_hook(lambda _m, _a, kwargs: received.update(kwargs), with_kwargs=True)
    observations = flow_case.observations(policy, tmp_path, 0)
    actions, tau = tiny_noisy_actions(policy.config, CONTRACT_ROWS), torch.full((CONTRACT_ROWS,), 0.7)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        assert conditioning.features.dtype == torch.bfloat16, "premise: the backbone computes in bf16"
        if cast:
            with pytest.raises(ValueError, match="fp32 noisy actions and timesteps"):
                policy.velocity(actions, tau, conditioning)
            assert received["timesteps"].dtype == torch.bfloat16, "premise: the wrap casts the times"
            return
        velocity = policy.velocity(actions, tau, conditioning)
    assert torch.equal(received["noisy_actions"], actions) and received["noisy_actions"].dtype == torch.float32
    assert torch.equal(times[0], tau) and times[0].dtype == torch.float32
    assert velocity.dtype == torch.float32 and torch.isfinite(velocity).all()


def test_a_frozen_backbone_encodes_without_grad_and_keeps_its_weights():
    """The policy's post_init redraws no weight of a plain backbone; frozen, it encodes without grad, a conditioning
    encoded without grad serves a grad-enabled velocity call, and the expert alone receives a gradient."""
    torch.manual_seed(0)
    drawn = TinyBackbone(24).state_dict()
    policy = tiny_flow_expert_policy(feature_dim=24, seed=0)
    assert all(torch.equal(policy.backbone.state_dict()[name], value) for name, value in drawn.items())
    policy.backbone.requires_grad_(False)
    observations, actions = tiny_observations(TASKS), tiny_noisy_actions(policy.config, len(TASKS))
    conditioning = policy.encode_observation(observations)
    assert not conditioning.features.requires_grad
    policy.velocity(actions, torch.full((len(TASKS),), 0.5), conditioning).sum().backward()
    assert all(parameter.grad is None for parameter in policy.backbone.parameters())
    assert policy.expert.action_queries.grad.abs().sum() > 0


def test_a_conditioning_encoded_without_grad_is_refused_while_the_backbone_trains(policy):
    observations, actions = tiny_observations(TASKS), tiny_noisy_actions(policy.config, len(TASKS))
    with torch.no_grad():
        stale = policy.encode_observation(observations)
    with pytest.raises(ValueError, match="encoded without grad"):
        policy.velocity(actions, torch.full((len(TASKS),), 0.5), stale)


def test_the_forward_refuses_an_ambiguous_misshapen_or_rounded_call(policy):
    observations, actions = tiny_observations(TASKS), tiny_noisy_actions(policy.config, len(TASKS))
    tau = torch.ones(len(TASKS))
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        with pytest.raises(ValueError, match="not both"):
            policy(**observations, conditioning=conditioning, noisy_actions=actions, timesteps=tau)
        with pytest.raises(ValueError, match="observation tensors"):
            policy(noisy_actions=actions, timesteps=tau)
        with pytest.raises(ValueError, match="together"):
            policy(noisy_actions=actions, conditioning=conditioning)
        with pytest.raises(ValueError, match="target_mask"):
            policy(**observations, actions=actions)
        with pytest.raises(ValueError, match="noisy actions"):
            policy.velocity(actions[:, :-1], tau, conditioning)
        for rounded in ((actions.bfloat16(), tau), (actions, tau.bfloat16())):
            with pytest.raises(ValueError, match="fp32 noisy actions and timesteps"):
                policy.velocity(*rounded, conditioning)


def test_the_objective_refuses_a_batch_with_no_kept_step():
    actions = torch.randn(2, 2, 3)
    with pytest.raises(ValueError, match="keeps no step"):
        flow_matching_loss(lambda x, tau: x, actions, torch.zeros(2, 2, dtype=torch.bool))


def test_the_forward_refuses_an_observation_entry_that_is_not_a_tensor(policy):
    """A trainer's flag passed beside the observation would reach the adapter as one of its entries."""
    observations = tiny_observations(TASKS)
    target_mask = torch.ones(len(TASKS), 2, dtype=torch.bool)
    actions = tiny_noisy_actions(policy.config, len(TASKS))
    with pytest.raises(ValueError, match=r"\['skip_logits'\]: .*use_liger_kernel: false"):
        policy(**observations, actions=actions, target_mask=target_mask, skip_logits=True)
    with pytest.raises(ValueError, match="observation tensors"):
        policy.encode_observation({**observations, "use_token_scaling": False})


def test_a_conditioning_refuses_misshapen_tensors_and_a_row_with_no_feature():
    features, proprio = torch.randn(2, 4, 8), torch.randn(2, 3)
    mask = torch.ones(2, 4, dtype=torch.bool)
    for bad in (
        {"feature_mask": mask.long()},
        {"feature_mask": mask[:, :3]},
        {"proprio": proprio[:1]},
        {"features": features[0]},
    ):
        with pytest.raises(ValueError, match="FlowConditioning needs"):
            FlowConditioning(**{"features": features, "feature_mask": mask, "proprio": proprio, **bad})
    empty = mask.clone()
    empty[1] = False
    with pytest.raises(ValueError, match="no feature"):
        FlowConditioning(features, empty, proprio)


def test_the_config_refuses_sizes_the_expert_cannot_build():
    for bad in ({"hidden_size": 30, "num_heads": 4}, {"hidden_size": 9, "num_heads": 3}, {"num_layers": 0}):
        with pytest.raises(ValueError, match="FlowExpertConfig"):
            FlowExpertConfig(**bad)
    with pytest.raises(ValueError, match="min_period"):
        FlowExpertConfig(min_period=1.0, max_period=0.5)


def test_decode_actions_maps_the_chunk_through_the_adapter(policy):
    chunk = tiny_noisy_actions(policy.config, len(TASKS))
    assert torch.equal(policy.decode_actions(chunk), chunk * ACTION_SCALE + ACTION_OFFSET)
    assert math.isclose(float(policy.decode_actions(torch.zeros(1, 2, 2))[0, 0, 0]), ACTION_OFFSET)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
