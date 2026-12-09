"""The value head SmolVLA and the shared flow expert carry for Flow-SDE PPO: the pool held to a float64 reference that
drops padded positions whatever they hold, values that no sampled action, noise or denoising state moves, a detached
input that keeps the value loss out of the trunk and an undetached one that reaches it, the head found by its
parameter names, ``evaluate_flow_rows(..., with_values=True)`` on both policies, under Halo's bf16 FSDP2 wrap too, a
saved head reloading, SmolVLA's velocities untouched by attaching one, a conditioning encoded under grad serving a
trunk that trains only what its tensors never need, and the calls refused."""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.distributed.device_mesh import init_device_mesh

from halo.distributed.fsdp import (
    IdentityParamSet,
    _should_cast_forward_inputs,
    apply_fsdp2_per_layer,
    mixed_precision_policy,
)
from halo.robotics.artifacts import sha256_hex
from halo.robotics.policies.distributions.flow_sde import rescore_flow_trace, sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.smolvla.model import SmolVLAConditioning, SmolVLAPolicy
from halo.robotics.policies.smolvla.release import load_saved_policy
from halo.robotics.policies.value_head import VALUE_HEAD_WIDTHS, StateValueHead
from halo.robotics.rl.flow_evaluation import evaluate_flow_rows
from halo.robotics.schema import PolicyFingerprints
from tests.common.flow_expert_backbone import (
    TinyAdapter,
    TinyBackbone,
    tiny_flow_expert_policy,
    tiny_observations,
)
from tests.common.flow_expert_backbone import tiny_noisy_actions as expert_noisy_actions
from tests.common.smolvla_policy import (
    TINY_FIRST_PROMPT_TOKENS,
    TINY_PROMPT_LENGTH,
    tiny_smolvla_config,
    tiny_smolvla_inputs,
)
from tests.common.smolvla_policy import tiny_noisy_actions as smolvla_noisy_actions

STOCHASTIC = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
FINGERPRINTS = PolicyFingerprints(
    checkpoint=sha256_hex(b"tiny"), processor=sha256_hex(b"tokens"), normalization=sha256_hex(b"stats")
)
WIDTHS = (16, 8)
TASKS = [2, 3, 2]
# The parameters each policy computes its conditioning with, which an undetached critic input reaches.
TRUNKS = {
    SmolVLAPolicy: ("vision_model.", "connector.", "embed_tokens.", "text_layers.", "state_proj."),
    FlowExpertPolicy: ("backbone.",),
}
POLICIES = ["smolvla", "flow_expert"]


def _policy(name: str, **overrides):
    """A tiny policy with a value head ``WIDTHS`` wide, drawn from seed 0, and one observation per decision."""
    fields = {"value_head": True, "value_head_widths": WIDTHS, **overrides}
    if name == "smolvla":
        with torch.random.fork_rng():
            torch.manual_seed(0)
            policy = SmolVLAPolicy(tiny_smolvla_config(**fields))
        return policy, tiny_smolvla_inputs(policy.config)
    return tiny_flow_expert_policy(seed=0, **fields), tiny_observations(TASKS)


def _noise(policy, rows: int, seed: int) -> torch.Tensor:
    if isinstance(policy, SmolVLAPolicy):
        return smolvla_noisy_actions(policy.config, rows, seed)
    return expert_noisy_actions(policy.config, rows, seed)


def _rows(observations) -> int:
    return len(next(iter(observations.values())))


def _flow_batch(policy, observations, noise_seed: int, sampler_seed: int) -> dict:
    """``evaluate_flow_rows``'s batch for one stochastic trace per row that ``policy`` sampled."""
    rows = _rows(observations)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        trace = sample_flow_trace(
            lambda x, t: policy.velocity(x, t, conditioning),
            STOCHASTIC,
            _noise(policy, rows, noise_seed),
            torch.Generator().manual_seed(sampler_seed),
        )
    return {
        "observations": observations,
        "flow_states": trace.states,
        "flow_times": trace.times.expand(rows, -1),
        "flow_diffusion": trace.diffusion.expand(rows, -1),
        "rollout_log_probs": trace.log_densities,
        "schedule_fingerprints": [STOCHASTIC.fingerprint] * rows,
        "policy_fingerprints": [FINGERPRINTS] * rows,
        "decision_mask": torch.ones(rows, dtype=torch.bool),
    }


def _scoring() -> dict:
    return {"schedule": STOCHASTIC, "fingerprints": FINGERPRINTS}


def _values(policy, observations) -> torch.Tensor:
    with torch.no_grad():
        return policy.state_values(policy.encode_observation(observations))


def _reference_values(head: StateValueHead, features, mask, proprio) -> torch.Tensor:
    """float64 per row: each kept token over its root mean square, their mean, the proprio after it, then the head's
    linear layers with a ReLU between each."""
    eps = torch.finfo(torch.float32).eps
    linears = [layer for layer in head.mlp if isinstance(layer, torch.nn.Linear)]
    values = []
    for row in range(features.shape[0]):
        kept = features[row][mask[row]].double()
        x = (kept / (kept.square().mean(dim=-1, keepdim=True) + eps).sqrt()).mean(dim=0)
        if proprio is not None:
            x = torch.cat([x, proprio[row].double()])
        for index, layer in enumerate(linears):
            x = F.linear(x, layer.weight.double(), layer.bias.double())
            x = x.relu() if index < len(linears) - 1 else x
        values.append(x[0])
    return torch.stack(values)


def test_the_head_pools_the_kept_tokens_alone_and_appends_the_proprio():
    """A padded position holding NaN or 1e30 changes neither the value nor, undetached, any gradient."""
    torch.manual_seed(0)
    features, proprio = torch.randn(3, 5, 8) * 4, torch.randn(3, 2)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 0, 1, 0, 0], [0, 0, 0, 1, 0]], dtype=torch.bool)
    features[1, 1], features[1, 4, 0], features[2, 0] = float("nan"), 1e30, float("inf")
    head = StateValueHead(8, WIDTHS, proprio_dim=2, detach_input=False)
    # Values of order 1, so the bf16 tolerance below sits far under them.
    torch.nn.init.normal_(head.mlp[-1].weight)
    features.requires_grad_(True)
    values = head(features, mask, proprio)
    assert values.dtype == torch.float32 and values.shape == (3,) and values.abs().min() > 0.2
    reference = _reference_values(head, features.detach(), mask, proprio)
    torch.testing.assert_close(values, reference.to(values.dtype))
    values.sum().backward()
    assert torch.isfinite(features.grad).all() and not features.grad[~mask].any()
    assert features.grad[mask].abs().sum(dim=-1).gt(0).all()
    moved = proprio.clone()
    moved[2, 0] += 1.0
    with torch.no_grad():
        assert not torch.equal(head(features, mask, moved)[2], values[2])
        bf16 = head.to(torch.bfloat16)(features, mask, proprio)
    assert bf16.dtype == torch.float32
    torch.testing.assert_close(bf16, values.detach(), atol=0.0, rtol=0.03)


def test_the_head_refuses_proprio_it_was_not_built_for():
    features, mask = torch.randn(2, 3, 4), torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="proprio_dim 2 and given no proprio"):
        StateValueHead(4, WIDTHS, proprio_dim=2, detach_input=True)(features, mask)
    with pytest.raises(ValueError, match=r"proprio_dim 0 and given proprio \(2, 2\)"):
        StateValueHead(4, WIDTHS, detach_input=True)(features, mask, torch.randn(2, 2))


@pytest.mark.parametrize("name", POLICIES)
def test_values_never_read_a_sampled_action_noise_or_a_denoising_state(name):
    policy, observations = _policy(name)
    rows = _rows(observations)
    before = _values(policy, observations)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        for seed, tau in ((3, 1.0), (4, 0.25)):
            output = policy(
                noisy_actions=_noise(policy, rows, seed),
                timesteps=torch.full((rows,), tau),
                conditioning=conditioning,
                with_values=True,
            )
            assert torch.equal(output.state_values, before) and output.velocity is not None
    batches = [_flow_batch(policy, observations, noise, sampler) for noise, sampler in ((5, 0), (6, 1))]
    assert not torch.equal(batches[0]["flow_states"], batches[1]["flow_states"])
    for batch in batches:
        values = evaluate_flow_rows(policy, batch, **_scoring(), with_values=True).values
        assert torch.equal(values.detach(), before)
    other = tiny_smolvla_inputs(policy.config, seed=7) if name == "smolvla" else tiny_observations([1, 6, 3], seed=7)
    assert not torch.allclose(_values(policy, other), before)


@pytest.mark.parametrize("detach", [True, False], ids=["detached", "undetached"])
@pytest.mark.parametrize("name", POLICIES)
def test_a_detached_critic_input_keeps_the_value_loss_out_of_the_trunk(name, detach):
    policy, observations = _policy(name, detach_critic_input=detach)
    policy.state_values(policy.encode_observation(observations)).square().sum().backward()
    trunk = TRUNKS[type(policy)]
    assert all(layer.weight.grad.abs().sum() > 0 for layer in (policy.value_head.mlp[0], policy.value_head.mlp[-1]))
    grads = {key: parameter.grad for key, parameter in policy.named_parameters()}
    reached = {key for key, grad in grads.items() if grad is not None and grad.abs().sum() > 0}
    assert all(key.startswith(("value_head.", *trunk)) for key in reached), "the critic reads no velocity weight"
    trunk_reached = {key for key in reached if key.startswith(trunk)}
    if detach:
        assert not trunk_reached
        assert all(grad is None for key, grad in grads.items() if not key.startswith("value_head."))
    else:
        expected = (
            [
                "state_proj.weight",
                "vision_model.embeddings.patch_embedding.weight",
                "text_layers.3.mlp.down_proj.weight",
            ]
            if name == "smolvla"
            else ["backbone.embed_tokens.weight", "backbone.down_proj.weight"]
        )
        assert set(expected) <= trunk_reached, sorted(trunk_reached)


@pytest.mark.parametrize("detach", [True, False], ids=["detached", "undetached"])
@pytest.mark.parametrize("name", POLICIES)
def test_a_value_call_refuses_a_conditioning_encoded_without_grad_while_the_trunk_trains(name, detach):
    """Its features predate the last update, detached or not; with the trunk frozen it stays valid."""
    policy, observations = _policy(name, detach_critic_input=detach)
    rows = _rows(observations)
    with torch.no_grad():
        stale = policy.encode_observation(observations)
    with pytest.raises(ValueError, match="encoded without grad"):
        policy.state_values(stale)
    with pytest.raises(ValueError, match="encoded without grad"):
        policy(noisy_actions=_noise(policy, rows, 3), timesteps=torch.ones(rows), conditioning=stale, with_values=True)
    for key, parameter in policy.named_parameters():
        parameter.requires_grad_(not key.startswith(TRUNKS[type(policy)]))
    policy.state_values(stale).sum().backward()
    assert policy.value_head.mlp[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("name", POLICIES)
def test_a_trunk_training_only_what_no_conditioning_tensor_needs_takes_a_conditioning_encoded_under_grad(name):
    """The trunk trains one parameter alone: a log-std beside the expert policy's backbone, which its adapter never
    reads, or SmolVLA's last value projection, which no prefix key reads. Encoded under grad, the conditioning's
    features or keys need no grad and it still serves both calls; encoded without grad, it is refused."""
    policy, observations = _policy(name)
    rows = _rows(observations)
    for key, parameter in policy.named_parameters():
        parameter.requires_grad_(not key.startswith(TRUNKS[type(policy)]))
    if name == "smolvla":
        trained = policy.text_layers[-1].self_attn.v_proj.weight.requires_grad_(True)
    else:
        trained = torch.nn.Parameter(torch.zeros(policy.config.action_dim))
        policy.backbone.log_std = trained
    fresh = policy.encode_observation(observations)
    assert not any(tensor.requires_grad for tensor in (fresh.prefix_keys if name == "smolvla" else (fresh.features,)))
    velocity = policy.velocity(_noise(policy, rows, 3), torch.ones(rows), fresh)
    (velocity.sum() + policy.state_values(fresh).sum()).backward()
    assert policy.value_head.mlp[-1].weight.grad.abs().sum() > 0
    assert (trained.grad is not None and trained.grad.abs().sum() > 0) == (name == "smolvla")
    with torch.no_grad():
        stale = policy.encode_observation(observations)
    with pytest.raises(ValueError, match="encoded without grad"):
        policy.velocity(_noise(policy, rows, 3), torch.ones(rows), stale)
    with pytest.raises(ValueError, match="encoded without grad"):
        policy.state_values(stale)


def test_smolvlas_padded_tokens_never_reach_its_value():
    policy, inputs = _policy("smolvla")
    base = _values(policy, inputs)
    padded = {**inputs, "input_ids": inputs["input_ids"].clone()}
    padded["input_ids"][0, TINY_PROMPT_LENGTH - 1] += 1
    assert torch.equal(_values(policy, padded), base)
    kept = {**inputs, "input_ids": inputs["input_ids"].clone()}
    kept["input_ids"][0, TINY_FIRST_PROMPT_TOKENS - 1] = 1 + kept["input_ids"][0, TINY_FIRST_PROMPT_TOKENS - 1] % 63
    moved = _values(policy, kept)
    assert not torch.equal(moved[0], base[0]) and torch.equal(moved[1], base[1])
    masked = {**inputs, "image_masks": inputs["image_masks"].clone()}
    masked["image_masks"][1, 1] = False
    masked_base = _values(policy, masked)
    flipped = {**masked, "pixel_values": masked["pixel_values"].clone()}
    flipped["pixel_values"][1, 1].mul_(-1)
    assert torch.equal(_values(policy, flipped), masked_base) and not torch.equal(masked_base[1], base[1])


def test_smolvlas_value_pools_the_last_text_layers_output():
    policy, inputs = _policy("smolvla")
    captured = {}
    handle = policy.text_layers[-1].register_forward_hook(lambda _m, _a, output: captured.update(hidden=output[0]))
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
    handle.remove()
    assert torch.equal(conditioning.prefix_hidden, captured["hidden"])
    head = policy.value_head
    reference = _reference_values(head, conditioning.prefix_hidden, conditioning.pad_mask, None)
    values = _values(policy, inputs)
    torch.testing.assert_close(values, reference.to(values.dtype))


def test_the_experts_value_reads_its_unmasked_features_and_its_proprio():
    policy, observations = _policy("flow_expert")
    base = _values(policy, observations)
    padded = {**observations, "input_ids": observations["input_ids"].clone()}
    padded["input_ids"][0, 2] = 7
    assert torch.equal(_values(policy, padded), base)
    kept = {**observations, "input_ids": observations["input_ids"].clone()}
    kept["input_ids"][0, 1] = 6
    state = {**observations, "state": observations["state"].clone()}
    state["state"][0, 1] += 1.0
    for moved in (kept, state):
        values = _values(policy, moved)
        assert not torch.equal(values[0], base[0]) and torch.equal(values[1:], base[1:])
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
    reference = _reference_values(
        policy.value_head, conditioning.features, conditioning.feature_mask, conditioning.proprio
    )
    torch.testing.assert_close(base, reference.to(base.dtype))


@pytest.mark.parametrize("name", POLICIES)
def test_evaluate_flow_rows_values_each_decision_of_either_policy(name):
    """A padding decision is valued like any row and masked by ``decision_mask``, and none of its transitions counts;
    a masked value loss trains the head and the rescored log-densities the velocity, the values through one call of
    the module."""
    policy, observations = _policy(name)
    batch = _flow_batch(policy, observations, 5, 0)
    batch["decision_mask"][-1] = False
    evaluation = evaluate_flow_rows(policy, batch, **_scoring(), with_values=True)
    values = evaluation.values
    assert values.dtype == torch.float32 and values.shape == (_rows(observations),)
    assert torch.equal(values.detach(), _values(policy, observations))
    assert torch.equal(evaluation.log_ratios("behavior"), torch.zeros_like(evaluation.log_probs[..., 0]))
    counted = evaluation.decision_mask
    assert counted.tolist() == [True] * (len(counted) - 1) + [False]
    assert torch.equal(evaluation.unit_mask.any(dim=1), counted)
    value_loss = torch.where(counted, (values - 1.0).square(), 0.0).sum()
    (value_loss - evaluation.log_probs[evaluation.term_mask].sum()).backward()
    assert policy.value_head.mlp[0].weight.grad.abs().sum() > 0
    velocity_head = policy.action_out_proj if name == "smolvla" else policy.expert.velocity_proj
    assert velocity_head.weight.grad.abs().sum() > 0


@pytest.fixture
def single_rank_mesh(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("name", POLICIES)
def test_values_leave_halos_bf16_fsdp2_wrap_in_fp32(name, single_rank_mesh):
    """The wrap unshards the head around the call of the module ``state_values`` runs and computes it in bf16."""
    policy, observations = _policy(name)
    # Values of order 1, so the bf16 tolerance below sits far under them.
    torch.nn.init.normal_(policy.value_head.mlp[-1].weight, generator=torch.Generator().manual_seed(0))
    batch, unwrapped = _flow_batch(policy, observations, 5, 0), _values(policy, observations)
    assert unwrapped.abs().min() > 0.2
    received = []
    policy.value_head.mlp[0].register_forward_pre_hook(lambda _m, args: received.append(args[0].dtype))
    cast = _should_cast_forward_inputs(policy)
    assert not cast, "both policies declare an fp32 input"
    wrap = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=cast)
    apply_fsdp2_per_layer(policy, single_rank_mesh, wrap, False, IdentityParamSet())
    values = evaluate_flow_rows(policy, batch, **_scoring(), with_values=True).values
    assert values.dtype == torch.float32 and received == [torch.bfloat16]
    torch.testing.assert_close(values.detach(), unwrapped, atol=0.0, rtol=0.05)
    values.square().sum().backward()
    assert policy.value_head.mlp[-1].weight.grad.full_tensor().abs().sum() > 0


@pytest.mark.parametrize("name", POLICIES)
def test_the_critic_is_found_by_its_parameter_names(name):
    """The critic is the policy's ``value_head``, GEM-4's attribute: exactly the parameters named under
    ``value_head.``, nothing else carrying that name, and none in a policy without one."""
    policy, _ = _policy(name)
    named = dict(policy.named_parameters())
    under_prefix = {key for key in named if key.startswith("value_head.")}
    head = {id(parameter) for parameter in policy.value_head.parameters()}
    assert under_prefix and {id(named[key]) for key in under_prefix} == head
    assert all("value_head" not in key for key in set(named) - under_prefix)
    assert {key for key in policy.state_dict() if key.startswith("value_head.")} == under_prefix
    bare, _ = _policy(name, value_head=False)
    assert bare.value_head is None and not any("value_head" in key for key in bare.state_dict())


def test_a_saved_smolvla_policy_reloads_its_value_head(tmp_path):
    policy, inputs = _policy("smolvla", value_head=False)
    policy.attach_value_head()
    policy.save_pretrained(tmp_path)
    reloaded = load_saved_policy(tmp_path)
    assert reloaded.config.value_head and reloaded.config.value_head_widths == WIDTHS
    assert torch.equal(_values(reloaded, inputs), _values(policy, inputs))


def test_a_saved_expert_policy_rebuilds_its_value_head(tmp_path):
    policy, observations = _policy("flow_expert", detach_critic_input=False)
    policy.save_pretrained(tmp_path)
    config = FlowExpertConfig.from_pretrained(tmp_path)
    assert config.value_head and config.value_head_widths == WIDTHS and not config.detach_critic_input
    rebuilt = FlowExpertPolicy(config, TinyBackbone(24), TinyAdapter(24))
    rebuilt.load_state_dict(load_file(tmp_path / "model.safetensors"), strict=True)
    assert torch.equal(_values(rebuilt, observations), _values(policy, observations))
    assert not rebuilt.value_head.detach_input


def _sampled_and_rescored(policy, inputs) -> tuple[torch.Tensor, ...]:
    """The prefix's keys and values, a stochastic trace sampled under them and its rescored log-densities."""
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)

        def velocity(x, tau):
            return policy.velocity(x, tau, conditioning)

        trace = sample_flow_trace(velocity, STOCHASTIC, _noise(policy, 2, 3), torch.Generator().manual_seed(2))
        rescored = rescore_flow_trace(velocity, trace, STOCHASTIC).log_densities
    return (*conditioning.prefix_keys, *conditioning.prefix_values, trace.states, rescored)


def test_neither_the_value_head_nor_the_hidden_states_it_reads_move_smolvlas_velocity():
    policy, inputs = _policy("smolvla", value_head=False)
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
        blind = SmolVLAConditioning(
            pad_mask=conditioning.pad_mask,
            prefix_keys=conditioning.prefix_keys,
            prefix_values=conditioning.prefix_values,
            prefix_hidden=torch.full_like(conditioning.prefix_hidden, float("nan")),
        )
        actions, tau = _noise(policy, 2, 3), torch.full((2,), 0.6)
        assert torch.equal(policy.velocity(actions, tau, blind), policy.velocity(actions, tau, conditioning))
    batch = _flow_batch(policy, inputs, 5, 0)
    before = _sampled_and_rescored(policy, inputs)
    policy.attach_value_head()
    built, _ = _policy("smolvla")
    built.load_state_dict(policy.state_dict())
    for scored in (_sampled_and_rescored(policy, inputs), _sampled_and_rescored(built, inputs)):
        assert all(torch.equal(a, b) for a, b in zip(before, scored, strict=True))
    assert torch.equal(evaluate_flow_rows(built, batch, **_scoring()).log_ratios("behavior"), torch.zeros(2, 4))


@pytest.mark.parametrize("name", POLICIES)
def test_an_attached_head_takes_the_velocity_heads_dtype(name):
    """SmolVLA's release keeps its action head in fp32 beside a bf16 trunk, and the head attaches in fp32 there."""
    policy, observations = _policy(name, value_head=False)
    policy.to(torch.bfloat16)
    velocity_head = policy.action_out_proj.float() if name == "smolvla" else policy.expert.velocity_proj
    policy.attach_value_head()
    assert policy.config.value_head
    assert {parameter.dtype for parameter in policy.value_head.parameters()} == {velocity_head.weight.dtype}
    assert velocity_head.weight.dtype == (torch.float32 if name == "smolvla" else torch.bfloat16)
    values = _values(policy, observations)
    assert values.dtype == torch.float32 and torch.isfinite(values).all()


@pytest.mark.parametrize("name", POLICIES)
def test_value_calls_without_a_head_or_beside_targets_are_refused(name):
    policy, observations = _policy(name, value_head=False)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        with pytest.raises(ValueError, match="has no value head: set value_head in its config, or call attach"):
            policy.state_values(conditioning)
    policy.attach_value_head()
    with pytest.raises(ValueError, match="already has a value head"):
        policy.attach_value_head()
    if name == "flow_expert":
        actions = expert_noisy_actions(policy.config, len(TASKS))
        target_mask = torch.ones(len(TASKS), policy.config.chunk_size, dtype=torch.bool)
        with pytest.raises(ValueError, match="without noisy actions or with_values"):
            policy(**observations, actions=actions, target_mask=target_mask, with_values=True)


@pytest.mark.parametrize("build_config", [tiny_smolvla_config, FlowExpertConfig], ids=["smolvla", "flow_expert"])
def test_the_configs_default_to_rlinfs_pi05_critic_and_refuse_bad_widths(build_config):
    config = build_config()
    assert (config.value_head, config.value_head_widths, config.detach_critic_input) == (
        False,
        VALUE_HEAD_WIDTHS,
        True,
    )
    assert VALUE_HEAD_WIDTHS == (1024, 512, 256)
    assert build_config(value_head_widths=[4, 2]).value_head_widths == (4, 2)
    for widths in ((), (8, 0), (8, 2.0), (8, True)):
        with pytest.raises(ValueError, match="value_head_widths must hold one or more positive ints"):
            build_config(value_head_widths=widths)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
