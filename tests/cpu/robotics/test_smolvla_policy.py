"""SmolVLA's port on a tiny random policy: where the cameras, instruction and state sit in the prefix and what each
token attends to, the expert's causal chunk over every prefix token, one decoder layer and its RoPE against
transformers' Llama layer, both interface calls running as module calls, a conditioning reused unchanged, and refused
by a grad-enabled call when encoded without grad while the prefix trains, every observation input reaching the
velocity, the time the velocity reads, fp32 times and noisy actions through Halo's bf16 FSDP2 wrap, the native sampler
replayed by the ``zero`` schedule, a stochastic trace that rescores to ratio 1, and decoding to the robot's actions."""

import copy
import math

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding, apply_rotary_pos_emb

from halo.distributed.fsdp import (
    IdentityParamSet,
    _should_cast_forward_inputs,
    apply_fsdp2_per_layer,
    mixed_precision_policy,
)
from halo.robotics.policies.distributions.flow_sde import path_log_ratio, rescore_flow_trace, sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.smolvla import model as smolvla_model
from halo.robotics.policies.smolvla.model import (
    SmolVLADecoderLayer,
    SmolVLAPolicy,
    build_attention_mask,
)
from tests.common.smolvla_policy import (
    TINY_FIRST_PROMPT_TOKENS,
    TINY_PROMPT_LENGTH,
    tiny_noisy_actions,
    tiny_smolvla_config,
    tiny_smolvla_inputs,
)

STOCHASTIC = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=10)
# Four pixel-shuffled tokens per camera, two cameras, the instruction and the state token.
PREFIX_LENGTH = 2 * 4 + TINY_PROMPT_LENGTH + 1


@pytest.fixture
def policy() -> SmolVLAPolicy:
    torch.manual_seed(0)
    return SmolVLAPolicy(tiny_smolvla_config()).eval()


def _layer_args(layer: torch.nn.Module, call) -> tuple:
    captured = {}
    handle = layer.register_forward_pre_hook(lambda _module, args: captured.update(args=args))
    call()
    handle.remove()
    return captured["args"]


def _velocity(policy: SmolVLAPolicy, inputs: dict, actions: torch.Tensor, tau: float = 0.7) -> torch.Tensor:
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
        return policy.velocity(actions, torch.full((actions.shape[0],), tau), conditioning)


def test_the_prefix_lays_out_cameras_instruction_and_state(policy):
    inputs = tiny_smolvla_inputs(policy.config)
    with torch.no_grad():
        hidden, positions, mask = _layer_args(policy.text_layers[0], lambda: policy.encode_observation(inputs))
    pad = torch.ones(2, PREFIX_LENGTH, dtype=torch.bool)
    pad[0, 8 + TINY_FIRST_PROMPT_TOKENS : 8 + TINY_PROMPT_LENGTH] = False
    state = PREFIX_LENGTH - 1
    # Image and instruction tokens attend among themselves; only the state token also attends to the state token.
    expected = pad[:, :, None] & pad[:, None, :]
    expected[:, :state, state] = False
    assert hidden.shape == (2, PREFIX_LENGTH, policy.config.text_config.hidden_size)
    assert torch.equal(mask, expected)
    assert torch.equal(positions, torch.cumsum(pad, dim=1) - 1)
    assert torch.equal(hidden[:, state], policy.state_proj(inputs["state"]))


def test_the_expert_attends_causally_over_the_chunk_and_to_every_prefix_token(policy):
    config = policy.config
    inputs, actions = tiny_smolvla_inputs(config), tiny_noisy_actions(config)
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
        calls = [
            _layer_args(layer, lambda: policy.velocity(actions, torch.full((2,), 0.5), conditioning))
            for layer in policy.expert_layers
        ]
    _, positions, mask, _, _ = calls[0]
    prefix_pad = conditioning.pad_mask
    chunk = config.chunk_size
    assert torch.equal(mask[:, :, :PREFIX_LENGTH], prefix_pad[:, None, :].expand(-1, chunk, -1))
    assert torch.equal(mask[:, :, PREFIX_LENGTH:], torch.ones(chunk, chunk, dtype=torch.bool).tril().expand(2, -1, -1))
    assert torch.equal(positions, prefix_pad.sum(dim=1, keepdim=True) + torch.arange(chunk))
    for index, (layer, args) in enumerate(zip(policy.expert_layers, calls, strict=True)):
        assert layer.cross_attention == (index % config.self_attn_every_n_layers != 0)
        assert args[3] is conditioning.prefix_keys[index] and args[4] is conditioning.prefix_values[index]


def test_a_decoder_layer_and_its_rope_match_transformers_llama():
    """transformers' eager Llama layer at rope_theta 10,000 computes lerobot's layer math independently."""
    config = copy.deepcopy(tiny_smolvla_config().text_config)
    # lerobot's apply_rope wavelength, which the port must reproduce.
    config.rope_parameters = {"rope_type": "default", "rope_theta": 10_000.0}
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    layer = SmolVLADecoderLayer(config)
    for norm in (layer.input_layernorm, layer.post_attention_layernorm):
        norm.weight.data.uniform_(0.5, 1.5)
    llama = LlamaDecoderLayer(config, layer_idx=0)
    llama.load_state_dict(layer.state_dict())
    hidden = torch.randn(2, 7, config.hidden_size)
    positions = torch.arange(7) + torch.tensor([[0], [5]])
    causal = torch.ones(2, 7, dtype=torch.bool)
    mask = build_attention_mask(causal, causal)
    with torch.no_grad():
        ours, key, _ = layer(hidden, positions, mask)
        cos, sin = LlamaRotaryEmbedding(config)(hidden, positions)
        additive = torch.zeros(mask.shape).masked_fill(~mask, torch.finfo(torch.float32).min)[:, None]
        theirs = llama(hidden, attention_mask=additive, position_ids=positions, position_embeddings=(cos, sin))
        projected = layer.self_attn.k_proj(layer.input_layernorm(hidden)).view(2, 7, -1, config.head_dim)
        _, rotated = apply_rotary_pos_emb(projected.transpose(1, 2), projected.transpose(1, 2), cos, sin)
    assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()
    assert torch.allclose(key, rotated.transpose(1, 2), atol=1e-6), (key - rotated.transpose(1, 2)).abs().max()


def test_both_interface_calls_run_as_calls_of_the_policy(policy):
    """FSDP2 unshards a module's parameters in hooks around its call; a method that skipped the call would read shards."""
    calls = []
    hooks = [
        policy.register_forward_pre_hook(lambda _m, _a, kwargs: calls.append(sorted(kwargs)), with_kwargs=True),
        policy.text_layers[0].register_forward_pre_hook(lambda _m, _a: calls.append("text")),
        policy.expert_layers[0].register_forward_pre_hook(lambda _m, _a: calls.append("expert")),
    ]
    inputs, actions = tiny_smolvla_inputs(policy.config), tiny_noisy_actions(policy.config)
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
        policy.velocity(actions, torch.full((2,), 0.5), conditioning)
    for hook in hooks:
        hook.remove()
    assert calls == [sorted(inputs), "text", ["conditioning", "noisy_actions", "timesteps"], "expert"]


def test_a_conditioning_is_read_unchanged_by_every_velocity_call(policy):
    inputs, actions = tiny_smolvla_inputs(policy.config), tiny_noisy_actions(policy.config)
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
        before = [tensor.clone() for tensor in (*conditioning.prefix_keys, *conditioning.prefix_values)]
        first = policy.velocity(actions, torch.full((2,), 1.0), conditioning)
        for tau in (0.9, 0.5, 0.1):
            policy.velocity(actions * tau, torch.full((2,), tau), conditioning)
        again = policy.velocity(actions, torch.full((2,), 1.0), conditioning)
        fresh = policy.velocity(actions, torch.full((2,), 1.0), policy.encode_observation(inputs))
    after = (*conditioning.prefix_keys, *conditioning.prefix_values)
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert torch.equal(first, again) and torch.equal(first, fresh)
    assert first.dtype == torch.float32 and first.shape == actions.shape


@pytest.mark.parametrize(
    ("name", "change", "moves"),
    [
        ("scene camera", lambda i: i["pixel_values"][1, 0].mul_(-1), True),
        ("wrist camera", lambda i: i["pixel_values"][1, 1].mul_(-1), True),
        ("camera mask", lambda i: i["image_masks"][1, 1].fill_(False), True),
        ("instruction token", lambda i: i["input_ids"][1, 2].add_(1), True),
        ("state", lambda i: i["state"][1, 0].add_(1.0), True),
        ("padded instruction token", lambda i: i["input_ids"][0, TINY_PROMPT_LENGTH - 1].add_(1), False),
    ],
)
def test_each_observation_input_reaches_the_velocity(policy, name, change, moves):
    actions = tiny_noisy_actions(policy.config)
    inputs = tiny_smolvla_inputs(policy.config)
    base = _velocity(policy, inputs, actions)
    change(inputs)
    changed = _velocity(policy, inputs, actions)
    row = 0 if name == "padded instruction token" else 1
    assert torch.equal(base[1 - row], changed[1 - row])
    assert (not torch.equal(base[row], changed[row])) == moves, name


def test_the_velocity_reads_tau_as_given(policy):
    """Halo's Flow-SDE time is SmolVLA's own: the expert embeds τ unchanged, so τ = 1 reads as pure noise."""
    config = policy.config
    width = policy.action_in_proj.out_features
    half = width // 2
    tau = torch.tensor([0.9, 0.2])
    actions = tiny_noisy_actions(config)
    with torch.no_grad():
        conditioning = policy.encode_observation(tiny_smolvla_inputs(config))
        (embedded,) = _layer_args(policy.action_time_mlp_in, lambda: policy.velocity(actions, tau, conditioning))
        projected = policy.action_in_proj(actions)
    periods = [config.min_period * (config.max_period / config.min_period) ** (i / (half - 1)) for i in range(half)]
    angles = [[2 * math.pi / period * float(t) for period in periods] for t in tau]
    expected = torch.tensor([[*map(math.sin, row), *map(math.cos, row)] for row in angles])
    assert torch.allclose(embedded[..., width:], expected[:, None, :].expand(-1, config.chunk_size, -1), atol=1e-6)
    assert torch.equal(embedded[..., :width], projected)


@pytest.fixture
def single_rank_mesh(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cast_forward_inputs", [None, True], ids=["as resolved", "forced cast (control)"])
def test_a_bf16_fsdp2_wrap_hands_the_expert_fp32_times_and_noisy_actions(
    policy, single_rank_mesh, monkeypatch, cast_forward_inputs
):
    """Halo's wrap computes in bf16 and casts every forward input to it unless a layer declares an fp32 input; a bf16
    τ = 0.7 reads as 0.6992."""
    times, received = [], {}
    embed = smolvla_model.sinusoidal_time_embedding
    monkeypatch.setattr(
        smolvla_model, "sinusoidal_time_embedding", lambda time, *a: times.append(time) or embed(time, *a)
    )
    cast = _should_cast_forward_inputs(policy) if cast_forward_inputs is None else cast_forward_inputs
    assert cast == (cast_forward_inputs is not None), "SmolVLA's layers declare an fp32 input; the wrap keeps it"
    wrap = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=cast)
    apply_fsdp2_per_layer(policy, single_rank_mesh, wrap, False, IdentityParamSet())
    policy.register_forward_pre_hook(lambda _m, _a, kwargs: received.update(kwargs), with_kwargs=True)
    inputs, actions, tau = tiny_smolvla_inputs(policy.config), tiny_noisy_actions(policy.config), torch.full((2,), 0.7)
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
        if cast:
            with pytest.raises(ValueError, match="fp32 noisy actions and timesteps"):
                policy.velocity(actions, tau, conditioning)
            assert received["timesteps"].dtype == torch.bfloat16, "premise: the wrap casts the times"
            return
        velocity = policy.velocity(actions, tau, conditioning)
    assert torch.equal(received["noisy_actions"], actions) and received["noisy_actions"].dtype == torch.float32
    assert torch.equal(times[0], tau) and times[0].dtype == torch.float32
    assert velocity.dtype == torch.float32 and torch.isfinite(velocity).all()


def test_the_zero_schedule_replays_smolvlas_euler_sampler(policy):
    config = policy.config
    noise = tiny_noisy_actions(config, seed=3)
    with torch.no_grad():
        conditioning = policy.encode_observation(tiny_smolvla_inputs(config))
        trace = sample_flow_trace(lambda x, t: policy.velocity(x, t, conditioning), config.native_schedule, noise)
        # lerobot v0.6.0's VLAFlowMatching.sample_actions, written out.
        dt, x = -1.0 / config.num_steps, noise
        for step in range(config.num_steps):
            assert torch.equal(trace.states[:, step], x), step
            time = torch.tensor(1.0 + step * dt, dtype=torch.float32).expand(x.shape[0])
            x = x + dt * policy.velocity(x, time, conditioning)
    assert torch.equal(trace.states[:, -1], x)
    assert trace.log_densities is None and trace.times[0] == 1.0 and trace.times[-1] == 0.0


def test_a_sampled_trace_rescores_to_ratio_one(policy):
    config = policy.config
    inputs, noise = tiny_smolvla_inputs(config), tiny_noisy_actions(config, seed=4)
    with torch.no_grad():
        sampled = policy.encode_observation(inputs)
        trace = sample_flow_trace(
            lambda x, t: policy.velocity(x, t, sampled), STOCHASTIC, noise, torch.Generator().manual_seed(0)
        )
        fresh = policy.encode_observation(inputs)
        assert torch.equal(
            rescore_flow_trace(lambda x, t: policy.velocity(x, t, fresh), trace, STOCHASTIC).log_densities,
            trace.log_densities,
        )
        other = policy.encode_observation(tiny_smolvla_inputs(config, seed=5))
        moved = rescore_flow_trace(lambda x, t: policy.velocity(x, t, other), trace, STOCHASTIC).log_densities
    assert not torch.equal(moved, trace.log_densities)
    conditioning = policy.encode_observation(inputs)
    rescored = rescore_flow_trace(lambda x, t: policy.velocity(x, t, conditioning), trace, STOCHASTIC).log_densities
    assert torch.equal(path_log_ratio(rescored, trace.log_densities), torch.zeros(2))
    rescored.sum().backward()
    for parameter in (policy.state_proj.weight, policy.vision_model.embeddings.patch_embedding.weight):
        assert parameter.grad.abs().sum() > 0
    assert policy.expert_layers[-1].mlp.down_proj.weight.grad.abs().sum() > 0


def test_a_conditioning_encoded_without_grad_is_refused_while_the_prefix_trains(policy):
    inputs, actions = tiny_smolvla_inputs(policy.config), tiny_noisy_actions(policy.config)
    with torch.no_grad():
        stale = policy.encode_observation(inputs)
    with pytest.raises(ValueError, match="encoded without grad"):
        policy.velocity(actions, torch.full((2,), 0.5), stale)
    for module in (policy.vision_model, policy.connector, policy.embed_tokens, policy.text_layers, policy.state_proj):
        module.requires_grad_(False)
    policy.velocity(actions, torch.full((2,), 0.5), stale).sum().backward()
    assert policy.action_out_proj.weight.grad.abs().sum() > 0


def test_the_forward_refuses_an_ambiguous_misshapen_or_rounded_call(policy):
    inputs, actions = tiny_smolvla_inputs(policy.config), tiny_noisy_actions(policy.config)
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
        with pytest.raises(ValueError, match="not both"):
            policy(**inputs, conditioning=conditioning, noisy_actions=actions, timesteps=torch.ones(2))
        with pytest.raises(ValueError, match="no noisy actions"):
            policy(conditioning=conditioning)
        with pytest.raises(ValueError, match="every observation tensor"):
            policy(**{**inputs, "state": None})
        with pytest.raises(ValueError, match="noisy actions"):
            policy.velocity(actions[:, :-1], torch.ones(2), conditioning)
        for rounded in ((actions.bfloat16(), torch.ones(2)), (actions, torch.ones(2, dtype=torch.bfloat16))):
            with pytest.raises(ValueError, match="fp32 noisy actions and timesteps"):
                policy.velocity(*rounded, conditioning)


def test_decode_actions_drops_the_padding_and_unnormalizes(policy):
    config = policy.config
    chunk = tiny_noisy_actions(config)
    mean, std = torch.tensor(config.action_stats["mean"]), torch.tensor(config.action_stats["std"])
    decoded = policy.decode_actions(chunk)
    assert decoded.shape == (2, config.chunk_size, config.action_dim)
    assert torch.equal(decoded, chunk[..., : config.action_dim] * std + mean)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
