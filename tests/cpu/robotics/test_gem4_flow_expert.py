"""GEM-4-VLA's flow-matching path on a tiny policy at the LIBERO release's shapes: the regression and Gaussian forward
matches an inline reference bit for bit, and the flow policy holds that path untouched; the adapter hands over the
Gemma state it names at the positions the action head reads, masked as the head masks them, and the head's output only
when asked, the same whether or not the backbone trains, with the state under the expert's bounds; LIBERO payloads
build the backbone's state under the release's statistics and the expert's under its own, alike for a demonstration
and a live observation; actions map to and from the expert's bounds by a fixed map; a saved expert reloads over its
own release and tokenizer only; Halo's SFT trainer trains it with the backbone frozen; and malformed inputs raise. The
shared Flow-SDE contract runs over this policy in test_flow_expert.py."""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.distributed.device_mesh import init_device_mesh
from trl import SFTConfig

from halo.configs.script_arguments import CommonScriptArguments, ModelArguments
from halo.distributed.fsdp import (
    IdentityParamSet,
    _should_cast_forward_inputs,
    apply_fsdp2_per_layer,
    mixed_precision_policy,
)
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.robotics.artifacts import ImageStore
from halo.robotics.libero import lerobot_libero_state
from halo.robotics.policies.distributions.flow_sde import path_log_ratio, rescore_flow_trace, sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.flow_expert import model as flow_expert_model
from halo.robotics.policies.flow_expert.checkpoints import FLOW_EXPERT_RECORD_FILE, FLOW_HEADS_FILE
from halo.robotics.policies.gem4.flow_expert import (
    EXPERT_PROPRIO_INPUT,
    Gem4ConditioningAdapter,
    build_gem4_flow_observations,
    build_gem4_flow_policy,
    gem4_release_identity,
    load_gem4_flow_expert,
    save_gem4_flow_expert,
)
from halo.robotics.policies.gem4.model import HEAD_INPUT_NOISE_STD, Gem4Policy, Gem4PolicyOutput, masked_l1
from halo.robotics.policies.normalization import normalize
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.flow_expert_backbone import tiny_flow_expert_config
from tests.common.gem4_policy import (
    PROMPT_WORDS,
    TINY_FLOW_ACTION_BOUNDS,
    TINY_FLOW_PROPRIO_BOUNDS,
    TINY_GEM4_FEATURE_LAYER,
    TINY_LIBERO_RELEASE,
    libero_tiny_gem4_config,
    tiny_gem4_actions,
    tiny_gem4_config,
    tiny_gem4_flow_adapter,
    tiny_gem4_flow_policy,
    tiny_gem4_inputs,
)
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tiny_vlm_backbones import libero_rows

LIBERO_DOMAIN = TINY_LIBERO_RELEASE.domain_id
STOCHASTIC = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=10)
NATIVE = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=10)
INSTRUCTIONS = ["pick up the bowl", "pick up the black bowl on the stove", "pick up the bowl"]


def _inputs(batch: int = 3, seed: int = 0) -> dict[str, torch.Tensor]:
    """Rows on the release's domain, the first prompt padded after three tokens, with a state under the expert's
    bounds."""
    inputs = tiny_gem4_inputs(libero_tiny_gem4_config(), domain_ids=(LIBERO_DOMAIN,) * batch, seed=seed)
    generator = torch.Generator().manual_seed(seed + 100)
    inputs[EXPERT_PROPRIO_INPUT] = torch.rand(batch, 8, generator=generator) * 2 - 1
    return inputs


def _noise(batch: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(batch, 8, 7, generator=torch.Generator().manual_seed(seed))


def _velocity(policy, inputs, noise, tau: float = 0.7) -> torch.Tensor:
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
        return policy.velocity(noise, torch.full((noise.shape[0],), tau), conditioning)


def _reference_forward(policy: Gem4Policy, **kwargs) -> Gem4PolicyOutput:
    """``Gem4Policy.forward`` written out op for op without ``encode_sequence`` or ``action_head_states``, so a change
    to the rounding or the RNG draws of the regression and Gaussian path fails against it; the layout it reads is
    pinned by ``test_inputs_land_in_the_documented_layout``."""
    self, config = policy, policy.config
    domain_id, input_ids = kwargs["domain_id"], kwargs["input_ids"]
    batch = domain_id.shape[0]
    wrist_mask, actions = kwargs.get("wrist_mask"), kwargs.get("actions")
    layer = config.vision_feature_layer
    scene_features = self.vision_model(pixel_values=kwargs["scene_image"], output_hidden_states=[layer]).hidden_states[
        layer
    ]
    wrist_features = self.vision_model(pixel_values=kwargs["wrist_image"], output_hidden_states=[layer]).hidden_states[
        layer
    ]
    wrist_tokens = self.wrist_projector(wrist_features, domain_id)
    scene_tokens = self.scene_projector(scene_features, domain_id)
    soft_prompt = self.soft_prompts(domain_id).view(batch, config.num_soft_prompt_tokens, config.hidden_size)
    queries = self.action_queries.unsqueeze(0).expand(batch, -1, -1)
    proprio = kwargs["proprio"].to(self.proprio_projector.fc1.fc.weight.dtype)
    proprio_token = self.proprio_projector(proprio, domain_id).unsqueeze(1)
    if wrist_mask is not None:
        wrist_tokens = wrist_tokens * wrist_mask.view(batch, 1, 1).to(wrist_tokens.dtype)
    layout_ids, layout = self._layout_input_ids(input_ids)
    token_embeds = self.language_model.embed_tokens(layout_ids)
    dtype = token_embeds.dtype
    inputs_embeds = torch.cat(
        [
            token_embeds[:, : layout.soft_prompt.start],
            soft_prompt.to(dtype),
            scene_tokens.to(dtype),
            token_embeds[:, layout.prompt],
            wrist_tokens.to(dtype),
            proprio_token.to(dtype),
            queries.to(dtype),
            token_embeds[:, layout.action.stop :],
        ],
        dim=1,
    )
    with torch.no_grad():
        per_layer_inputs = self.language_model.get_per_layer_inputs(layout_ids)
    positions = torch.arange(layout_ids.shape[1]).unsqueeze(0).expand(batch, -1)
    hidden_states = self.language_model(
        inputs_embeds=inputs_embeds,
        per_layer_inputs=per_layer_inputs,
        attention_mask=torch.ones_like(layout_ids),
        position_ids=positions,
        use_cache=False,
        output_hidden_states=list(config.head_layer_indices),
    ).hidden_states
    layers = [hidden_states[index] for index in config.head_layer_indices]
    task_mask = torch.cat(
        [torch.ones(batch, 2 * config.num_image_tokens + 1, dtype=torch.bool), kwargs["attention_mask"].bool()], dim=1
    )
    head_input = torch.zeros(
        batch, config.action_chunk_len, config.action_dim * config.hidden_size, dtype=layers[0].dtype
    )
    if self.training and kwargs.get("perturb_head_input", True):
        head_input = head_input + HEAD_INPUT_NOISE_STD * torch.randn_like(head_input)
    head_out = self.action_head(
        head_input,
        action_states=[h[:, layout.action] for h in layers],
        task_states=[
            torch.cat([h[:, layout.scene], h[:, layout.wrist], h[:, layout.proprio], h[:, layout.prompt]], dim=1)
            for h in layers
        ],
        soft_prompt_states=[h[:, layout.soft_prompt] for h in layers],
        task_mask=task_mask,
    )
    if config.fp32_action_decoder:
        decoder_in = head_out.float()
        mean = self.action_decoder(decoder_in, domain_id)
        if self.extra_action_decoder is not None:
            extra = decoder_in
            for layer in self.extra_action_decoder:
                extra = (
                    F.linear(extra, layer.weight.float(), layer.bias.float())
                    if isinstance(layer, torch.nn.Linear)
                    else layer(extra)
                )
            mean = torch.cat([mean, extra], dim=-1)
    else:
        mean = self.action_decoder(head_out, domain_id)
        if self.extra_action_decoder is not None:
            mean = torch.cat([mean, self.extra_action_decoder(head_out)], dim=-1)
    loss = sampled = log_probs = state_values = None
    if self.value_head is not None:
        state_values = self.value_head(head_out.mean(dim=1).detach()).squeeze(-1).float()
    if actions is not None:
        action_mask = kwargs.get("action_mask")
        if action_mask is None:
            action_mask = torch.ones(mean.shape[:2], dtype=torch.bool)
        loss = masked_l1(mean, actions, action_mask)
        log_probs = self.action_distribution.log_prob(mean, actions)
    elif kwargs.get("sample", False):
        sampled, log_probs = self.action_distribution.sample(mean, kwargs.get("generator"))
    return Gem4PolicyOutput(
        loss=loss,
        mean_actions=mean,
        sampled_actions=sampled,
        log_probs=log_probs,
        action_log_std=self.action_distribution.effective_log_std(),
        state_values=state_values,
    )


def _forward_cases(config, batch: int) -> dict[str, dict]:
    steps = config.action_chunk_len
    mask = torch.ones(batch, steps, dtype=torch.bool)
    mask[0, -1] = False
    return {
        "mean": {},
        "score": {"actions": tiny_gem4_actions(config, batch=batch), "action_mask": mask},
        "sample": {"sample": True},
        "missing wrist": {"wrist_mask": torch.tensor([False] + [True] * (batch - 1))},
        "unperturbed": {"perturb_head_input": False},
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize(
    "build",
    [
        lambda: tiny_gem4_config(extra_action_dim=2),
        lambda: tiny_gem4_config(extra_action_dim=2, fp32_action_decoder=True),
        libero_tiny_gem4_config,
    ],
    ids=["extra decoder", "fp32 decoders", "libero shapes"],
)
def test_the_regression_and_gaussian_forward_matches_its_inline_reference_bit_for_bit(build, mode, dtype):
    """Every output and every gradient, under each mode's RNG draws (the train-time head noise, a seeded Gaussian
    draw), with a value head attached."""
    torch.manual_seed(0)
    policy = Gem4Policy(build()).to(dtype)
    policy.attach_value_head()
    getattr(policy, mode)()
    domains = tuple(range(min(policy.config.num_domains, 3)))
    inputs = tiny_gem4_inputs(policy.config, domain_ids=domains)
    for name, case in _forward_cases(policy.config, len(domains)).items():
        outputs, gradients = [], []
        for forward in (Gem4Policy.forward, _reference_forward):
            policy.zero_grad(set_to_none=True)
            torch.manual_seed(3)
            generator = {"generator": torch.Generator().manual_seed(4)} if case.get("sample") else {}
            output = forward(policy, **inputs, **case, **generator)
            sum(value.float().sum() for value in output.values() if value.requires_grad).backward()
            outputs.append(output)
            gradients.append({n: p.grad.clone() for n, p in policy.named_parameters() if p.grad is not None})
        assert list(outputs[0].keys()) == list(outputs[1].keys()), name
        for key in outputs[0]:
            assert torch.equal(outputs[0][key], outputs[1][key]), (name, key)
        assert gradients[0].keys() == gradients[1].keys() and gradients[0], name
        assert all(torch.equal(gradients[0][n], gradients[1][n]) for n in gradients[0]), name


def test_the_flow_policy_holds_the_regression_path_untouched():
    """Wrapping draws no backbone weight, and the backbone's own forward still regresses and samples as a standalone
    policy with the same weights does."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        standalone = Gem4Policy(libero_tiny_gem4_config()).eval()
    weights = {name: tensor.clone() for name, tensor in standalone.state_dict().items()}
    policy = tiny_gem4_flow_policy(seed=0)
    assert policy.backbone.state_dict().keys() == weights.keys()
    assert all(torch.equal(policy.backbone.state_dict()[name], value) for name, value in weights.items())
    inputs = {name: tensor for name, tensor in _inputs().items() if name != EXPERT_PROPRIO_INPUT}
    with torch.no_grad():
        for kwargs in ({}, {"sample": True}):
            held, alone = (
                model(**inputs, **kwargs, generator=torch.Generator().manual_seed(1))
                for model in (policy.backbone, standalone)
            )
            for key in alone:
                assert torch.equal(held[key], alone[key]), key


def _hidden_state(policy, inputs, index: int) -> torch.Tensor:
    """Gemma's hidden state ``index`` as its decoder layer returned it, captured by a hook outside the adapter."""
    captured = []
    layer = policy.backbone.language_model.layers[index - 1]
    handle = layer.register_forward_hook(lambda _module, _args, output: captured.append(output))
    with torch.no_grad():
        policy.encode_observation(inputs)
    handle.remove()
    return captured[0]


def _read_positions(config) -> tuple[slice, slice]:
    """Where the read span starts and ends in the sequence (after BOS, before EOS), and the prompt inside it."""
    images = config.num_image_tokens
    soft, prompt = config.num_soft_prompt_tokens, config.prompt_max_len
    end = 1 + soft + 2 * images + prompt + 1 + config.num_action_queries
    return slice(1, end), slice(soft + images, soft + images + prompt)


@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize("action_head_features", [False, True], ids=["gemma", "gemma+head"])
def test_the_adapter_hands_over_the_named_state_where_the_head_reads(action_head_features, mode):
    """At unit RMS: Gemma's state ``feature_layer`` from the soft prompt through the action queries, BOS and EOS left
    out and the padded prompt positions masked, then under ``action_head_features`` the head's output without its
    train-time noise; and as the proprioception the state under the expert's bounds, not the backbone's input."""
    policy = tiny_gem4_flow_policy(action_head_features=action_head_features)
    getattr(policy, mode)()
    config = policy.backbone.config
    inputs = _inputs()
    head = []
    handle = policy.backbone.action_head.register_forward_hook(lambda _module, _args, output: head.append(output))
    hidden = _hidden_state(policy, inputs, TINY_GEM4_FEATURE_LAYER)
    with torch.no_grad():
        conditioning = policy.encode_observation(inputs)
    handle.remove()
    read, prompt = _read_positions(config)
    expected = hidden[:, read].float()
    expected_mask = torch.ones(expected.shape[:2], dtype=torch.bool)
    expected_mask[:, prompt] = inputs["attention_mask"].bool()
    if action_head_features:
        expected = torch.cat([expected, head[-1].float()], dim=1)
        expected_mask = torch.cat([expected_mask, torch.ones(3, config.action_chunk_len, dtype=torch.bool)], dim=1)
        backbone_inputs = {name: tensor for name, tensor in inputs.items() if name != EXPERT_PROPRIO_INPUT}
        with torch.no_grad():
            unperturbed = policy.backbone(**backbone_inputs, perturb_head_input=False)
            decoded = policy.backbone.action_decoder(head[-1], inputs["domain_id"])
        torch.testing.assert_close(decoded, unperturbed.mean_actions)
    else:
        assert not head, "the head runs only when its output is handed over"
    assert conditioning.features.shape == (3, read.stop - read.start + action_head_features * 8, config.hidden_size)
    assert torch.equal(conditioning.features, F.rms_norm(expected, (config.hidden_size,), eps=1e-6))
    assert torch.equal(conditioning.feature_mask, expected_mask)
    assert int((~conditioning.feature_mask[0]).sum()) == config.prompt_max_len - 3
    assert (
        torch.equal(conditioning.proprio, inputs[EXPERT_PROPRIO_INPUT]) and conditioning.proprio.dtype == torch.float32
    )


@pytest.mark.parametrize(
    ("name", "change", "row"),
    [
        ("scene frame", lambda o: o["scene_image"][1].add_(0.5), 1),
        ("wrist frame", lambda o: o["wrist_image"][1].add_(0.5), 1),
        ("instruction token", lambda o: o["input_ids"][2, 0].add_(1), 2),
        ("backbone's state", lambda o: o["proprio"][1, 0].add_(0.5), 1),
        ("expert's state", lambda o: o[EXPERT_PROPRIO_INPUT][1, 0].add_(0.5), 1),
    ],
)
def test_each_observation_input_reaches_the_velocity_of_its_own_row(name, change, row):
    policy, inputs, noise = tiny_gem4_flow_policy(), _inputs(), _noise(3)
    base = _velocity(policy, inputs, noise)
    change(inputs)
    changed = _velocity(policy, inputs, noise)
    others = [index for index in range(3) if index != row]
    assert torch.equal(base[others], changed[others]), name
    assert not torch.equal(base[row], changed[row]), name


@pytest.mark.parametrize("action_head_features", [False, True], ids=["gemma", "gemma+head"])
def test_the_head_and_the_layers_above_the_named_state_condition_only_when_handed_over(action_head_features):
    """With ``feature_layer`` 2 of 4, Gemma's last layer and the action head reach the velocity through the head's
    output alone."""
    policy, inputs, noise = tiny_gem4_flow_policy(action_head_features=action_head_features), _inputs(), _noise(3)
    base = _velocity(policy, inputs, noise)
    for module in (policy.backbone.language_model.layers[-1], policy.backbone.action_head.blocks[-1]):
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(0.1)
        moved = _velocity(policy, inputs, noise)
        assert torch.equal(moved, base) != action_head_features, type(module).__name__
        base = moved


@pytest.mark.parametrize("action_head_features", [False, True], ids=["gemma", "gemma+head"])
def test_a_sampled_trace_rescores_to_ratio_one_with_the_backbone_frozen(action_head_features):
    """Rescored in train mode with a fresh conditioning, as an update rescores it; the gradient reaches the expert
    and no backbone parameter."""
    policy, inputs = tiny_gem4_flow_policy(action_head_features=action_head_features), _inputs()
    policy.backbone.requires_grad_(False)
    with torch.no_grad():
        sampled = policy.encode_observation(inputs)
        trace = sample_flow_trace(
            lambda x, t: policy.velocity(x, t, sampled),
            STOCHASTIC,
            _noise(3, seed=4),
            torch.Generator().manual_seed(0),
        )
    policy.train()
    conditioning = policy.encode_observation(inputs)
    assert not conditioning.features.requires_grad
    rescored = rescore_flow_trace(lambda x, t: policy.velocity(x, t, conditioning), trace, STOCHASTIC).log_densities
    assert torch.equal(rescored, trace.log_densities)
    assert torch.equal(path_log_ratio(rescored, trace.log_densities), torch.zeros(3))
    rescored.sum().backward()
    assert all(parameter.grad is None for parameter in policy.backbone.parameters())
    assert policy.expert.feature_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("batch", [3, 8])
@pytest.mark.parametrize("action_head_features", [False, True], ids=["gemma", "gemma+head"])
def test_the_conditioning_is_the_same_whether_or_not_the_backbone_trains(action_head_features, batch, dtype):
    """A rollout copy holds the backbone frozen while a learner may train it. The action head reads strided slices of
    Gemma's states, which PyTorch's matmul folds one way or another by whether the head's weights require grad; the
    adapter hands it contiguous copies, so the features agree bit for bit and a recorded ratio starts at exactly 1."""
    policy, inputs = tiny_gem4_flow_policy(action_head_features=action_head_features), _inputs(batch=batch)
    policy.backbone.to(dtype)
    encoded = []
    for trains in (True, False):
        policy.backbone.requires_grad_(trains)
        with torch.no_grad():
            encoded.append(policy.encode_observation(inputs))
    assert torch.equal(encoded[0].features, encoded[1].features)


@pytest.fixture
def single_rank_mesh(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def test_a_bf16_fsdp2_wrap_hands_the_expert_fp32_times_and_noisy_actions(single_rank_mesh, monkeypatch):
    """The expert's layers declare an fp32 input, so Halo's wrap leaves its forward-input cast off for the whole
    policy, GEM-4's bf16 towers included; a bf16 tau = 0.7 would read as 0.6992."""
    policy = tiny_gem4_flow_policy(action_head_features=True)
    times, received = [], {}
    embed = flow_expert_model.sinusoidal_time_embedding
    monkeypatch.setattr(
        flow_expert_model, "sinusoidal_time_embedding", lambda time, *a: times.append(time) or embed(time, *a)
    )
    assert not _should_cast_forward_inputs(policy)
    wrap = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=False)
    apply_fsdp2_per_layer(policy, single_rank_mesh, wrap, False, IdentityParamSet())
    policy.register_forward_pre_hook(lambda _m, _a, kwargs: received.update(kwargs), with_kwargs=True)
    noise, tau = _noise(3), torch.full((3,), 0.7)
    with torch.no_grad():
        conditioning = policy.encode_observation(_inputs())
        velocity = policy.velocity(noise, tau, conditioning)
    assert torch.equal(received["noisy_actions"], noise) and received["noisy_actions"].dtype == torch.float32
    assert torch.equal(times[0], tau) and times[0].dtype == torch.float32
    assert velocity.dtype == torch.float32 and torch.isfinite(velocity).all()


def _rows(tmp_path, seed: int = 0) -> list[dict]:
    return libero_rows(ImageStore(tmp_path / "images"), INSTRUCTIONS, seed)


def test_libero_payloads_give_the_backbone_the_release_s_state_and_the_expert_its_own(tmp_path):
    """The backbone's inputs are the native binding's: its state under the release's statistics on the release's row;
    the expert's state is the same 8-D vector under the expert's bounds."""
    adapter = tiny_gem4_flow_adapter(Gem4Policy(libero_tiny_gem4_config()))
    rows = _rows(tmp_path)
    observations = build_gem4_flow_observations(adapter, rows, device="cpu")
    states = torch.tensor([row["state"] for row in rows])
    assert torch.equal(observations["proprio"], normalize(states, TINY_LIBERO_RELEASE.proprio_bounds))
    assert torch.equal(observations[EXPERT_PROPRIO_INPUT], normalize(states, TINY_FLOW_PROPRIO_BOUNDS))
    assert not torch.equal(observations["proprio"], observations[EXPERT_PROPRIO_INPUT])
    assert observations["domain_id"].tolist() == [LIBERO_DOMAIN] * 3
    assert observations["scene_image"].shape == (3, 3, 224, 224) and observations["input_ids"].shape == (3, 20)


def test_a_demonstration_and_a_live_observation_of_one_pose_build_one_observation(tmp_path):
    """A LeRobot demonstration records the eef axis-angle where a live observation records the quaternion; both
    rows' tensors agree, so the expert trains on what it is shown at rollout."""
    adapter = tiny_gem4_flow_adapter(Gem4Policy(libero_tiny_gem4_config()))
    row = _rows(tmp_path)[1]
    position, axis_angle, fingers = row["state"][:3], np.asarray(row["state"][3:6]), row["state"][6:]
    angle = float(np.linalg.norm(axis_angle))
    quaternion = [*(axis_angle / angle * math.sin(angle / 2)).tolist(), math.cos(angle / 2)]
    live = lerobot_libero_state(
        {"robot0_eef_pos": position, "robot0_eef_quat": quaternion, "robot0_gripper_qpos": fingers}
    )
    torch.testing.assert_close(live, torch.tensor(row["state"]), rtol=0, atol=2e-6)
    observed = {**row, "state": live.tolist()}
    built = [build_gem4_flow_observations(adapter, [r], device="cpu") for r in (row, observed)]
    for name in built[0]:
        torch.testing.assert_close(built[0][name], built[1][name], rtol=0, atol=1e-5, msg=name)


def test_actions_map_to_the_expert_s_bounds_and_back_by_a_fixed_map():
    """Inside the bounds an action returns, the gripper command included; outside them it clips; and no parameter
    reaches the decode, so a sampled chunk's density holds for the action it decodes to."""
    policy = tiny_gem4_flow_policy(action_head_features=True)
    adapter = policy.adapter
    q01, q99 = torch.tensor(TINY_FLOW_ACTION_BOUNDS.q01), torch.tensor(TINY_FLOW_ACTION_BOUNDS.q99)
    actions = q01 + (q99 - q01) * torch.rand(5, 8, 7, generator=torch.Generator().manual_seed(0))
    normalized = adapter.normalize_actions(actions)
    torch.testing.assert_close(normalized, 2 * (actions - q01) / (q99 - q01) - 1)
    torch.testing.assert_close(adapter.decode_actions(normalized), actions)
    outside = actions.clone()
    outside[0, 0, 0] = 5.0
    assert float(adapter.normalize_actions(outside)[0, 0, 0]) == 1.0
    chunk = _noise(2).requires_grad_()
    policy.decode_actions(chunk).sum().backward()
    assert chunk.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in policy.parameters())


def _fixed_draw_loss(policy, batch: dict) -> float:
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(7)
        return float(policy(**batch).loss)


class _Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def test_halos_sft_trainer_trains_the_expert_with_the_backbone_frozen(tmp_path):
    """``freeze_layers_patterns: ["backbone.*"]`` leaves the whole GEM-4 release as loaded while the flow-matching
    loss at a fixed draw falls on rows built from LIBERO payloads, as the rollout worker builds them."""
    policy = tiny_gem4_flow_policy(action_head_features=True)
    args = CommonScriptArguments(dataset="unused", freeze_layers_patterns=["backbone.*"])
    assert configure_adapter_training(args, policy, ModelArguments(), expected_task_type=None) is None
    payloads = _rows(tmp_path) + _rows(tmp_path, seed=1)
    generator = torch.Generator().manual_seed(3)
    actions = torch.tanh(torch.randn(len(payloads), 8, 7, generator=generator))
    rows = [
        {**payload, "actions": actions[i].tolist(), "target_mask": [True] * 8} for i, payload in enumerate(payloads)
    ]

    def collate(batch_rows):
        return {
            **build_gem4_flow_observations(policy.adapter, batch_rows, device="cpu"),
            "actions": policy.adapter.normalize_actions(torch.tensor([row["actions"] for row in batch_rows])),
            "target_mask": torch.tensor([row["target_mask"] for row in batch_rows]),
        }

    batch = collate(rows)
    backbone = {name: tensor.clone() for name, tensor in policy.backbone.state_dict().items()}
    expert = {name: tensor.clone() for name, tensor in policy.expert.state_dict().items()}
    before = _fixed_draw_loss(policy, batch)
    torch.manual_seed(0)
    trainer = DistributedSFTTrainer(
        model=policy,
        args=SFTConfig(
            output_dir=str(tmp_path / "run"),
            use_cpu=True,
            bf16=False,
            gradient_checkpointing=False,
            per_device_train_batch_size=6,
            max_steps=30,
            learning_rate=3e-3,
            lr_scheduler_type="constant",
            save_strategy="no",
            use_liger_kernel=False,
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            label_names=["actions"],
            dataloader_num_workers=0,
            report_to="none",
            disable_tqdm=True,
            seed=0,
        ),
        train_dataset=_Rows(rows),
        processing_class=word_level_tokenizer(PROMPT_WORDS),
        data_collator=collate,
        parallelism_config=ParallelismConfig(),
    )
    trainer.train()
    assert all(math.isfinite(entry["loss"]) for entry in trainer.state.log_history if "loss" in entry)
    assert _fixed_draw_loss(policy, batch) < 0.8 * before
    assert all(torch.equal(policy.backbone.state_dict()[name], value) for name, value in backbone.items())
    assert all(not torch.equal(policy.expert.state_dict()[name], value) for name, value in expert.items())


def _release_identity(tmp_path) -> dict:
    model = tmp_path / "release" / "model.pt"
    model.parent.mkdir(exist_ok=True)
    model.write_bytes(b"tiny release weights")
    return gem4_release_identity(model.parent, name="org/tiny-release", revision="0" * 40)


def _trained(seed: int = 0):
    policy = tiny_gem4_flow_policy(seed=seed, action_head_features=True)
    policy.backbone.requires_grad_(False)
    with torch.no_grad():
        for parameter in policy.expert.parameters():
            parameter.add_(0.01)
    return policy


def test_a_saved_expert_reloads_over_its_release_with_the_same_velocities_and_densities(tmp_path):
    """The record states the split: the backbone reads the state under the release's statistics on its row, the expert
    under its own bounds; the reload holds the read layer, the head's output and both bounds."""
    trained, identity = _trained(), _release_identity(tmp_path)
    saved = save_gem4_flow_expert(trained, tmp_path / "expert", release=identity)
    record = json.loads((saved / FLOW_EXPERT_RECORD_FILE).read_text())
    assert record["format"] == "halo-gem4-flow-expert/1" and record["release"] == identity
    assert record["backbone_attn_implementation"] == {"text": "sdpa", "vision": "sdpa"}
    assert (record["release_suite"], record["domain_id"], record["feature_layer"]) == ("libero_object", 11, 2)
    assert record["release_proprio_bounds"]["q01"] == list(TINY_LIBERO_RELEASE.proprio_bounds.q01)
    assert record["proprio_bounds"]["q01"] == list(TINY_FLOW_PROPRIO_BOUNDS.q01)
    assert set(load_file(saved / FLOW_HEADS_FILE)) == {
        name for name in trained.state_dict() if name.startswith("expert.")
    }
    backbone = tiny_gem4_flow_policy(seed=0).backbone
    reloaded = load_gem4_flow_expert(
        saved, backbone, word_level_tokenizer(PROMPT_WORDS), TINY_LIBERO_RELEASE, identity
    )
    inputs = _inputs()
    assert torch.equal(_velocity(reloaded, inputs, _noise(3)), _velocity(trained.eval(), inputs, _noise(3)))
    with torch.no_grad():
        conditioning = trained.encode_observation(inputs)
        trace = sample_flow_trace(
            lambda x, t: trained.velocity(x, t, conditioning),
            STOCHASTIC,
            _noise(3, 6),
            torch.Generator().manual_seed(2),
        )
        fresh = reloaded.encode_observation(inputs)
        rescored = rescore_flow_trace(lambda x, t: reloaded.velocity(x, t, fresh), trace, STOCHASTIC).log_densities
    assert torch.equal(rescored, trace.log_densities)


def test_saved_prompt_cap_is_explicit_and_validated(tmp_path):
    trained, identity = _trained(), _release_identity(tmp_path)
    saved = save_gem4_flow_expert(trained, tmp_path / "expert", release=identity)
    record = saved / "conditioning.json"
    settings = json.loads(record.read_text())
    assert "prompt_max_len" not in settings

    def reload_at(limit):
        record.write_text(json.dumps({**settings, "prompt_max_len": limit}))
        return load_gem4_flow_expert(
            saved,
            tiny_gem4_flow_policy(seed=0).backbone,
            word_level_tokenizer(PROMPT_WORDS),
            TINY_LIBERO_RELEASE,
            identity,
        )

    for limit in (True, 0, -1, 3.5, "64", None):
        with pytest.raises(ValueError, match="prompt_max_len"):
            reload_at(limit)
    loaded = reload_at(64)
    assert loaded.adapter.prompt_max_len == loaded.backbone.config.prompt_max_len == 64
    loaded.backbone.requires_grad_(False)
    copy = save_gem4_flow_expert(loaded, tmp_path / "copy", release=identity)
    assert json.loads((copy / "conditioning.json").read_text())["prompt_max_len"] == 64


def test_an_expert_loads_over_its_own_release_tokenizer_and_weights_only(tmp_path):
    """Another release file, another row or statistics, another tokenizer and another backbone dtype or attention are
    refused by the record's key; an expert file holding a key the expert lacks is refused by name; and a policy whose
    backbone trains saves no expert alone."""
    trained, identity = _trained(), _release_identity(tmp_path)
    saved = save_gem4_flow_expert(trained, tmp_path / "expert", release=identity)
    tokenizer = word_level_tokenizer(PROMPT_WORDS)

    def load(release=TINY_LIBERO_RELEASE, identity=identity, tokenizer=tokenizer, dtype=torch.float32, attention=None):
        backbone = tiny_gem4_flow_policy(seed=0).backbone.to(dtype)
        if attention is not None:
            backbone.config.vision_config._attn_implementation = attention
        return load_gem4_flow_expert(saved, backbone, tokenizer, release, identity)

    refused = {
        "release.model_sha256": {"identity": {**identity, "model_sha256": "1" * 64}},
        "release.revision": {"identity": {**identity, "revision": "1" * 40}},
        "domain_id": {"release": dataclasses.replace(TINY_LIBERO_RELEASE, domain_id=10)},
        "release_suite": {"release": dataclasses.replace(TINY_LIBERO_RELEASE, suite="libero_spatial")},
        "release_proprio_bounds": {
            "release": dataclasses.replace(TINY_LIBERO_RELEASE, proprio_bounds=TINY_FLOW_PROPRIO_BOUNDS)
        },
        "tokenizer_sha256": {"tokenizer": word_level_tokenizer((*PROMPT_WORDS, "bowl"))},
        "backbone_dtype": {"dtype": torch.bfloat16},
        "backbone_attn_implementation": {"attention": "eager"},
    }
    for key, kwargs in refused.items():
        with pytest.raises(ValueError, match=rf"in \[[^]]*'{key}'"):
            load(**kwargs)
    weights = load_file(saved / FLOW_HEADS_FILE)
    save_file({**weights, "expert.extra": torch.zeros(1)}, saved / FLOW_HEADS_FILE)
    with pytest.raises(ValueError, match="expert.extra"):
        load()
    trained.backbone.requires_grad_(True)
    with pytest.raises(ValueError, match="backbone trains"):
        save_gem4_flow_expert(trained, tmp_path / "unfrozen", release=identity)


def test_the_action_head_refuses_a_sequence_without_its_layers():
    policy = tiny_gem4_flow_policy()
    inputs = {name: tensor for name, tensor in _inputs().items() if name != EXPERT_PROPRIO_INPUT}
    with torch.no_grad():
        sequence = policy.backbone.encode_sequence(**inputs, hidden_state_indices=(TINY_GEM4_FEATURE_LAYER,))
        with pytest.raises(ValueError, match=r"hidden states \(1, 4\)"):
            policy.backbone.action_head_states(sequence, perturb=False)


def test_a_row_off_the_release_s_domain_or_without_the_expert_s_state_is_refused():
    policy = tiny_gem4_flow_policy()
    inputs = _inputs()
    inputs["domain_id"] = torch.tensor([LIBERO_DOMAIN, 3, LIBERO_DOMAIN])
    with pytest.raises(ValueError, match=r"domain row 11, got domain_id \[11, 3, 11\]"):
        policy.encode_observation(inputs)
    inputs = _inputs()
    del inputs[EXPERT_PROPRIO_INPUT]
    with pytest.raises(ValueError, match="build_gem4_flow_observations"):
        policy.encode_observation(inputs)


def test_configs_the_adapter_cannot_serve_are_refused():
    backbone = Gem4Policy(libero_tiny_gem4_config())
    tokenizer = word_level_tokenizer(PROMPT_WORDS)
    bounds = {"proprio_bounds": TINY_FLOW_PROPRIO_BOUNDS, "action_bounds": TINY_FLOW_ACTION_BOUNDS}
    for layer in (-1, 4):
        with pytest.raises(ValueError, match=r"hidden state in \[0, 4\)"):
            Gem4ConditioningAdapter(
                backbone.config,
                tokenizer,
                TINY_LIBERO_RELEASE,
                feature_layer=layer,
                action_head_features=False,
                **bounds,
            )
    with pytest.raises(ValueError, match="domain row"):
        Gem4ConditioningAdapter(
            backbone.config,
            tokenizer,
            dataclasses.replace(TINY_LIBERO_RELEASE, domain_id=13),
            feature_layer=2,
            action_head_features=False,
            **bounds,
        )
    adapter = tiny_gem4_flow_adapter(backbone)
    for chunk in ({"chunk_size": 4, "action_dim": 7}, {"chunk_size": 8, "action_dim": 6}):
        with pytest.raises(ValueError, match="release's own 8x7 chunk"):
            build_gem4_flow_policy(backbone, adapter, tiny_flow_expert_config(**chunk))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
