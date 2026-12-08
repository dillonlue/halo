"""GEM-4-VLA's forward on a tiny random policy: where each input lands in the Gemma sequence, the masked L1 loss, the
per-domain rows a sample reads, domain growth that leaves existing rows untouched, the Gaussian's densities against
``torch.distributions.Normal``, outputs readable as a mapping, save/load round trips in fp32 and in bf16, and the
RoboCasa adapter recording each sample in the policy's own action space."""

import json

import pytest
import torch
from torch.distributions import Normal

from halo.model_loading.finalization import finalize_loaded_model
from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.gem4.action_distribution import StateIndependentGaussian, gaussian_log_density
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.normalization import BoundsQ99
from halo.robotics.policies.gem4.projectors import DomainAwareLinear
from halo.robotics.policies.gem4.release import load_saved_policy
from halo.robotics.policies.gem4.robocasa import PANDA_OMRON_ACTION_NORMALIZED
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.policies.policy_base import PreparedDecision
from halo.robotics.schema import PolicyOutput, from_json_dict, to_json_dict
from tests.common.gem4_policy import tiny_gem4_actions, tiny_gem4_config, tiny_gem4_inputs

# The per-domain tables: four domain-aware MLPs of two linears, each a weight and a bias table, and the soft prompts.
PER_DOMAIN_TABLES = 17


@pytest.fixture
def policy() -> Gem4Policy:
    torch.manual_seed(0)
    return Gem4Policy(tiny_gem4_config(extra_action_dim=2)).eval()


def _per_domain_tables(policy: Gem4Policy) -> dict[str, torch.Tensor]:
    tables = {"soft_prompts.weight": policy.soft_prompts.weight}
    for name, module in policy.named_modules():
        if isinstance(module, DomainAwareLinear):
            tables.update({f"{name}.fc.weight": module.fc.weight, f"{name}.bias.weight": module.bias.weight})
    return tables


def _language_kwargs(policy: Gem4Policy, inputs: dict) -> dict:
    """The keyword arguments the policy hands its Gemma text model."""
    captured = {}
    handle = policy.language_model.register_forward_pre_hook(
        lambda _module, _args, kwargs: captured.update(kwargs), with_kwargs=True
    )
    with torch.no_grad():
        policy(**inputs)
    handle.remove()
    return captured


def test_inputs_land_in_the_documented_layout(policy):
    config = policy.config
    inputs = tiny_gem4_inputs(config)
    scene = []
    handle = policy.scene_projector.register_forward_hook(lambda _m, _i, out: scene.append(out))
    kwargs = _language_kwargs(policy, inputs)
    handle.remove()
    embeds, per_layer = kwargs["inputs_embeds"], kwargs["per_layer_inputs"]
    batch, soft, images, prompt, queries = 2, 2, config.num_image_tokens, config.prompt_max_len, 3
    assert images == 4
    assert embeds.shape == (batch, 1 + soft + images + prompt + images + 1 + queries + 1, config.hidden_size)

    def run(start: int, length: int) -> torch.Tensor:
        return torch.arange(start, start + length).expand(batch, -1)

    ids = torch.cat(
        [
            run(config.bos_token_id, 1),
            run(config.soft_prompt_token_start, soft),
            run(config.scene_token_start, images),
            inputs["input_ids"],
            run(config.wrist_token_start, images),
            run(config.proprio_token_id, 1),
            run(config.action_token_start, queries),
            run(config.eos_token_id, 1),
        ],
        dim=1,
    )
    with torch.no_grad():
        assert torch.equal(per_layer, policy.language_model.get_per_layer_inputs(ids))
        text = policy.language_model.embed_tokens(ids)
        domains = inputs["domain_id"]
        prompt_at = 1 + soft + images
        proprio_at = prompt_at + prompt + images
        action_at = proprio_at + 1
        assert torch.equal(embeds[:, 0], text[:, 0])
        assert torch.equal(embeds[:, -1], text[:, -1])
        assert torch.equal(embeds[:, prompt_at : prompt_at + prompt], text[:, prompt_at : prompt_at + prompt])
        soft_rows = policy.soft_prompts.weight[domains].view(batch, soft, config.hidden_size)
        assert torch.equal(embeds[:, 1 : 1 + soft], soft_rows)
        assert torch.equal(embeds[:, 1 + soft : prompt_at], scene[0])
        proprio = policy.proprio_projector(inputs["proprio"], domains)
        assert torch.equal(embeds[:, proprio_at], proprio)
        assert torch.equal(embeds[:, action_at : action_at + queries], policy.action_queries.expand(batch, -1, -1))


def test_wrist_mask_zeroes_only_the_masked_wrist_slot(policy):
    config = policy.config
    inputs = tiny_gem4_inputs(config)
    embeds = _language_kwargs(policy, {**inputs, "wrist_mask": torch.tensor([False, True])})["inputs_embeds"]
    start = 1 + config.num_soft_prompt_tokens + config.num_image_tokens + config.prompt_max_len
    wrist = slice(start, start + config.num_image_tokens)
    assert torch.count_nonzero(embeds[0, wrist]) == 0
    assert torch.count_nonzero(embeds[1, wrist]) > 0


def test_loss_is_l1_over_the_kept_steps(policy):
    inputs = tiny_gem4_inputs(policy.config)
    actions = tiny_gem4_actions(policy.config, batch=2)
    mask = torch.tensor([[True, False], [True, True]])
    with torch.no_grad():
        out = policy(**inputs, actions=actions, action_mask=mask)
        expected = (out.mean_actions - actions).abs()[mask].mean()
        torch.testing.assert_close(out.loss, expected)
        moved = actions.clone()
        moved[0, 1] += 100.0
        assert torch.equal(policy(**inputs, actions=moved, action_mask=mask).loss, out.loss)
        unmasked = policy(**inputs, actions=actions).loss
        torch.testing.assert_close(unmasked, (out.mean_actions - actions).abs().mean())
        assert out.mean_actions.shape == (2, policy.config.action_chunk_len, policy.config.total_action_dim)
        with pytest.raises(ValueError, match="must match the chunk"):
            policy(**inputs, actions=actions[..., :-1])


def test_a_sample_reads_only_its_own_domain_rows(policy):
    inputs = tiny_gem4_inputs(policy.config, domain_ids=(0, 2))
    tables = list(_per_domain_tables(policy).values())
    assert len(tables) == PER_DOMAIN_TABLES
    with torch.no_grad():
        before = policy(**inputs).mean_actions
        for table in tables:
            table[1] += 1.0
        assert torch.equal(policy(**inputs).mean_actions, before)
        for table in tables:
            table[2] += 1.0
        after = policy(**inputs).mean_actions
    assert torch.equal(after[0], before[0])
    assert not torch.allclose(after[1], before[1])


def test_resize_domains_keeps_existing_rows_bit_identical(policy):
    config = policy.config
    inputs = tiny_gem4_inputs(config)
    before = {name: tensor.clone() for name, tensor in policy.state_dict().items()}
    with torch.no_grad():
        actions_before = policy(**inputs).mean_actions
    policy.resize_domains(4)
    after = policy.state_dict()
    grown = sorted(name for name in before if after[name].shape != before[name].shape)
    assert grown == sorted(_per_domain_tables(policy)) and len(grown) == PER_DOMAIN_TABLES
    for name, old in before.items():
        if name in grown:
            assert after[name].shape[0] == 4 and torch.equal(after[name][:3], old), name
        else:
            assert torch.equal(after[name], old), name
    assert config.num_domains == 4
    for projector in (policy.scene_projector, policy.wrist_projector, policy.proprio_projector, policy.action_decoder):
        for linear in (projector.fc1, projector.fc2):
            assert torch.count_nonzero(linear.bias.weight[3]) == 0
            std = float(linear.fc.weight[3].detach().std())
            assert 0.75 * linear.init_std < std < 1.25 * linear.init_std, (std, linear.init_std)
    with torch.no_grad():
        assert torch.equal(policy(**inputs).mean_actions, actions_before)
        new_domain = policy(**tiny_gem4_inputs(config, domain_ids=(3,))).mean_actions
    assert torch.isfinite(new_domain).all()
    with pytest.raises(ValueError, match="grows only"):
        policy.resize_domains(4)


def test_sampled_log_probs_are_normal_densities_and_rescore_identically(policy):
    inputs = tiny_gem4_inputs(policy.config)
    with torch.no_grad():
        policy.action_distribution.log_std.copy_(torch.tensor([-1.0, 0.0, 0.5, -2.0, 0.3]))
        out = policy(**inputs, sample=True, generator=torch.Generator().manual_seed(3))
        normal = Normal(out.mean_actions, policy.action_distribution.log_std.exp())
        torch.testing.assert_close(out.log_probs, normal.log_prob(out.sampled_actions))
        rescored = policy(**inputs, actions=out.sampled_actions)
        torch.testing.assert_close(rescored.log_probs, out.log_probs)
        again = policy(**inputs, sample=True, generator=torch.Generator().manual_seed(3))
        assert torch.equal(again.sampled_actions, out.sampled_actions)
        mean_only = policy(**inputs)
    assert mean_only.sampled_actions is None and mean_only.log_probs is None and mean_only.loss is None
    assert torch.equal(mean_only.mean_actions, out.mean_actions)


def test_outputs_read_as_a_mapping_and_a_tuple(policy):
    """Trainers read ``outputs["loss"]`` and ``to_tuple()``, which see only fields the output was built with."""
    inputs = tiny_gem4_inputs(policy.config)
    with torch.no_grad():
        scored = policy(**inputs, actions=tiny_gem4_actions(policy.config, batch=2))
        sampled = policy(**inputs, sample=True, generator=torch.Generator().manual_seed(3))
    assert list(scored.keys()) == ["loss", "mean_actions", "log_probs", "action_log_std"]
    assert torch.equal(scored["loss"], scored.loss) and torch.equal(scored.to_tuple()[2], scored.log_probs)
    assert list(sampled.keys()) == ["mean_actions", "sampled_actions", "log_probs", "action_log_std"]
    assert torch.equal(sampled["sampled_actions"], sampled.sampled_actions)


def test_gaussian_matches_torch_normal_in_value_gradient_and_draws():
    torch.manual_seed(0)
    gaussian = StateIndependentGaussian(3)
    with torch.no_grad():
        gaussian.log_std.copy_(torch.tensor([-0.7, 0.2, 1.1]))
    mean = torch.randn(4, 5, 3, dtype=torch.float64, requires_grad=True)
    actions = torch.randn(4, 5, 3, dtype=torch.float64)
    log_probs = gaussian.log_prob(mean, actions)
    reference_std = gaussian.log_std.detach().clone().requires_grad_()
    reference_mean = mean.detach().float().requires_grad_()
    reference = Normal(reference_mean, reference_std.exp()).log_prob(actions.float())
    torch.testing.assert_close(log_probs, reference)
    log_probs.sum().backward()
    reference.sum().backward()
    torch.testing.assert_close(gaussian.log_std.grad, reference_std.grad)
    torch.testing.assert_close(mean.grad.float(), reference_mean.grad)
    draws, draw_log_probs = gaussian.sample(torch.zeros(200_000, 3, dtype=torch.bfloat16))
    assert draws.dtype == torch.float32 and draw_log_probs.shape == draws.shape
    torch.testing.assert_close(draws.std(dim=0), gaussian.log_std.detach().exp(), rtol=1e-2, atol=0)
    torch.testing.assert_close(draws.mean(dim=0), torch.zeros(3), rtol=0, atol=2e-2)


def test_a_draw_s_log_density_carries_a_gradient_to_the_mean():
    """Kept in the graph, the draw cancels the mean out of its own density, so a policy gradient would never reach it."""
    gaussian = StateIndependentGaussian(3)
    with torch.no_grad():
        gaussian.log_std.fill_(-1.0)
    mean = torch.zeros(4, 3, requires_grad=True)
    actions, log_probs = gaussian.sample(mean, generator=torch.Generator().manual_seed(0))
    assert not actions.requires_grad
    log_probs.sum().backward()
    torch.testing.assert_close(mean.grad, (actions - mean.detach()) / torch.exp(torch.tensor(-1.0)) ** 2)
    assert mean.grad.abs().min() > 0


def test_the_forward_returns_a_log_std_that_scores_samples_as_the_gaussian_does(policy):
    """``action_log_std`` is a tensor of its own, not the parameter, so a sharded forward can return it."""
    inputs = tiny_gem4_inputs(policy.config)
    sampled = policy(**inputs, sample=True, generator=torch.Generator().manual_seed(1))
    assert sampled.action_log_std.data_ptr() != policy.action_distribution.log_std.data_ptr()
    rescored = gaussian_log_density(sampled.sampled_actions, sampled.mean_actions, sampled.action_log_std)
    assert torch.equal(rescored, sampled.log_probs)
    rescored.sum().backward()
    assert policy.action_distribution.log_std.grad.abs().sum() > 0


def test_fp32_action_decoders_return_an_fp32_mean_from_a_bf16_policy_and_train_their_weights():
    torch.manual_seed(0)
    model = Gem4Policy(tiny_gem4_config(extra_action_dim=2)).to(torch.bfloat16).eval()
    inputs = {
        k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in tiny_gem4_inputs(model.config).items()
    }
    rounded = model(**inputs).mean_actions
    model.config.fp32_action_decoder = True
    exact = model(**inputs).mean_actions
    assert (rounded.dtype, exact.dtype) == (torch.bfloat16, torch.float32)
    assert not torch.equal(exact, exact.to(torch.bfloat16).float())
    assert torch.allclose(exact, rounded.float(), rtol=0.05, atol=0.05)
    exact.float().sum().backward()
    assert model.action_decoder.fc2.fc.weight.grad.abs().sum() > 0
    assert model.extra_action_decoder[-1].weight.grad.abs().sum() > 0


def test_training_mode_perturbs_the_head_input_and_eval_does_not(policy):
    inputs = tiny_gem4_inputs(policy.config)
    with torch.no_grad():
        first, second = policy(**inputs).mean_actions, policy(**inputs).mean_actions
        policy.train()
        noisy = policy(**inputs).mean_actions
    assert torch.equal(first, second)
    assert not torch.allclose(noisy, first)


def test_gradients_reach_the_used_rows_and_skip_the_token_identity_table(policy):
    policy.train()
    inputs = tiny_gem4_inputs(policy.config, domain_ids=(0, 0))
    out = policy(**inputs, actions=tiny_gem4_actions(policy.config, batch=2))
    (out.loss - out.log_probs.mean()).backward()
    rows = policy.scene_projector.fc1.fc.weight.grad
    assert torch.count_nonzero(rows[0]) > 0 and torch.count_nonzero(rows[1:]) == 0
    assert policy.action_distribution.log_std.grad is not None
    assert torch.count_nonzero(policy.action_queries.grad) > 0
    assert policy.language_model.embed_tokens_per_layer.weight.grad is None


def test_prompts_must_be_padded_to_the_configured_length(policy):
    inputs = tiny_gem4_inputs(policy.config)
    inputs["input_ids"] = inputs["input_ids"][:, :-1]
    with pytest.raises(ValueError, match="prompt_max_len"):
        policy(**inputs)


def test_save_and_reload_round_trip(policy, tmp_path):
    policy.resize_domains(4)
    policy.save_pretrained(tmp_path)
    reloaded = Gem4Policy.from_pretrained(tmp_path).eval()
    assert reloaded.config.num_domains == 4 and reloaded.config.extra_action_dim == 2
    assert reloaded.config.head_layer_indices == policy.config.head_layer_indices
    inputs = tiny_gem4_inputs(policy.config, domain_ids=(3, 1))
    with torch.no_grad():
        assert torch.equal(reloaded(**inputs).mean_actions, policy(**inputs).mean_actions)


def test_a_bf16_policy_reloads_at_the_precision_it_was_saved_from(policy, tmp_path):
    """RoPE's frequencies are non-persistent buffers, rebuilt in fp32 on load; the reload rounds them to bf16 again,
    as the release load does. The buffers carry the check: this policy's 21 positions are too few for fp32 frequencies
    to move its bf16 actions, while the release's 631 are not."""
    finalize_loaded_model(policy)
    policy = policy.to(torch.bfloat16)
    policy.save_pretrained(tmp_path)
    reloaded = load_saved_policy(tmp_path, dtype=torch.bfloat16).eval()
    buffers = dict(policy.named_buffers())
    for name, buffer in reloaded.named_buffers():
        assert buffer.dtype == buffers[name].dtype and torch.equal(buffer, buffers[name]), name
    inputs = tiny_gem4_inputs(policy.config)
    with torch.no_grad():
        assert torch.equal(reloaded(**inputs).mean_actions, policy(**inputs).mean_actions)


def test_the_robocasa_adapter_records_the_sample_a_constant_dimension_loses(tmp_path):
    """Denormalizing maps every sample of a dimension the demonstrations hold constant (q01 == q99, as PandaOmron's
    torso is in CloseFridge) to one value, so only the normalized sample the output keeps can be rescored."""
    torso = 10
    q01, q99 = [-1.0] * 12, [1.0] * 12
    q01[torso] = q99[torso] = 0.25
    adapter = Gem4RobotPolicy(
        "gem4:test",
        ImageStore(tmp_path),
        action_bounds=BoundsQ99(q01=tuple(q01), q99=tuple(q99), mask=PANDA_OMRON_ACTION_NORMALIZED),
        proprio_bounds=BoundsQ99(q01=(-1.0,) * 8, q99=(1.0,) * 8, mask=(True,) * 8),
    )
    sample = torch.randn(4, 12, generator=torch.Generator().manual_seed(0)).tolist()
    raw = {"actions": sample, "log_probs": [[-0.5] * 12] * 4}
    output = adapter.interpret(PreparedDecision("0" * 64, {}), raw, policy_version=3, sampling={"temperature": 1.0})
    assert len({row[torso] for row in output.action_chunk}) == 1
    assert output.policy_actions == tuple(map(tuple, sample))
    assert from_json_dict(PolicyOutput, json.loads(json.dumps(to_json_dict(output)))) == output


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
