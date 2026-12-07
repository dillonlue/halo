"""PandaOmron as a GEM-4-VLA domain: its 12-D action comes out in RoboCasa's env order with the arm's 7 dimensions from
the arm decoder, and its 16-D state cuts to LIBERO's 8-D proprio with robosuite's quaternion to axis-angle."""

import math

import pytest
import torch

from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.robocasa import (
    PANDA_OMRON_ACTION_NORMALIZED,
    PANDA_OMRON_EXTRA_ACTION_DIM,
    ROBOCASA_DOMAIN_ID,
    ROBOCASA_NUM_DOMAINS,
    panda_omron_proprio,
    quat_to_axis_angle,
)
from halo.robotics.robocasa import PANDA_OMRON_ACTION_SPEC
from tests.common.gem4_policy import tiny_gem4_config, tiny_gem4_inputs

ARM_ACTION_DIM = 7


def _robosuite_quat2axisangle(quat: list[float]) -> list[float]:
    """robosuite.utils.transform_utils.quat2axisangle, transcribed."""
    w = min(1.0, max(-1.0, quat[3]))
    den = math.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return [0.0, 0.0, 0.0]
    return [q * 2.0 * math.acos(w) / den for q in quat[:3]]


def test_quat_to_axis_angle_matches_robosuite():
    generator = torch.Generator().manual_seed(0)
    quats = torch.nn.functional.normalize(torch.randn(32, 4, generator=generator, dtype=torch.float64), dim=-1)
    quats = torch.cat([quats, torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0 + 1e-9]], dtype=torch.float64)])
    expected = torch.tensor([_robosuite_quat2axisangle(q.tolist()) for q in quats], dtype=torch.float64)
    torch.testing.assert_close(quat_to_axis_angle(quats), expected)
    half = math.sqrt(0.5)
    torch.testing.assert_close(
        quat_to_axis_angle(torch.tensor([0.0, 0.0, half, half])), torch.tensor([0, 0, math.pi / 2])
    )


def test_panda_omron_proprio_is_libero_shaped():
    state = torch.arange(16, dtype=torch.float64).repeat(3, 1)
    rotation = torch.tensor([0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)], dtype=torch.float64)
    state[:, 10:14] = rotation
    proprio = panda_omron_proprio(state)
    assert proprio.shape == (3, 8)
    assert torch.equal(proprio[:, :3], state[:, 7:10])
    torch.testing.assert_close(proprio[:, 3:6], quat_to_axis_angle(rotation).expand(3, -1))
    assert torch.equal(proprio[:, 6:], state[:, 14:16])
    with pytest.raises(ValueError, match="16-D"):
        panda_omron_proprio(state[:, :15])


def test_the_action_layout_constants_agree():
    assert PANDA_OMRON_ACTION_SPEC.dim == ARM_ACTION_DIM + PANDA_OMRON_EXTRA_ACTION_DIM
    assert len(PANDA_OMRON_ACTION_NORMALIZED) == PANDA_OMRON_ACTION_SPEC.dim
    assert [i for i, kept in enumerate(PANDA_OMRON_ACTION_NORMALIZED) if not kept] == [6, 11]
    assert ROBOCASA_NUM_DOMAINS == ROBOCASA_DOMAIN_ID + 1


def test_arm_dimensions_come_from_the_arm_decoder_and_the_rest_from_the_extra_decoder():
    torch.manual_seed(0)
    config = tiny_gem4_config(action_dim=ARM_ACTION_DIM, extra_action_dim=PANDA_OMRON_EXTRA_ACTION_DIM)
    policy = Gem4Policy(config).eval()
    policy.resize_domains(config.num_domains + 1)
    inputs = tiny_gem4_inputs(config, domain_ids=(config.num_domains - 1, 0))
    with torch.no_grad():
        before = policy(**inputs).mean_actions
        assert before.shape == (2, config.action_chunk_len, PANDA_OMRON_ACTION_SPEC.dim)
        policy.extra_action_decoder[-1].bias += 1.0
        after_extra = policy(**inputs).mean_actions
        policy.action_decoder.fc2.bias.weight += 1.0
        after_arm = policy(**inputs).mean_actions
    assert torch.equal(after_extra[..., :ARM_ACTION_DIM], before[..., :ARM_ACTION_DIM])
    torch.testing.assert_close(after_extra[..., ARM_ACTION_DIM:], before[..., ARM_ACTION_DIM:] + 1.0)
    torch.testing.assert_close(after_arm[..., :ARM_ACTION_DIM], before[..., :ARM_ACTION_DIM] + 1.0)
    assert torch.equal(after_arm[..., ARM_ACTION_DIM:], after_extra[..., ARM_ACTION_DIM:])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
