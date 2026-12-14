"""The Flow-SDE schedule: its grid and diffusion scales against hand-computed values, the endpoint rules that keep every
step's std finite and positive, the settings it refuses, and a fingerprint that names exactly its fields."""

import hashlib
import math

import pytest

from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule


def test_uniform_grid_runs_from_noise_toward_the_action():
    schedule = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
    assert schedule.start_times == (1.0, 0.75, 0.5, 0.25)
    assert schedule.step_size == 0.25


def test_diffusion_scales_match_hand_computed_values():
    sqrt_tau = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=4)
    assert sqrt_tau.diffusion_scales == pytest.approx((0.4, 0.4 * math.sqrt(0.75), 0.4 * math.sqrt(0.5), 0.2))
    # τ = 1 divides by 1 - τ_1 = 0.25; the rest by 1 - τ_k.
    sqrt_odds = FlowSdeSchedule(kind="sqrt_odds", scale=0.5, num_steps=4)
    assert sqrt_odds.diffusion_scales == pytest.approx((1.0, 0.5 * math.sqrt(3.0), 0.5, 0.5 / math.sqrt(3.0)))
    assert FlowSdeSchedule(kind="zero", scale=0.0, num_steps=3).diffusion_scales == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("num_steps", [2, 3, 4, 10, 50])
def test_sqrt_odds_endpoint_stds_are_finite_and_match_the_reference_rule(num_steps):
    scale = 0.5
    schedule = FlowSdeSchedule(kind="sqrt_odds", scale=scale, num_steps=num_steps)
    stds = [g * math.sqrt(schedule.step_size) for g in schedule.diffusion_scales]
    assert all(math.isfinite(std) and std > 0 for std in stds)
    assert stds[0] == pytest.approx(scale, rel=1e-12)
    assert stds[-1] == pytest.approx(scale / math.sqrt(num_steps * (num_steps - 1)), rel=1e-9)


@pytest.mark.parametrize("num_steps", [1, 2, 10, 50])
def test_sqrt_tau_stds_are_finite_and_positive_at_both_ends(num_steps):
    schedule = FlowSdeSchedule(kind="sqrt_tau", scale=0.4, num_steps=num_steps)
    stds = [g * math.sqrt(schedule.step_size) for g in schedule.diffusion_scales]
    assert all(math.isfinite(std) and std > 0 for std in stds)
    assert stds[0] == pytest.approx(0.4 / math.sqrt(num_steps))
    assert stds[-1] == pytest.approx(0.4 / num_steps, rel=1e-9)


@pytest.mark.parametrize(
    "settings, match",
    [
        ({"kind": "gaussian"}, "is not one of"),
        ({"num_steps": 0}, "positive int"),
        ({"num_steps": True}, "positive int"),
        ({"num_steps": 10.0}, "positive int"),
        ({"scale": math.nan}, "finite number"),
        ({"scale": math.inf}, "finite number"),
        ({"kind": "zero"}, "takes scale 0.0"),
        ({"kind": "sqrt_tau", "scale": 0.0}, "needs scale > 0"),
        ({"kind": "sqrt_odds", "scale": -0.5}, "needs scale > 0"),
        ({"kind": "sqrt_odds", "scale": 0.5, "num_steps": 1}, "num_steps >= 2"),
    ],
)
def test_schedule_refuses_settings_it_cannot_sample(settings, match):
    with pytest.raises(ValueError, match=match):
        FlowSdeSchedule(**settings)


def test_fingerprint_hashes_the_convention_tag_and_canonical_fields():
    canonical = b'halo-flow-sde/1\n{"kind":"sqrt_tau","num_steps":10,"scale":0.4}'
    assert FlowSdeSchedule().fingerprint == hashlib.sha256(canonical).hexdigest()


def test_fingerprint_changes_with_every_field_and_survives_a_round_trip():
    base = FlowSdeSchedule(kind="sqrt_odds", scale=0.5, num_steps=4)
    variants = [
        FlowSdeSchedule(kind="sqrt_tau", scale=0.5, num_steps=4),
        FlowSdeSchedule(kind="sqrt_odds", scale=0.5000001, num_steps=4),
        FlowSdeSchedule(kind="sqrt_odds", scale=0.5, num_steps=5),
    ]
    assert len({base.fingerprint, *(variant.fingerprint for variant in variants)}) == 4
    rebuilt = FlowSdeSchedule(**base.to_json_dict())
    assert rebuilt == base and rebuilt.fingerprint == base.fingerprint
    assert FlowSdeSchedule(kind="sqrt_tau", scale=1, num_steps=4).fingerprint == (
        FlowSdeSchedule(kind="sqrt_tau", scale=1.0, num_steps=4).fingerprint
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
