"""The RL bindings: each combination a robot-policy RL run selects, resolved from the fields a recipe sets."""

from typing import get_args

import pytest

from halo.configs.robotics import (
    RobotActionDistribution,
    RobotActionExpert,
    RobotPolicyRLScriptArguments,
    RobotRLEnvironment,
    RobotRLPolicy,
)
from halo.robotics.rl.policy_bindings import RL_POLICY_BINDINGS, resolve_rl_binding

# The binding fields and the script-argument Literal each takes its values from.
_FIELD_CHOICES = {
    "policy": RobotRLPolicy,
    "action_expert": RobotActionExpert,
    "environment": RobotRLEnvironment,
    "distribution": RobotActionDistribution,
}


def test_every_binding_takes_values_the_script_arguments_accept_and_is_keyed_once():
    for binding in RL_POLICY_BINDINGS:
        for name, choices in _FIELD_CHOICES.items():
            assert getattr(binding, name) in get_args(choices), (binding, name)
    assert len({binding.key for binding in RL_POLICY_BINDINGS}) == len(RL_POLICY_BINDINGS)


def test_a_policy_s_one_binding_fills_every_unset_field():
    assert resolve_rl_binding("smolvla").key == ("smolvla", "native_flow", "libero")
    assert resolve_rl_binding("smolvla").distribution == "flow_sde"
    assert resolve_rl_binding("gem4", environment="robocasa") == resolve_rl_binding(
        "gem4", action_expert="regression_head", environment="robocasa", distribution="gaussian"
    )
    assert resolve_rl_binding("gem4", action_expert="regression_head", environment="libero").distribution == "gaussian"
    assert resolve_rl_binding("gem4", action_expert="flow_expert").distribution == "flow_sde"
    assert resolve_rl_binding(RobotPolicyRLScriptArguments.policy, environment="robocasa").policy == "gem4"


@pytest.mark.parametrize(
    ("policy", "settings", "match"),
    [
        ("ministral", {"action_expert": "native_flow"}, "no RL binding trains policy=ministral"),
        ("smolvla", {"action_expert": "flow_expert"}, "action_expert=flow_expert"),
        ("smolvla", {"environment": "robocasa"}, "environment=robocasa"),
        ("smolvla", {"distribution": "gaussian"}, "distribution=gaussian"),
    ],
    ids=["unbound-expert-of-model", "other-expert", "other-simulator", "other-distribution"],
)
def test_a_combination_no_binding_trains_is_refused_naming_the_registered_ones(policy, settings, match):
    with pytest.raises(ValueError, match=match) as raised:
        resolve_rl_binding(policy, **settings)
    assert "smolvla/native_flow/libero/flow_sde" in str(raised.value)


def test_a_policy_of_several_bindings_needs_the_fields_that_pick_one():
    """GEM-4's regression head trains on RoboCasa and on native LIBERO, and its flow expert on native LIBERO, so its
    action expert and environment pick one."""
    with pytest.raises(ValueError, match="policy=gem4 matches 3 RL bindings"):
        resolve_rl_binding("gem4")
    with pytest.raises(ValueError, match="policy=gem4, environment=libero matches 2 RL bindings"):
        resolve_rl_binding("gem4", environment="libero")
    picked = resolve_rl_binding("gem4", action_expert="regression_head", environment="libero")
    assert picked.key == ("gem4", "regression_head", "libero")


def test_the_script_arguments_refuse_a_value_outside_their_choices():
    with pytest.raises(ValueError, match="action_expert 'diffusion_head' is not one of"):
        RobotPolicyRLScriptArguments(action_expert="diffusion_head")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
