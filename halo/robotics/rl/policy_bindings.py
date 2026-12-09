"""The combinations a robot-policy RL round trains: a policy's model, the action expert it decides through and the
simulator it acts in, each with the action distribution its update scores and the ``collect_rollouts.py`` policy that
samples it; and how a flow policy on native LIBERO loads for its update."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch import nn

from halo.robotics.policies.libero_policy import LiberoPolicyBase
from halo.robotics.policies.smolvla.libero import smolvla_numerics
from halo.robotics.policies.smolvla.release import load_smolvla_checkpoint, resolve_smolvla_checkpoint
from halo.robotics.rollouts.policy_loading import build_smolvla_libero_policy, build_smolvla_observations


@dataclass(frozen=True)
class RLPolicyBinding:
    """One trainable combination. ``policy``, ``action_expert``, ``environment`` and ``distribution`` take the values
    of the like-named ``RobotPolicyRLScriptArguments`` fields; ``collect_policy`` is ``collect_rollouts.py --policy``."""

    policy: str
    action_expert: str
    environment: str
    distribution: str
    collect_policy: str

    @property
    def key(self) -> tuple[str, str, str]:
        return self.policy, self.action_expert, self.environment


RL_POLICY_BINDINGS = (
    RLPolicyBinding("gem4", "regression_head", "robocasa", "gaussian", "gem4"),
    RLPolicyBinding("gem4", "regression_head", "libero", "gaussian", "gem4"),
    RLPolicyBinding("smolvla", "native_flow", "libero", "flow_sde", "smolvla"),
)


@dataclass(frozen=True)
class LiberoFlowLoading:
    """How a flow policy on native LIBERO loads for its Flow-SDE update, as its rollout worker loaded it:

    - ``load(model, *, device, dtype=None)`` returns the policy, at its stored dtypes unless ``dtype`` casts them, and
      the directory it loaded;
    - ``resolve(model)`` returns that directory without loading it;
    - ``numerics(policy, *, batch_size)`` is the ``inference`` record its worker writes at that batch size;
    - ``binding(model, policy, checkpoint, images, tensors)`` is the LIBERO binding whose digests and fingerprints a
      rollout from ``model`` recorded;
    - ``observations(policy, *, device)`` turns prepared payloads into the policy's observation tensors."""

    load: Callable[..., tuple[nn.Module, Path]]
    resolve: Callable[[str], Path]
    numerics: Callable[..., dict[str, Any]]
    binding: Callable[..., LiberoPolicyBase]
    observations: Callable[..., Callable[[list[dict[str, Any]]], Mapping[str, Any]]]


SMOLVLA_LIBERO_LOADING = LiberoFlowLoading(
    load=load_smolvla_checkpoint,
    resolve=resolve_smolvla_checkpoint,
    numerics=smolvla_numerics,
    binding=build_smolvla_libero_policy,
    observations=build_smolvla_observations,
)


# The native flow policies' loadings, by policy.
_NATIVE_FLOW_LOADINGS = {"smolvla": SMOLVLA_LIBERO_LOADING}


def resolve_flow_loading(binding: RLPolicyBinding) -> LiberoFlowLoading:
    """How the native flow policy ``binding`` trains loads for its update; raises for any other binding."""
    if binding.distribution != "flow_sde" or binding.action_expert != "native_flow":
        raise ValueError(f"{binding} trains no native flow policy, the bindings a LiberoFlowLoading loads")
    return _NATIVE_FLOW_LOADINGS[binding.policy]


def resolve_rl_binding(
    policy: str, *, action_expert: str | None = None, environment: str | None = None, distribution: str | None = None
) -> RLPolicyBinding:
    """The one binding of :data:`RL_POLICY_BINDINGS` that matches ``policy`` and every other setting given, None matching
    any. Raises when none matches or several do, naming the registered combinations."""
    asked = {"action_expert": action_expert, "environment": environment, "distribution": distribution}
    matches = [
        binding
        for binding in RL_POLICY_BINDINGS
        if binding.policy == policy and all(v is None or getattr(binding, k) == v for k, v in asked.items())
    ]
    if len(matches) == 1:
        return matches[0]
    registered = [f"{b.policy}/{b.action_expert}/{b.environment}/{b.distribution}" for b in RL_POLICY_BINDINGS]
    given = ", ".join(f"{k}={v}" for k, v in {"policy": policy, **asked}.items() if v is not None)
    if not matches:
        raise ValueError(
            f"no RL binding trains {given}: the registered policy/action_expert/environment/distribution are "
            f"{registered}. A combination trains once its RLPolicyBinding and update builder are registered"
        )
    raise ValueError(f"{given} matches {len(matches)} RL bindings of {registered}; set the fields that pick one")
