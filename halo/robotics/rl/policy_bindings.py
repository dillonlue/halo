"""The combinations a robot-policy RL round trains: a policy's model, the action expert it decides through and the
simulator it acts in, each with the action distribution its update scores and the ``collect_rollouts.py`` policy that
samples it; and how a flow policy on native LIBERO loads for its update."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from torch import nn

from halo.robotics.policies.libero_flow_families import require_libero_flow_family
from halo.robotics.policies.libero_policy import LiberoPolicyBase
from halo.robotics.policies.smolvla.libero import smolvla_numerics
from halo.robotics.policies.smolvla.release import load_smolvla_checkpoint, resolve_smolvla_checkpoint
from halo.robotics.rollouts.policy_loading import build_smolvla_libero_policy, build_smolvla_observations


@dataclass(frozen=True)
class RLPolicyBinding:
    """One trainable combination. ``policy``, ``action_expert``, ``environment`` and ``distribution`` take the values
    of the like-named ``RobotPolicyRLScriptArguments`` fields; ``collect_policy`` is ``collect_rollouts.py --policy``;
    a flow expert's ``flow_family`` names the ``LIBERO_FLOW_FAMILIES`` entry that loads, binds and saves it, and
    ``backbone_model_type`` the backbone ``policy`` names, which the expert a run loads must sit on."""

    policy: str
    action_expert: str
    environment: str
    distribution: str
    collect_policy: str
    flow_family: str | None = None
    backbone_model_type: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return self.policy, self.action_expert, self.environment

    @property
    def is_flow(self) -> bool:
        """Whether its policy is a flow policy, one a flow family or a native flow loading loads, whose decisions
        sample a Flow-SDE path, alone or under a command span, from seeded noise."""
        return self.flow_family is not None or self.policy in _NATIVE_FLOW_LOADINGS


RL_POLICY_BINDINGS = (
    RLPolicyBinding("gem4", "regression_head", "robocasa", "gaussian", "gem4"),
    RLPolicyBinding("gem4", "regression_head", "libero", "gaussian", "gem4"),
    RLPolicyBinding("smolvla", "native_flow", "libero", "flow_sde", "smolvla"),
    RLPolicyBinding("ministral", "flow_expert", "libero", "flow_sde", "flow_expert", "vlm", "mistral3"),
    RLPolicyBinding("neso", "flow_expert", "libero", "flow_sde", "flow_expert", "vlm", "qwen3_5"),
    RLPolicyBinding("gem4", "flow_expert", "libero", "flow_sde", "flow_expert", "gem4", "gem4_vla"),
    RLPolicyBinding(
        "ministral",
        "command_flow_expert",
        "libero",
        "command_flow_sde",
        "command_flow_expert",
        "vlm_command",
        "mistral3",
    ),
    RLPolicyBinding(
        "neso", "command_flow_expert", "libero", "command_flow_sde", "command_flow_expert", "vlm_command", "qwen3_5"
    ),
)


class LiberoFlowLoading(Protocol):
    """How a flow policy on native LIBERO loads for its Flow-SDE update, as its rollout worker loaded it. A
    ``LiberoFlowFamilyBase`` implements it, and so does SmolVLA's ``SMOLVLA_LIBERO_LOADING``."""

    def load(self, model: str, *, device: str, dtype=None) -> tuple[nn.Module, Path]:
        """The policy, at its stored dtypes unless ``dtype`` casts them, and the directory it loaded."""

    def resolve(self, model: str) -> Path:
        """That directory, without loading it."""

    def numerics(self, policy: nn.Module, *, batch_size: int) -> dict[str, Any]:
        """The ``inference`` record its worker writes at ``batch_size``."""

    def binding(self, model: str, policy: nn.Module, checkpoint: Path, images, tensors) -> LiberoPolicyBase:
        """The LIBERO binding whose digests and fingerprints a rollout from ``model`` recorded."""

    def observations(self, policy: nn.Module, *, device: str) -> Callable[[list[dict[str, Any]]], Mapping[str, Any]]:
        """What turns prepared payloads into the policy's observation tensors."""


@dataclass(frozen=True)
class _FunctionLoading:
    """A :class:`LiberoFlowLoading` made of a native policy's own functions."""

    load: Callable[..., tuple[nn.Module, Path]]
    resolve: Callable[[str], Path]
    numerics: Callable[..., dict[str, Any]]
    binding: Callable[..., LiberoPolicyBase]
    observations: Callable[..., Callable[[list[dict[str, Any]]], Mapping[str, Any]]]


SMOLVLA_LIBERO_LOADING: LiberoFlowLoading = _FunctionLoading(
    load=load_smolvla_checkpoint,
    resolve=resolve_smolvla_checkpoint,
    numerics=smolvla_numerics,
    binding=build_smolvla_libero_policy,
    observations=build_smolvla_observations,
)


# The native flow policies' loadings, by policy.
_NATIVE_FLOW_LOADINGS = {"smolvla": SMOLVLA_LIBERO_LOADING}


def resolve_flow_loading(binding: RLPolicyBinding) -> LiberoFlowLoading:
    """How the flow policy ``binding`` trains loads for its update: its flow family's, or a native policy's own;
    raises for a binding of another distribution."""
    if not binding.is_flow:
        raise ValueError(f"{binding} trains no flow policy, the bindings a LiberoFlowLoading loads")
    if binding.flow_family is not None:
        return require_libero_flow_family(binding.flow_family)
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
