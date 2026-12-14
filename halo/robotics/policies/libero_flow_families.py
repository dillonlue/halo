"""Every family of flow-expert policies trained and sampled on native LIBERO, by the name a training run selects and by
the record format a saved expert carries."""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertConfig
from halo.robotics.policies.gem4.flow_libero import Gem4LiberoFlowFamily
from halo.robotics.policies.libero_flow_family import LiberoFlowFamilyBase, read_flow_expert_format
from halo.robotics.policies.vlm_conditioning.command_libero import VlmCommandLiberoFlowFamily
from halo.robotics.policies.vlm_conditioning.libero import VlmLiberoFlowFamily

LIBERO_FLOW_FAMILIES: Mapping[str, LiberoFlowFamilyBase] = MappingProxyType(
    {family.name: family for family in (VlmLiberoFlowFamily(), VlmCommandLiberoFlowFamily(), Gem4LiberoFlowFamily())}
)


def require_libero_flow_family(name: str) -> LiberoFlowFamilyBase:
    """The family ``name`` selects; raises for a name no family has."""
    if name not in LIBERO_FLOW_FAMILIES:
        raise ValueError(
            f"no LIBERO flow family is named {name!r}; LIBERO_FLOW_FAMILIES holds {sorted(LIBERO_FLOW_FAMILIES)}"
        )
    return LIBERO_FLOW_FAMILIES[name]


def is_command_flow_family(family: LiberoFlowFamilyBase) -> bool:
    """Whether ``family``'s policies write a command span before their flow expert acts."""
    return issubclass(family.expert_config_class, CommandFlowExpertConfig)


def supports_warm_start(family: LiberoFlowFamilyBase) -> bool:
    """Whether ``family`` starts its expert from a saved one (``load_warm_start_expert``) instead of fresh."""
    return type(family).load_warm_start_expert is not LiberoFlowFamilyBase.load_warm_start_expert


def resolve_libero_flow_family(directory: str | Path) -> LiberoFlowFamilyBase:
    """The family of the expert saved in ``directory``, by its record's format; raises for a format no family
    writes."""
    record_format = read_flow_expert_format(directory)
    families = [family for family in LIBERO_FLOW_FAMILIES.values() if family.record_format == record_format]
    if not families:
        raise ValueError(
            f"{directory} holds a {record_format!r} flow expert; the LIBERO flow families write "
            f"{sorted(family.record_format for family in LIBERO_FLOW_FAMILIES.values())}"
        )
    return families[0]
