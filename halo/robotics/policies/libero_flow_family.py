"""What one family of flow-expert policies brings to native LIBERO, so one SFT path trains and one rollout path samples
every family: a fresh policy over its backbone, the observation tensors its worker and its training rows are built
with, its action targets, its saved expert and the record naming the family, and its binding."""

import inspect
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import torch

from halo.robotics.artifacts import ImageStore, TensorStore, TrajectoryStore
from halo.robotics.libero import LIBERO_ACTION_SPEC
from halo.robotics.policies.demonstrated_decisions import ActionWindow
from halo.robotics.policies.flow_expert.checkpoints import FLOW_EXPERT_RECORD_FILE
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.model import FlowExpertPolicy
from halo.robotics.policies.libero_policy import LiberoFlowPolicyBase, build_libero_window_rows
from halo.robotics.schema import RobotTrajectory


@dataclass(frozen=True)
class LiberoFlowWindowCollator:
    """Stacks rows of :func:`~halo.robotics.policies.libero_policy.build_libero_window_rows` into a flow-expert
    policy's forward inputs: ``build_observations(rows)``, the builder its rollout worker runs, the ``actions`` as
    ``normalize_actions`` maps them to the expert's targets, and their ``target_mask``."""

    build_observations: Callable[[Sequence[Mapping[str, Any]]], dict[str, torch.Tensor]]
    normalize_actions: Callable[[torch.Tensor], torch.Tensor]

    def __call__(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        actions = torch.tensor([row["actions"] for row in rows], dtype=torch.float32)
        return {
            **self.build_observations(rows),
            "actions": self.normalize_actions(actions),
            "target_mask": torch.tensor([row["target_mask"] for row in rows], dtype=torch.bool),
        }


class LiberoFlowFamilyBase(ABC):
    """One family of flow-expert policies on native LIBERO: ``name`` selects it for training, ``record_format`` is the
    ``format`` of the :data:`FLOW_EXPERT_RECORD_FILE` its saved experts carry, ``binding_class`` is the policy class
    its rollouts bind to and its demonstration windows are cut for, and ``expert_config_class`` configures its expert.
    ``saves_trained_backbone`` says whether :meth:`save_updated_expert` saves an update that trained the backbone.
    ``model`` names a saved expert as a run gives it."""

    name: ClassVar[str]
    record_format: ClassVar[str]
    binding_class: ClassVar[type[LiberoFlowPolicyBase]]
    expert_config_class: ClassVar[type[FlowExpertConfig]]
    saves_trained_backbone: ClassVar[bool]

    @abstractmethod
    def build_policy(
        self,
        model_name: str,
        expert_config: FlowExpertConfig,
        *,
        revision: str | None,
        attn_implementation: str | None,
        dtype: torch.dtype,
        device: str | torch.device,
        demonstrations: Iterable[RobotTrajectory],
    ) -> FlowExpertPolicy:
        """A fresh expert of ``expert_config`` over the backbone ``model_name`` names at ``revision``, loaded at
        ``dtype`` under ``attn_implementation`` on ``device`` and frozen; a family normalizing with the statistics of
        its training data reads them from ``demonstrations``, the train split's trajectories."""

    @abstractmethod
    def observations(
        self, policy: FlowExpertPolicy, *, device: str | torch.device
    ) -> Callable[[Sequence[Mapping[str, Any]]], dict[str, torch.Tensor]]:
        """The builder of the policy's observation tensors on ``device`` from rows holding the binding's payload, the
        one its rollout worker, its rescoring collator and its training collator run."""

    @abstractmethod
    def action_normalizer(self, policy: FlowExpertPolicy) -> Callable[[torch.Tensor], torch.Tensor]:
        """The map of LIBERO's demonstrated actions ``[..., 7]`` to the expert's fp32 targets."""

    @abstractmethod
    def processing_class(self, policy: FlowExpertPolicy) -> Any:
        """What the trainer saves beside its checkpoints as the policy's processing class."""

    @abstractmethod
    def save_expert(
        self, policy: FlowExpertPolicy, directory: str | Path, *, model_name: str, model_revision: str | None
    ) -> Path:
        """COLLECTIVE under an FSDP2 wrap. Writes the trained expert, with its record, into ``directory`` and returns
        it; ``model_name`` and ``model_revision`` are what the backbone was loaded from, and it stays as loaded."""

    def resolve(self, model: str | Path) -> Path:
        """The directory ``model`` names, holding an expert of this family, without loading it; raises when its record
        is another family's."""
        record_format = read_flow_expert_format(model)
        if record_format != self.record_format:
            raise ValueError(f"{model} holds a {record_format!r} flow expert, not a {self.record_format} one")
        return Path(model)

    @abstractmethod
    def backbone_source(self, checkpoint_dir: str | Path) -> tuple[str, str | None]:
        """The name and revision the backbone of the expert in ``checkpoint_dir`` loads from, read from its record."""

    @abstractmethod
    def backbone_model_type(self, checkpoint_dir: str | Path) -> str:
        """The ``model_type`` of the backbone the expert in ``checkpoint_dir`` sits on, read without loading it."""

    def save_updated_expert(
        self, policy: FlowExpertPolicy, directory: str | Path, *, parent: Path, backbone_trained: bool
    ) -> Path:
        """COLLECTIVE under an FSDP2 wrap. Writes ``policy``, an update of the expert saved in ``parent``, into
        ``directory`` as the next round loads it, and returns it: here through :meth:`save_expert` over the backbone
        :meth:`backbone_source` reads from ``parent``. Raises when ``backbone_trained``, any backbone parameter having
        trained, which a family whose ``saves_trained_backbone`` is False cannot save."""
        if backbone_trained:
            raise ValueError(
                f"the {self.name!r} flow family saves its expert over the backbone as loaded, and this update trained "
                "the backbone, which no round could load back: train trainable_scope: action_expert"
            )
        model_name, model_revision = self.backbone_source(parent)
        return self.save_expert(policy, directory, model_name=model_name, model_revision=model_revision)

    @abstractmethod
    def load(
        self, model: str | Path, *, device: str | torch.device, dtype: torch.dtype | None = None
    ) -> tuple[FlowExpertPolicy, Path]:
        """The expert ``model`` names, over the backbone its record names, in eval mode on ``device``, and its
        directory. Every weight loads at the dtype it was saved in unless ``dtype`` casts them all."""

    @abstractmethod
    def binding(
        self,
        model: str | Path,
        policy: FlowExpertPolicy,
        checkpoint_dir: Path,
        images: ImageStore,
        tensors: TensorStore,
    ) -> LiberoFlowPolicyBase:
        """The ``binding_class`` of ``policy``, loaded from ``checkpoint_dir`` as ``model`` named it, recording each
        decision's path in ``tensors``; its fingerprints and decision digests are those a rollout of ``model``
        recorded."""

    @abstractmethod
    def numerics(self, policy: FlowExpertPolicy, *, batch_size: int) -> dict[str, Any]:
        """How a forward on ``batch_size`` rows computes a decision, as every rollout's inference provenance records
        it."""

    def load_warm_start_expert(self, policy: FlowExpertPolicy, init_expert: str | Path) -> FlowExpertPolicy:
        """``policy`` with every weight outside its backbone taken from the expert saved in ``init_expert``. Raises
        here, for a family that starts its expert fresh; a family that warm-starts one overrides it."""
        raise ValueError(
            f"the {self.name!r} flow family starts its expert fresh, from no saved one: unset init_expert"
        )

    def window_rows(
        self, policy: FlowExpertPolicy, store: TrajectoryStore, windows: Sequence[ActionWindow], *, stride: int
    ) -> list[dict[str, Any]]:
        """The training rows, which :meth:`collator` stacks, of the demonstration ``windows`` of ``store``, every step's
        of each demonstration in step order: here one per ``stride``-th step, in order, :func:`build_libero_window_rows`'
        payload of the window's decision with its recorded actions."""
        return build_libero_window_rows(
            store.images, [window for window in windows if window.step_index % stride == 0]
        )

    def collator(self, policy: FlowExpertPolicy) -> LiberoFlowWindowCollator:
        """The training collator of ``policy``, building observations on the CPU as the worker builds them."""
        return LiberoFlowWindowCollator(self.observations(policy, device="cpu"), self.action_normalizer(policy))


def build_libero_flow_expert_config(
    config_class: type[FlowExpertConfig], sizes: Mapping[str, int], **settings: Any
) -> FlowExpertConfig:
    """``config_class`` at LIBERO's action width with ``sizes`` and ``settings`` set. Raises on a size that is not one
    of its int fields, or a setting that is none of its fields, which a config would otherwise keep as an unused
    attribute."""
    fields = {
        name: hint
        for klass in config_class.__mro__
        if isinstance(klass, type) and issubclass(klass, FlowExpertConfig)
        for name, hint in inspect.get_annotations(klass).items()
    }
    settable = sorted(name for name, hint in fields.items() if hint is int and name != "action_dim")
    unknown = sorted(set(sizes) - set(settable))
    if unknown:
        raise ValueError(f"flow_expert sets {config_class.__name__}'s sizes {settable}, got {unknown}")
    undeclared = sorted(set(settings) - set(fields))
    if undeclared:
        raise ValueError(f"{config_class.__name__} has no field {undeclared}; this flow family's expert takes none")
    return config_class(**sizes, **settings, action_dim=LIBERO_ACTION_SPEC.dim)


def read_flow_expert_format(directory: str | Path) -> str:
    """The ``format`` of the record a saved flow expert carries; raises when ``directory`` holds none."""
    path = Path(directory) / FLOW_EXPERT_RECORD_FILE
    if not path.is_file():
        raise ValueError(f"{directory} holds no {FLOW_EXPERT_RECORD_FILE}, so it is no saved flow expert")
    return json.loads(path.read_text()).get("format")
