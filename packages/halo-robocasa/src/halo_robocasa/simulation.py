"""The simulator interface the server drives, independent of RoboCasa so the server's session logic is testable alone."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from halo_robocasa.protocol import EpisodeRequest


@dataclass(frozen=True)
class StartResult:
    observation: dict[str, Any]
    scene: dict[str, Any]
    initial_state: np.ndarray


@dataclass(frozen=True)
class StepOutcome:
    """After one executed action: the next observation, the simulator's own success check and its native reward."""

    observation: dict[str, Any]
    success: bool
    native_reward: float


class SimulatorBase(ABC):
    """One simulator instance. The server calls it from one session at a time; reuse across episodes is allowed when
    :attr:`simulator_key` matches the next request's. The action space attributes hold once :meth:`start` returned."""

    simulator_key: tuple[Any, ...]
    action_dim: int
    action_low: np.ndarray
    action_high: np.ndarray
    control_frequency_hz: float
    action_parts: tuple[str, ...]

    @abstractmethod
    def start(self, request: EpisodeRequest) -> StartResult: ...

    @abstractmethod
    def step(self, action: np.ndarray) -> StepOutcome: ...

    @abstractmethod
    def snapshot(self) -> np.ndarray: ...

    @abstractmethod
    def restore(self, state: np.ndarray, step_index: int) -> dict[str, Any]: ...

    @abstractmethod
    def privileged(self) -> dict[str, Any]: ...

    @abstractmethod
    def finish_episode(self) -> str | None:
        """Ends the current episode and returns the path of its video, if one was recorded."""

    @abstractmethod
    def replay(
        self, model_xml: str, scene: dict[str, Any], states: np.ndarray, actions: np.ndarray, tolerance: float
    ) -> dict[str, Any]:
        """Checks a recorded episode: whether its last recorded state passes the native success check, and how far an
        open-loop replay of its actions from its first state drifts from the recorded states and whether it succeeds.
        Contact dynamics make open-loop drift normal; the recorded final state is the strict check."""

    @abstractmethod
    def close(self) -> None: ...
