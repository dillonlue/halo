"""The simulator interface the server drives and the release it reports, independent of any one simulator so the
server's session logic is testable alone, the source digests a release names its code by, and the host a server
runs on."""

import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import socket
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from halo_simulator_server.protocol import EpisodeRequest


def source_digest(root: Path, pattern: str = "*.py") -> str:
    """sha256 over the files under ``root`` matching ``pattern``, each one's relative path, length and bytes in path
    order. Over Python files, the default, it is the revision of the code that runs, whether it was installed editable
    or from a wheel; over ``*``, the revision of a data tree. Raises ``NotADirectoryError`` when ``root`` is none, which
    would otherwise hash like an empty tree."""
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory, so it names no source or data tree to digest")
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob(pattern) if p.is_file()):
        data = path.read_bytes()
        digest.update(f"{path.relative_to(root).as_posix()}\0{len(data)}\0".encode() + data)
    return digest.hexdigest()


def distribution_source(name: str) -> dict[str, str]:
    """The installed distribution ``name``'s version and its revision: the commit of a git install, or the
    :func:`source_digest` of an editable install's package (imported as ``name``), whose version alone does not move
    with its checkout. Raises ``PackageNotFoundError`` when it is not installed."""
    distribution = importlib.metadata.distribution(name)
    source = {"version": distribution.version}
    direct_url = distribution.read_text("direct_url.json")
    origin = json.loads(direct_url) if direct_url else {}
    if commit := origin.get("vcs_info", {}).get("commit_id"):
        source["commit"] = commit
    elif origin.get("dir_info", {}).get("editable"):
        package = importlib.util.find_spec(name)
        if package is None or package.origin is None or package.submodule_search_locations is None:
            raise importlib.metadata.PackageNotFoundError(
                f"{name} is installed editable but imports no package {name}"
            )
        source["source_sha256"] = source_digest(Path(package.origin).parent)
    return source


def server_identity() -> dict[str, dict[str, str]]:
    """This package's entry in a backend's release identity: the :func:`source_digest` of the server code it runs."""
    return {"halo-simulator-server": {"source_sha256": source_digest(Path(__file__).parent)}}


def get_simulator_host(cpuinfo: Path = Path("/proc/cpuinfo")) -> dict[str, str]:
    """The host a server runs on: its hostname and CPU model (``model name`` in ``cpuinfo``, else the machine
    architecture). Settle-step physics can differ in its last bits between CPU types, so a start's settled state is
    comparable only between sessions on one host; the release identity leaves the host out, so a cohort stays
    portable across hosts."""
    models = [
        line.split(":", 1)[1].strip()
        for line in (cpuinfo.read_text().splitlines() if cpuinfo.exists() else [])
        if line.startswith("model name")
    ]
    return {"hostname": socket.gethostname(), "cpu": models[0] if models else platform.machine()}


@dataclass(frozen=True)
class SimulatorRelease:
    """What a server runs, reported before any episode: ``identity`` names each package of the simulator with its
    version and revision, and ``native_horizons`` holds every task's step budget from the simulator's own registry."""

    identity: dict[str, dict[str, str]]
    native_horizons: dict[str, int]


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

    def replay(
        self, model_xml: str, scene: dict[str, Any], states: np.ndarray, actions: np.ndarray, tolerance: float
    ) -> dict[str, Any]:
        """Checks a recorded episode: whether its last recorded state passes the native success check, and how far an
        open-loop replay of its actions from its first state drifts from the recorded states and whether it succeeds.
        Contact dynamics make open-loop drift normal; the recorded final state is the strict check. A backend whose
        ``ServerBackend.serves_replay`` is set overrides it; the server asks no other."""
        raise NotImplementedError(f"{type(self).__name__} replays no recorded episodes")

    @abstractmethod
    def close(self) -> None: ...
