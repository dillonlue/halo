"""The fake simulator servers of the backend packages, in processes of their own: worker launches for a pool, a
running server's URL, and each package's committed wire fixtures. A fake's flags are its own, documented in the
``serve_fake.py`` beside it. :class:`FakeBackend` pairs a fake with its Halo backend, so a test of the client and
pool runs once per backend; a cohort frozen against the RoboCasa fake serves the entry scripts' tests."""

import ast
import contextlib
import dataclasses
import json
import os
import subprocess
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from halo.robotics.artifacts import ImageStore
from halo.robotics.evaluation.cohorts import EvaluationCohort, EvaluationSettings, TaskHorizon
from halo.robotics.libero import LIBERO_BACKEND
from halo.robotics.rl.chat_environment import ROBOCASA_CHAT_ENVIRONMENT, RoboCasaChatEnvironment
from halo.robotics.robocasa import ROBOCASA_BACKEND
from halo.robotics.schema import EpisodeSpec
from halo.robotics.simulation.backend import SimulatorBackend
from halo.robotics.simulation.worker_pool import SimulatorLaunch, SimulatorWorkerPool
from tests.common.repo import REPO_ROOT

_SERVER_SOURCES = REPO_ROOT / "packages" / "halo-simulator-server" / "src"


@dataclass(frozen=True)
class FakeServer:
    """The fake server of the backend package at ``package``."""

    package: Path

    @property
    def wire_fixtures(self) -> Path:
        return self.package / "tests" / "fixtures" / "wire"

    def source_constant(self, module: str, name: str):
        """The literal ``name`` is assigned at the top of ``module``, a path under the package's ``src``, read from
        its source: Halo never imports a backend package."""
        tree = ast.parse((self.package / "src" / module).read_text())
        return next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign) and [getattr(target, "id", None) for target in node.targets] == [name]
        )

    @property
    def _command(self) -> tuple[str, ...]:
        return (sys.executable, str(self.package / "tests" / "serve_fake.py"))

    @property
    def _import_path(self) -> str:
        return f"{_SERVER_SOURCES}:{self.package / 'src'}:{self.package / 'tests'}"

    def launch(self, *flags: str, num_workers: int = 1) -> SimulatorLaunch:
        return SimulatorLaunch(
            command=(*self._command, *flags),
            num_workers=num_workers,
            env={"PYTHONPATH": self._import_path},
            startup_timeout_s=60,
        )

    @contextlib.contextmanager
    def running(self, *flags: str) -> Iterator[str]:
        """Yields the URL of a fake server that runs for the block, as one someone else started."""
        process = subprocess.Popen(
            [*self._command, "--port", "0", *flags],
            stdout=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": self._import_path},
            text=True,
        )
        try:
            assert process.stdout is not None
            ready = json.loads(process.stdout.readline())
            yield f"http://{ready['host']}:{ready['port']}"
        finally:
            process.terminate()
            process.wait(timeout=30)


ROBOCASA_FAKE = FakeServer(REPO_ROOT / "packages" / "halo-robocasa")
LIBERO_FAKE = FakeServer(REPO_ROOT / "packages" / "halo-libero")
# The identity each fake simulator reports, which a cohort frozen against it records.
ROBOCASA_FAKE_IDENTITY = json.loads((ROBOCASA_FAKE.wire_fixtures / "server_identity.json").read_text())["identity"]
LIBERO_FAKE_IDENTITY = json.loads((LIBERO_FAKE.wire_fixtures / "server_identity.json").read_text())["identity"]
# An environment its entry script registers, as the ``(cls, kwargs)`` spec ``build_environment`` takes: the kwargs
# are those the script adds before the first build, the fake's identity standing in for the cohort's simulator.
SCRIPT_ENVIRONMENTS = {
    ROBOCASA_CHAT_ENVIRONMENT: (RoboCasaChatEnvironment, {"simulator_identity": ROBOCASA_FAKE_IDENTITY}),
}


@dataclass(frozen=True)
class FakeBackend:
    """A backend's fake server and what a backend-generic test drives it with: an episode of a task the fake serves,
    and the flags that make the fake report another release of its simulator."""

    server: FakeServer
    backend: SimulatorBackend
    episode_template: EpisodeSpec
    other_release: tuple[str, ...]

    def launch(self, *flags: str, num_workers: int = 1, success_at: int = 3) -> SimulatorLaunch:
        return self.server.launch("--success-at", str(success_at), *flags, num_workers=num_workers)

    def episode(self, seed: int | None = 5, horizon: int = 6, **overrides) -> EpisodeSpec:
        return dataclasses.replace(
            self.episode_template, episode_id=f"episode-{seed}", seed=seed, horizon=horizon, **overrides
        )

    def pool(self, images: Path, **kwargs) -> SimulatorWorkerPool:
        return SimulatorWorkerPool(ImageStore(images), backend=self.backend, **kwargs)


def _template(task: str, split: str, cameras: tuple[str, ...]) -> EpisodeSpec:
    return EpisodeSpec("episode", task, split, 0, 6, cameras, 2, 3)


ROBOCASA = FakeBackend(
    ROBOCASA_FAKE,
    ROBOCASA_BACKEND,
    _template("CloseFridge", "pretrain", ("robot0_agentview_left", "robot0_eye_in_hand")),
    ("--robocasa-commit", "1" * 40),
)
LIBERO = FakeBackend(
    LIBERO_FAKE,
    LIBERO_BACKEND,
    _template("pick_up_the_alphabet_soup", "libero_object", LIBERO_BACKEND.default_cameras),
    ("--libero-source", "1" * 64),
)
FAKE_BACKENDS = (ROBOCASA, LIBERO)


def build_fake_cohort(seeds: Iterable[int], *, cameras: Sequence[str], side: int) -> EvaluationCohort:
    """A cohort of one CloseFridge episode per seed frozen against the RoboCasa fake: its identity, and each seed's
    kitchen as the fake draws it (layout ``seed % 50 + 11``, style 30). It pins no start digest
    (``expected_initial_state_digest``), which a cohort may leave unset."""
    return EvaluationCohort(
        name="rl",
        simulator=ROBOCASA_FAKE_IDENTITY,
        horizons={"CloseFridge": TaskHorizon(20, "override", 6)},
        settings=EvaluationSettings(executed_steps=2, sampling={"temperature": 1.0}),
        episodes=tuple(
            EpisodeSpec(
                f"episode-{seed}",
                "CloseFridge",
                "pretrain",
                seed,
                20,
                tuple(cameras),
                side,
                side,
                expected_scene={"layout_id": seed % 50 + 11, "style_id": 30},
            )
            for seed in seeds
        ),
    )
