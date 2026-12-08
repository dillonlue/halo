"""The fake halo-robocasa server in processes of its own: worker launches for a pool, a running server's URL, and a
cohort frozen against it. Its flags are the fake's own, documented in ``serve_fake.py``."""

import contextlib
import json
import os
import subprocess
import sys
from collections.abc import Iterable, Iterator, Sequence

from halo.robotics.evaluation.cohorts import EvaluationCohort, EvaluationSettings, TaskHorizon
from halo.robotics.rl.chat_environment import ROBOCASA_CHAT_ENVIRONMENT, RoboCasaChatEnvironment
from halo.robotics.schema import EpisodeSpec
from halo.robotics.simulation.worker_pool import SimulatorLaunch
from tests.common.repo import REPO_ROOT

PACKAGE = REPO_ROOT / "packages" / "halo-robocasa"
WIRE_FIXTURES = PACKAGE / "tests" / "fixtures" / "wire"
_SERVE_FAKE = PACKAGE / "tests" / "serve_fake.py"
_IMPORT_PATH = f"{REPO_ROOT / 'packages' / 'halo-simulator-server' / 'src'}:{PACKAGE / 'src'}:{PACKAGE / 'tests'}"
# The identity the fake simulator reports, which a cohort frozen against it records.
FAKE_SIMULATOR_IDENTITY = json.loads((WIRE_FIXTURES / "server_identity.json").read_text())["identity"]
# An environment its entry script registers, as the ``(cls, kwargs)`` spec ``build_environment`` takes: the kwargs
# are those the script adds before the first build, the fake's identity standing in for the cohort's simulator.
SCRIPT_ENVIRONMENTS = {
    ROBOCASA_CHAT_ENVIRONMENT: (RoboCasaChatEnvironment, {"simulator_identity": FAKE_SIMULATOR_IDENTITY}),
}


def build_fake_launch(*flags: str, num_workers: int = 1) -> SimulatorLaunch:
    return SimulatorLaunch(
        command=(sys.executable, str(_SERVE_FAKE), *flags),
        num_workers=num_workers,
        env={"PYTHONPATH": _IMPORT_PATH},
        startup_timeout_s=60,
    )


@contextlib.contextmanager
def running_fake_server(*flags: str) -> Iterator[str]:
    """Yields the URL of a fake server that runs for the block, as one someone else started."""
    process = subprocess.Popen(
        [sys.executable, str(_SERVE_FAKE), "--port", "0", *flags],
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": _IMPORT_PATH},
        text=True,
    )
    try:
        assert process.stdout is not None
        ready = json.loads(process.stdout.readline())
        yield f"http://{ready['host']}:{ready['port']}"
    finally:
        process.terminate()
        process.wait(timeout=30)


def build_fake_cohort(seeds: Iterable[int], *, cameras: Sequence[str], side: int) -> EvaluationCohort:
    """A cohort of one CloseFridge episode per seed frozen against the fake server: its identity, and each seed's
    kitchen as the fake draws it (layout ``seed % 50 + 11``, style 30). It pins no start digest
    (``expected_initial_state_digest``), which a cohort may leave unset."""
    return EvaluationCohort(
        name="rl",
        simulator=FAKE_SIMULATOR_IDENTITY,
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
