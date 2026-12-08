"""The fake halo-robocasa server in processes of its own: worker launches for a pool, and a running server's URL. Its
flags are the fake's own, documented in ``serve_fake.py``."""

import contextlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator

from halo.robotics.simulation.worker_pool import SimulatorLaunch
from tests.common.repo import REPO_ROOT

PACKAGE = REPO_ROOT / "packages" / "halo-robocasa"
WIRE_FIXTURES = PACKAGE / "tests" / "fixtures" / "wire"
_SERVE_FAKE = PACKAGE / "tests" / "serve_fake.py"
_IMPORT_PATH = f"{REPO_ROOT / 'packages' / 'halo-simulator-server' / 'src'}:{PACKAGE / 'src'}:{PACKAGE / 'tests'}"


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
