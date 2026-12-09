"""Serve the fake LIBERO simulator over real HTTP with ``serve``'s arguments and ready line, for client tests that
need a process to kill. ``--success-at 0`` never succeeds; ``--hang-once PATH`` hangs the step of the first server to
create PATH; ``--fail-start-once PATH`` fails the start of the first server to create PATH; ``--libero-source`` makes
it another simulator; every start reports ``--hostname`` (``fake-host``) and the CPU ``fake cpu`` as its host."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from fake_simulator import FakeLiberoSimulator, build_fake_release
from halo_libero.backend import LIBERO_SERVER
from halo_simulator_server.server import SimulatorServer, build_http_server


def _first_to_create(path: str | None) -> bool:
    if path is None:
        return False
    try:
        Path(path).touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


class _ScriptedSimulator(FakeLiberoSimulator):
    def __init__(self, request, success_at, hang_once, fail_start_once):
        super().__init__(request, success_at)
        self.hang_once, self.fail_start_once = hang_once, fail_start_once

    def start(self, request):
        if _first_to_create(self.fail_start_once):
            raise RuntimeError("the reset raised a RandomizationError")
        return super().start(request)

    def step(self, action):
        if _first_to_create(self.hang_once):
            time.sleep(3600)
        return super().step(action)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind")
    parser.add_argument("--port", type=int, default=0, help="port to bind; 0 picks a free one")
    parser.add_argument("--max-sessions", type=int, default=1, help="episodes served at once")
    parser.add_argument("--success-at", type=int, default=3, help="step at which episodes succeed; 0 never")
    parser.add_argument("--hang-once", default=None, help="hang the step of the first server to create this file")
    parser.add_argument("--fail-start-once", default=None, help="fail the start of the first server to create it")
    parser.add_argument("--libero-source", default="0" * 64, help="LIBERO source digest the release reports")
    parser.add_argument("--hostname", default="fake-host", help="the host name every start reports")
    args = parser.parse_args()
    server = SimulatorServer(
        lambda request: _ScriptedSimulator(request, args.success_at or None, args.hang_once, args.fail_start_once),
        build_fake_release(args.libero_source),
        backend=LIBERO_SERVER,
        max_sessions=args.max_sessions,
        host={"hostname": args.hostname, "cpu": "fake cpu"},
    )
    http_server = build_http_server(server, args.host, args.port)
    host, port = http_server.server_address[:2]
    sys.stdout.write(json.dumps({"event": "ready", "host": host, "port": port, "pid": os.getpid()}) + "\n")
    sys.stdout.flush()
    http_server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
