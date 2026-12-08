"""Serve the fake simulator over real HTTP with ``serve``'s arguments and ready line, for client tests that need a
process to kill. ``--success-at 0`` never succeeds; ``--hang-once PATH`` hangs the step of the first server to create
PATH; ``--stdout-bytes-per-step N`` prints N bytes on stdout at every step; ``--robocasa-commit`` and
``--layout-shift`` make it another simulator, or one whose seeds draw other kitchens."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from fake_simulator import FakeSimulator, build_fake_release
from halo_robocasa.backend import ROBOCASA_SERVER
from halo_simulator_server.server import SimulatorServer, build_http_server


class _ScriptedSimulator(FakeSimulator):
    def __init__(self, request, success_at, layout_shift, hang_once, stdout_bytes_per_step):
        super().__init__(request, success_at, layout_shift)
        self.hang_once, self.stdout_bytes_per_step = hang_once, stdout_bytes_per_step

    def step(self, action):
        if self.hang_once is not None:
            try:
                Path(self.hang_once).touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                time.sleep(3600)
        if self.stdout_bytes_per_step:
            sys.stdout.write(("." * 1023 + "\n") * (self.stdout_bytes_per_step // 1024))
            sys.stdout.flush()
        return super().step(action)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind")
    parser.add_argument("--port", type=int, default=0, help="port to bind; 0 picks a free one")
    parser.add_argument("--max-sessions", type=int, default=1, help="episodes served at once")
    parser.add_argument("--success-at", type=int, default=3, help="step at which episodes succeed; 0 never")
    parser.add_argument("--hang-once", default=None, help="hang the step of the first server to create this file")
    parser.add_argument("--stdout-bytes-per-step", type=int, default=0, help="bytes printed on stdout per step")
    parser.add_argument("--robocasa-commit", default="0" * 40, help="RoboCasa commit the release reports")
    parser.add_argument("--layout-shift", type=int, default=0, help="added to every seed's layout draw")
    args = parser.parse_args()
    success_at = args.success_at or None
    server = SimulatorServer(
        lambda request: _ScriptedSimulator(
            request, success_at, args.layout_shift, args.hang_once, args.stdout_bytes_per_step
        ),
        build_fake_release(args.robocasa_commit),
        backend=ROBOCASA_SERVER,
        max_sessions=args.max_sessions,
    )
    http_server = build_http_server(server, args.host, args.port)
    host, port = http_server.server_address[:2]
    sys.stdout.write(json.dumps({"event": "ready", "host": host, "port": port, "pid": os.getpid()}) + "\n")
    sys.stdout.flush()
    http_server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
