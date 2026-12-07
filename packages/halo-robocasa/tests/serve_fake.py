"""Serve the fake simulator over real HTTP with ``serve``'s arguments and ready line, for client tests that need a
process to kill. ``--success-at 0`` never succeeds."""

import argparse
import json
import os
import sys

from fake_simulator import FakeSimulator
from halo_robocasa.server import SimulatorServer, build_http_server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind")
    parser.add_argument("--port", type=int, default=0, help="port to bind; 0 picks a free one")
    parser.add_argument("--max-sessions", type=int, default=1, help="episodes served at once")
    parser.add_argument("--success-at", type=int, default=3, help="step at which episodes succeed; 0 never")
    args = parser.parse_args()
    success_at = args.success_at or None
    server = SimulatorServer(lambda request: FakeSimulator(request, success_at), max_sessions=args.max_sessions)
    http_server = build_http_server(server, args.host, args.port)
    host, port = http_server.server_address[:2]
    sys.stdout.write(json.dumps({"event": "ready", "host": host, "port": port, "pid": os.getpid()}) + "\n")
    sys.stdout.flush()
    http_server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
