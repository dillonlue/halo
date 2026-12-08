"""The command line every backend's server runs: serve one simulator's sessions on one port until SIGTERM, then close
every simulator.

Prints one JSON line ``{"event": "ready", "host", "port", "pid"}`` on stdout once it accepts connections, so a launcher
that asked for port 0 learns the port it got."""

import argparse
import json
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from halo_simulator_server.protocol import EpisodeRequest, ServerBackend
from halo_simulator_server.server import SimulatorServer, build_http_server
from halo_simulator_server.simulation import SimulatorBase, SimulatorRelease

logger = logging.getLogger(__name__)


def parse_args(description: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=0, help="port to bind; 0 picks a free one (default 0)")
    parser.add_argument("--max-sessions", type=int, default=1, help="episodes served at once (default 1)")
    parser.add_argument(
        "--idle-timeout", type=float, default=600.0, help="seconds before an idle session is closed (default 600)"
    )
    parser.add_argument("--video-dir", default=None, help="directory for episode videos (default: none recorded)")
    parser.add_argument("--log-level", default="INFO", help="Python logging level (default INFO)")
    return parser.parse_args(argv)


def serve(
    argv: list[str] | None,
    *,
    description: str,
    backend: ServerBackend,
    build_release: Callable[[], SimulatorRelease],
    build_simulator: Callable[[EpisodeRequest, Path | None], SimulatorBase],
) -> int:
    """Serves ``backend`` with simulators from ``build_simulator(request, video_dir)`` until SIGTERM or SIGINT."""
    args = parse_args(description, argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    video_dir = None if args.video_dir is None else Path(args.video_dir)
    server = SimulatorServer(
        lambda request: build_simulator(request, video_dir),
        build_release(),
        backend=backend,
        max_sessions=args.max_sessions,
        idle_timeout_s=args.idle_timeout,
    )
    http_server = build_http_server(server, args.host, args.port)
    server.run_reaper()

    def stop(signum, _frame):
        logger.info("signal %s: shutting down", signum)
        threading.Thread(target=http_server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    host, port = http_server.server_address[:2]
    sys.stdout.write(json.dumps({"event": "ready", "host": host, "port": port, "pid": os.getpid()}) + "\n")
    sys.stdout.flush()
    try:
        http_server.serve_forever()
    finally:
        http_server.server_close()
        server.shutdown()
    return 0
