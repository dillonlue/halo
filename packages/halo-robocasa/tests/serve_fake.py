"""Serve the fake simulator over real HTTP with ``serve``'s arguments and ready line, for client tests that need a
process to kill. ``--success-at 0`` never succeeds; ``--hang-once PATH`` hangs the step of the first server to create
PATH; ``--fail-start-once PATH`` fails the start of the first server to create PATH; ``--stdout-bytes-per-step N``
prints N bytes on stdout at every step; ``--robocasa-commit`` and ``--layout-shift`` make it another simulator, or one
whose seeds draw other kitchens; ``--robocasa-state`` reports the RoboCasa state vectors a session asks for, the end
effector's position among them, which a chat policy's robot tools expand from; ``--refuse-gpu ID``, repeatable,
exits before the ready line when ``CUDA_VISIBLE_DEVICES`` is ID, as a server whose render check refuses its GPU does;
every start reports ``--hostname`` (``fake-host``) and the CPU ``fake cpu`` as its host."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from fake_simulator import FakeSimulator, build_fake_release
from halo_robocasa.backend import ROBOCASA_SERVER
from halo_simulator_server.server import SimulatorServer, build_http_server


def _first_to_create(path: str | None) -> bool:
    if path is None:
        return False
    try:
        Path(path).touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


class _ScriptedSimulator(FakeSimulator):
    def __init__(
        self, request, success_at, layout_shift, hang_once, fail_start_once, stdout_bytes_per_step, robocasa_state
    ):
        super().__init__(request, success_at, layout_shift)
        self.hang_once, self.fail_start_once = hang_once, fail_start_once
        self.stdout_bytes_per_step = stdout_bytes_per_step
        self.robocasa_state = robocasa_state

    def _state_vectors(self):
        if not self.robocasa_state:
            return super()._state_vectors()
        upright = np.array([0.0, 0.0, 0.0, 1.0])
        state = {
            "robot0_base_pos": self._state[:3],
            "robot0_base_quat": upright,
            "robot0_base_to_eef_pos": self._state[3:6],
            "robot0_base_to_eef_quat": upright,
            "robot0_gripper_qpos": self._state[3:5],
        }
        # As RoboCasa's server does, only the vectors the session asked for.
        return {key: state[key] for key in self._request.state_keys}

    def start(self, request):
        if _first_to_create(self.fail_start_once):
            raise RuntimeError("the reset raised a RandomizationError")
        return super().start(request)

    def step(self, action):
        if _first_to_create(self.hang_once):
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
    parser.add_argument("--fail-start-once", default=None, help="fail the start of the first server to create it")
    parser.add_argument("--stdout-bytes-per-step", type=int, default=0, help="bytes printed on stdout per step")
    parser.add_argument("--robocasa-commit", default="0" * 40, help="RoboCasa commit the release reports")
    parser.add_argument("--layout-shift", type=int, default=0, help="added to every seed's layout draw")
    parser.add_argument("--robocasa-state", action="store_true", help="report the RoboCasa state vectors asked for")
    parser.add_argument("--hostname", default="fake-host", help="the host name every start reports")
    parser.add_argument("--refuse-gpu", action="append", default=[], help="exit before ready on this CUDA device")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") in args.refuse_gpu:
        sys.stderr.write("RuntimeError: a second context on another thread rendered the check scene differently\n")
        return 1
    success_at = args.success_at or None
    server = SimulatorServer(
        lambda request: _ScriptedSimulator(
            request,
            success_at,
            args.layout_shift,
            args.hang_once,
            args.fail_start_once,
            args.stdout_bytes_per_step,
            args.robocasa_state,
        ),
        build_fake_release(args.robocasa_commit),
        backend=ROBOCASA_SERVER,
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
