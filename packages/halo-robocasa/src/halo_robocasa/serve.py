"""``halo-robocasa-server``: serve RoboCasa365 sessions on one port until SIGTERM, then close every simulator.

Prints one JSON line ``{"event": "ready", "host", "port", "pid", "render_device"}`` on stdout once it accepts
connections, so a launcher that asked for port 0 learns the port it got and where the server renders."""

import sys

from halo_simulator_server.render_device import MjSimRenderProbe
from halo_simulator_server.serve import serve
from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

from halo_robocasa.backend import ROBOCASA_SERVER
from halo_robocasa.robocasa_simulator import RoboCasaSimulator, build_robocasa_release


def main(argv: list[str] | None = None) -> int:
    return serve(
        argv,
        description=__doc__.splitlines()[0],
        backend=ROBOCASA_SERVER,
        build_release=build_robocasa_release,
        build_simulator=RoboCasaSimulator,
        open_render_probe=lambda: MjSimRenderProbe(MjSim, MjRenderContextOffscreen),
    )


if __name__ == "__main__":
    sys.exit(main())
