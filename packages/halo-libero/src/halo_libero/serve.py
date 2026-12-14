"""``halo-libero-server``: serve LIBERO sessions on one port until SIGTERM, then close every simulator.

Prints one JSON line ``{"event": "ready", "host", "port", "pid", "render_device"}`` on stdout once it accepts
connections, so a launcher that asked for port 0 learns the port it got and where the server renders. LIBERO reads
its paths from ``$LIBERO_CONFIG_PATH/config.yaml``."""

import sys

from halo_simulator_server.render_device import MjSimRenderProbe
from halo_simulator_server.serve import serve
from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

from halo_libero.backend import LIBERO_SERVER
from halo_libero.libero_simulator import LiberoSimulator, build_libero_release


def main(argv: list[str] | None = None) -> int:
    return serve(
        argv,
        description=__doc__.splitlines()[0],
        backend=LIBERO_SERVER,
        build_release=build_libero_release,
        build_simulator=LiberoSimulator,
        open_render_probe=lambda: MjSimRenderProbe(MjSim, MjRenderContextOffscreen),
    )


if __name__ == "__main__":
    sys.exit(main())
