"""The render device a server picks, against a fake DRM tree laid out like an H200 node's (EGL lists the GPUs in an
order unrelated to CUDA's, one of them twice, then a software renderer) with a simpledrm framebuffer beside them, and
the render check, against fake probes. Neither needs a GPU, CUDA or EGL."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from halo_simulator_server import render_device
from halo_simulator_server.render_device import (
    MUJOCO_EGL_MAX_DEVICES,
    SOFTWARE,
    EglDevice,
    canonical_bus_id,
    configure_render_device,
    find_drm_bus_id,
    place_egl_device,
    resolve_render_device,
    verify_render_path,
)

# card -> sysfs device directory, as della-i21g1 lays its GPUs out, plus a platform framebuffer off PCI.
CARDS = {
    "card0": "platform/simple-framebuffer.0",
    "card1": "pci0000:00/0000:db:00.0",
    "card2": "pci0000:00/0000:19:00.0",
    "card3": "pci0000:00/0000:5d:00.0",
    "card8": "pci0000:00/0000:cb:00.0",
}
NVIDIA = "EGL_NV_device_cuda EGL_EXT_device_drm EGL_EXT_device_drm_render_node"
MESA_SOFTWARE = "EGL_MESA_device_software EGL_EXT_device_drm_render_node"
# EGL's devices there: extension string and DRM file of each.
EGL_LISTING = [
    (NVIDIA, "/dev/dri/card2"),
    (NVIDIA, "/dev/dri/card8"),
    (NVIDIA, "/dev/dri/card3"),
    (NVIDIA, "/dev/dri/card2"),
    (NVIDIA, "/dev/dri/card1"),
    ("EGL_EXT_device_drm", "/dev/dri/card0"),
    (MESA_SOFTWARE, None),
]
GPU = {bus: EglDevice(bus=bus) for bus in ("0000:19:00.0", "0000:cb:00.0", "0000:5d:00.0", "0000:db:00.0")}
SIMPLEDRM = EglDevice(unplaced="DRM node card0 is not a PCI device")
EGL_DEVICES = [
    GPU["0000:19:00.0"],
    GPU["0000:cb:00.0"],
    GPU["0000:5d:00.0"],
    GPU["0000:19:00.0"],
    GPU["0000:db:00.0"],
    SIMPLEDRM,
    EglDevice(software=True),
]


@pytest.fixture
def drm_root(tmp_path) -> Path:
    """``/sys/class/drm``'s shape: ``cardN/device`` links to the device's directory under ``/sys/devices``."""
    root = tmp_path / "class" / "drm"
    for card, device_path in CARDS.items():
        device = tmp_path / "devices" / device_path
        device.mkdir(parents=True)
        (root / card).mkdir(parents=True)
        (root / card / "device").symlink_to(device)
    return root


def test_egl_devices_are_placed_on_their_bus_as_software_or_as_unplaced(drm_root):
    assert [place_egl_device(extensions, drm, None, drm_root) for extensions, drm in EGL_LISTING] == EGL_DEVICES
    # A card sysfs does not list is no PCI device either.
    assert find_drm_bus_id("/dev/dri/card9", drm_root) is None
    # An NVIDIA device with no DRM file (no nvidia-drm module) is placed through the CUDA device it names.
    assert place_egl_device(NVIDIA, None, "0000:cb:00.0", drm_root) == GPU["0000:cb:00.0"]
    assert place_egl_device(NVIDIA, None, None, drm_root).unplaced == "it names no DRM file and no CUDA device"
    assert canonical_bus_id("00000000:19:00.0") == canonical_bus_id("0000:19:00.0") == "0000:19:00.0"
    assert canonical_bus_id("0000:CB:00.0") == "0000:cb:00.0"
    with pytest.raises(ValueError, match="not a PCI address"):
        canonical_bus_id("simple-framebuffer.0")


def test_cuda_s_gpu_maps_to_the_egl_device_on_its_bus_not_to_its_cuda_index():
    # CUDA device 0 of a one-GPU job is the GPU at cb:00.0, which EGL lists as device 1.
    assert resolve_render_device(["0000:cb:00.0"], EGL_DEVICES, None) == 1
    # The GPU EGL lists twice goes to its first entry, and the framebuffer off PCI never matches.
    assert resolve_render_device(["0000:19:00.0"], EGL_DEVICES, None) == 0
    assert resolve_render_device(["0000:5d:00.0", "0000:db:00.0"], EGL_DEVICES, 4) == 4
    # No visible GPU: the device that says it is a software renderer, never a GPU or an unplaced device.
    assert resolve_render_device([], EGL_DEVICES, None) == 6
    # A software device asked for is fine either way: it renders on no one's GPU.
    assert resolve_render_device(["0000:cb:00.0"], EGL_DEVICES, 6) == 6


def test_an_egl_device_on_a_gpu_cuda_does_not_show_is_refused_with_both_bus_ids_and_the_right_index():
    with pytest.raises(RuntimeError) as refused:
        resolve_render_device(["0000:cb:00.0"], EGL_DEVICES, 0)
    message = str(refused.value)
    assert "MUJOCO_EGL_DEVICE_ID=0 renders on the GPU at 0000:19:00.0, but CUDA shows ['0000:cb:00.0']" in message
    assert (
        "EGL device 1 renders on the GPU at 0000:cb:00.0, the first CUDA shows: unset MUJOCO_EGL_DEVICE_ID" in message
    )
    with pytest.raises(
        RuntimeError, match="MUJOCO_EGL_DEVICE_ID=2 renders on the GPU at 0000:5d:00.0, but CUDA shows no"
    ):
        resolve_render_device([], EGL_DEVICES, 2)
    with pytest.raises(RuntimeError, match="MUJOCO_EGL_DEVICE_ID=5 renders on an unplaced device"):
        resolve_render_device(["0000:cb:00.0"], EGL_DEVICES, 5)
    with pytest.raises(RuntimeError, match="no EGL device renders on the GPU at 0000:3b:00.0.* Run on a node whose"):
        resolve_render_device(["0000:3b:00.0"], EGL_DEVICES[:5], None)
    with pytest.raises(RuntimeError, match="EGL lists 7 devices"):
        resolve_render_device(["0000:cb:00.0"], EGL_DEVICES, 7)


def test_a_host_without_nvidia_drm_or_a_software_device_is_refused_with_its_remedy():
    """Without nvidia-drm every NVIDIA device lacks a DRM file; one that names no CUDA device cannot be placed."""
    unplaced = [EglDevice(unplaced="it names no DRM file and no CUDA device")] * 2
    with pytest.raises(RuntimeError, match=r"EGL devices \[0, 1\] cannot be placed on a PCI bus: load the nvidia-drm"):
        resolve_render_device(["0000:cb:00.0"], unplaced, None)
    with pytest.raises(RuntimeError, match="no EGL device renders on the software renderer, since CUDA shows no GPU"):
        resolve_render_device([], [GPU["0000:cb:00.0"]], None)


def test_an_egl_device_beyond_mujoco_s_reach_is_refused():
    beyond = [GPU["0000:19:00.0"]] * MUJOCO_EGL_MAX_DEVICES + [GPU["0000:cb:00.0"]]
    with pytest.raises(RuntimeError, match=f"reaches only the first {MUJOCO_EGL_MAX_DEVICES} of the 11 devices"):
        resolve_render_device(["0000:cb:00.0"], beyond, None)


def test_configuring_sets_the_egl_index_of_cuda_s_gpu(monkeypatch):
    monkeypatch.setattr(render_device, "get_egl_devices", lambda drm_root: EGL_DEVICES)
    monkeypatch.setattr(render_device, "get_cuda_bus_ids", lambda: ["0000:cb:00.0"])
    environ = {"MUJOCO_GL": "egl"}
    assert configure_render_device(environ) == "0000:cb:00.0" and environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    with pytest.raises(RuntimeError, match="MUJOCO_EGL_DEVICE_ID=0 renders on the GPU at 0000:19:00.0"):
        configure_render_device({"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "0"})
    monkeypatch.setattr(render_device, "get_cuda_bus_ids", lambda: [])
    environ = {"MUJOCO_GL": "egl"}
    assert configure_render_device(environ) == SOFTWARE and environ["MUJOCO_EGL_DEVICE_ID"] == "6"
    untouched = {"MUJOCO_GL": "osmesa"}
    assert configure_render_device(untouched) is None and untouched == {"MUJOCO_GL": "osmesa"}


class _Probe:
    """A fake render context: the check scene as ``frame`` through ``renderer``, recording the thread of every
    call."""

    calls: list[tuple[str, str]] = []

    def __init__(self, frame: np.ndarray, renderer: str = "NVIDIA H200/PCIe/SSE2"):
        self.frame, self._renderer = frame, renderer
        self.calls.append(("open", threading.current_thread().name))

    def render(self) -> np.ndarray:
        self.calls.append(("render", threading.current_thread().name))
        return self.frame

    def renderer(self) -> str:
        return self._renderer

    def close(self) -> None:
        self.calls.append(("close", threading.current_thread().name))


def _scene(value: int = 0) -> np.ndarray:
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    frame[2:6, 2:6] = (200, 40, 20 + value)
    return frame


def test_the_render_check_uses_two_contexts_each_on_its_own_thread():
    _Probe.calls = []
    verify_render_path(lambda: _Probe(_scene()), "0000:cb:00.0")
    threads = [thread for _, thread in _Probe.calls]
    assert [call for call, _ in _Probe.calls] == ["open", "render", "open", "render", "close", "render", "close"]
    assert threads[0] == threads[1] == threads[5] == threads[6] != threads[2] == threads[3] == threads[4]


@pytest.mark.parametrize(
    ("frames", "error"),
    [
        (
            [_scene(), np.zeros((8, 8, 3), np.uint8)],
            "a second context on another thread rendered the check scene as a",
        ),
        ([np.full((8, 8, 3), 77, np.uint8), _scene()], "the first context rendered the check scene as a single color"),
        ([_scene(), _scene(1)], "a second context on another thread rendered the check scene differently"),
    ],
)
def test_the_render_check_stops_on_a_blank_or_mismatched_frame(frames, error):
    opened = iter(frames)
    with pytest.raises(RuntimeError, match=error):
        verify_render_path(lambda: _Probe(next(opened)), SOFTWARE)


def test_a_gpu_device_that_renders_on_a_cpu_rasterizer_is_refused():
    """A Mesa device on the GPU's DRM node shares its bus ID but rasterizes on the CPU."""
    mesa = "llvmpipe (LLVM 15.0.7, 256 bits)"
    with pytest.raises(RuntimeError, match="renders through 'llvmpipe .*', a CPU rasterizer, .* GPU at 0000:cb:00.0"):
        verify_render_path(lambda: _Probe(_scene(), mesa), "0000:cb:00.0")
    verify_render_path(lambda: _Probe(_scene(), mesa), SOFTWARE)
    verify_render_path(lambda: _Probe(_scene(), mesa), None)


def _serve(script: str) -> subprocess.Popen:
    """``script`` in a process of its own under ``MUJOCO_GL=egl``, importing this package from where the tests do."""
    tests = Path(__file__).parent
    return subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=tests,
        env={**os.environ, "PYTHONPATH": f"{tests}:{Path(render_device.__file__).parents[1]}", "MUJOCO_GL": "egl"},
    )


# A server on a node where EGL lists the job's GPU second, with a probe that checks the device was chosen before it
# opens and renders the check scene with {fill} in its box.
_SERVE = """
import os, sys
import numpy as np
from fake_simulator import TEST_BACKEND, FakeSimulator, build_fake_release
from halo_simulator_server import render_device
from halo_simulator_server.render_device import EglDevice
from halo_simulator_server.serve import serve

render_device.get_egl_devices = lambda drm_root: [EglDevice(bus="0000:19:00.0"), EglDevice(bus="0000:cb:00.0")]
render_device.get_cuda_bus_ids = lambda: ["0000:cb:00.0"]

class Probe:
    def __init__(self):
        assert os.environ.get("MUJOCO_EGL_DEVICE_ID") == "1", os.environ.get("MUJOCO_EGL_DEVICE_ID")
    def render(self):
        frame = np.zeros((8, 8, 3), np.uint8)
        frame[2:6, 2:6] = {fill}
        return frame
    def renderer(self):
        return "NVIDIA H200/PCIe/SSE2"
    def close(self):
        pass

sys.exit(serve(["--port", "0"], description="test", backend=TEST_BACKEND, build_release=build_fake_release,
               build_simulator=lambda request, video_dir: FakeSimulator(request), open_render_probe=Probe))
"""


def test_a_server_reports_the_device_it_chose_before_its_render_check():
    server = _serve(_SERVE.format(fill=200))
    try:
        line = server.stdout.readline()
        assert line, server.stderr.read()
        ready = json.loads(line)
        assert (ready["event"], ready["render_device"]) == ("ready", "0000:cb:00.0")
    finally:
        server.terminate()
        server.wait(timeout=30)


def test_a_server_whose_render_check_fails_never_reports_ready():
    """The check runs before the ready line, so a launcher sees the error, never a port."""
    server = _serve(_SERVE.format(fill=0))
    out, err = server.communicate(timeout=60)
    assert server.returncode != 0 and not any(json.loads(line).get("event") == "ready" for line in out.splitlines())
    assert "rendered the check scene as a single color" in err
