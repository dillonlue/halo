"""The GPU a server renders on and the check that it renders: MuJoCo's EGL device chosen by the PCI bus ID of the GPU
CUDA shows, never by CUDA's index, and one fixed frame rendered from two contexts on two threads, on that GPU's own
renderer, before the server reports ready."""

import ctypes
import logging
import os
import re
from collections.abc import Callable, MutableMapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

DRM_ROOT = Path("/sys/class/drm")
# The ready line's render_device for an EGL device that renders on the CPU.
SOFTWARE = "software"
# MuJoCo's eglQueryDevicesEXT, which robosuite calls, returns at most this many devices; a later one is out of reach.
MUJOCO_EGL_MAX_DEVICES = 10
# CUDA_ERROR_NO_DEVICE: no GPU is visible to this process.
_CUDA_ERROR_NO_DEVICE = 100
# Device queries of EGL_EXT_device_query, EGL_EXT_device_drm and EGL_NV_device_cuda, and glGetString's GL_RENDERER.
_EGL_EXTENSIONS = 0x3055
_EGL_DRM_DEVICE_FILE = 0x3233
_EGL_CUDA_DEVICE_NV = 0x323A
_GL_RENDERER = 0x1F01
# GL_RENDERER substrings of CPU rasterizers: Mesa's llvmpipe and softpipe, and its swrast drivers.
_SOFTWARE_RASTERIZERS = ("llvmpipe", "softpipe", "swrast")
_PCI_ADDRESS = re.compile(r"([0-9a-f]+):([0-9a-f]+):([0-9a-f]+)\.([0-9a-f])")
# The fixed scene the render check draws: a lit box on a floor, seen by one camera, so a working render is never a
# single color.
PROBE_SCENE = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba="0.2 0.3 0.4 1"/>
    <geom type="box" pos="0 0 0.2" size="0.2 0.2 0.2" rgba="0.9 0.2 0.1 1"/>
    <camera name="probe" pos="0 -1.5 1" xyaxes="1 0 0 0 0.6 0.8"/>
  </worldbody>
</mujoco>
"""
PROBE_SIDE = 64


@dataclass(frozen=True)
class EglDevice:
    """Where an EGL device renders: on the GPU at PCI address ``bus``, on the CPU (``software``, a device that says
    so), or somewhere this server cannot place, as ``unplaced`` explains."""

    bus: str | None = None
    software: bool = False
    unplaced: str | None = None

    def describe(self) -> str:
        if self.bus is not None:
            return f"the GPU at {self.bus}"
        return "the software renderer" if self.software else f"an unplaced device ({self.unplaced})"


class RenderProbe(Protocol):
    """A fresh render context of the backend's renderer, opened, used and closed on one thread."""

    def render(self) -> np.ndarray: ...

    def renderer(self) -> str: ...

    def close(self) -> None: ...


def get_gl_renderer() -> str:
    """``GL_RENDERER`` of the GL context current on this thread. Raises when none is."""
    gl = ctypes.CDLL("libOpenGL.so.0")
    gl.glGetString.restype = ctypes.c_char_p
    gl.glGetString.argtypes = [ctypes.c_uint]
    name = gl.glGetString(_GL_RENDERER)
    if name is None:
        raise RuntimeError("no GL context is current on this thread, so its renderer cannot be read")
    return name.decode()


class MjSimRenderProbe:
    """:data:`PROBE_SCENE` in a ``sim_class`` (robosuite's ``MjSim``) with an offscreen context of ``context_class``
    (its ``MjRenderContextOffscreen``), the context the backend's simulators render through. robosuite makes that
    context current on the thread that builds it."""

    def __init__(self, sim_class: Any, context_class: Any):
        self._sim = sim_class.from_xml_string(PROBE_SCENE)
        context_class(self._sim, device_id=-1)

    def render(self) -> np.ndarray:
        return np.asarray(self._sim.render(width=PROBE_SIDE, height=PROBE_SIDE, camera_name="probe"))

    def renderer(self) -> str:
        return get_gl_renderer()

    def close(self) -> None:
        self._sim.free()


def canonical_bus_id(address: str) -> str:
    """``domain:bus:device.function`` in sysfs' form (``0000:19:00.0``), from CUDA's, nvidia-smi's (eight-digit
    domain) or sysfs' spelling. Raises on anything else."""
    match = _PCI_ADDRESS.fullmatch(address.strip().lower())
    if match is None:
        raise ValueError(f"{address!r} is not a PCI address (domain:bus:device.function)")
    domain, bus, device, function = (int(part, 16) for part in match.groups())
    return f"{domain:04x}:{bus:02x}:{device:02x}.{function:x}"


def find_drm_bus_id(device_file: str, drm_root: Path = DRM_ROOT) -> str | None:
    """The PCI address of the device behind DRM device file ``device_file`` (``/dev/dri/card2``), read from
    ``drm_root/card2/device``; ``None`` when sysfs has no such link or it leads off PCI, as a simpledrm framebuffer's
    does."""
    link = drm_root / Path(device_file).name / "device"
    if not link.exists():
        return None
    try:
        return canonical_bus_id(link.resolve().name)
    except ValueError:
        return None


def place_egl_device(
    extensions: str, drm_file: str | None, cuda_bus: str | None, drm_root: Path = DRM_ROOT
) -> EglDevice:
    """Where an EGL device renders, from its extension string, its DRM device file and, for one with no DRM file, the
    PCI address of the CUDA device it names (EGL_NV_device_cuda), each ``None`` when the device gives none."""
    if "EGL_MESA_device_software" in extensions.split():
        return EglDevice(software=True)
    if drm_file is not None:
        bus = find_drm_bus_id(drm_file, drm_root)
        if bus is None:
            return EglDevice(unplaced=f"DRM node {Path(drm_file).name} is not a PCI device")
        return EglDevice(bus=bus)
    if cuda_bus is not None:
        return EglDevice(bus=cuda_bus)
    return EglDevice(unplaced="it names no DRM file and no CUDA device")


def _load_cuda() -> ctypes.CDLL | None:
    """The CUDA driver, initialized; ``None`` without a driver or a visible GPU. Raises when it fails otherwise."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    status = cuda.cuInit(0)
    if status == _CUDA_ERROR_NO_DEVICE:
        return None
    if status:
        raise RuntimeError(f"the CUDA driver failed to start (cuInit returned {status})")
    return cuda


def _find_cuda_bus_id(cuda: ctypes.CDLL, device: int) -> str | None:
    address = ctypes.create_string_buffer(32)
    if cuda.cuDeviceGetPCIBusId(address, 32, ctypes.c_int(device)):
        return None
    return canonical_bus_id(address.value.decode())


def get_cuda_bus_ids() -> list[str]:
    """The PCI addresses of the GPUs CUDA shows this process, in CUDA's order (``CUDA_VISIBLE_DEVICES`` applied);
    empty without a driver or a visible GPU. Raises when the driver fails otherwise."""
    cuda = _load_cuda()
    if cuda is None:
        return []
    count = ctypes.c_int()
    if cuda.cuDeviceGetCount(ctypes.byref(count)):
        raise RuntimeError("the CUDA driver failed to count its GPUs")
    buses = []
    for index in range(count.value):
        device = ctypes.c_int()
        bus = None if cuda.cuDeviceGet(ctypes.byref(device), index) else _find_cuda_bus_id(cuda, device.value)
        if bus is None:
            raise RuntimeError(f"the CUDA driver gave no PCI address for its GPU {index}")
        buses.append(bus)
    return buses


def _egl_function(egl: ctypes.CDLL, name: str, prototype: Any) -> Any:
    address = egl.eglGetProcAddress(name.encode())
    if not address:
        raise RuntimeError(
            f"libEGL has no {name}: this node's EGL cannot enumerate devices, which MuJoCo's EGL backend needs. "
            "Install an EGL vendor library with EGL_EXT_device_enumeration, or run MuJoCo under osmesa"
        )
    return prototype(address)


def get_egl_devices(drm_root: Path = DRM_ROOT) -> list[EglDevice]:
    """Every EGL device, in the order ``MUJOCO_EGL_DEVICE_ID`` indexes them, placed by :func:`place_egl_device`."""
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    egl.eglGetError.restype = ctypes.c_int
    query_devices = _egl_function(
        egl,
        "eglQueryDevicesEXT",
        ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)),
    )
    query_string = _egl_function(
        egl, "eglQueryDeviceStringEXT", ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)
    )
    count = ctypes.c_int()
    query_devices(0, None, ctypes.byref(count))
    handles = (ctypes.c_void_p * count.value)()
    query_devices(count.value, handles, ctypes.byref(count))
    devices = []
    for handle in handles[: count.value]:
        extensions = (query_string(handle, _EGL_EXTENSIONS) or b"").decode()
        drm_file = query_string(handle, _EGL_DRM_DEVICE_FILE)
        cuda_bus = None
        if drm_file is None and "EGL_NV_device_cuda" in extensions.split():
            query_attribute = _egl_function(
                egl,
                "eglQueryDeviceAttribEXT",
                ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)),
            )
            cuda_device, cuda = ctypes.c_ssize_t(), _load_cuda()
            if cuda is not None and query_attribute(handle, _EGL_CUDA_DEVICE_NV, ctypes.byref(cuda_device)):
                cuda_bus = _find_cuda_bus_id(cuda, cuda_device.value)
        drm_name = None if drm_file is None else drm_file.decode()
        devices.append(place_egl_device(extensions, drm_name, cuda_bus, drm_root))
    # A device without a DRM file leaves EGL_BAD_PARAMETER behind, which robosuite would read as its own error.
    egl.eglGetError()
    return devices


def resolve_render_device(cuda_buses: Sequence[str], devices: Sequence[EglDevice], requested: int | None) -> int:
    """The EGL device to render on, given the GPUs CUDA shows, every EGL device and the ``MUJOCO_EGL_DEVICE_ID`` asked
    for, if any. Unasked, it is the first EGL device on CUDA's first GPU, or the first software device when CUDA shows
    none. Asked, it may be a GPU CUDA shows or a software device. Raises when the device asked for is any other, since
    on a shared node that GPU can be another job's, when no EGL device fits, and when the device lies past the first
    :data:`MUJOCO_EGL_MAX_DEVICES`, beyond robosuite's reach."""
    if cuda_buses:
        target = f"the GPU at {cuda_buses[0]}, the first CUDA shows"
        fits = [index for index, device in enumerate(devices) if device.bus == cuda_buses[0]]
    else:
        target = "the software renderer, since CUDA shows no GPU"
        fits = [index for index, device in enumerate(devices) if device.software]
    listing = "; ".join(f"{index}: {device.describe()}" for index, device in enumerate(devices))
    if not fits:
        unplaced = [index for index, device in enumerate(devices) if device.unplaced is not None]
        remedy = (
            f" EGL devices {unplaced} cannot be placed on a PCI bus: load the nvidia-drm kernel module, which gives "
            "each NVIDIA device a DRM file"
            if unplaced
            else " Run on a node whose EGL vendor libraries see it"
        )
        raise RuntimeError(f"no EGL device renders on {target}. EGL lists {listing}.{remedy}")
    index = fits[0]
    if requested is not None:
        if not 0 <= requested < len(devices):
            raise RuntimeError(f"MUJOCO_EGL_DEVICE_ID={requested}, but EGL lists {len(devices)} devices")
        if not (devices[requested].software or devices[requested].bus in cuda_buses):
            raise RuntimeError(
                f"MUJOCO_EGL_DEVICE_ID={requested} renders on {devices[requested].describe()}, but CUDA shows "
                f"{list(cuda_buses) or 'no GPU'}. EGL device {index} renders on {target}: unset MUJOCO_EGL_DEVICE_ID "
                "and the server picks it, since robosuite reads the variable as a CUDA index"
            )
        index = requested
    if index >= MUJOCO_EGL_MAX_DEVICES:
        raise RuntimeError(
            f"EGL device {index} renders on {devices[index].describe()}, but MuJoCo's EGL backend, which robosuite "
            f"uses, reaches only the first {MUJOCO_EGL_MAX_DEVICES} of the {len(devices)} devices EGL lists. Run on a "
            "node with fewer EGL devices"
        )
    return index


def configure_render_device(environ: MutableMapping[str, str] = os.environ, drm_root: Path = DRM_ROOT) -> str | None:
    """Under ``MUJOCO_GL=egl``, sets ``MUJOCO_EGL_DEVICE_ID`` to :func:`resolve_render_device`'s choice before any
    render context exists, and returns where it renders: a PCI address, or :data:`SOFTWARE`. Under any other GL
    backend, which picks its device itself, it changes nothing and returns ``None``."""
    if environ.get("MUJOCO_GL", "").lower() != "egl":
        return None
    requested = environ.get("MUJOCO_EGL_DEVICE_ID")
    if requested is not None and not requested.isdigit():
        raise RuntimeError(f"MUJOCO_EGL_DEVICE_ID={requested!r} is not an EGL device index")
    devices = get_egl_devices(drm_root)
    index = resolve_render_device(get_cuda_bus_ids(), devices, None if requested is None else int(requested))
    environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
    logger.info("rendering on EGL device %d, %s", index, devices[index].describe())
    return devices[index].bus or SOFTWARE


def verify_render_path(open_probe: Callable[[], RenderProbe], render_device: str | None) -> None:
    """Renders :data:`PROBE_SCENE` from a context on one thread, from a second on another while the first lives, and
    from the first again; each context is opened and closed on its own thread. Raises unless all three frames are
    equal and none is a single color, and, when ``render_device`` is a GPU's PCI address, unless every context
    renders on a GPU rather than a CPU rasterizer: a renderer that fails here returns wrong frames later without an
    error, and a CPU rasterizer on the GPU's bus (another vendor's EGL device for the same card) only looks like the
    GPU."""
    with ThreadPoolExecutor(1, "render-check-a") as first, ThreadPoolExecutor(1, "render-check-b") as second:
        probe_a = first.submit(open_probe).result()
        try:
            frames = [first.submit(probe_a.render).result()]
            renderers = [first.submit(probe_a.renderer).result()]
            probe_b = second.submit(open_probe).result()
            try:
                frames.append(second.submit(probe_b.render).result())
                renderers.append(second.submit(probe_b.renderer).result())
            finally:
                second.submit(probe_b.close).result()
            frames.append(first.submit(probe_a.render).result())
        finally:
            first.submit(probe_a.close).result()
    names = ("the first context", "a second context on another thread", "the first context again")
    for name, frame in zip(names, frames, strict=True):
        if frame.size == 0 or (frame == frame.reshape(-1, frame.shape[-1])[0]).all():
            raise RuntimeError(
                f"{name} rendered the check scene as a single color: this node's renderer returns blank frames. Run "
                "the server on another node"
            )
    for name, frame in zip(names[1:], frames[1:], strict=True):
        if not np.array_equal(frame, frames[0]):
            raise RuntimeError(
                f"{name} rendered the check scene differently from the first: this node's renderer is not "
                "deterministic across contexts. Run the server on another node"
            )
    if render_device not in (None, SOFTWARE):
        for name, renderer in zip(names[:2], renderers, strict=True):
            if any(rasterizer in renderer.lower() for rasterizer in _SOFTWARE_RASTERIZERS):
                raise RuntimeError(
                    f"{name} renders through {renderer!r}, a CPU rasterizer, though its EGL device sits on the GPU at "
                    f"{render_device}: another vendor's EGL device for that card was picked. Report the EGL device "
                    "list this server logs"
                )
    logger.info("render check passed on %s", renderers[0])
