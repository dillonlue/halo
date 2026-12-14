"""Upstream's LIBERO evaluation of GEM-4-VLA in CPU tests: the gripper command XVLAAdapterPolicy sends and the frame
transform LIBEROSimRobot and XVLAAdapterPolicy apply, transcribed from vla_project at GEM-4-VLA@d933f9d4; and the
stand-in renders and pixel summary that ``tests/gpu/models/gem4_libero_upstream_reference.py`` records upstream's
evaluation on, in upstream's environment, for the binding's parity test."""

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


def upstream_gripper_command(gripper: np.ndarray) -> np.ndarray:
    """XVLAAdapterPolicy's native gripper command for the release's gripper output."""
    binary = np.sign(2.0 * gripper - 1.0)
    return -np.where(binary == 0, -1.0, binary)


def upstream_pixels(frame: np.ndarray) -> torch.Tensor:
    """XVLAAdapterPolicy._np_image_to_chw of a frame as given."""
    pixels = torch.from_numpy(frame.copy()).permute(2, 0, 1).float() / 255.0
    if pixels.shape[1:] != (224, 224):
        pixels = F.interpolate(pixels[None], size=(224, 224), mode="bicubic", antialias=True)[0].clamp(0.0, 1.0)
    transform = T.Compose(
        [
            T.Resize(248, interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.CenterCrop(224),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transform(pixels)


def upstream_eval_pixels(rendered: np.ndarray) -> torch.Tensor:
    """LIBEROSimRobot's 180-degree rotation of MuJoCo's rendered frame, then XVLAAdapterPolicy._np_image_to_chw."""
    return upstream_pixels(rendered[::-1, ::-1])


def synthetic_libero_render(index: int, size: int = 256) -> np.ndarray:
    """A deterministic uint8 frame ``[size, size, 3]`` standing in for MuJoCo's bottom-up render of LIBERO camera
    ``index``: smooth, asymmetric in both axes and different per camera, so a frame turned or read from the other
    camera changes the pixels a policy reads."""
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float64) / (size - 1)
    red = 255.0 * cols
    green = 255.0 * rows**2
    blue = 127.5 * (1.0 + np.sin(2.0 * np.pi * ((1.0 + 1.5 * index) * cols + 3.0 * rows * cols)))
    return np.stack([red, green, blue], axis=-1).round().astype(np.uint8)


def pooled_pixels(pixels: torch.Tensor, cells: int = 4) -> list[list[list[float]]]:
    """A SigLIP input ``[3, H, W]`` averaged over a ``cells`` x ``cells`` grid: a summary that a turned, swapped or
    otherwise resized frame changes, small enough to record."""
    return F.adaptive_avg_pool2d(pixels.float()[None], cells)[0].tolist()
