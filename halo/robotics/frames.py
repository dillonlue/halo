"""How a camera frame Halo stores (top-down rows, as every simulator server sends them) is turned before a policy reads
it, and the reader that decodes a stored frame file to RGB and turns it."""

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

# ``none`` keeps a stored frame, ``mirror`` flips it left to right (MuJoCo's render rotated 180 degrees), ``raw``
# restores MuJoCo's bottom-up rows.
FrameOrientation = Literal["none", "mirror", "raw"]


def orient_frame(frame: np.ndarray, orientation: FrameOrientation) -> np.ndarray:
    """A stored frame ``[H, W, 3]`` turned to ``orientation``; each turn is its own inverse."""
    if orientation == "none":
        return frame
    if orientation == "mirror":
        return frame[:, ::-1]
    if orientation == "raw":
        return frame[::-1]
    raise ValueError(f"orient_frame: unknown orientation {orientation!r}")


def read_stored_frame(path: str | Path, orientation: FrameOrientation) -> np.ndarray:
    """The RGB uint8 frame ``[H, W, 3]`` stored at ``path``, turned to ``orientation``, contiguous."""
    with Image.open(path) as image:
        frame = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(orient_frame(frame, orientation))
