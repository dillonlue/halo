"""Content-addressed storage for robot episodes: camera frames named by their pixels, sampling-trace tensors named by
their values, trajectories as versioned JSON, and manifests that pin every file of a dataset or report by sha256 and
raise when one changes."""

import hashlib
import io
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import numpy as np
import safetensors.numpy
from PIL import Image

from halo.checkpoint.atomic import create_staged_file, publish_staged_file_once
from halo.robotics.schema import (
    ImageRef,
    RobotTrajectory,
    TensorDtype,
    TensorRef,
    from_json_dict,
    to_json_dict,
)

# Bumped only when the bytes a digest covers change; each is part of every digest of its kind.
_PIXEL_DIGEST_TAG = b"halo-robotics-pixels-v1"
_TENSOR_DIGEST_TAG = b"halo-robotics-tensor-v1"
_TRAJECTORY_IDENTITY_TAG = b"halo-robotics-trajectory-identity-v1"
# The one tensor a stored safetensors file holds.
_TENSOR_KEY = "tensor"


def canonical_json(value: Any) -> bytes:
    """One byte string per JSON value: sorted keys, no whitespace, finite numbers only."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_frame(pixels: np.ndarray) -> np.ndarray:
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] not in (1, 3):
        raise ValueError(
            f"a camera frame is uint8 HxWx3 (or HxWx1), got dtype {pixels.dtype} shape {tuple(pixels.shape)}"
        )
    return np.ascontiguousarray(pixels)


def pixel_digest(pixels: np.ndarray) -> str:
    """sha256 over the frame's shape and raw uint8 bytes, so a frame keeps its name whatever encoder stores it."""
    frame = _require_frame(pixels)
    header = b"%s:%d:%d:%d:" % (_PIXEL_DIGEST_TAG, *frame.shape)
    return sha256_hex(header + frame.tobytes())


def _validate_tensor(array: np.ndarray) -> np.ndarray:
    """Raises on a dtype a :class:`TensorRef` cannot name or a non-finite value; returns ``array`` normalized to a
    contiguous little-endian array, the layout a digest and a file are taken over."""
    if array.dtype.name not in get_args(TensorDtype):
        raise ValueError(f"a stored tensor is one of {list(get_args(TensorDtype))}, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"a stored tensor holds finite values only; this {list(array.shape)} one does not")
    # asarray keeps a 0-d tensor 0-d, where ascontiguousarray would make it [1].
    return np.asarray(array, dtype=array.dtype.newbyteorder("<"), order="C")


def tensor_digest(array: np.ndarray) -> str:
    """sha256 over the tensor's dtype, shape and little-endian bytes, so a tensor keeps its name whatever file holds
    it."""
    tensor = _validate_tensor(array)
    header = b"%s:%s:%s:" % (_TENSOR_DIGEST_TAG, tensor.dtype.name.encode(), ",".join(map(str, tensor.shape)).encode())
    return sha256_hex(header + tensor.tobytes())


def _identity_of(trajectory: RobotTrajectory, data: dict[str, Any]) -> str:
    """:func:`trajectory_identity` of ``trajectory`` from ``data``, its encoded record."""
    if not any(decision.output.trace_kind == "categorical" for decision in trajectory.decisions):
        data = {key: value for key, value in data.items() if key != "trajectory_id"}
    return sha256_hex(_TRAJECTORY_IDENTITY_TAG + canonical_json(data))


def trajectory_identity(trajectory: RobotTrajectory) -> str:
    """sha256 naming what ``trajectory`` recorded, whatever id it was written under: its canonical record without the
    id, so a copy under another id shares it. That covers the episode spec and start digest, each decision's input
    digest, policy version, fingerprints, sampling settings and sample (a flow decision's initial noise among it), and
    every step. Two independent token draws can match token for token, and the record keeps no noise that tells them
    apart, so a trajectory holding a ``categorical`` decision keeps its id in the identity: only a copy under the same
    id shares it."""
    return _identity_of(trajectory, to_json_dict(trajectory)["data"])


def _publish_once(path: Path, data: bytes) -> bool:
    """Publish ``data`` at ``path`` atomically unless a file is there, or a concurrent writer publishes one first;
    returns whether this call published. A file already there is never replaced."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = create_staged_file(path.parent, path.name)
    try:
        staged.write_bytes(data)
        return publish_staged_file_once(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _write_bytes_once(path: Path, data: bytes) -> None:
    """Publish ``data`` at ``path``; a file already there, or one a concurrent writer published first, must hold
    exactly ``data``."""
    if not _publish_once(path, data) and path.read_bytes() != data:
        raise FileExistsError(f"{path} already holds different content; stored records are immutable")


class ImageStore:
    """Frames stored losslessly as PNG under ``root/<digest[:2]>/<digest>.png``. :meth:`get` decodes and re-hashes, so a
    changed or swapped file raises instead of feeding the wrong pixels to a policy."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, ref: ImageRef) -> Path:
        return self.root / ref.digest[:2] / f"{ref.digest}.png"

    def put(self, pixels: np.ndarray, camera: str) -> ImageRef:
        frame = _require_frame(pixels)
        ref = ImageRef(
            digest=pixel_digest(frame),
            camera=camera,
            height=frame.shape[0],
            width=frame.shape[1],
            channels=frame.shape[2],
        )
        destination = self.path(ref)
        if not destination.exists():
            buffer = io.BytesIO()
            Image.fromarray(frame[..., 0] if frame.shape[2] == 1 else frame).save(buffer, format="PNG")
            # The name covers the pixels, not the PNG bytes, and get() checks the pixels: another writer's file stays.
            _publish_once(destination, buffer.getvalue())
        return ref

    def get(self, ref: ImageRef) -> np.ndarray:
        with Image.open(self.path(ref)) as image:
            pixels = np.asarray(image)
        if pixels.ndim == 2:
            pixels = pixels[..., None]
        if pixels.shape != (ref.height, ref.width, ref.channels) or pixel_digest(pixels) != ref.digest:
            raise ValueError(f"{self.path(ref)} does not hold the frame {ref.digest}; the store was modified")
        return pixels

    def contains(self, ref: ImageRef) -> bool:
        return self.path(ref).is_file()


class TensorStore:
    """Tensors stored as safetensors files under ``root/<digest[:2]>/<digest>.safetensors``, one tensor per file. Equal
    tensors give equal file bytes, and :meth:`get` re-hashes what it reads, so a changed or swapped file raises
    instead of feeding a trainer another trace."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, ref: TensorRef) -> Path:
        return self.root / ref.digest[:2] / f"{ref.digest}.safetensors"

    def put(self, array: np.ndarray) -> TensorRef:
        tensor = _validate_tensor(array)
        ref = TensorRef(digest=tensor_digest(tensor), dtype=tensor.dtype.name, shape=tensor.shape)
        # The name covers the values, not the file bytes, and get() checks the values: another writer's file stays.
        _publish_once(self.path(ref), safetensors.numpy.save({_TENSOR_KEY: tensor}))
        return ref

    def get(self, ref: TensorRef) -> np.ndarray:
        stored = safetensors.numpy.load(self.path(ref).read_bytes())
        tensor = stored.get(_TENSOR_KEY) if len(stored) == 1 else None
        if (
            tensor is None
            or tensor.dtype.name != ref.dtype
            or tensor.shape != ref.shape
            or tensor_digest(tensor) != ref.digest
        ):
            raise ValueError(
                f"{self.path(ref)} does not hold the {ref.dtype} tensor {ref.digest} of shape {list(ref.shape)}; "
                "the store was modified"
            )
        return tensor

    def contains(self, ref: TensorRef) -> bool:
        return self.path(ref).is_file()


class TrajectoryStore:
    """One versioned JSON file per trajectory under ``root/trajectories/``, beside the :class:`ImageStore` its frames
    live in (``root/images/``) and the :class:`TensorStore` its sampling traces live in (``root/tensors/``). Writing
    checks that every frame and tensor is stored; rewriting an id with other content raises, and so does writing a
    rollout the store already holds under another id. Each write claims its :func:`trajectory_identity` under
    ``root/identities/``, so a trajectory written before claims existed is not compared."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.images = ImageStore(self.root / "images")
        self.tensors = TensorStore(self.root / "tensors")

    def path(self, trajectory_id: str) -> Path:
        if not trajectory_id or "/" in trajectory_id or trajectory_id.startswith("."):
            raise ValueError(f"trajectory id {trajectory_id!r} is not a plain file name")
        return self.root / "trajectories" / f"{trajectory_id}.json"

    def write(self, trajectory: RobotTrajectory) -> Path:
        stored = (
            ("frames", trajectory.image_refs(), self.images),
            ("tensors", trajectory.tensor_refs(), self.tensors),
        )
        for noun, refs, store in stored:
            missing = [ref.digest for ref in refs if not store.contains(ref)]
            if missing:
                raise FileNotFoundError(
                    f"trajectory {trajectory.trajectory_id!r} names {len(missing)} {noun} not in {store.root}, first "
                    f"{missing[0]}; put every one through {type(store).__name__}.put before writing the trajectory"
                )
        destination = self.path(trajectory.trajectory_id)
        payload = to_json_dict(trajectory)
        identity = _identity_of(trajectory, payload["data"])
        claim = self.root / "identities" / identity[:2] / identity
        claimed = _publish_once(claim, trajectory.trajectory_id.encode())
        if not claimed and (holder := claim.read_text()) != trajectory.trajectory_id:
            raise FileExistsError(
                f"trajectory {trajectory.trajectory_id!r} records the same rollout as {holder!r}, which {self.root} "
                f"already holds (identity {identity}); a store holds each rollout once"
            )
        try:
            _write_bytes_once(destination, canonical_json(payload))
        except BaseException:
            # The claim names this id, whose file now holds other content or none.
            if claimed:
                claim.unlink(missing_ok=True)
            raise
        return destination

    def read(self, trajectory_id: str) -> RobotTrajectory:
        return from_json_dict(RobotTrajectory, json.loads(self.path(trajectory_id).read_bytes()))

    def trajectory_ids(self) -> list[str]:
        directory = self.root / "trajectories"
        return sorted(p.stem for p in directory.glob("*.json")) if directory.is_dir() else []

    def __iter__(self) -> Iterator[RobotTrajectory]:
        return (self.read(trajectory_id) for trajectory_id in self.trajectory_ids())


@dataclass(frozen=True)
class ManifestEntry:
    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ArtifactManifest:
    """A named, hashed list of files relative to a root. :attr:`digest` names the whole manifest, so a config that
    records it pins every byte the run read."""

    name: str
    entries: tuple[ManifestEntry, ...]
    metadata: dict[str, Any]

    def __post_init__(self):
        paths = [entry.path for entry in self.entries]
        if paths != sorted(set(paths)):
            raise ValueError(f"manifest {self.name!r}: entries must be unique and sorted by path")

    @property
    def digest(self) -> str:
        return sha256_hex(canonical_json(to_json_dict(self)["data"]))


def build_manifest(
    root: str | Path, paths: Iterable[str | Path], name: str, metadata: dict[str, Any]
) -> ArtifactManifest:
    """A manifest of ``paths`` (relative to ``root``, or absolute under it as spelled), hashing each file now. An entry
    keeps the path it was given: through a symbolic link it hashes the target, so :func:`verify_manifest` raises once
    the link names other bytes. A path that leaves ``root``, by ``..`` or by a link, raises."""
    root = Path(root).absolute()
    resolved_root = root.resolve()
    entries = []
    for path in paths:
        requested = root / path
        inside = (
            requested.is_relative_to(root)
            and ".." not in requested.relative_to(root).parts
            and requested.resolve().is_relative_to(resolved_root)
        )
        if not inside or not requested.is_file():
            raise ValueError(f"manifest {name!r}: {path} is not a file inside {root}")
        entries.append(
            ManifestEntry(
                path=requested.relative_to(root).as_posix(),
                sha256=file_sha256(requested),
                size=requested.stat().st_size,
            )
        )
    return ArtifactManifest(name=name, entries=tuple(sorted(entries, key=lambda e: e.path)), metadata=metadata)


def write_manifest(manifest: ArtifactManifest, path: str | Path) -> Path:
    destination = Path(path)
    _write_bytes_once(destination, canonical_json(to_json_dict(manifest)))
    return destination


def read_manifest(path: str | Path) -> ArtifactManifest:
    return from_json_dict(ArtifactManifest, json.loads(Path(path).read_bytes()))


def verify_manifest(manifest: ArtifactManifest, root: str | Path) -> None:
    """Raises when a listed file under ``root`` is missing or differs in size or sha256."""
    root = Path(root)
    problems = []
    for entry in manifest.entries:
        path = root / entry.path
        if not path.is_file():
            problems.append(f"{entry.path}: missing")
        elif path.stat().st_size != entry.size or file_sha256(path) != entry.sha256:
            problems.append(f"{entry.path}: changed")
    if problems:
        raise ValueError(
            f"manifest {manifest.name!r} ({manifest.digest}) no longer matches {root}: {problems[:10]}"
            + (f" and {len(problems) - 10} more" if len(problems) > 10 else "")
        )
