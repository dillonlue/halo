"""Prepare an independent environment for the GEM-4 prompt-64 Spatial comparison."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.robocasa import evaluate_libero

BASE = Path(__file__).resolve().parent
LIBERO = "cde5306e36f3602ad3624665e6bdc57d759160df7e23b05d26c0605499ab6417"
SERVER = "cc2246963a3f4a0ac4f4b0842499cb32d84339163deb27af9a58c3a103cb9696"
ROBOSUITE = "3745a6e214ac23d081d55b1edcd51f46597c827c21e1112a2f2f8e43706b55ba"
PRIMARY = "54ff1e92356d6996eb5e51f533f58b7e6a7a151fd8eb8364ca5285ef78c89186"


def verify(root: Path, expected: str) -> None:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*.py") if p.is_file()):
        data = path.read_bytes()
        digest.update(f"{path.relative_to(root).as_posix()}\0{len(data)}\0".encode() + data)
    if digest.hexdigest() != expected:
        raise RuntimeError(f"Unexpected {root} digest {digest.hexdigest()}, expected {expected}")
    sys.stdout.write(f"{root} {expected}\n")


def prepare_sources(root: Path, out: Path) -> Path:
    source = out / "source"
    source.mkdir(parents=True)
    for name in ("LICENSE", "APACHE-2.0.txt"):
        shutil.copyfile(root / name, source / name)
    for package in ("halo-libero", "halo-simulator-server"):
        src, dst = root / "packages" / package, source / "packages" / package
        shutil.copytree(src / "src", dst / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(src / "pyproject.toml", dst / "pyproject.toml")
    simulator = source / "packages" / "halo-libero"
    shutil.copyfile(root / "packages" / "halo-libero" / "uv.lock", simulator / "uv.lock")
    subprocess.run(["git", "apply", str(BASE / "gemma-sim.patch")], cwd=source, check=True)
    verify(simulator / "src" / "halo_libero", LIBERO)
    verify(source / "packages" / "halo-simulator-server" / "src" / "halo_simulator_server", SERVER)
    return simulator


def restore_logging(package: Path) -> None:
    verify(package, PRIMARY)
    macros = package / "macros.py"
    # The historical GNU sed replacement consumed the carriage return on this line.
    orig = macros.read_bytes()
    data = orig.replace(b"FILE_LOGGING_LEVEL = None\r\n", b"FILE_LOGGING_LEVEL = None\n")
    if data == orig:
        raise RuntimeError(f"Unexpected robosuite macro file {macros}")
    tmp = macros.with_suffix(".new")
    tmp.write_bytes(data)
    tmp.replace(macros)
    macros.with_name("macros_private.py").unlink()
    verify(package, ROBOSUITE)


def ensure_original_simulator(directory: Path) -> Path:
    """Keep the patched editable packages outside the checkout and separate from the primary simulator."""
    root = Path.cwd().resolve()
    out = directory.resolve()
    marker = out / "original-spatial.sha256"
    if out == root or root in out.parents:
        raise SystemExit("Use a new directory outside the checkout for this isolated simulator.")
    if marker.exists() and marker.read_text().strip() == LIBERO:
        verify(out / "source/packages/halo-libero/src/halo_libero", LIBERO)
        verify(out / "source/packages/halo-simulator-server/src/halo_simulator_server", SERVER)
        verify(out / "venv/lib/python3.11/site-packages/robosuite", ROBOSUITE)
        if not (out / "libero-config/config.yaml").is_file():
            raise RuntimeError(f"Missing LIBERO configuration under {out}")
        return out
    if out.exists():
        raise SystemExit("Use a fresh --sim-env for the original cohort. Never reuse the stock environment.")

    original = evaluate_libero.SIMULATOR_PACKAGE
    try:
        evaluate_libero.SIMULATOR_PACKAGE = prepare_sources(root, out)
        python = evaluate_libero.ensure_simulator_environment(out)
    finally:
        evaluate_libero.SIMULATOR_PACKAGE = original
    purelib = subprocess.check_output(
        [python, "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], text=True
    )
    package = (Path(purelib.strip()) / "robosuite").resolve()
    if out not in package.parents:
        raise RuntimeError(f"Refusing to modify a shared package {package}")
    restore_logging(package)
    marker.write_text(LIBERO + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New simulator directory outside the checkout")
    out = ensure_original_simulator(parser.parse_args().directory)
    sys.stdout.write(f"Ready for evaluate_libero.py --sim-env {out}\n")


if __name__ == "__main__":
    main()
