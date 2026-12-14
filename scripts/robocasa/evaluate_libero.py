#!/usr/bin/env python
"""Score a flow policy on native LIBERO in one command: build the halo-libero simulator environment under --sim-env
when it is absent, run --model on each frozen --cohort (by default LIBERO-Spatial's and LIBERO-Object's ten tasks at
init states 0 and 1) with collect_rollouts.py on servers it starts and stops, score each store with
report_evaluation.py, and print one JSON line with successes, attempts and success rate, also written to
<out>/score.json."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

from halo.robotics.evaluation.cohorts import read_cohort
from scripts.robocasa import collect_rollouts, report_evaluation

REPO_ROOT = Path(__file__).resolve().parents[2]
COHORTS = REPO_ROOT / "examples" / "rl" / "libero" / "cohorts"
DEFAULT_COHORTS = (COHORTS / "libero-spatial-primary.json", COHORTS / "libero-object-primary.json")
LIBERO_REPOSITORY = "https://github.com/Lifelong-Robot-Learning/LIBERO"
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SIMULATOR_PACKAGE = REPO_ROOT / "packages" / "halo-libero"
RUN_NAME = "score"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--policy",
        required=True,
        help="collect_rollouts.py's policy kind: smolvla, flow_expert or command_flow_expert",
    )
    parser.add_argument("--model", required=True, help="checkpoint directory, or a Hub repository with --revision")
    parser.add_argument("--revision", default=None, help="commit of a Hub --model, which it is downloaded at")
    parser.add_argument("--seed", type=int, required=True, help="sampling seed of every episode's policy noise")
    parser.add_argument(
        "--cohort",
        type=Path,
        action="append",
        default=None,
        help="frozen cohort to score, once per cohort (default: the LIBERO-Spatial and LIBERO-Object primary cohorts)",
    )
    parser.add_argument(
        "--sim-env", type=Path, required=True, help="directory of the simulator environment, built when absent"
    )
    parser.add_argument(
        "--sim-workers",
        type=int,
        default=None,
        help="simulator servers per cohort (default: one per episode, so every episode starts on a fresh server)",
    )
    parser.add_argument("--original-flow-noise", action="store_true", help="Replay Gemma flow-decision/1 draws")
    parser.add_argument("--reset-sequences", type=Path, help="Unscored cohort resets before specific starts")
    parser.add_argument("--sim-gpus", default="", help="CUDA device ids the servers render on, one per worker in turn")
    parser.add_argument("--device", default="cuda", help="device of the policy (default cuda)")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the rollouts, reports and score")
    args = parser.parse_args(argv)
    args.cohort = args.cohort or list(DEFAULT_COHORTS)
    return args


def _run(command: list, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


def _check_out_libero(checkout: Path) -> None:
    """LIBERO at LIBERO_COMMIT in ``checkout``, fetched alone; raises for a checkout at another commit or edited."""
    if not (checkout / ".git").is_dir():
        _run(["git", "init", "--quiet", checkout])
        _run(["git", "-C", checkout, "fetch", "--quiet", "--depth", "1", LIBERO_REPOSITORY, LIBERO_COMMIT])
        _run(["git", "-C", checkout, "-c", "advice.detachedHead=false", "checkout", "--quiet", "FETCH_HEAD"])
    head = subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    edits = subprocess.run(
        ["git", "-C", checkout, "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    if head.stdout.strip() != LIBERO_COMMIT or edits:
        raise SystemExit(f"{checkout} is not a clean LIBERO checkout at {LIBERO_COMMIT}; remove it to fetch it again")


def ensure_simulator_environment(directory: Path) -> Path:
    """The interpreter of the halo-libero environment under ``directory``, built there first unless its LIBERO config,
    written last, exists: Python 3.11 and packages/halo-libero's locked dependencies, LIBERO at LIBERO_COMMIT installed
    editable, robosuite's file logging turned off, and LIBERO's config. uv's cache and Python live under
    ``directory`` too, and nothing is installed into the running image."""
    venv, checkout, config_dir = directory / "venv", directory / "LIBERO", directory / "libero-config"
    python = venv / "bin" / "python"
    if (config_dir / "config.yaml").is_file():
        return python
    directory.mkdir(parents=True, exist_ok=True)
    _check_out_libero(checkout)
    uv_env = {
        **os.environ,
        "UV_PROJECT_ENVIRONMENT": str(venv),
        "UV_CACHE_DIR": str(directory / "uv-cache"),
        "UV_PYTHON_INSTALL_DIR": str(directory / "python"),
        # The image copies from uv's cache; on one filesystem a hardlink keeps a single copy of each file.
        "UV_LINK_MODE": "hardlink",
    }
    # The lock pins Python 3.11, which the image's 3.12 does not satisfy, so uv downloads it.
    _run(["uv", "sync", "--frozen", "--inexact", "--no-dev", "--python", "3.11"], cwd=SIMULATOR_PACKAGE, env=uv_env)
    # LIBERO's top-level libero/ has no __init__.py, which only setuptools' compat editable mode maps.
    install = ["uv", "pip", "install", "--python", python, "--no-deps", "-C", "editable_mode=compat", "-e", checkout]
    _run(install, env=uv_env)
    shutil.rmtree(checkout / "libero.egg-info", ignore_errors=True)
    site = subprocess.run(
        [python, "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    macros = Path(site) / "robosuite" / "macros.py"
    source = macros.read_bytes()
    if source.count(b'FILE_LOGGING_LEVEL = "DEBUG"') != 1:
        raise SystemExit(f"{macros} sets FILE_LOGGING_LEVEL otherwise than robosuite 1.4.0; check the robosuite pin")
    # robosuite 1.4.0 logs to a shared /tmp/robosuite.log, which another user's file makes every import fail. The
    # frozen cohorts' robosuite digest covers this file and the private copy robosuite reads in its place.
    patched = macros.with_suffix(".new")
    patched.write_bytes(source.replace(b'FILE_LOGGING_LEVEL = "DEBUG"', b"FILE_LOGGING_LEVEL = None"))
    os.replace(patched, macros)
    shutil.copyfile(macros, macros.with_name("macros_private.py"))
    libero = checkout / "libero" / "libero"
    (config_dir / "datasets").mkdir(parents=True, exist_ok=True)
    paths = {
        "assets": libero / "assets",
        "bddl_files": libero / "bddl_files",
        "benchmark_root": libero,
        "datasets": config_dir / "datasets",
        "init_states": libero / "init_files",
    }
    (config_dir / "config.yaml").write_text("".join(f"{key}: {path}\n" for key, path in paths.items()))
    return python


def _resolve_model(model: str, revision: str | None) -> str:
    """``model`` itself when it is a directory, else the Hub snapshot of that repository at ``revision``, which a
    score needs to name what it scored."""
    if Path(model).is_dir():
        if revision is not None:
            raise SystemExit(f"--model {model} is a local directory, which --revision cannot name; drop --revision")
        return model
    if revision is None:
        raise SystemExit(f"--model {model} is not a local directory; give the Hub commit to score with --revision")
    return snapshot_download(model, revision=revision)


def _score_cohort(args: argparse.Namespace, model: str, sim_python: Path, path: Path) -> tuple[str, dict]:
    """Runs ``model`` once on every episode of the cohort at ``path``: the cohort's name and its counts from the
    report."""
    cohort = read_cohort(path)
    directory = args.out / cohort.name
    store = directory / "rollouts"
    workers = args.sim_workers or len(cohort.episodes)
    flags = ["--policy", args.policy, "--model", model, "--cohort", path, "--seed", args.seed, "--group-size", 1]
    flags += ["--feedback", "none", "--sim-python", sim_python, "--sim-workers", workers, "--sim-gpus", args.sim_gpus]
    flags += ["--device", args.device, "--store", store]
    if args.original_flow_noise:
        flags.append("--original-flow-noise")
    if args.reset_sequences is not None:
        flags += ["--reset-sequences", args.reset_sequences]
    if collect_rollouts.main([str(flag) for flag in flags]) != 0:
        raise SystemExit(f"collect_rollouts.py failed on cohort {cohort.name!r}")
    report_evaluation.main(["--cohort", str(path), "--run", f"{RUN_NAME}={store}", "--out", str(directory)])
    metrics = json.loads((directory / "report.json").read_text())["runs"][RUN_NAME]["metrics"]
    counts = {"successes": metrics["successes"], "attempts": metrics["episodes"]}
    return cohort.name, {"digest": cohort.digest, **counts, "success_rate": metrics["success_rate"]}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"--out {args.out} is not empty; give a new directory, since a store adds to what it holds")
    sim_python = ensure_simulator_environment(args.sim_env.resolve())
    # The launched servers inherit this process's environment.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["LIBERO_CONFIG_PATH"] = str(args.sim_env.resolve() / "libero-config")
    model = _resolve_model(args.model, args.revision)
    cohorts = dict(_score_cohort(args, model, sim_python, path) for path in args.cohort)
    successes = sum(cohort["successes"] for cohort in cohorts.values())
    attempts = sum(cohort["attempts"] for cohort in cohorts.values())
    score = {
        "event": "score",
        "policy": args.policy,
        "model": args.model,
        "revision": args.revision,
        "seed": args.seed,
        "successes": successes,
        "attempts": attempts,
        "success_rate": successes / attempts,
        "cohorts": cohorts,
    }
    (args.out / "score.json").write_text(json.dumps(score, indent=1))
    print(json.dumps(score), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
