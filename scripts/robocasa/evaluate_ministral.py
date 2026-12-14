"""Evaluate original Ministral through Halo's robot tools or its trained command-flow policy on the same starts."""

import argparse
import asyncio
import dataclasses
import json
import os
import sys

import torch
from transformers import AutoModelForImageTextToText

from competition.neso.neso_sft_data import MODEL, MODEL_REVISION, load_processor
from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.evaluation.cohorts import EvaluationSettings, read_cohort, write_cohort
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.libero_chat_policy import LiberoChatPolicy
from halo.robotics.rollouts.decision_draws import _decision_seed
from halo.robotics.rollouts.policy_workers import ChatModelWorker
from scripts.robocasa import collect_rollouts, evaluate_libero, report_evaluation

MAX_TOKENS = 1536


class ToolWorker(ChatModelWorker):
    """ChatModelWorker decodes one decision per batch. Key its sample exactly once, independent of server order."""

    def __init__(self, model, processor, seed):
        super().__init__(model, processor, policy_version=0, max_new_tokens=MAX_TOKENS)
        self.seed = seed

    def resolve_draw_seed(self, sampling):
        return self.seed

    def act_batch(self, payloads, sampling, keys=None):
        if not keys or len(keys) != 1 or len(payloads) != 1:
            raise ValueError("Expected one keyed chat decision")
        settings = dict(sampling, seed=_decision_seed(self.seed, keys[0], "span_tokens"))
        (answer,) = super().act_batch(payloads, settings, keys)
        return [dict(answer, span_ids=answer["token_ids"])]


def load_base(device):
    processor = load_processor()
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=MODEL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    return model.eval(), processor


def score_base(path, directory, model, processor, seed, simulator):
    """Only the sampling and execution settings change. Keep every episode id, state, scene and horizon."""
    source = read_cohort(path)
    cohort = dataclasses.replace(
        source,
        name=source.name + "-base-tools",
        settings=EvaluationSettings(None, {"temperature": 1.0, "max_new_tokens": MAX_TOKENS}),
    )
    directory.mkdir(parents=True, exist_ok=False)
    frozen = directory / "cohort.json"
    write_cohort(cohort, frozen)
    store = TrajectoryStore(directory / "rollouts")
    store.root.mkdir()
    flags = [
        "--policy",
        "chat",
        "--model",
        MODEL,
        "--cohort",
        frozen,
        "--seed",
        seed,
        "--group-size",
        1,
        "--max-new-tokens",
        MAX_TOKENS,
        "--feedback",
        "none",
        "--store",
        store.root,
        *simulator,
    ]
    args = collect_rollouts.parse_args(list(map(str, flags)))
    specs = collect_rollouts._episode_specs(args, cohort)
    settings = collect_rollouts._rollout_settings(args, cohort)
    policy = LiberoChatPolicy(
        MODEL,
        store.images,
        processor,
        TOOL_CALL_SYNTAXES[model.config.model_type],
        chunk_steps=8,
        max_command_steps=64,
    )
    worker = ToolWorker(model, processor, seed)
    rows, _ = asyncio.run(collect_rollouts._collect(args, store, policy, worker, cohort, specs, settings))
    for row in rows:
        store.write(row)
    report = ["--cohort", str(frozen), "--run", f"score={store.root}", "--out", str(directory)]
    if report_evaluation.main(report) != 0:
        raise RuntimeError("Baseline report failed")
    data = json.loads((directory / "report.json").read_text())
    metrics = data["runs"]["score"]["metrics"]
    if metrics["episodes"] != len(source.episodes) or metrics["successes"] != sum(int(r.success) for r in rows):
        raise ValueError("Incomplete or inconsistent baseline")
    episodes = [
        {
            "id": r.episode.episode_id,
            "task": r.episode.task,
            "start": r.episode.seed,
            "seed": seed,
            "success": int(r.success),
            "termination": r.termination.reason,
            "steps": len(r.transitions),
            "decisions": len(r.decisions),
            "initial_state": r.episode.expected_initial_state_digest,
            "invalid": sum(not d.output.valid for d in r.decisions),
            "trajectory": r.trajectory_id,
        }
        for r in rows
    ]
    (directory / "episodes.json").write_text(json.dumps(episodes, indent=2))
    return source.name, {
        "digest": cohort.digest,
        "source_digest": source.digest,
        "successes": metrics["successes"],
        "attempts": metrics["episodes"],
        "success_rate": metrics["success_rate"],
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    selected, _ = parser.parse_known_args(argv)
    if selected.model != MODEL:
        return evaluate_libero.main(["--policy", "command_flow_expert", *argv])
    if selected.revision not in (None, MODEL_REVISION):
        raise SystemExit(f"Base model requires revision {MODEL_REVISION}")
    args = evaluate_libero.parse_args(["--policy", "chat", *argv])
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit("Use an empty output directory")
    python = evaluate_libero.ensure_simulator_environment(args.sim_env.resolve())
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["LIBERO_CONFIG_PATH"] = str(args.sim_env.resolve() / "libero-config")
    model, processor = load_base(args.device)
    cohorts = {}
    for path in args.cohort:
        flags = ["--sim-python", python, "--sim-workers", args.sim_workers or 6, "--sim-gpus", args.sim_gpus]
        name, result = score_base(path, args.out / path.stem, model, processor, args.seed, flags)
        cohorts[name] = result
    successes = sum(c["successes"] for c in cohorts.values())
    attempts = sum(c["attempts"] for c in cohorts.values())
    score = {
        "event": "score",
        "policy": "libero_chat",
        "model": MODEL,
        "revision": MODEL_REVISION,
        "seed": args.seed,
        "successes": successes,
        "attempts": attempts,
        "success_rate": successes / attempts,
        "cohorts": cohorts,
    }
    (args.out / "score.json").write_text(json.dumps(score, indent=1))
    sys.stdout.write(json.dumps(score) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
