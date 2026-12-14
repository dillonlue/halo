"""The robotics results registry: check its numbers against the committed episode records, render tables and figures.

experiments.json is the one home of every reported number. `check` recounts the ten-seed matrix from
evidence/ten-seed-matrix/episodes.csv and extra-seed23.csv and fails on any difference; `tables` prints the result
tables in Markdown; `figures --out DIR` writes SVG figures (standard library only) outside the repository.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence" / "ten-seed-matrix"
FAMILY = {"smol": "SmolVLA", "ministral": "Ministral 3B"}
SUITE = {"spatial": "LIBERO-Spatial", "object": "LIBERO-Object"}
NEW_SEEDS = {31, 41, 53, 61, 71, 83, 97, 109}
BENCHMARK_LABELS = {
    "ifeval": "IFEval",
    "ifbench": "IFBench",
    "multi_if": "Multi-IF",
    "mmlu_redux_2": "MMLU-Redux",
    "mmlu_pro": "MMLU-Pro",
    "triviaqa_unfiltered_validation": "TriviaQA",
    "simpleqa": "SimpleQA",
    "math_500": "MATH-500",
    "gsm8k_main": "GSM8K",
    "svamp": "SVAMP",
    "aime_2026": "AIME 2026",
    "bfcl_v4_non_live": "BFCL v4",
}


def load_registry() -> dict:
    return json.loads((HERE / "experiments.json").read_text())


def _by_id(registry: dict) -> dict:
    return {e["id"]: e for e in registry["experiments"]}


def _read_episodes(name: str) -> list[dict]:
    with (EVIDENCE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def _recount(rows: list[dict]) -> dict:
    """Successes, per-seed counts, terminations and paired gains/losses per (policy, suite, stage)."""
    cells: dict = defaultdict(
        lambda: {"successes": 0, "attempts": 0, "per_seed": defaultdict(int), "end": defaultdict(int)}
    )
    outcome = {}
    for r in rows:
        key = (r["policy"], r["suite"], r["stage"])
        ok = int(r["success"])
        cell = cells[key]
        cell["successes"] += ok
        cell["attempts"] += 1
        cell["per_seed"][int(r["seed"])] += ok
        cell["end"][r["termination"]] += 1
        outcome[(r["policy"], r["suite"], r["stage"], r["seed"], r["task_id"], r["start"])] = ok
    for (policy, suite, stage), cell in cells.items():
        if stage != "grpo":
            continue
        pairs = [
            (outcome[(policy, suite, "baseline", *k[3:])], v)
            for k, v in outcome.items()
            if k[:3] == (policy, suite, "grpo")
        ]
        cell["gains"] = sum(1 for b, g in pairs if g > b)
        cell["losses"] = sum(1 for b, g in pairs if b > g)
    return cells


def check(registry: dict) -> list[str]:
    """Every difference between the registry's ten-seed entries and a recount of the committed episode records."""
    entries = _by_id(registry)
    problems = []
    for prefix, name in (("ten-seed", "episodes.csv"), ("extra-seed23-states2-4", "extra-seed23.csv")):
        for (policy, suite, stage), cell in _recount(_read_episodes(name)).items():
            entry = entries.get(f"{prefix}/{policy}/{suite}/{stage}")
            if entry is None:
                problems.append(f"{prefix}/{policy}/{suite}/{stage}: in the episode records, not in the registry")
                continue
            got = {"successes": cell["successes"], "attempts": cell["attempts"]}
            if prefix == "ten-seed":
                got["per_seed_successes_of_20"] = {str(s): n for s, n in sorted(cell["per_seed"].items())}
                got["eight_new_seeds"] = {
                    "seeds": sorted(NEW_SEEDS),
                    "successes": sum(n for s, n in cell["per_seed"].items() if s in NEW_SEEDS),
                    "attempts": 20 * len(NEW_SEEDS),
                }
                if stage == "grpo":
                    got["paired_vs_baseline"] = {"gains": cell["gains"], "losses": cell["losses"]}
            for field, value in got.items():
                want = entry.get(field)
                if field == "paired_vs_baseline" and want is not None:
                    want = {k: want[k] for k in ("gains", "losses")}
                if want != value:
                    problems.append(f"{entry['id']}.{field}: registry {want!r}, episode records {value!r}")
    return problems


def _rate(entry: dict) -> str:
    return f"{entry['successes']}/{entry['attempts']} ({100 * entry['successes'] / entry['attempts']:.1f}%)"


def tables(registry: dict) -> str:
    e = _by_id(registry)
    out = [
        "| Suite | Policy | Before GRPO | After GRPO | Change (pp) | Gains / losses | Status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for suite in ("spatial", "object"):
        for policy in ("smol", "ministral"):
            b, g = e[f"ten-seed/{policy}/{suite}/baseline"], e[f"ten-seed/{policy}/{suite}/grpo"]
            pp = 100 * (g["successes"] - b["successes"]) / b["attempts"]
            paired = g.get("paired_vs_baseline") or {}
            out.append(
                f"| {SUITE[suite]} | {FAMILY[policy]} | {_rate(b)} | {_rate(g)} | {pp:+.1f} | "
                f"{paired.get('gains')} / {paired.get('losses')} | {g['verification_status']} |"
            )
    out += [
        "",
        "| Sampling seed | SmolVLA Spatial | Ministral Spatial | SmolVLA Object | Ministral Object |",
        "|---:|---:|---:|---:|---:|",
    ]
    cols = [(p, s) for s in ("spatial", "object") for p in ("smol", "ministral")]
    for seed in e["ten-seed/smol/spatial/baseline"]["sampling_seeds"]:
        cells = [
            f"{e[f'ten-seed/{p}/{s}/baseline']['per_seed_successes_of_20'][str(seed)]} → "
            f"{e[f'ten-seed/{p}/{s}/grpo']['per_seed_successes_of_20'][str(seed)]}"
            for p, s in cols
        ]
        out.append(f"| {seed} | " + " | ".join(cells) + " |")
    out += ["", "| Id | Successes / attempts | Protocol | Status |", "|---|---:|---|---|"]
    for entry in registry["experiments"]:
        if entry["id"].startswith(
            ("ministral-early-toolcall", "ministral-native-tools", "ministral-general-capability", "gem4/")
        ):
            score = f"{entry['successes']}/{entry['attempts']}" if entry["successes"] is not None else "null"
            out.append(
                f"| {entry['id']} | {score} | {entry['protocol'] or 'not recorded'} | {entry['verification_status']} |"
            )
    return "\n".join(out)


def _svg_bars(
    title: str, groups: list[tuple[str, list[tuple[str, float, str]]]], y_max: float, y_label: str, width: int = 640
) -> str:
    """A grouped bar chart as SVG text: groups of (label, value, colour) bars, each bar labelled with its value."""
    height, left, bottom, top = 320, 60, 50, 50
    plot_h = height - bottom - top
    slot = (width - left - 20) / max(1, len(groups))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="11">',
        f'<text x="{width / 2}" y="20" text-anchor="middle" font-size="13">{title}</text>',
        f'<text x="14" y="{top + plot_h / 2}" transform="rotate(-90 14 {top + plot_h / 2})" text-anchor="middle">{y_label}</text>',
    ]
    zero_y = (
        top + plot_h * (y_max / (2 * y_max)) if any(v < 0 for _, bars in groups for _, v, _ in bars) else top + plot_h
    )
    scale = (zero_y - top) / y_max
    parts.append(f'<line x1="{left}" y1="{zero_y:.1f}" x2="{width - 20}" y2="{zero_y:.1f}" stroke="black"/>')
    legend = {label: colour for _, bars in groups for label, _, colour in bars}
    if len(legend) > 1:
        for k, (label, colour) in enumerate(legend.items()):
            parts.append(f'<rect x="{left + 10 + 110 * k}" y="28" width="10" height="10" fill="{colour}"/>')
            parts.append(f'<text x="{left + 24 + 110 * k}" y="37">{label}</text>')
    for i, (group, bars) in enumerate(groups):
        bar_w = slot * 0.8 / len(bars)
        x0 = left + i * slot + slot * 0.1
        for j, (label, value, colour) in enumerate(bars):
            x = x0 + j * bar_w
            h = abs(value) * scale
            y = zero_y - h if value >= 0 else zero_y
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.9:.1f}" height="{h:.1f}" fill="{colour}"><title>{label}: {value:g}</title></rect>'
            )
            ty = y - 4 if value >= 0 else y + h + 12
            parts.append(f'<text x="{x + bar_w * 0.45:.1f}" y="{ty:.1f}" text-anchor="middle">{value:g}</text>')
        lines = "".join(
            f'<tspan x="{x0 + slot * 0.4:.1f}" dy="{0 if n == 0 else 13}">{line}</tspan>'
            for n, line in enumerate(group.split(", "))
        )
        parts.append(f'<text y="{height - bottom + 16}" text-anchor="middle">{lines}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def figures(registry: dict, out_dir: Path) -> list[Path]:
    """Write the result figures as SVG files: the paired results, SmolVLA's change per seed and Ministral's general scores."""
    e = _by_id(registry)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = []
    for suite in ("spatial", "object"):
        for policy in ("smol", "ministral"):
            b, g = e[f"ten-seed/{policy}/{suite}/baseline"], e[f"ten-seed/{policy}/{suite}/grpo"]
            groups.append(
                (
                    f"{FAMILY[policy]}, {SUITE[suite]}",
                    [("before GRPO", b["successes"], "#8aa1c1"), ("after GRPO", g["successes"], "#2b5d9b")],
                )
            )
    paired = out_dir / "main-paired-results.svg"
    paired.write_text(
        _svg_bars(
            "Successes out of 200: 20 starts x 10 sampling seeds (RL on Spatial only)",
            groups,
            200,
            "successful episodes",
        )
    )
    seeds = e["ten-seed/smol/spatial/baseline"]["sampling_seeds"]
    groups = []
    for seed in seeds:
        diff = (
            e["ten-seed/smol/spatial/grpo"]["per_seed_successes_of_20"][str(seed)]
            - e["ten-seed/smol/spatial/baseline"]["per_seed_successes_of_20"][str(seed)]
        )
        colour = "#2a7a4a" if diff > 0 else "#b33" if diff < 0 else "#999"
        groups.append((f"{seed}{'*' if seed == 11 else ''}", [("change", diff, colour)]))
    per_seed = out_dir / "smolvla-spatial-per-seed.svg"
    per_seed.write_text(
        _svg_bars(
            "SmolVLA LIBERO-Spatial: GRPO minus baseline successes per seed (* selected the checkpoint)",
            groups,
            5,
            "change of 20",
        )
    )
    general = [e[f"ministral-general-capability/{k}"] for k in ("base", "checkpoint-250", "recovery-75")]
    benchmarks = list(general[0]["by_benchmark"])
    colours = ("#999999", "#8aa1c1", "#2b5d9b")
    labels = ("base", "robotics SFT", "mixed SFT")
    groups = [
        (
            BENCHMARK_LABELS[name],
            [
                (label, entry["by_benchmark"][name], colour)
                for label, entry, colour in zip(labels, general, colours, strict=True)
            ],
        )
        for name in benchmarks
    ]
    capability = out_dir / "ministral-general-capability.svg"
    capability.write_text(
        _svg_bars(
            "Ministral 3B general benchmark, correct of 30 per task (joint VLA SFT, no surviving record: 7 of 360)",
            groups,
            30,
            "correct",
            width=960,
        )
    )
    return [paired, per_seed, capability]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("tables")
    fig = sub.add_parser("figures")
    fig.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    registry = load_registry()
    if args.cmd == "check":
        problems = check(registry)
        lines = [*problems, "registry matches the episode records" if not problems else f"{len(problems)} differences"]
        sys.stdout.write("\n".join(lines) + "\n")
        return 1 if problems else 0
    if args.cmd == "tables":
        sys.stdout.write(tables(registry) + "\n")
        return 0
    sys.stdout.write("".join(f"{path}\n" for path in figures(registry, args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
