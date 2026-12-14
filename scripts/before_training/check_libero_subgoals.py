#!/usr/bin/env python
"""Label LIBERO demonstrations with subgoal phases and robot tool commands, and check the labels.

Reads each split manifest from ``--store`` (verified first), labels every demonstration from its gripper events and
finger gaps over ``--chunk-steps``-step chunks and checks it with ``build_subgoal_label_report``. Each ``--processor``
renders every segment's command, which must read back unchanged and fit ``LIBERO_TOOL_COMMAND_MAX_TOKENS``. Writes
``report.json`` into ``--out`` and, under ``contact_sheets/<suite>/<split>/``, a sheet of the scene and wrist frames at
each segment's first step for ``--sample`` random demonstrations per manifest (``sampled/``) and every flagged one
(``flagged/``), for a person to confirm that grasps start at the object and places over the target. Prints one summary
line per manifest and exits 1 when a span passes the bound."""

import argparse
import dataclasses
import json
import random
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

from PIL import Image, ImageDraw
from transformers import AutoConfig, AutoProcessor

from halo.robotics.artifacts import ImageStore, TrajectoryStore, read_manifest
from halo.robotics.datasets.libero_subgoals import (
    HOLDING_DELAY_STEPS,
    HOLDING_MIN_GAP_M,
    LIFT_MIN_RISE_M,
    ROTATION_MIN_DEG,
    SubgoalLabelReport,
    SubgoalPhase,
    build_subgoal_label_report,
)
from halo.robotics.datasets.splits import read_split
from halo.robotics.libero import LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES, ToolCallSyntax
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.libero_tool_commands import (
    LIBERO_TOOL_COMMAND_MAX_TOKENS,
    ToolCommand,
    find_tool_command,
    render_tool_command_ids,
)
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.schema import RobotTrajectory

# The height of one line of a sheet's text, in pixels.
_LINE_PX = 14


@dataclasses.dataclass(frozen=True)
class _Renderer:
    """One ``--processor``: what it renders a command with and reads it back in."""

    name: str
    processor: Any
    chat_template_kwargs: dict[str, Any]
    syntax: ToolCallSyntax


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifests", type=Path, nargs="+", help="LIBERO split manifests to label and check")
    parser.add_argument("--store", type=Path, required=True, help="trajectory store the manifests pin")
    parser.add_argument("--out", type=Path, required=True, help="directory for report.json and contact_sheets/")
    parser.add_argument(
        "--processor",
        action="append",
        required=True,
        help="name@revision of a processor to render every command with, once per processor",
    )
    parser.add_argument(
        "--chunk-steps",
        type=int,
        default=FlowExpertConfig.chunk_size,
        help="steps of the chunk a gripper's gap settles over, the expert's chunk_size (default %(default)s)",
    )
    parser.add_argument(
        "--sample", type=int, default=10, help="random demonstrations per manifest to draw (default %(default)s)"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the random draw (default 0)")
    return parser.parse_args(argv)


def _load_renderer(spec: str) -> _Renderer:
    name, _, revision = spec.partition("@")
    if not name or not revision:
        raise SystemExit(f"--processor {spec!r} pins no revision; name each processor as name@revision")
    model_type = AutoConfig.from_pretrained(name, revision=revision).model_type
    if model_type not in TOOL_CALL_SYNTAXES:
        raise SystemExit(
            f"--processor {spec} is a {model_type!r} model; commands render for {sorted(TOOL_CALL_SYNTAXES)}"
        )
    return _Renderer(
        name=spec,
        processor=AutoProcessor.from_pretrained(name, revision=revision),
        chat_template_kwargs=dict(VLM_CONDITIONING_FAMILIES[model_type].chat_template_kwargs),
        syntax=TOOL_CALL_SYNTAXES[model_type],
    )


def _spread(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "p90": ordered[int(0.9 * (len(ordered) - 1))],
        "min": ordered[0],
        "max": ordered[-1],
    }


def _call_kind(command: ToolCommand) -> str:
    if command.name == "set_gripper":
        return f"set_gripper {command.arguments['gripper']}"
    return f"{command.name} turning" if "eef_rotation_delta_deg" in command.arguments else command.name


def _summary(reports: Sequence[SubgoalLabelReport], chunk_steps: int) -> dict[str, Any]:
    grasps = [grasp for report in reports for grasp in report.grasps]
    gaps = [grasp.holding_gap for grasp in grasps if grasp.holding_gap is not None]
    segments = [segment for report in reports for segment in report.segments]
    phases = {}
    for phase in get_args(SubgoalPhase):
        of_phase = [segment for segment in segments if segment.phase == phase]
        lengths = [segment.stop - segment.start for segment in of_phase]
        phases[phase] = {
            "steps": sum(lengths),
            "segments": len(lengths),
            "segment_length": _spread(lengths),
            "shorter_than_chunk": sum(length < chunk_steps for length in lengths),
            "commands": dict(Counter(_call_kind(segment.command) for segment in of_phase).most_common()),
        }
    return {
        "demonstrations": len(reports),
        "patterns": dict(Counter(" ".join(f"{c:+d}" for c in report.pattern) for report in reports).most_common()),
        "holding": {
            "closes": len(grasps),
            "released_before_check": len(grasps) - len(gaps),
            "gap_m": _spread(gaps),
            "empty": sum(gap <= HOLDING_MIN_GAP_M for gap in gaps),
        },
        "lift": {
            "rise_m": _spread([grasp.rise for grasp in grasps]),
            "flat": sum(g.rise < LIFT_MIN_RISE_M for g in grasps),
        },
        "phases": phases,
        "flagged": sorted(report.trajectory_id for report in reports if report.problems),
    }


def _span_lengths(renderer: _Renderer, commands: Sequence[ToolCommand]) -> dict[str, Any]:
    """The span length of every distinct command in ``commands`` under ``renderer``; raises when a span does not read
    back as its command."""
    distinct = {json.dumps(dataclasses.asdict(command), sort_keys=True): command for command in commands}
    lengths = {}
    for key, command in distinct.items():
        ids = render_tool_command_ids(renderer.processor, command, chat_template_kwargs=renderer.chat_template_kwargs)
        if find_tool_command(renderer.processor, ids, renderer.syntax) != command:
            raise SystemExit(f"{renderer.name} renders {command} to a span that does not read back as the command")
        lengths[key] = len(ids)
    values = sorted(lengths[json.dumps(dataclasses.asdict(command), sort_keys=True)] for command in commands)
    return {
        "spans": len(values),
        "distinct": len(distinct),
        "tokens": {**_spread(values), "p99": values[int(0.99 * (len(values) - 1))]},
        "histogram": dict(sorted(Counter(8 * (value // 8) for value in values).items())),
        "longest": json.loads(max(lengths, key=lengths.__getitem__)),
    }


def _call_caption(command: ToolCommand) -> str:
    if command.name == "set_gripper":
        return f"set_gripper {command.arguments['gripper']}"
    delta = ", ".join(f"{v:+.3f}" for v in command.arguments["eef_position_delta"])
    turn = command.arguments.get("eef_rotation_delta_deg")
    return f"{command.name} [{delta}]" + (f" turn {[round(v) for v in turn]}" if turn else "")


def _contact_sheet(trajectory: RobotTrajectory, report: SubgoalLabelReport, images: ImageStore) -> Image.Image:
    """Columns of the scene frame over the wrist frame at each segment's first step and at the last step, captioned with
    the segment's phase and call, under the trajectory's id, instruction, gripper pattern and problems."""
    columns = [(s.start, s.phase, _call_caption(s.command)) for s in report.segments]
    columns.append((len(trajectory.transitions) - 1, "end", ""))
    frames = [
        [images.get(trajectory.transitions[step].observation.image(camera)) for step, _, _ in columns]
        for camera in (LIBERO_SCENE_CAMERA, LIBERO_WRIST_CAMERA)
    ]
    height, width = frames[0][0].shape[:2]
    lines = [
        trajectory.trajectory_id,
        trajectory.transitions[0].observation.instruction,
        f"gripper pattern {report.pattern}",
        *report.problems,
    ]
    top = _LINE_PX * (len(lines) + 2)
    sheet = Image.new("RGB", (width * len(columns), top + 2 * height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, line in enumerate(lines):
        draw.text((4, _LINE_PX * index), line, fill="black")
    for column, (step, phase, call) in enumerate(columns):
        draw.text((column * width + 4, top - 2 * _LINE_PX), f"t={step} {phase}", fill="black")
        draw.text((column * width + 4, top - _LINE_PX), call, fill="black")
        for row, camera_frames in enumerate(frames):
            sheet.paste(Image.fromarray(camera_frames[column]), (column * width, top + row * height))
    return sheet


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = TrajectoryStore(args.store)
    renderers = [_load_renderer(spec) for spec in args.processor]
    args.out.mkdir(parents=True, exist_ok=True)
    checked: dict[str, Any] = {}
    over_bound = []
    for path in args.manifests:
        manifest = read_manifest(path)
        suite = manifest.metadata.get("dataset", {}).get("suite")
        if suite is None:
            raise SystemExit(f"{path} names no LIBERO suite under its metadata's dataset; it is no LIBERO manifest")
        name = f"{suite}/{manifest.metadata['split']}"
        if name in checked:
            raise SystemExit(f"two manifests name the {name} split; give each split once")
        reports = {
            trajectory.trajectory_id: build_subgoal_label_report(trajectory, chunk_steps=args.chunk_steps)
            for trajectory in read_split(store, path)
        }
        summary = _summary(list(reports.values()), args.chunk_steps)
        commands = [segment.command for report in reports.values() for segment in report.segments]
        summary["spans"] = {renderer.name: _span_lengths(renderer, commands) for renderer in renderers}
        over_bound += [
            f"{name} under {renderer}: {spans['tokens']['max']} tokens"
            for renderer, spans in summary["spans"].items()
            if spans["tokens"]["max"] > LIBERO_TOOL_COMMAND_MAX_TOKENS
        ]
        sampled = random.Random(args.seed).sample(sorted(reports), min(args.sample, len(reports)))
        for kind, trajectory_ids in (("sampled", sampled), ("flagged", summary["flagged"])):
            sheets = args.out / "contact_sheets" / name / kind
            sheets.mkdir(parents=True, exist_ok=True)
            for trajectory_id in trajectory_ids:
                sheet = _contact_sheet(store.read(trajectory_id), reports[trajectory_id], store.images)
                sheet.save(sheets / f"{trajectory_id}.png")
        checked[name] = {
            "manifest": str(path),
            "digest": manifest.digest,
            **summary,
            "sampled": sampled,
            "labels": {
                trajectory_id: {
                    key: value
                    for key, value in dataclasses.asdict(report).items()
                    if key not in ("trajectory_id", "phases")
                }
                for trajectory_id, report in reports.items()
            },
        }
        print(json.dumps({"event": "summary", "manifest": name, **summary}), flush=True)
    report = {
        "chunk_steps": args.chunk_steps,
        "checks": {
            "holding_delay_steps": HOLDING_DELAY_STEPS,
            "holding_min_gap_m": HOLDING_MIN_GAP_M,
            "lift_min_rise_m": LIFT_MIN_RISE_M,
            "rotation_min_deg": ROTATION_MIN_DEG,
            "span_max_tokens": LIBERO_TOOL_COMMAND_MAX_TOKENS,
        },
        "manifests": checked,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    if over_bound:
        print(
            f"spans past LIBERO_TOOL_COMMAND_MAX_TOKENS ({LIBERO_TOOL_COMMAND_MAX_TOKENS}): {over_bound}", flush=True
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
