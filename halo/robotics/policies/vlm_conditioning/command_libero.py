"""A VLM flow expert that writes a LIBERO tool command before it acts, on native LIBERO: the rule that has it plan
again; the decision's payload with the latest correction, the command span it carries and where that command was
issued; the observation tensors, command features included, built from payloads alike for training rows, rollouts and
updates; and the family that builds, warm-starts, saves and loads these experts."""

import dataclasses
import functools
import inspect
import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from halo.robotics.artifacts import ImageStore, TensorStore, TrajectoryStore, canonical_json, sha256_hex
from halo.robotics.datasets.libero_primitives import primitive_segment
from halo.robotics.datasets.libero_subgoals import (
    SubgoalPhase,
    SubgoalSegment,
    build_subgoal_label_report,
    find_grasp_retry,
    window_commands,
)
from halo.robotics.feedback.feedback_workers import RuleFeedbackWorker
from halo.robotics.libero import (
    LIBERO_GRIPPER_INDEX,
    EndEffectorPose,
    lerobot_libero_state,
    read_end_effector_pose,
    read_gripper_gap,
)
from halo.robotics.policies.chat_policy import TOOL_CALL_SYNTAXES
from halo.robotics.policies.demonstrated_decisions import ActionWindow
from halo.robotics.policies.fingerprints import weights_fingerprint
from halo.robotics.policies.flow_expert.checkpoints import (
    differing_record_keys,
    flow_heads_dtype,
    load_flow_heads,
    read_flow_expert_record,
)
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertConfig, CommandFlowExpertPolicy
from halo.robotics.policies.flow_expert.conditioning import COMMAND_FEATURES_INPUT
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.libero_command_features import LiberoCommandFeatureScales, build_libero_command_features
from halo.robotics.policies.libero_flow_family import read_flow_expert_format
from halo.robotics.policies.libero_policy import libero_demonstration_bounds
from halo.robotics.policies.libero_tool_commands import (
    LIBERO_ROBOT_TOOLS,
    ToolCommand,
    find_tool_command,
    render_tool_command_ids,
)
from halo.robotics.policies.libero_tool_executor import (
    GRIPPER_OPEN_MIN_M,
    GRIPPER_STEADY_M,
    POSITION_TOLERANCE_M,
    ROTATION_TOLERANCE_RAD,
    is_gripper_settled,
    is_pose_reached,
    resolve_gripper_command,
    resolve_move_by_target,
)
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision
from halo.robotics.policies.vlm_conditioning.checkpoints import CONDITIONING_FORMAT, load_vlm_backbone
from halo.robotics.policies.vlm_conditioning.commands import CommandConditioningAdapter
from halo.robotics.policies.vlm_conditioning.libero import (
    LIBERO_FLOW_PROMPT,
    VlmFlowLiberoPolicy,
    VlmLiberoFlowFamily,
    read_libero_decisions,
    save_derived_vlm_flow_expert,
    vlm_flow_libero_fingerprints,
)
from halo.robotics.schema import PolicyFingerprints, PolicyOutput, ReplanReason, RobotTrajectory

# Hashed into the processor fingerprint; bumped when the binding builds its inputs or plans again another way.
_COMMAND_INPUTS_CONVENTION = "halo-vlm-command-libero-inputs/1"
# The expert config's fields a warm start from a plain expert must match: all but the command policy's own.
_EXPERT_FIELDS = tuple(inspect.get_annotations(FlowExpertConfig))
# The task a row shows in place of its instruction under instruction dropout: no object, target or place.
NEUTRAL_INSTRUCTION = "follow the command"


def _turn_error(target: EndEffectorPose, pose: EndEffectorPose) -> float:
    """The angle, in radians, ``pose`` is turned from ``target``'s orientation."""
    return float((target.rotation * pose.rotation.inv()).magnitude())


@dataclass(frozen=True)
class CommandReplanRule:
    """When a policy stops carrying its LIBERO command into another chunk and plans again, judged at a chunk boundary
    from three native LIBERO states: the one the command was sampled at, the one a chunk ago and the current one. A
    command runs at most ``max_steps`` executed steps. A ``move_by`` completes as the executor judges it done,
    :func:`is_pose_reached` at :func:`resolve_move_by_target`; a ``set_gripper`` once its last chunk commanded the gripper its
    way and :func:`is_gripper_settled` over it, since a gap already steady says nothing of a command never run. A
    command stalls when a chunk brings it less than ``stall_m`` closer and turns it less than ``stall_rad`` closer, a
    tenth of each completion tolerance. A ``move_to`` names a target in the robot's base frame, whose origin LIBERO does
    not record, so it never completes and stalls when the end effector moves less than ``stall_m``."""

    max_steps: int
    stall_m: float = POSITION_TOLERANCE_M / 10
    stall_rad: float = ROTATION_TOLERANCE_RAD / 10

    def __post_init__(self):
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError(
                f"CommandReplanRule.max_steps is a command's executed steps, an int from 1, got {self.max_steps!r}"
            )

    def resolve_replan(
        self,
        command: ToolCommand,
        start: Mapping[str, Sequence[float]],
        previous: Mapping[str, Sequence[float]],
        current: Mapping[str, Sequence[float]],
        *,
        steps: int,
        gripper_commands: Sequence[float],
        new_feedback: bool,
    ) -> ReplanReason | None:
        """Why the policy plans again instead of carrying ``command``, sampled at the state ``start`` and run for
        ``steps`` executed steps, the last chunk from the state ``previous`` to ``current`` under LIBERO's gripper
        ``gripper_commands`` (+1 closing, -1 opening); None while it carries it. A correction issued since the command
        was sampled (``new_feedback``) comes first, then the step cap, completion and a stall."""
        if new_feedback:
            return "feedback"
        if steps >= self.max_steps:
            return "step_cap"
        if command.name == "set_gripper":
            gaps = [read_gripper_gap(previous), read_gripper_gap(current)]
            way = resolve_gripper_command(command)
            commanded = bool(gripper_commands) and all(way * value > 0 for value in gripper_commands)
            if commanded and is_gripper_settled(gaps, opening=way < 0):
                return "completed"
            return "stalled" if way * (gaps[0] - gaps[1]) < self.stall_m else None
        before, now = read_end_effector_pose(previous), read_end_effector_pose(current)
        if command.name == "move_to":
            return "stalled" if np.linalg.norm(now.position - before.position) < self.stall_m else None
        target = resolve_move_by_target(command, read_end_effector_pose(start))
        rotates = "eef_rotation_delta_deg" in command.arguments
        if is_pose_reached(now, target, rotates=rotates):
            return "completed"
        closer = np.linalg.norm(target.position - before.position) - np.linalg.norm(target.position - now.position)
        turned_closer = _turn_error(target, before) - _turn_error(target, now) if rotates else 0.0
        return "stalled" if closer < self.stall_m and turned_closer < self.stall_rad else None


def resolve_command_feature_scales(config: CommandFlowExpertConfig) -> LiberoCommandFeatureScales | None:
    """The scales of the command features an expert of ``config`` reads: elapsed steps over its
    ``max_command_steps`` and the default translation and rotation scales; None when it reads none."""
    return LiberoCommandFeatureScales(max_steps=config.max_command_steps) if config.command_features else None


def build_libero_command_feature_rows(
    adapter: CommandConditioningAdapter, rows: Sequence[Mapping[str, Any]]
) -> torch.Tensor:
    """The fp32 ``[B, LIBERO_COMMAND_FEATURE_DIM]`` command features of rows that each hold a
    :class:`VlmCommandFlowLiberoPolicy` payload, under the adapter's scales and state bounds: the command the row's
    ``span_ids`` read back as in the family's tool-call syntax, issued at the 8-D ``command_state``
    ``command_steps`` executed steps before the row's ``state``. A row holding no span, or a span that reads back as no
    command, gets the features of no command. Raises on a row whose span reads back as a command without
    ``command_state`` and ``command_steps``."""
    syntax = TOOL_CALL_SYNTAXES[adapter.model_type]
    vectors = []
    for row in rows:
        span = row.get("span_ids")
        command = find_tool_command(adapter.processor, span, syntax) if span else None
        if command is not None and (row.get("command_state") is None or row.get("command_steps") is None):
            raise ValueError(
                "build_libero_command_feature_rows: a row carries a command span without its command_state and "
                "command_steps, the state and steps of the decision that issued it; build the row as the "
                "vlm_command binding prepares a payload or as window_rows labels a window"
            )
        issued, steps = (row["state"], 0) if command is None else (row["command_state"], row["command_steps"])
        vectors.append(
            build_libero_command_features(
                command,
                issued,
                row["state"],
                elapsed_steps=steps,
                state_bounds=adapter.proprio_bounds,
                scales=adapter.command_feature_scales,
            )
        )
    return torch.stack(vectors)


@dataclass(frozen=True)
class _CommandLabels:
    segments: tuple[SubgoalSegment, ...]
    phases: tuple[SubgoalPhase, ...]
    plans: bool
    feedback: str | None = None


def _label_segments(
    trajectory: RobotTrajectory, chunk_steps: int, recovery_rule: RuleFeedbackWorker | None
) -> _CommandLabels | None:
    """A primitive carries its given command. A demonstration plans at each segment's first step.
    With a recovery rule, keep only a verified retry that starts on the rule's empty-grasp observation."""
    if recovery_rule is not None and (trajectory.source != "demonstration" or not trajectory.success):
        return None
    if trajectory.source == "primitive":
        segment = primitive_segment(trajectory)
        return _CommandLabels((segment,), (segment.phase,) * segment.stop, False)
    report = build_subgoal_label_report(trajectory, chunk_steps=chunk_steps)
    if recovery_rule is None:
        return _CommandLabels(report.segments, report.phases, True)
    retry = find_grasp_retry(report, chunk_steps=chunk_steps)
    if retry is None or retry[0].start < recovery_rule.window:
        return None
    step = retry[0].start
    feedback = recovery_rule.find_empty_grasp_correction(
        trajectory.transitions[step].observation,
        closing=trajectory.transitions[step - 1].executed_action[LIBERO_GRIPPER_INDEX] > 0,
    )
    return _CommandLabels(retry, report.phases, True, feedback) if feedback else None


def with_dropped_instructions(
    rows: Sequence[Mapping[str, Any]], *, fraction: float, seed: int
) -> list[dict[str, Any]]:
    """``rows`` with the instruction of each row that carries its span replaced, with probability ``fraction`` drawn
    from ``seed`` in row order, by :data:`NEUTRAL_INSTRUCTION`; frames, state and span stay. A row that samples its
    span keeps its instruction: its cross-entropy asks the backbone to write the command from the task."""
    draws = random.Random(seed)
    return [
        {**row, "instruction": NEUTRAL_INSTRUCTION} if not row["span_sampled"] and draws.random() < fraction else row
        for row in rows
    ]


def build_libero_command_observations(
    adapter: CommandConditioningAdapter, rows: Sequence[Mapping[str, Any]], *, device: str | torch.device
) -> dict[str, torch.Tensor]:
    """The adapter's observation tensors on ``device`` for rows that each hold a
    :class:`VlmCommandFlowLiberoPolicy` payload: each camera of the adapter's prompt, the 8-D state and the
    instruction, with ``Feedback: <text>`` for a row's ``feedback`` and the span it carries, its ``span_ids``, marked
    as this decision's draw where the row's ``span_sampled`` is true, as on a labeled demonstration window that plans,
    and as carried otherwise. A row holding no span shows its prompt alone, and no feedback shows no correction. An
    adapter with command features also takes each row's :func:`build_libero_command_feature_rows`."""
    observations = adapter.build_observations(
        *read_libero_decisions(adapter, rows), feedback=[row.get("feedback") for row in rows]
    )
    spans = [row.get("span_ids") or () for row in rows]
    ids = torch.zeros(len(rows), adapter.max_span_tokens, dtype=torch.long)
    for row, span in enumerate(spans):
        ids[row, : len(span)] = torch.tensor(span, dtype=torch.long)
    lengths = torch.tensor([len(span) for span in spans], dtype=torch.long)
    sampled = torch.tensor([bool(row.get("span_sampled")) for row in rows], dtype=torch.bool)
    observations = adapter.with_spans(observations, ids, lengths, sampled=sampled)
    if adapter.command_feature_scales is not None:
        observations[COMMAND_FEATURES_INPUT] = build_libero_command_feature_rows(adapter, rows)
    return {name: tensor.to(device) for name, tensor in observations.items()}


def vlm_command_libero_fingerprints(
    directory: str | Path, record: Mapping[str, Any], rule: CommandReplanRule
) -> PolicyFingerprints:
    """:func:`vlm_flow_libero_fingerprints` of the command expert saved in ``directory``, its processor fingerprint
    also naming the command interface: the tool schema, the span bound and terminator, the token budget, the feedback
    line and how many corrections it shows, the command features' layout and scales where the expert reads them, and
    the re-plan ``rule`` with the executor's completion tolerances."""
    flow = vlm_flow_libero_fingerprints(directory, record)
    features = {"command_features": record["command_features"]} if "command_features" in record else {}
    interface = {
        "convention": _COMMAND_INPUTS_CONVENTION,
        "inputs": flow.processor,
        "tools_sha256": None if record["tools"] is None else sha256_hex(record["tools"].encode()),
        **{key: record[key] for key in ("max_span_tokens", "span_terminator", "max_length", "show_feedback")},
        "feedback_shown": VlmCommandFlowLiberoPolicy.feedback_shown,
        "replan": {
            **dataclasses.asdict(rule),
            "completion": [POSITION_TOLERANCE_M, ROTATION_TOLERANCE_RAD, GRIPPER_STEADY_M, GRIPPER_OPEN_MIN_M],
        },
        **features,
    }
    return dataclasses.replace(flow, processor=sha256_hex(canonical_json(interface)))


class VlmCommandFlowLiberoPolicy(VlmFlowLiberoPolicy):
    """A command flow expert on native LIBERO, rendering its decisions through ``adapter``, which holds no weight. A
    decision either plans, sampling a command span and the path under it, or carries the command in force, re-encoding
    its span on the decision's observation. It plans at an episode's first decision and whenever ``replan_rule`` gives
    a reason, from the arm's state when the command was sampled, one chunk ago and now, the steps run since, the last
    chunk's gripper commands and whether a correction arrived since. The payload adds to the shared LIBERO payload the
    latest correction's ``feedback`` text, the carried ``span_ids`` (None when planning) and where the command in force
    was issued: ``command_state``, the 8-D state of the decision that samples or sampled it, and ``command_steps``,
    the steps executed since (0 when planning). The digest covers the feedback, the span, the decision carried from
    and the reason, and the command's state and steps when the adapter hands command features; the decision records
    the unpadded prompt ids the adapter renders. A span that parses to no command ends the episode with its tokens
    recorded and no path."""

    feedback_shown = 1

    def __init__(
        self,
        policy_id: str,
        images: ImageStore,
        tensors: TensorStore,
        *,
        config: CommandFlowExpertConfig,
        adapter: CommandConditioningAdapter,
        replan_rule: CommandReplanRule,
        fingerprints: PolicyFingerprints,
    ):
        super().__init__(policy_id, images, tensors, config=config, prompt=adapter.prompt, fingerprints=fingerprints)
        self.adapter = adapter
        self.replan_rule = replan_rule

    def prepare(self, context: DecisionContext) -> PreparedDecision:
        """Raises when ``context`` holds earlier outputs without the observations they were decided on, which the
        re-plan rule reads."""
        prepared = super().prepare(context)
        command_from, reason = self._carried_command(context)
        span = None if command_from is None else list(context.previous_outputs[command_from].token_ids)
        feedback = context.feedback[-1].text if context.feedback else None
        origin = {"command_state": prepared.payload["state"], "command_steps": 0}
        if command_from is not None:
            issued = context.decision_observations[command_from]
            origin = {
                "command_state": [float(value) for value in lerobot_libero_state(issued.state)],
                "command_steps": context.observations[-1].step_index - issued.step_index,
            }
        payload = {**prepared.payload, "feedback": feedback, "span_ids": span, **origin}
        inputs = {
            "decision": prepared.digest,
            "feedback": feedback,
            "span_ids": span,
            "command_from": command_from,
            "replan_reason": reason,
            **({} if self.adapter.command_feature_scales is None else origin),
        }
        observations = build_libero_command_observations(self.adapter, [payload], device="cpu")
        prompt = observations["input_ids"][0][observations["attention_mask"][0].bool()]
        return PreparedDecision(
            digest=sha256_hex(canonical_json(inputs)),
            payload=payload,
            prompt_token_ids=tuple(prompt.tolist()),
            command_from=command_from,
            replan_reason=reason,
        )

    def interpret(
        self, prepared: PreparedDecision, raw: dict[str, Any], *, policy_version: int, sampling: dict[str, Any]
    ) -> PolicyOutput:
        """A motor decision's ``raw`` holds the chunk and path :meth:`LiberoFlowPolicyBase.interpret` reads; a planning
        decision's also holds its span's ``span_ids``, ``span_log_probs``, ``text`` and the ``command`` it parsed to,
        and no path when it parsed to none, which records an invalid output."""
        if "span_ids" not in raw:
            return super().interpret(prepared, raw, policy_version=policy_version, sampling=sampling)
        span = {
            "text": raw["text"],
            "token_ids": tuple(raw["span_ids"]),
            "token_logprobs": tuple(raw["span_log_probs"]),
        }
        command: ToolCommand | None = raw["command"]
        if command is None:
            return PolicyOutput(
                policy_id=self.policy_id,
                policy_version=policy_version,
                action_chunk=(),
                sampling=sampling,
                valid=False,
                error=f"the span holds no LIBERO tool command: {raw['text']!r}",
                fingerprints=self.fingerprints,
                **span,
            )
        output = super().interpret(prepared, raw, policy_version=policy_version, sampling=sampling)
        recorded = {"reasoning": command.reasoning, "name": command.name, "arguments": dict(command.arguments)}
        return dataclasses.replace(output, command=recorded, **span)

    def _carried_command(self, context: DecisionContext) -> tuple[int | None, ReplanReason | None]:
        """The earlier decision whose command this one carries and None; or, when it plans, None and why it ended the
        command in force, None at an episode's first command."""
        planned = [index for index, output in enumerate(context.previous_outputs) if output.command is not None]
        if not planned:
            return None, None
        if len(context.decision_observations) != len(context.previous_outputs):
            raise ValueError(
                f"{type(self).__name__} reads the observation each earlier decision was made on, and this context "
                "holds none: build it with run_policy_episode or decision_context"
            )
        start, current = planned[-1], context.observations[-1]
        started_at, previous = context.decision_observations[start], context.decision_observations[-1]
        latest = context.feedback[-1] if context.feedback else None
        executed = context.previous_outputs[-1].action_chunk[: current.step_index - previous.step_index]
        reason = self.replan_rule.resolve_replan(
            ToolCommand(**context.previous_outputs[start].command),
            started_at.state,
            previous.state,
            current.state,
            steps=current.step_index - started_at.step_index,
            gripper_commands=[action[LIBERO_GRIPPER_INDEX] for action in executed],
            new_feedback=latest is not None and latest.issued_at_step > started_at.step_index,
        )
        return (None, reason) if reason is not None else (start, None)


class VlmCommandLiberoFlowFamily(VlmLiberoFlowFamily):
    """The VLM flow experts that write a command before they act, on native LIBERO: the ``vlm`` family's backbone,
    prompt and bounds, with :data:`LIBERO_ROBOT_TOOLS` listed and a feedback line, a span of at most the adapter's
    bound, every decision padded to the family's command budget, and a backbone stored in fp32 so an update can train
    it. Its record adds the command interface, and its saves follow the ``vlm`` family's, the backbone saved with the
    expert once it trained."""

    name = "vlm_command"
    record_format = CommandConditioningAdapter.record_format
    binding_class = VlmCommandFlowLiberoPolicy
    expert_config_class = CommandFlowExpertConfig
    adapter_class = CommandConditioningAdapter
    policy_class = CommandFlowExpertPolicy

    def build_policy(
        self,
        model_name: str,
        expert_config: CommandFlowExpertConfig,
        *,
        revision: str | None,
        attn_implementation: str | None,
        dtype: torch.dtype,
        device: str | torch.device,
        demonstrations: Iterable[RobotTrajectory],
    ) -> CommandFlowExpertPolicy:
        """Raises on a ``dtype`` other than fp32: an update trains this backbone, which it stores and computes in
        fp32."""
        if dtype != torch.float32:
            raise ValueError(
                f"the {self.name!r} flow family stores its backbone in fp32, which an update trains with the expert; "
                f"got {dtype}: set bf16: false"
            )
        backbone, processor = load_vlm_backbone(
            model_name, revision=revision, dtype=dtype, attn_implementation=attn_implementation, device=device
        )
        state_bounds, action_bounds = libero_demonstration_bounds(demonstrations)
        adapter = CommandConditioningAdapter(
            backbone.config,
            processor,
            LIBERO_FLOW_PROMPT,
            proprio_bounds=state_bounds,
            action_bounds=action_bounds,
            tools=LIBERO_ROBOT_TOOLS,
            show_feedback=True,
            command_feature_scales=resolve_command_feature_scales(expert_config),
        )
        policy = CommandFlowExpertPolicy(expert_config, backbone, adapter).to(device)
        policy.backbone.requires_grad_(False)
        return policy

    def load_warm_start_expert(
        self, policy: CommandFlowExpertPolicy, init_expert: str | Path
    ) -> CommandFlowExpertPolicy:
        """``policy`` with every weight outside its backbone loaded from the ``vlm`` or ``vlm_command`` flow expert saved
        in ``init_expert``, at the policy's dtype. Raises, naming what differs, unless that expert read this backbone's
        weights at the same model type, layer and width, under the same state and action bounds, and shares every
        expert config field but the command policy's own. A policy that reads command features keeps its command
        projection as built, at zero output, when that expert read none, and otherwise needs the same features'
        scales; a policy that reads none refuses an expert that did."""
        config_classes = {CONDITIONING_FORMAT: FlowExpertConfig, self.record_format: CommandFlowExpertConfig}
        record_format = read_flow_expert_format(init_expert)
        if record_format not in config_classes:
            raise ValueError(
                f"{init_expert} holds a {record_format!r} flow expert; a command expert warm-starts from an expert of "
                f"{sorted(config_classes)}"
            )
        record = read_flow_expert_record(init_expert, record_format)
        saved_config = config_classes[record_format].from_pretrained(init_expert)
        adapter = policy.adapter.to_json_dict()
        read_features = "command_features" in record
        keys = ("model_type", "feature_layer", "feature_dim", "proprio_bounds", "action_bounds")
        keys += ("command_features",) if read_features else ()
        expected = {
            **{key: adapter.get(key) for key in keys},
            "backbone": {"weights_sha256": weights_fingerprint(policy.backbone)},
            "expert": {name: getattr(policy.config, name) for name in _EXPERT_FIELDS},
        }
        saved = {
            **{key: record[key] for key in keys},
            "backbone": {"weights_sha256": record["backbone"]["weights_sha256"]},
            "expert": {name: getattr(saved_config, name) for name in _EXPERT_FIELDS},
        }
        differing = differing_record_keys(json.loads(json.dumps(saved)), expected, nested=("backbone", "expert"))
        if differing:
            raise ValueError(
                f"the flow expert in {init_expert} differs from this command policy in {differing}: warm-start "
                "from an expert trained over this backbone, read at the same layer and width under the same bounds, "
                "of the same sizes"
            )
        fresh = None if read_features else policy.expert.command_proj
        return load_flow_heads(policy, init_expert, getattr(torch, flow_heads_dtype(policy)), kept=fresh)

    def window_rows(
        self,
        policy: CommandFlowExpertPolicy,
        store: TrajectoryStore,
        windows: Sequence[ActionWindow],
        *,
        stride: int,
        recoveries_only: bool = False,
    ) -> list[dict[str, Any]]:
        """The base's rows of each demonstration's ``stride``-th steps and of the first step of each of its subgoal
        segments over chunks of the expert's ``chunk_size``, each labeled with its segment: the ``phase`` and the
        ``span_ids`` the segment's command renders to through the family's chat template, carried by every row of the
        segment. ``span_sampled`` is true on the first step's row alone: the planning decision, where the command's
        ``move_by`` starts. A primitive's rows carry its given command from its first step and add no cross-entropy.
        Both sources carry the issuing step's 8-D state as ``command_state`` and the steps since as ``command_steps``.
        With ``recoveries_only``, rows begin at a verified retry and show its empty-grasp correction.
        Each row supervises actions only until its segment ends. Raises when the windows omit a segment's start or
        are out of step order."""
        rule = RuleFeedbackWorker() if recoveries_only else None
        labels = {}
        for trajectory in dict.fromkeys(w.trajectory_id for w in windows):
            label = _label_segments(store.read(trajectory), policy.config.chunk_size, rule)
            if label is not None:
                labels[trajectory] = label
        stops = {(trajectory, s.start): s.stop for trajectory, label in labels.items() for s in label.segments}
        chosen = [
            w
            for w in windows
            if w.trajectory_id in labels
            and w.step_index >= labels[w.trajectory_id].segments[0].start
            and (w.step_index % stride == 0 or (w.trajectory_id, w.step_index) in stops)
        ]
        missing = stops.keys() - {(window.trajectory_id, window.step_index) for window in chosen}
        if missing:
            raise ValueError(
                f"window_rows labels a segment's command at its first step, and the windows lack {sorted(missing)[:3]}: "
                "give every step's window of each demonstration"
            )
        rows = super().window_rows(policy, store, chosen, stride=1)
        adapter = policy.adapter
        spans: dict[bytes, tuple[int, ...]] = {}
        by_trajectory: dict[str, list[int]] = {}
        for index, window in enumerate(chosen):
            by_trajectory.setdefault(window.trajectory_id, []).append(index)
        for trajectory_id, indices in by_trajectory.items():
            label = labels[trajectory_id]
            segments = label.segments
            steps = [chosen[index].step_index for index in indices]
            for index, step, (command, first) in zip(indices, steps, window_commands(segments, steps), strict=True):
                key = canonical_json(dataclasses.asdict(command))
                if key not in spans:
                    spans[key] = render_tool_command_ids(
                        adapter.processor, command, chat_template_kwargs=dict(adapter.family.chat_template_kwargs)
                    )
                if first:
                    command_state, issued_step = rows[index]["state"], step
                    stop = stops[trajectory_id, step]
                window = chosen[index]
                remaining = stop - step
                if remaining < window.chunk_len and window.target_mask[remaining]:
                    clipped = ActionWindow.from_actions(
                        trajectory_id, step, window.context, window.actions[:remaining], window.chunk_len
                    )
                    rows[index].update(actions=clipped.actions.tolist(), target_mask=clipped.target_mask.tolist())
                rows[index].update(
                    span_ids=list(spans[key]),
                    span_sampled=first and label.plans,
                    phase=label.phases[step],
                    feedback=label.feedback,
                    command_state=command_state,
                    command_steps=step - issued_step,
                )
        return rows

    def save_updated_expert(
        self, policy: CommandFlowExpertPolicy, directory: str | Path, *, parent: Path, backbone_trained: bool
    ) -> Path:
        """As the ``vlm`` family saves an update of the expert in ``parent``, which may also be the ``vlm`` expert the
        policy warm-started from (:meth:`load_warm_start_expert`): a full-scope SFT saves its policy as an update of
        that expert, the trained backbone with it. Raises for a ``vlm`` parent when the backbone did not train, a
        policy :meth:`save_expert` saves over the backbone as loaded."""
        if read_flow_expert_format(parent) != CONDITIONING_FORMAT:
            return super().save_updated_expert(policy, directory, parent=parent, backbone_trained=backbone_trained)
        if not backbone_trained:
            raise ValueError(
                f"{parent} holds the vlm flow expert this command expert warm-started from, and an update of it saves "
                "the backbone it trained; a run over the frozen backbone saves through save_expert"
            )
        record = read_flow_expert_record(parent, CONDITIONING_FORMAT)
        return save_derived_vlm_flow_expert(policy, directory, parent=parent, record=record)

    def observations(
        self, policy: CommandFlowExpertPolicy, *, device: str | torch.device
    ) -> Callable[[Sequence[Mapping[str, Any]]], dict[str, torch.Tensor]]:
        return functools.partial(build_libero_command_observations, policy.adapter, device=device)

    def command_feature_rows(
        self, policy: CommandFlowExpertPolicy
    ) -> Callable[[Sequence[Mapping[str, Any]]], torch.Tensor] | None:
        """The builder of payload rows' command features, :func:`build_libero_command_feature_rows` over the policy's
        adapter, with which a worker rebuilds a planning decision's once it drew its span; None for an expert that
        reads none."""
        if policy.adapter.command_feature_scales is None:
            return None
        return functools.partial(build_libero_command_feature_rows, policy.adapter)

    def binding(
        self,
        model: str | Path,
        policy: CommandFlowExpertPolicy,
        checkpoint_dir: Path,
        images: ImageStore,
        tensors: TensorStore,
    ) -> VlmCommandFlowLiberoPolicy:
        rule = CommandReplanRule(max_steps=policy.config.max_command_steps)
        record = read_flow_expert_record(checkpoint_dir, self.record_format)
        return VlmCommandFlowLiberoPolicy(
            f"vlm_command:{model}",
            images,
            tensors,
            config=policy.config,
            adapter=policy.adapter,
            replan_rule=rule,
            fingerprints=vlm_command_libero_fingerprints(checkpoint_dir, record, rule),
        )
