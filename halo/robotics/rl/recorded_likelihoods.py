"""What a rollout recorded of each sampled decision's likelihood, and its trainer-side log-likelihood through the
policy's training forward: the sampled tokens of a chat decision under teacher forcing, or GEM-4's sampled chunk under
its Gaussian. The decision's context is rebuilt from the trajectory and must hash to the digest and render the prompt
ids the rollout recorded, so the trainer scores exactly the input the policy acted on."""

from collections.abc import Iterable
from dataclasses import fields
from typing import Any

import torch

from halo.robotics.artifacts import TensorStore, canonical_json
from halo.robotics.policies.gem4.action_distribution import gaussian_log_density
from halo.robotics.policies.policy_base import DecisionContext, PreparedDecision, RobotPolicyBase
from halo.robotics.rollouts.policy_workers import COMMAND_SAMPLING, gem4_inputs, render_chat_inputs
from halo.robotics.schema import PolicyDecision, PolicyFingerprints, PolicyOutput, RobotTrajectory


def decision_context(
    trajectory: RobotTrajectory, decision: PolicyDecision | None, history: int, *, policy_class: type[RobotPolicyBase]
) -> DecisionContext:
    """The context the policy saw at ``decision``: the observations up to its step (``history`` earlier ones), the
    outputs of the decisions before it with the observation each was decided on, of the corrections it listed those
    ``policy_class`` shows, and the action executed just before its step. A decision that lists every correction
    issued so far thus rebuilds the input its policy was shown. ``decision=None`` is the context a next decision would
    have seen after the rollout's last step: its final observation, every output and every correction issued."""
    step = len(trajectory.transitions) if decision is None else decision.step_index
    index = len(trajectory.decisions) if decision is None else decision.decision_index
    issued = (
        trajectory.feedback if decision is None else tuple(trajectory.feedback[i] for i in decision.feedback_indices)
    )
    observations = [t.observation for t in trajectory.transitions] + [trajectory.final_observation]
    previous_action = trajectory.transitions[step - 1].executed_action if step else None
    _, corrections = policy_class.resolve_shown_feedback(issued)
    earlier = trajectory.decisions[:index]
    return DecisionContext(
        instruction=observations[step].instruction,
        observations=tuple(observations[: step + 1][-(history + 1) :]),
        previous_outputs=tuple(d.output for d in earlier),
        feedback=corrections,
        previous_action=previous_action,
        decision_observations=tuple(observations[d.step_index] for d in earlier),
    )


def recorded_numerics(trajectories: Iterable[RobotTrajectory]) -> dict[str, Any] | None:
    """The inference numerics the rollouts' worker recorded (``provenance["inference"]``), or None where none recorded
    any. Raises on rollouts recorded at different numerics, which no one forward reproduces."""
    recorded = {
        canonical_json(numerics): numerics
        for trajectory in trajectories
        if (numerics := (trajectory.provenance or {}).get("inference")) is not None
    }
    if len(recorded) > 1:
        raise ValueError(
            f"the rollouts record {len(recorded)} different inference numerics {list(recorded.values())}; collect one "
            "store per worker setting"
        )
    return next(iter(recorded.values()), None)


def require_policy_version(trajectory: RobotTrajectory, decision: PolicyDecision, policy_version: int) -> PolicyOutput:
    """The decision's output; raises when another policy version sampled it, since a synchronous round trains only on
    its own rollouts."""
    output = decision.output
    if output.policy_version != policy_version:
        raise ValueError(
            f"{trajectory.trajectory_id} decision {decision.decision_index} was sampled by policy version "
            f"{output.policy_version}, not {policy_version}: a synchronous round trains only on its own rollouts"
        )
    return output


def recorded_sampling(trajectories: Iterable[RobotTrajectory]) -> dict[str, Any]:
    """The one set of sampling settings every decision of the rollouts recorded. Raises on rollouts of several, which
    no one evaluator scores."""
    sampled = {canonical_json(d.output.sampling): d.output.sampling for t in trajectories for d in t.decisions}
    if len(sampled) != 1:
        command = any(COMMAND_SAMPLING in settings for settings in sampled.values())
        raise ValueError(
            f"the rollouts sampled under {len(sampled)} settings {list(sampled.values())[:3]}; an update scores one "
            f"Flow-SDE schedule{' and span temperature' if command else ''}, so collect one store per setting"
        )
    return next(iter(sampled.values()))


def sampled_action_std(trajectories: Iterable[RobotTrajectory]) -> float | None:
    """The exploration standard deviation the decisions' sampling settings name (``action_std``), which a GEM-4
    policy sets before rescoring them, or None when they name none. Raises when they name different ones."""
    named = {
        decision.output.sampling.get("action_std") for trajectory in trajectories for decision in trajectory.decisions
    }
    if len(named) > 1:
        raise ValueError(
            f"the decisions were sampled at different action_std settings {sorted(named, key=str)}; rescore the "
            "rollouts of each setting apart"
        )
    return next(iter(named), None)


def sampled_decisions(
    trajectory: RobotTrajectory, tensors: TensorStore | None = None
) -> list[tuple[PolicyDecision, torch.Tensor]]:
    """Each decision whose output recorded a token, Gaussian or Flow-SDE likelihood (its ``trace_kind``), with that
    likelihood flattened to fp32; a ``deterministic`` decision is skipped. A chat completion that decoded into no action
    is one of them: it was sampled, and its episode's reward answers for it. A ``flow_sde`` decision's likelihood is
    the behavior log-density of each denoising transition, read from ``tensors``, the trajectory store's tensors, and a
    ``command_flow`` decision's its span's token log-probabilities followed by those densities; without the tensors
    either raises."""
    sampled = []
    for decision in trajectory.decisions:
        output = decision.output
        kind = output.trace_kind
        if kind == "deterministic":
            continue
        parts = [output.action_log_probs] if kind == "gaussian" else [output.token_logprobs or ()]
        if kind in ("flow_sde", "command_flow"):
            if tensors is None:
                raise ValueError(
                    f"{trajectory.trajectory_id} decision {decision.decision_index} recorded a {kind} trace, whose "
                    "transition densities are tensors in the trajectory store: pass its TensorStore as tensors"
                )
            parts.append(tensors.get(output.flow_trace.log_densities))
        sampled.append((decision, torch.cat([torch.tensor(part, dtype=torch.float32).flatten() for part in parts])))
    return sampled


def _shown_history(trajectory: RobotTrajectory) -> int:
    """How many earlier observations the rollout showed its policy with each one."""
    return (trajectory.provenance or {}).get("settings", {}).get("history", 0)


def prepare_recorded(
    policy: RobotPolicyBase, trajectory: RobotTrajectory, decision: PolicyDecision
) -> PreparedDecision:
    """The decision's input rebuilt from the trajectory; raises when the policy renders inputs otherwise than the
    rollout recorded (a chat policy's prompt version), when the input no longer hashes to what the rollout saw or
    carries another decision's command or re-plan reason, or when the policy renders it to other prompt ids than the
    rollout recorded."""
    policy.verify_recording(trajectory)
    prepared = policy.prepare(
        decision_context(trajectory, decision, _shown_history(trajectory), policy_class=type(policy))
    )
    where = f"{trajectory.trajectory_id} decision {decision.decision_index}"
    if prepared.digest != decision.conditioning_digest:
        raise ValueError(
            f"{where}: the rebuilt input hashes to {prepared.digest}, the rollout recorded "
            f"{decision.conditioning_digest}; the trainer would score another input than the policy acted on"
        )
    rebuilt, recorded = (
        (prepared.command_from, prepared.replan_reason),
        (decision.command_from, decision.replan_reason),
    )
    if rebuilt != recorded:
        raise ValueError(
            f"{where}: the rebuilt input carries the command of decision {rebuilt[0]} and plans again for "
            f"{rebuilt[1]!r}, the rollout recorded decision {recorded[0]}'s and {recorded[1]!r}"
        )
    # The digest covers the messages, frames and tools but not their rendering, which a processor or chat template
    # changed under the same model path would alter.
    if prepared.prompt_token_ids is not None and prepared.prompt_token_ids != decision.prompt_token_ids:
        raise ValueError(
            f"{where}: the policy's processor renders other prompt ids than the rollout recorded; score with the "
            "processor and chat template the rollout was collected with"
        )
    return prepared


def prepare_after_last_step(policy: RobotPolicyBase, trajectory: RobotTrajectory) -> PreparedDecision:
    """The input a next decision would have been shown at the observation the rollout stopped on; raises when the
    rollout recorded no final observation. No digest checks it: no decision was made there."""
    if trajectory.final_observation is None:
        raise ValueError(f"{trajectory.trajectory_id} recorded no final observation to rebuild an input at")
    return policy.prepare(decision_context(trajectory, None, _shown_history(trajectory), policy_class=type(policy)))


def chat_token_logprobs(
    model, processor, prepared: PreparedDecision, token_ids: tuple[int, ...], sampling: dict
) -> torch.Tensor:
    """Per-token log-probabilities of ``token_ids`` after the decision's prompt under teacher forcing (fp32), from the
    distribution the worker sampled: logits divided by the sampling temperature. Top-p truncation reshapes that
    distribution per token, so a decision sampled with ``top_p < 1`` raises, as does a prompt rendered to other ids
    than ``prepared.prompt_token_ids``."""
    if sampling.get("top_p", 1.0) < 1.0:
        raise ValueError(f"top_p={sampling['top_p']} truncates the sampling distribution; score top_p=1 rollouts")
    temperature = float(sampling.get("temperature", 1.0))
    if temperature <= 0:
        raise ValueError("a greedy decision has no sampling distribution to score")
    inputs = render_chat_inputs(processor, prepared.payload).to(model.device)
    if inputs["input_ids"][0].tolist() != list(prepared.prompt_token_ids or ()):
        raise ValueError("the processor renders other prompt ids than the decision was prepared with")
    completion = torch.tensor([token_ids], device=model.device)
    input_ids = torch.cat([inputs["input_ids"], completion], dim=1)
    attention_mask = torch.ones_like(input_ids)
    prompt_length = inputs["input_ids"].shape[1]
    extra = {}
    for key, value in inputs.items():
        if key in ("input_ids", "attention_mask"):
            continue
        # Per-token tensors the processor emits for the prompt (Qwen3.5's mm_token_type_ids) mark the completion as
        # text: zeros.
        if value.dim() == 2 and value.shape == (1, prompt_length) and not value.is_floating_point():
            value = torch.cat([value, torch.zeros_like(completion)], dim=1)
        extra[key] = value
    logits = model(input_ids=input_ids, attention_mask=attention_mask, **extra).logits
    scored = (logits[0, prompt_length - 1 : -1].float() / temperature).log_softmax(dim=-1)
    return scored.gather(-1, completion[0].unsqueeze(-1)).squeeze(-1)


def gem4_action_logprobs(
    model, tokenizer, prepared: PreparedDecision, policy_actions, batch_size: int
) -> torch.Tensor:
    """Per-element fp32 log-densities of a recorded GEM-4 chunk, as sampled in the policy's normalized action space
    (``PolicyOutput.policy_actions``), under the policy's Gaussian, in a forward of ``batch_size`` rows: the shape the
    worker sampled at, its padding repeating the decision."""
    actions = torch.tensor(policy_actions, dtype=torch.float32, device=model.device)
    output = model(**gem4_inputs(model, tokenizer, [prepared.payload] * batch_size))
    return gaussian_log_density(actions, output.mean_actions[0], output.action_log_std)


def verify_behavior_policy(
    trajectories: Iterable[RobotTrajectory],
    fingerprints: PolicyFingerprints | None,
    numerics: dict[str, Any],
    *,
    required: bool,
) -> None:
    """Raises when a sampled decision names other weights, processor or normalization statistics than
    ``fingerprints`` (None, as for a resume's partly trained weights, compares none), or, when ``required``, when its
    rollout's worker computed the log-densities at other ``numerics`` (dtype, attention, batch shape, decoder
    precision) than the update scores them at. A rollout recorded without either raises only when ``required``."""
    for trajectory in trajectories:
        recorded = (trajectory.provenance or {}).get("inference")
        if required and recorded is None:
            raise ValueError(
                f"{trajectory.trajectory_id} records no inference numerics, so nothing shows its log-densities were "
                "computed as this update computes them; collect it again, or set old_log_prob_source: trainer"
            )
        if required and recorded != numerics:
            differing = sorted(
                name for name in numerics.keys() | recorded.keys() if numerics.get(name) != recorded.get(name)
            )
            raise ValueError(
                f"{trajectory.trajectory_id} was sampled at {recorded}, this update scores at {numerics}: "
                f"{differing} differ, and each rounds the density another way. Load the update as the worker ran, "
                "or collect at the update's numerics, its batch size among them"
            )
        for decision in trajectory.decisions:
            if fingerprints is None or decision.output.trace_kind != "gaussian":
                continue
            sampled_with = decision.output.fingerprints
            if sampled_with is None:
                if required:
                    raise ValueError(
                        f"{trajectory.trajectory_id} decision {decision.decision_index} names no policy "
                        "fingerprints; collect it again, or set old_log_prob_source: trainer"
                    )
                continue
            differing = [
                spec.name
                for spec in fields(fingerprints)
                if getattr(sampled_with, spec.name) != getattr(fingerprints, spec.name)
            ]
            if differing:
                raise ValueError(
                    f"{trajectory.trajectory_id} decision {decision.decision_index} was sampled with another "
                    f"{differing} than this update loaded: it would rescore another policy than the one that "
                    "sampled. Update the checkpoint the rollouts came from, with its tokenizer and the store's bounds"
                )
