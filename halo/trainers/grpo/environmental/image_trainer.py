"""Environmental GRPO over environments whose turns show images: each turn's frames, expanded by the checkpoint's
processor and checked against the engine's prompt ids, ride beside its row into the scored batch and the loss forward.
Image rows train under plain FSDP2 data parallelism."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import ProcessorMixin
from trl.trainer.utils import pad, split_pixel_values_by_grid, unsplit_pixel_values_by_grid

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.data.chat_render import render_chat_template
from halo.data.vlm_render import SEQUENCE_ALIGNED_VISION_KEYS, decode_image, run_vlm_processor
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollout_config import VLLM_BACKEND
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.rollout_routing import RowsReplay
from halo.trainers.grpo.environmental.step_batch import StepRows
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow
from halo.trainers.grpo.rounds.microbatch_plan import MicrobatchPlan

# The per-row image count TRL's scorers cut ``pixel_values`` and its grid by.
IMAGE_COUNT_KEY = "num_images"
IMAGE_LOG_MARKER = "<image>"
_LENGTH_DEAL_BLOCKER = (
    "the deal reorders a round's rows apart from the image inputs that ride beside them, so the no-grad pass would "
    "score rows against another row's frames"
)


@dataclass(frozen=True)
class TurnImages:
    """One turn's processor tensors beside its row, on the host: ``row_major`` holds its images back to back
    (``pixel_values`` and their grid or sizes), ``per_token`` one value per prompt token."""

    count: int
    row_major: dict[str, torch.Tensor]
    per_token: dict[str, torch.Tensor]


def reject_image_rollout_config(config: AsyncRolloutConfig) -> None:
    """Refuse the rollout settings whose shared row code is text-only. Reads the config alone, so the script raises it
    before the model load."""
    refused = [
        reason
        for reason, on in (
            (
                "train_on_sampled_tokens: false (a re-rendered trajectory row carries no frames; set it true)",
                not config.train_on_sampled_tokens,
            ),
            (
                "packed_microbatch_tokens (a packed micro-batch carries no image inputs; unset it)",
                config.packed_microbatch_tokens is not None,
            ),
            (
                "score_centering_top_k (the candidates score through the text-only hidden-state path; unset it)",
                bool(config.score_centering_top_k),
            ),
            (
                "isr_engine_reference (the engine re-score sends token ids without the frames; set it false)",
                config.isr_engine_reference,
            ),
            (
                f"routing_replay: {config.routing_replay} (its masks align to text rows; set it none)",
                config.routing_replay != "none",
            ),
            (
                f"length_ordered_microbatches: true ({_LENGTH_DEAL_BLOCKER}; unset it)",
                bool(config.length_ordered_microbatches),
            ),
            (
                f"rollout_backend: {config.rollout_backend} (image turns are served by Halo's vLLM image; set vllm)",
                config.rollout_backend != VLLM_BACKEND,
            ),
        )
        if on
    ]
    if refused:
        raise ValueError(f"Environmental GRPO on image turns does not support {'; '.join(refused)}.")


def reject_image_rollout_parallelism(parallelism_config: ParallelismConfig | None) -> None:
    """Image rows train under plain FSDP2 data parallelism: the TP/ETP leader broadcast carries top-level tensors
    alone, the CP split would scatter a prompt's image placeholders from its pixels, and the EP and PP paths were never
    run with them."""
    if parallelism_config is None:
        return
    axes = [
        name
        for name, on in (
            ("tensor_parallel_size", parallelism_config.is_tp_mode),
            ("expert_tensor_parallel_size", parallelism_config.is_expert_tp_mode),
            ("expert_parallel_size", parallelism_config.ep_size > 1),
            ("context_parallel_size", parallelism_config.is_cp_mode),
            ("pipeline_parallel_size", parallelism_config.is_pp_mode),
        )
        if on
    ]
    if axes:
        raise ValueError(
            f"Environmental GRPO on image turns trains under plain FSDP2 data parallelism; drop {axes} and launch with "
            "torchrun."
        )


def processor_conversation(messages: Sequence[Message]) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """``messages`` as a processor's chat template renders them, each ``image_url`` part a placeholder, and the decoded
    images in placeholder order."""
    conversation, images = [], []
    for message in messages:
        rendered = message.to_dict(include_thinking=True)
        if isinstance(rendered["content"], list):
            parts = []
            for part in rendered["content"]:
                if part.get("type") == "image_url":
                    images.append(decode_image(part["image_url"]["url"]).pixels)
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            rendered["content"] = parts
        conversation.append(rendered)
    return conversation, images


def stack_turn_images(
    images: Sequence[TurnImages | None], prompt_lengths: Sequence[int], completion_width: int, device: torch.device
) -> dict[str, Any]:
    """The step's image inputs, ``{}`` when no row shows one: the row-major tensors back to back in row order, the
    per-row image counts, and each per-token tensor left-padded with the prompts and zero over the completions."""
    shown = [turn for turn in images if turn is not None]
    if not shown:
        return {}
    batch: dict[str, Any] = {
        key: torch.cat([turn.row_major[key] for turn in shown]).to(device) for key in shown[0].row_major
    }
    batch[IMAGE_COUNT_KEY] = [0 if turn is None else turn.count for turn in images]
    for key, first in shown[0].per_token.items():
        rows = [
            first.new_zeros(length) if turn is None else turn.per_token[key]
            for turn, length in zip(images, prompt_lengths, strict=True)
        ]
        batch[key] = F.pad(pad(rows, padding_value=0, padding_side="left"), (0, completion_width)).to(device)
    return batch


def find_uneven_frames(images: Sequence[TurnImages | None]) -> dict[str, list[tuple[int, ...]]] | None:
    """Each row-major tensor whose trailing shape differs across ``images``, with its shapes; ``None`` where every one
    holds one shape, as stacking back to back needs. Qwen3.5's flat patches always do, Pixtral's frames at one size."""
    shown = [turn for turn in images if turn is not None]
    shapes = {
        key: sorted({tuple(turn.row_major[key].shape[1:]) for turn in shown})
        for key in (shown[0].row_major if shown else {})
    }
    uneven = {key: found for key, found in shapes.items() if len(found) > 1}
    return uneven or None


def _shows_image(message: Message) -> bool:
    return isinstance(message.content, list) and any(part.get("type") == "image_url" for part in message.content)


def _log_text(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    return "\n".join(part["text"] if part.get("type") == "text" else IMAGE_LOG_MARKER for part in content)


class ImageEnvironmentalGRPOTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    """Takes the checkpoint's ``processor`` beside the tokenizer ``processing_class``. Each turn's view must expand,
    through that processor, to exactly the engine's ``prompt_token_ids``; a turn that does not fails the step on every
    rank."""

    _SCORED_BATCHES_CARRY_IMAGES = True

    def __init__(self, *args, processor: ProcessorMixin, **kwargs):
        if not isinstance(processor, ProcessorMixin):
            raise ValueError(
                f"{type(self).__name__} needs the checkpoint's processor, got {type(processor).__name__}: it expands "
                "every turn's frames into the image placeholders the engine sampled after."
            )
        reject_image_rollout_config(kwargs.get("async_config") or AsyncRolloutConfig())
        reject_image_rollout_parallelism(kwargs.get("parallelism_config"))
        self._processor = processor
        # One step's images: per tokenized row, then stacked for the no-grad pass and the batch.
        self._row_images: list[TurnImages | None] = []
        self._step_images: dict[str, Any] = {}
        # The trajectory being tokenized, and each sampled row's images by the row's identity.
        self._turn_trajectory: Trajectory | None = None
        self._sampled_images: dict[int, tuple[TurnRow, TurnImages | None]] = {}
        super().__init__(*args, **kwargs)

    def _build_training_tensors(
        self,
        rollout_results: list[RolloutResult],
        device: torch.device,
        mode: str,
        num_padding: int,
        reasoning_tokens: list[list[int]],
    ) -> dict[str, Any]:
        """The text batch plus the step's image inputs, which TRL's shuffle and split carry with their rows."""
        try:
            batch = super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)
            return {**batch, **self._step_images}
        finally:
            self._step_images = {}

    def _rows_for_step(
        self, rollout_results: list[RolloutResult], num_padding: int, device: torch.device
    ) -> tuple[list[TurnRow], list[int]]:
        """Frames of one shape per tensor across the step are recorded on the fence otherwise, ahead of the stacking
        that concatenates them."""
        self._row_images = []
        rows = super()._rows_for_step(rollout_results, num_padding, device)
        uneven = find_uneven_frames(self._row_images)
        if uneven is not None:
            self._batch_errors.record(
                f"This step's turns hold {sorted(uneven)} of different shapes ({uneven}), which stack back to back "
                "only at one shape: render every episode's frames at one size."
            )
        return rows

    def _tokenize_trajectory_turns(self, result: RolloutResult) -> list[TurnRow]:
        """Each row the turn's images, ``None`` on a row no sampled turn built (a masked or fallback row)."""
        self._turn_trajectory = result.trajectory
        self._sampled_images = {}
        rows = super()._tokenize_trajectory_turns(result)
        self._row_images.extend(self._sampled_images.get(id(row), (row, None))[1] for row in rows)
        return rows

    def _tokenize_trajectory(self, result: RolloutResult) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A trajectory that shows images and fell back to one re-rendered row leaves the baseline: the re-render holds
        no frames, so the row would train on prompts the policy never read."""
        messages = result.trajectory.messages if result.trajectory else []
        if any(m.role == "assistant" for m in messages) and any(_shows_image(m) for m in messages):
            self._invalidate_unrenderable_episode(
                result,
                "a turn of an episode that shows images came back without sampled token ids, and a re-rendered row "
                "carries no frames",
            )
            return self._masked_trajectory_tensors()
        return super()._tokenize_trajectory(result)

    def _sampled_turn_row(self, message, prompt_ids: list[int]) -> TurnRow:
        row = super()._sampled_turn_row(message, prompt_ids)
        # Keyed by identity and holding the row, so no id is reused while the trajectory's rows are matched.
        self._sampled_images[id(row)] = (row, self._expand_turn_images(message))
        return row

    def _stack_rows(self, rows: list[TurnRow], device: torch.device) -> StepRows:
        step = super()._stack_rows(rows, device)
        if len(self._row_images) > len(rows):
            raise RuntimeError(
                f"{len(self._row_images)} tokenized rows carry images, but the step stacks {len(rows)} rows: the rows "
                "and their images fell out of step"
            )
        images = self._row_images + [None] * (len(rows) - len(self._row_images))
        self._step_images = stack_turn_images(
            images, [len(row.prompt_ids) for row in rows], step.completion_ids.size(1), device
        )
        return step

    def _scored_rows(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        order: torch.Tensor | None,
        plan: MicrobatchPlan | None = None,
        replay: RowsReplay | None = None,
    ) -> torch.Tensor:
        """The policy recompute and the reference pass, both over the step's image inputs."""
        if order is not None or plan is not None or replay is not None:
            raise RuntimeError(
                "An image step's no-grad pass was handed reordered rows, packed bins or a routing replay, which "
                "construction refuses: the image inputs ride in batch order."
            )
        logps, _, _ = self._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep, compute_entropy=False, **self._step_images
        )
        return logps

    def _full_logits_logps(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        compute_aux_loss=False,
        **image_inputs,
    ):
        """TRL's scorer one chunk of ``batch_size`` rows at a time, a chunk whose rows show no image without the image
        inputs: a vision tower fails on an empty ``pixel_values``, and padding and dummy rows show none."""
        image_inputs = {key: value for key, value in image_inputs.items() if value is not None}
        counts = image_inputs.get(IMAGE_COUNT_KEY)
        if counts is None:
            return super()._full_logits_logps(
                model,
                input_ids,
                attention_mask,
                logits_to_keep,
                batch_size,
                compute_entropy,
                compute_aux_loss,
                **image_inputs,
            )
        batch_size = batch_size or input_ids.size(0)
        per_row = split_pixel_values_by_grid(image_inputs)
        logps, entropies = [], []
        for start in range(0, input_ids.size(0), batch_size):
            rows = slice(start, start + batch_size)
            chunk = (
                unsplit_pixel_values_by_grid({key: value[rows] for key, value in per_row.items()})
                if sum(counts[rows])
                else {}
            )
            chunk_logps, chunk_entropies, _ = super()._full_logits_logps(
                model,
                input_ids[rows],
                attention_mask[rows],
                logits_to_keep,
                batch_size,
                compute_entropy,
                compute_aux_loss,
                **chunk,
            )
            logps.append(chunk_logps)
            entropies.append(chunk_entropies)
        return torch.cat(logps), torch.cat(entropies) if compute_entropy else None, None

    def _length_order_blocker(self) -> str | None:
        return _LENGTH_DEAL_BLOCKER

    def _render_trajectory_for_log(self, trajectory: Trajectory | None) -> str:
        """Each image part as :data:`IMAGE_LOG_MARKER`: a data URI would write the frame's bytes into the record."""
        if trajectory is None:
            return super()._render_trajectory_for_log(trajectory)
        messages = [replace(m, content=_log_text(m.content)) for m in trajectory.messages]
        return super()._render_trajectory_for_log(replace(trajectory, messages=messages))

    def _expand_turn_images(self, message: Message) -> TurnImages | None:
        """The images of the view the engine answered ``message`` from, expanded by the processor; ``None`` for a view
        without one. A view whose frames do not decode, that the processor cannot render, or whose expansion is not
        the engine's prompt is recorded on the fence, as a raise on one rank would strand its peers."""
        trajectory = self._turn_trajectory
        index = next(i for i, m in enumerate(trajectory.messages) if m is message)
        try:
            view = self._rollout_env.observation_view(trajectory.messages[:index])
            conversation, images = processor_conversation(view)
        except Exception as error:
            self._batch_errors.record(
                f"An image turn's view holds a frame that does not decode ({type(error).__name__}: {error}); the "
                "environment writes each frame as a PNG data URI in an image_url part."
            )
            return None
        if not images:
            return None
        engine_ids = list(message.prompt_token_ids or [])
        if not engine_ids:
            self._batch_errors.record(
                "An image turn came back without the engine's prompt_token_ids, and only those ids hold its image "
                "placeholders as the engine expanded them. The rollout requests ask vLLM for them (return_token_ids); "
                "serve with Halo's vLLM image."
            )
            return None
        try:
            text = render_chat_template(
                self._processor,
                conversation,
                add_generation_prompt=True,
                tools=self._tools_schema,
                **self._template_kwargs(trajectory),
            )
            encoded = run_vlm_processor(self._processor, [text], [images])
        except Exception as error:
            self._batch_errors.record(
                f"{type(self._processor).__name__} could not render or expand an image turn ({type(error).__name__}: "
                f"{error}); load the processor and chat template of the checkpoint the server runs."
            )
            return None
        expanded = encoded["input_ids"][0].tolist()
        if expanded != engine_ids:
            first = next(
                (i for i, (ours, theirs) in enumerate(zip(expanded, engine_ids, strict=False)) if ours != theirs),
                min(len(expanded), len(engine_ids)),
            )
            self._batch_errors.record(
                f"An image turn's prompt expands to {len(expanded)} tokens through {type(self._processor).__name__}, "
                f"and the engine's prompt_token_ids hold {len(engine_ids)}, first differing at position {first}: the "
                "server renders the chat template or sizes the images otherwise, so the trainer would score the turn "
                "under another prompt than the policy sampled from. Serve the checkpoint's own processor and chat "
                "template, or load the processor the server runs."
            )
            return None
        tensors = {key: value for key, value in encoded.items() if key not in ("input_ids", "attention_mask")}
        return TurnImages(
            count=len(images),
            row_major={key: value for key, value in tensors.items() if key not in SEQUENCE_ALIGNED_VISION_KEYS},
            per_token={key: value[0] for key, value in tensors.items() if key in SEQUENCE_ALIGNED_VISION_KEYS},
        )
