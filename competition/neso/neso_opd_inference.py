"""Sample and score current-student completions on the inference GPU."""

from pathlib import Path

import torch
from neso_sft_data import MODEL, MODEL_REVISION
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForImageTextToText, GenerationConfig, PreTrainedModel

from halo.model_loading.finalization import finalize_loaded_model


def load_inference_model(model_id: str, device: torch.device, revision: str | None = None) -> PreTrainedModel:
    with torch.cuda.device(device):
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="flash_attention_2",
            local_files_only=True,
            token=False,
        )
        finalize_loaded_model(model)
        return model.requires_grad_(False).eval()


class GeneralRollouts:
    """Keep a student replica and the original Ministral teacher on one inference GPU."""

    def __init__(self, student_path: Path, device: torch.device, max_new_tokens: int):
        if device.type != "cuda" or device.index is None:
            raise ValueError("General rollouts require an explicitly indexed CUDA device")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.device = device
        self.student = load_inference_model(str(student_path), device)
        self.teacher = load_inference_model(MODEL, device, revision=MODEL_REVISION)
        config = self.student.generation_config
        self.pad_id = config.pad_token_id
        eos = config.eos_token_id
        if self.pad_id is None or eos is None or eos == []:
            raise ValueError("The rollout checkpoint must define pad and EOS token IDs")
        self.eos_ids = torch.as_tensor(eos, dtype=torch.long, device=device).reshape(-1)
        self.vocab_size = self.student.config.text_config.vocab_size
        if self.vocab_size != self.teacher.config.text_config.vocab_size:
            raise ValueError("The student and teacher vocabulary sizes differ")
        self.generation_config = GenerationConfig(
            bos_token_id=config.bos_token_id,
            pad_token_id=self.pad_id,
            eos_token_id=eos,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            use_cache=True,
        )

    @torch.no_grad()
    def collect(
        self, train_model: nn.Module, prompts: list[torch.Tensor]
    ) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
        """Return each unpadded sequence, teacher next-token logits, and prompt length on the inference GPU."""
        if not prompts or any(
            prompt.ndim != 1 or prompt.numel() == 0 or prompt.dtype != torch.long for prompt in prompts
        ):
            raise ValueError("Expected a nonempty batch of unpadded, one-dimensional long token sequences")

        with torch.cuda.device(self.device):
            self._sync_student(train_model)
            prompts = [prompt.to(self.device) for prompt in prompts]
            prompt_lengths = [prompt.numel() for prompt in prompts]
            padded = pad_sequence(prompts, batch_first=True, padding_value=self.pad_id, padding_side="left")
            width = padded.shape[1]
            left_pad = width - torch.tensor(prompt_lengths, device=self.device)
            attention_mask = torch.arange(width, device=self.device)[None, :] >= left_pad[:, None]
            generated = self.student.generate(
                input_ids=padded,
                attention_mask=attention_mask.long(),
                generation_config=self.generation_config,
            )[:, width:]
            if generated.shape[1] == 0:
                raise RuntimeError("Student generation returned no completion tokens")

            # Truncate after the first EOS so padded tokens in a finished row never enter the loss.
            offsets = torch.arange(1, generated.shape[1] + 1, device=self.device)
            ends = torch.where(torch.isin(generated, self.eos_ids), offsets, generated.shape[1]).amin(1).tolist()
            results = []
            for prompt, completion, end in zip(prompts, generated, ends, strict=True):
                sequence = torch.cat((prompt, completion[:end]))
                logits = self._teacher_logits(sequence, prompt.numel())
                results.append((sequence, logits, prompt.numel()))
            return results

    def _sync_student(self, train_model: nn.Module) -> None:
        sources = dict(train_model.named_parameters())
        targets = dict(self.student.named_parameters())
        if sources.keys() != targets.keys():
            raise ValueError("Trainable student and rollout replica parameter names differ")
        for name, target in targets.items():
            source = sources[name]
            if source.shape != target.shape:
                raise ValueError(f"Student and rollout replica parameter shapes differ for {name}")
            target.copy_(source)

    def _teacher_logits(self, sequence: torch.Tensor, prompt_length: int) -> torch.Tensor:
        predictors = torch.arange(prompt_length - 1, sequence.numel() - 1, device=self.device)
        logits = self.teacher(input_ids=sequence[None, :], logits_to_keep=predictors, use_cache=False).logits[0]
        if logits.shape != (predictors.numel(), self.vocab_size) or not torch.isfinite(logits).all():
            raise RuntimeError("Teacher logits must be finite and aligned to the student completion tokens")
        return logits
