"""The GEM-4-VLA policy: SigLIP features and projected proprio, soft prompts and action queries placed into one Gemma-4
sequence, and an action head reading Gemma's states that regresses a chunk of normalized actions, with a Gaussian
around it for RL."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers import initialization as init
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
from transformers.models.siglip.modeling_siglip import SiglipVisionModel
from transformers.utils import ModelOutput

from halo.robotics.policies.distributions.row_draws import RowGenerators
from halo.robotics.policies.gem4.action_distribution import StateIndependentGaussian
from halo.robotics.policies.gem4.action_head import Gem4ActionHead, Gem4HeadBlock
from halo.robotics.policies.gem4.config import Gem4Config
from halo.robotics.policies.gem4.projectors import DomainAwareLinear, DomainAwareMLP, append_embedding_rows

# Upstream's train-time noise on the action head's all-zero input, which breaks the symmetry of the action positions.
HEAD_INPUT_NOISE_STD = 0.02
SOFT_PROMPT_INIT_STD = 0.02
# RLinf's pi0 critic: an MLP over the pooled action-expert states (rlinf/models/embodiment/modules/value_head.py).
VALUE_HEAD_WIDTHS = (512, 256, 128)


@dataclass
class Gem4PolicyOutput(ModelOutput):
    """``mean_actions`` is the regressed chunk ``[B, T, total_action_dim]`` in normalized units. ``loss`` is the
    masked L1 against ``actions`` when given; ``log_probs`` are per-element log-densities of ``actions``, or of
    ``sampled_actions`` when the forward sampled. ``action_log_std`` is the Gaussian's fp32 ``[total_action_dim]`` log
    standard deviation, computed in the forward, so a caller scores a sample against ``mean_actions`` outside a
    sharded model. ``state_values`` is the value head's fp32 ``[B]`` estimate when the policy has one."""

    loss: torch.Tensor | None = None
    mean_actions: torch.Tensor | None = None
    sampled_actions: torch.Tensor | None = None
    log_probs: torch.Tensor | None = None
    action_log_std: torch.Tensor | None = None
    state_values: torch.Tensor | None = None


def _linears_at_input_dtype(module: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """``module`` over ``x``, each linear's weights cast to ``x``'s dtype."""
    for layer in module:
        x = F.linear(x, layer.weight.to(x.dtype), layer.bias.to(x.dtype)) if isinstance(layer, nn.Linear) else layer(x)
    return x


def _build_value_head(hidden: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in VALUE_HEAD_WIDTHS:
        layers += [nn.Linear(hidden, width), nn.ReLU()]
        hidden = width
    return nn.Sequential(*layers, nn.Linear(hidden, 1))


@dataclass(frozen=True)
class SequenceLayout:
    """Where each block of the Gemma sequence sits: ``[BOS | soft prompt | scene | prompt | wrist | proprio |
    action queries | EOS]``."""

    soft_prompt: slice
    scene: slice
    prompt: slice
    wrist: slice
    proprio: slice
    action: slice


@dataclass(frozen=True, eq=False)
class Gem4Sequence:
    """Gemma's pass over one decision per row: ``hidden_states`` indexed as Gemma's (0 the embedding output, the last
    after its final norm), None at an index not asked for; where each block sits; and ``task_mask [B, K_task]`` over
    the task stream (scene, wrist, proprio, prompt), False at padded prompt positions."""

    hidden_states: tuple[torch.Tensor | None, ...]
    layout: SequenceLayout
    task_mask: torch.Tensor


def masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean absolute error over the ``[B, T]`` steps ``mask`` keeps, summed in fp32 as upstream sums it."""
    weights = mask.unsqueeze(-1).expand_as(prediction).to(torch.float32)
    return ((prediction - target).abs().to(torch.float32) * weights).sum() / weights.sum().clamp_min(1.0)


class Gem4Policy(PreTrainedModel):
    config: Gem4Config
    config_class = Gem4Config
    base_model_prefix = "gem4"
    main_input_name = "scene_image"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _no_split_modules = ["Gem4HeadBlock", "Gemma4TextDecoderLayer", "SiglipEncoderLayer"]

    def __init__(self, config: Gem4Config):
        super().__init__(config)
        hidden = config.hidden_size
        vision_hidden = config.vision_config.hidden_size
        self.vision_model = SiglipVisionModel(config.vision_config)
        self.language_model = Gemma4TextModel(config.text_config)
        self.scene_projector = DomainAwareMLP(vision_hidden, hidden, hidden, config.num_domains)
        self.wrist_projector = DomainAwareMLP(vision_hidden, hidden, hidden, config.num_domains)
        self.proprio_projector = DomainAwareMLP(config.proprio_dim, hidden, hidden, config.num_domains)
        self.soft_prompts = nn.Embedding(config.num_domains, config.num_soft_prompt_tokens * hidden)
        self.action_queries = nn.Parameter(torch.empty(config.num_action_queries, hidden))
        self.action_head = Gem4ActionHead(
            hidden, config.action_dim, len(config.head_layer_indices), config.head_num_heads
        )
        self.action_decoder = DomainAwareMLP(hidden, hidden, config.action_dim, config.num_domains)
        self.extra_action_decoder = (
            nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, config.extra_action_dim))
            if config.extra_action_dim
            else None
        )
        self.action_distribution = StateIndependentGaussian(config.total_action_dim, config.action_std_bounds)
        self.value_head = _build_value_head(hidden) if config.value_head else None
        self.post_init()

    def forward(
        self,
        scene_image: torch.Tensor,
        wrist_image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        proprio: torch.Tensor,
        domain_id: torch.Tensor,
        wrist_mask: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        sample: bool = False,
        generator: RowGenerators = None,
        perturb_head_input: bool = True,
        use_cache: bool = False,
    ) -> Gem4PolicyOutput:
        """Images are SigLIP-normalized ``[B, 3, H, W]``; the prompt ``input_ids`` and its ``attention_mask`` are
        ``[B, prompt_max_len]``, right-padded; ``proprio`` is ``[B, proprio_dim]`` and ``actions``
        ``[B, T, total_action_dim]``, both normalized; ``wrist_mask`` (default all True) zeroes a missing wrist view and
        ``action_mask`` ``[B, T]`` (default all True) drops steps from the loss. ``sample`` draws actions from the
        Gaussian with ``generator``, one generator across the batch or one per row; the mean is returned either way.
        ``perturb_head_input=False`` drops the train-time noise on the action head's input, so a training forward
        scores a recorded sample as the inference forward drew it."""
        sequence = self.encode_sequence(
            scene_image,
            wrist_image,
            input_ids,
            attention_mask,
            proprio,
            domain_id,
            wrist_mask,
            hidden_state_indices=self.config.head_layer_indices,
            use_cache=use_cache,
        )
        head_out = self.action_head_states(sequence, perturb=self.training and perturb_head_input)
        if self.config.fp32_action_decoder:
            # fp32 inputs and fp32 copies of the weights: the mean carries no bf16 rounding into the Gaussian's
            # density, whose standard deviation of 0.1 resolves one bf16 step of a mean near 1.
            decoder_in = head_out.float()
            mean = self.action_decoder(decoder_in, domain_id)
            if self.extra_action_decoder is not None:
                mean = torch.cat([mean, _linears_at_input_dtype(self.extra_action_decoder, decoder_in)], dim=-1)
        else:
            mean = self.action_decoder(head_out, domain_id)
            if self.extra_action_decoder is not None:
                mean = torch.cat([mean, self.extra_action_decoder(head_out)], dim=-1)

        # Built once every field is known: ModelOutput maps only the fields set at construction.
        loss = sampled = log_probs = state_values = None
        if self.value_head is not None:
            # Detached, as RLinf's critic input is: the value loss trains the head alone, not the policy it scores.
            state_values = self.value_head(head_out.mean(dim=1).detach()).squeeze(-1).float()
        if actions is not None:
            if actions.shape != mean.shape:
                raise ValueError(f"Gem4Policy actions {tuple(actions.shape)} must match the chunk {tuple(mean.shape)}")
            if action_mask is None:
                action_mask = torch.ones(mean.shape[:2], dtype=torch.bool, device=mean.device)
            loss = masked_l1(mean, actions, action_mask)
            log_probs = self.action_distribution.log_prob(mean, actions)
        elif sample:
            sampled, log_probs = self.action_distribution.sample(mean, generator)
        return Gem4PolicyOutput(
            loss=loss,
            mean_actions=mean,
            sampled_actions=sampled,
            log_probs=log_probs,
            action_log_std=self.action_distribution.effective_log_std(),
            state_values=state_values,
        )

    def encode_sequence(
        self,
        scene_image: torch.Tensor,
        wrist_image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        proprio: torch.Tensor,
        domain_id: torch.Tensor,
        wrist_mask: torch.Tensor | None = None,
        *,
        hidden_state_indices: tuple[int, ...],
        use_cache: bool = False,
    ) -> Gem4Sequence:
        """Gemma's pass over the forward's observation inputs, keeping the hidden states at ``hidden_state_indices``.
        Raises on a prompt not padded to ``prompt_max_len``."""
        config = self.config
        batch = domain_id.shape[0]
        if input_ids.shape != (batch, config.prompt_max_len):
            raise ValueError(
                f"Gem4Policy takes prompts padded to prompt_max_len={config.prompt_max_len}, got "
                f"{tuple(input_ids.shape)}"
            )
        scene_features = self._image_features(scene_image)
        wrist_features = self._image_features(wrist_image)
        wrist_tokens = self.wrist_projector(wrist_features, domain_id)
        scene_tokens = self.scene_projector(scene_features, domain_id)
        soft_prompt = self.soft_prompts(domain_id).view(batch, config.num_soft_prompt_tokens, config.hidden_size)
        queries = self.action_queries.unsqueeze(0).expand(batch, -1, -1)
        proprio = proprio.to(self.proprio_projector.fc1.fc.weight.dtype)
        proprio_token = self.proprio_projector(proprio, domain_id).unsqueeze(1)
        if wrist_mask is not None:
            wrist_tokens = wrist_tokens * wrist_mask.view(batch, 1, 1).to(wrist_tokens.dtype)

        layout_ids, layout = self._layout_input_ids(input_ids)
        token_embeds = self.language_model.embed_tokens(layout_ids)
        dtype = token_embeds.dtype
        inputs_embeds = torch.cat(
            [
                token_embeds[:, : layout.soft_prompt.start],
                soft_prompt.to(dtype),
                scene_tokens.to(dtype),
                token_embeds[:, layout.prompt],
                wrist_tokens.to(dtype),
                proprio_token.to(dtype),
                queries.to(dtype),
                token_embeds[:, layout.action.stop :],
            ],
            dim=1,
        )
        # The token-identity half of the per-layer embeddings reads the placeholder ids, without grad as upstream
        # trained it; the half projected from inputs_embeds carries the gradient.
        with torch.no_grad():
            per_layer_inputs = self.language_model.get_per_layer_inputs(layout_ids)
        positions = torch.arange(layout_ids.shape[1], device=layout_ids.device).unsqueeze(0).expand(batch, -1)
        hidden_states = self.language_model(
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            attention_mask=torch.ones_like(layout_ids),
            position_ids=positions,
            use_cache=use_cache,
            output_hidden_states=list(hidden_state_indices),
        ).hidden_states
        task_mask = torch.cat(
            [
                torch.ones(batch, 2 * config.num_image_tokens + 1, dtype=torch.bool, device=layout_ids.device),
                attention_mask.bool(),
            ],
            dim=1,
        )
        return Gem4Sequence(hidden_states=tuple(hidden_states), layout=layout, task_mask=task_mask)

    def action_head_states(
        self, sequence: Gem4Sequence, *, perturb: bool, contiguous_states: bool = False
    ) -> torch.Tensor:
        """The action head's output ``[B, action_chunk_len, hidden]``, which the action decoders read, from Gemma's
        states at ``head_layer_indices``; ``perturb`` adds upstream's train-time noise to the head's all-zero input.
        ``contiguous_states`` copies the action-query and soft-prompt slices before the head projects them, so the
        output does not depend on whether the head's weights require grad: PyTorch's matmul folds a strided input one
        way or another by that flag. Raises when ``sequence`` holds no state at a head layer."""
        config = self.config
        layers = [sequence.hidden_states[index] for index in config.head_layer_indices]
        if any(layer is None for layer in layers):
            raise ValueError(
                f"Gem4Policy.action_head_states reads Gemma's hidden states {config.head_layer_indices}; encode the "
                "sequence with them among its hidden_state_indices"
            )
        layout = sequence.layout
        head_input = torch.zeros(
            layers[0].shape[0],
            config.action_chunk_len,
            config.action_dim * config.hidden_size,
            dtype=layers[0].dtype,
            device=layers[0].device,
        )
        if perturb:
            head_input = head_input + HEAD_INPUT_NOISE_STD * torch.randn_like(head_input)
        action_states = [h[:, layout.action] for h in layers]
        soft_prompt_states = [h[:, layout.soft_prompt] for h in layers]
        if contiguous_states:
            action_states = [state.contiguous() for state in action_states]
            soft_prompt_states = [state.contiguous() for state in soft_prompt_states]
        return self.action_head(
            head_input,
            action_states=action_states,
            task_states=[
                torch.cat([h[:, layout.scene], h[:, layout.wrist], h[:, layout.proprio], h[:, layout.prompt]], dim=1)
                for h in layers
            ],
            soft_prompt_states=soft_prompt_states,
            task_mask=sequence.task_mask,
        )

    @torch.no_grad()
    def resize_domains(self, num_domains: int) -> None:
        """Append rows for new domains to every per-domain table, keeping the existing rows bit for bit; a new row
        starts as upstream starts one (``resume_da_row_init: random``). Run before sharding or building an
        optimizer: the tables are replaced, not resized in place."""
        count = num_domains - self.config.num_domains
        if count <= 0:
            raise ValueError(f"Gem4Policy.resize_domains grows only: {self.config.num_domains} -> {num_domains}")
        for projector in (self.scene_projector, self.wrist_projector, self.proprio_projector, self.action_decoder):
            projector.append_domains(count)
        append_embedding_rows(self.soft_prompts, count).normal_(std=SOFT_PROMPT_INIT_STD)
        self.config.num_domains = num_domains

    @torch.no_grad()
    def attach_value_head(self) -> None:
        """Add a state-value head whose output layer starts at zero, so every state's estimate starts at 0. Run before
        sharding or building an optimizer."""
        if self.value_head is not None:
            raise ValueError("Gem4Policy already has a value head")
        anchor = self.action_queries
        self.value_head = _build_value_head(self.config.hidden_size).to(device=anchor.device, dtype=anchor.dtype)
        self._init_value_head(self.value_head)
        self.config.value_head = True

    def apply_action_std_bounds(self, bounds: tuple[float, float] | None) -> None:
        """Hold the Gaussian's standard deviation inside ``bounds`` from now on, in this model and its config."""
        self.config.action_std_bounds = None if bounds is None else (float(bounds[0]), float(bounds[1]))
        self.action_distribution.std_bounds = self.config.action_std_bounds

    @torch.no_grad()
    def set_action_std(self, std: float) -> None:
        """Set every action dimension's log standard deviation to ``log(std)``, rounded to its storage dtype: the
        exploration standard deviation sampling and scoring read from now on, inside any bounds. Run before sharding."""
        if not std > 0:
            raise ValueError(f"Gem4Policy.set_action_std takes a standard deviation above 0, got {std}")
        self.action_distribution.log_std.fill_(math.log(std))

    def holds_action_std(self, std: float) -> bool:
        """Whether every action dimension's log standard deviation is ``log(std)`` as :meth:`set_action_std` stores
        it."""
        log_std = self.action_distribution.log_std
        return torch.equal(log_std.detach(), torch.full_like(log_std, math.log(std)))

    @staticmethod
    def _init_value_head(value_head: nn.Sequential) -> None:
        for layer in value_head:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        nn.init.zeros_(value_head[-1].weight)
        nn.init.zeros_(value_head[-1].bias)

    def _image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        layer = self.config.vision_feature_layer
        return self.vision_model(pixel_values=pixel_values, output_hidden_states=[layer]).hidden_states[layer]

    def _layout_input_ids(self, prompt_input_ids: torch.Tensor) -> tuple[torch.Tensor, SequenceLayout]:
        """The placeholder ids around the prompt, and where each block sits."""
        config = self.config
        device = prompt_input_ids.device
        images, soft, queries = config.num_image_tokens, config.num_soft_prompt_tokens, config.num_action_queries

        def span(start: int, length: int) -> torch.Tensor:
            return torch.arange(start, start + length, device=device)

        prefix = torch.cat(
            [
                span(config.bos_token_id, 1),
                span(config.soft_prompt_token_start, soft),
                span(config.scene_token_start, images),
            ]
        )
        suffix = torch.cat(
            [
                span(config.wrist_token_start, images),
                span(config.proprio_token_id, 1),
                span(config.action_token_start, queries),
                span(config.eos_token_id, 1),
            ]
        )
        batch = prompt_input_ids.shape[0]
        input_ids = torch.cat([prefix.expand(batch, -1), prompt_input_ids, suffix.expand(batch, -1)], dim=1)
        prompt_start = 1 + soft + images
        wrist_start = prompt_start + config.prompt_max_len
        action_start = wrist_start + images + 1
        layout = SequenceLayout(
            soft_prompt=slice(1, 1 + soft),
            scene=slice(1 + soft, prompt_start),
            prompt=slice(prompt_start, wrist_start),
            wrist=slice(wrist_start, wrist_start + images),
            proprio=slice(wrist_start + images, action_start),
            action=slice(action_start, action_start + queries),
        )
        return input_ids, layout

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, DomainAwareLinear):
            init.normal_(module.fc.weight, std=module.init_std)
            init.zeros_(module.bias.weight)
        elif isinstance(module, nn.Linear):
            module.reset_parameters()
        elif isinstance(module, nn.LayerNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)
        elif isinstance(module, Gem4HeadBlock):
            init.constant_(module.layer_scale, self.config.layer_scale_init)
        elif isinstance(module, StateIndependentGaussian):
            init.constant_(module.log_std, math.log(self.config.action_std_init))
        elif isinstance(module, Gem4Policy):
            init.normal_(module.soft_prompts.weight, std=SOFT_PROMPT_INIT_STD)
            init.zeros_(module.action_queries)
            # The extra decoder starts as a fresh arm-decoder row starts.
            for layer in module.extra_action_decoder or ():
                if isinstance(layer, nn.Linear):
                    init.normal_(layer.weight, std=layer.in_features**-0.5)
                    init.zeros_(layer.bias)
            if module.value_head is not None:
                init.zeros_(module.value_head[-1].weight)
                init.zeros_(module.value_head[-1].bias)
