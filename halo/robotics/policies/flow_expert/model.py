"""The shared flow-matching action expert and the policy that puts it behind a backbone: a small transformer over the
proprioception token, learned query tokens and the noisy chunk's tokens, cross-attending to the backbone's features
and predicting the chunk's velocity; the policy encodes a decision through the backbone's adapter once and runs the
expert once per denoising step, both as calls of its module, and a value head values the decision from its
conditioning."""

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.utils import ModelOutput

from halo.robotics.policies.flow_expert.conditioning import ConditioningAdapterBase, FlowConditioning
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.objective import flow_matching_loss
from halo.robotics.policies.time_embedding import sinusoidal_time_embedding
from halo.robotics.policies.value_head import StateValueHead

# The std of the learned query and position tables at construction, the usual transformer embedding init.
_EMBEDDING_INIT_STD = 0.02
# The command projection reads its features zero-padded to a multiple of this many values, whole 64-byte fp32 rows:
# MKL's GEMM over two rows of 29 values rounds the second, which starts mid-line, otherwise than the first, so a
# decision would project differently in each batch slot.
_COMMAND_ROW_VALUES = 16


@dataclass
class FlowExpertOutput(ModelOutput):
    """The fp32 supervised ``loss`` when the forward was given target ``actions``, with its ``loss_terms`` by name,
    detached, while the policy trains; otherwise the fp32 ``velocity [B, chunk_size, action_dim]`` when it was given
    noisy actions, the ``conditioning`` it encoded or was given, and the value head's fp32 ``state_values [B]`` under
    ``with_values``."""

    loss: torch.Tensor | None = None
    loss_terms: dict[str, torch.Tensor] | None = None
    velocity: torch.Tensor | None = None
    conditioning: FlowConditioning | None = None
    state_values: torch.Tensor | None = None


class FlowExpertAttention(nn.Module):
    """Multi-head attention of ``queries [B, L, width]`` over ``context [B, S, width]`` through SDPA, in the
    projections' dtype; ``mask [B, S]``, when given, marks the context positions a query may attend to."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, queries: torch.Tensor, context: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, width = queries.shape

        def heads(x: torch.Tensor) -> torch.Tensor:
            return x.view(batch, x.shape[1], self.heads, -1).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            heads(self.q_proj(queries)),
            heads(self.k_proj(context)),
            heads(self.v_proj(context)),
            attn_mask=None if mask is None else mask[:, None, None, :],
        )
        return self.o_proj(attended.transpose(1, 2).reshape(batch, length, width))


class FlowExpertLayer(nn.Module):
    """A pre-norm decoder layer: self-attention among the expert's tokens, cross-attention to the backbone's features,
    then a GELU MLP, each added to a residual stream kept in fp32 whatever the weights' dtype."""

    # Every layer takes the fp32 residual stream, so the FSDP2 wrap leaves its forward-input cast off, the policy's fp32
    # noisy actions and times included.
    _fp32_interlayer_residual = True

    def __init__(self, config: FlowExpertConfig):
        super().__init__()
        width = config.hidden_size
        self.self_attn_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.self_attn = FlowExpertAttention(width, config.num_heads)
        self.cross_attn_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.cross_attn = FlowExpertAttention(width, config.num_heads)
        self.mlp_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(width, config.intermediate_size), nn.GELU("tanh"), nn.Linear(config.intermediate_size, width)
        )

    def forward(self, hidden: torch.Tensor, features: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
        """``hidden [B, L, width]`` fp32 after the layer; ``features [B, S, width]`` in the weights' dtype."""
        dtype = self.self_attn.q_proj.weight.dtype
        normed = self.self_attn_norm(hidden).to(dtype)
        hidden = hidden + self.self_attn(normed, normed).float()
        hidden = hidden + self.cross_attn(self.cross_attn_norm(hidden).to(dtype), features, feature_mask).float()
        return hidden + self.mlp(self.mlp_norm(hidden).to(dtype)).float()


class FlowActionExpert(nn.Module):
    """The velocity network. Each chunk step's token mixes its projected noisy action with the sine-cosine embedding of
    the time through a two-layer MLP, as SmolVLA's does, and adds a learned position embedding. The proprioception's
    projection and ``num_action_queries`` learned query tokens precede the chunk's tokens, as GR00T N1's state and
    future tokens do. Every token cross-attends to the backbone's features, projected from ``feature_dim`` to the
    expert's width, and the chunk's tokens give the velocity.

    With ``command_dim`` above 0, ``command_proj``, a two-layer MLP, maps each decision's command features, zero-padded
    to whole 64-byte fp32 rows, to the expert's width and adds them to the time embedding, so every chunk token reads
    the command at every denoising step without attending to it. Its output layer starts at zero, so a warm-started
    expert's velocity starts as it was."""

    def __init__(self, config: FlowExpertConfig, feature_dim: int, proprio_dim: int, command_dim: int = 0):
        super().__init__()
        width = config.hidden_size
        self.config = config
        self.feature_proj = nn.Linear(feature_dim, width)
        self.proprio_proj = nn.Linear(proprio_dim, width)
        self.action_in_proj = nn.Linear(config.action_dim, width)
        self.action_time_mlp_in = nn.Linear(2 * width, width)
        self.action_time_mlp_out = nn.Linear(width, width)
        self.action_position_embeddings = nn.Parameter(torch.randn(config.chunk_size, width) * _EMBEDDING_INIT_STD)
        self.action_queries = nn.Parameter(torch.randn(config.num_action_queries, width) * _EMBEDDING_INIT_STD)
        self.layers = nn.ModuleList(FlowExpertLayer(config) for _ in range(config.num_layers))
        self.norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.velocity_proj = nn.Linear(width, config.action_dim)
        # Built last, so the weights above draw alike with and without it.
        self.command_dim = command_dim
        self.command_proj: nn.Sequential | None = None
        if command_dim:
            padded = -(-command_dim // _COMMAND_ROW_VALUES) * _COMMAND_ROW_VALUES
            self.command_proj = nn.Sequential(nn.Linear(padded, width), nn.SiLU(), nn.Linear(width, width))
            nn.init.zeros_(self.command_proj[-1].weight)
            nn.init.zeros_(self.command_proj[-1].bias)

    def forward(
        self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, conditioning: FlowConditioning
    ) -> torch.Tensor:
        """The fp32 velocity ``[B, chunk_size, action_dim]`` of ``noisy_actions`` at ``timesteps [B]``. Raises on any
        other shape, on command features an expert without ``command_proj`` would drop or one with it lacks, and on a
        non-fp32 input: bf16 rounds τ=0.7 to 0.6992, which turns the time embedding's fastest feature by 1.2 rad."""
        config = self.config
        batch = conditioning.features.shape[0]
        if (
            tuple(noisy_actions.shape) != (batch, config.chunk_size, config.action_dim)
            or tuple(timesteps.shape) != (batch,)
            or tuple(conditioning.features.shape[2:]) != (self.feature_proj.in_features,)
            or tuple(conditioning.proprio.shape[1:]) != (self.proprio_proj.in_features,)
        ):
            raise ValueError(
                f"FlowActionExpert takes noisy actions [{batch}, {config.chunk_size}, {config.action_dim}], timesteps "
                f"[{batch}], features [{batch}, S, {self.feature_proj.in_features}] and proprio [{batch}, "
                f"{self.proprio_proj.in_features}], got {tuple(noisy_actions.shape)}, {tuple(timesteps.shape)}, "
                f"{tuple(conditioning.features.shape)} and {tuple(conditioning.proprio.shape)}"
            )
        command = conditioning.command_features
        if (0 if command is None else command.shape[1]) != self.command_dim:
            reads = f"command features {self.command_dim} wide" if self.command_dim else "no command features"
            raise ValueError(
                f"FlowActionExpert reads {reads}, and the conditioning carries "
                f"{'none' if command is None else tuple(command.shape)}: build the observations of an expert whose "
                "config sets command_features with them, and of any other without"
            )
        if noisy_actions.dtype != torch.float32 or timesteps.dtype != torch.float32:
            raise ValueError(
                f"FlowActionExpert takes fp32 noisy actions and timesteps, got {noisy_actions.dtype} and "
                f"{timesteps.dtype}: a wrap that casts forward inputs rounds them, so leave its cast off"
            )
        dtype = self.action_in_proj.weight.dtype
        actions = self.action_in_proj(noisy_actions.to(dtype))
        time = sinusoidal_time_embedding(timesteps, actions.shape[-1], config.min_period, config.max_period).to(dtype)
        if self.command_proj is not None:
            time = time + self.project_command_features(command)
        tokens = torch.cat([actions, time[:, None, :].expand_as(actions)], dim=2)
        tokens = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(tokens))) + self.action_position_embeddings
        proprio = self.proprio_proj(conditioning.proprio.to(dtype))[:, None, :]
        queries = self.action_queries.to(dtype)[None].expand(batch, -1, -1)
        hidden = torch.cat([proprio, queries, tokens], dim=1).float()
        features = self.feature_proj(conditioning.features.to(dtype))
        for layer in self.layers:
            hidden = layer(hidden, features, conditioning.feature_mask)
        chunk = self.norm(hidden[:, -config.chunk_size :]).to(dtype)
        return self.velocity_proj(chunk).float()

    def project_command_features(self, features: torch.Tensor) -> torch.Tensor:
        """The learned numeric command embedding added to each denoising step's time embedding."""
        if self.command_proj is None:
            raise ValueError("This expert has no command projection. Enable command_features to project a command.")
        padding = self.command_proj[0].in_features - self.command_dim
        return self.command_proj(F.pad(features.to(self.action_in_proj.weight.dtype), (0, padding)))


class FlowExpertPolicy(PreTrainedModel):
    """A backbone, its conditioning adapter and a :class:`FlowActionExpert` behind the
    :class:`~halo.robotics.policies.flow_policy.FlowPolicy` interface. The backbone's parameters live under
    ``backbone.``, the expert's under ``expert.`` and the value head's, when it has one, under ``value_head.``: the
    names a run freezes, adapts or groups them by. The forward takes the adapter's observation tensors by keyword; with
    target ``actions`` and their ``target_mask`` it returns :meth:`supervised_loss`, the flow-matching loss here, so
    Halo's SFT trainer trains the policy as it is."""

    config: FlowExpertConfig
    config_class = FlowExpertConfig
    base_model_prefix = "flow_expert"
    # The loss is a mean over the kept targets; HF's token-count scaling would rescale it.
    accepts_loss_kwargs = False
    _no_split_modules = ["FlowExpertLayer"]
    # What an RL update's action-expert scope trains: the expert, its feature and state projections included, which
    # is every parameter flow-matching SFT trains over the frozen backbone; the value head is trained apart.
    ACTION_EXPERT_MODULES: ClassVar[tuple[str, ...]] = ("expert",)

    def __init__(self, config: FlowExpertConfig, backbone: nn.Module, adapter: ConditioningAdapterBase):
        super().__init__(config)
        self.backbone = backbone
        self.adapter = adapter
        self.expert = FlowActionExpert(config, adapter.feature_dim, adapter.proprio_dim, adapter.command_feature_dim)
        self.value_head: StateValueHead | None = None
        self.post_init()
        if config.value_head:
            self.attach_value_head()

    def attach_value_head(self) -> None:
        """Add a fresh :class:`StateValueHead` over the conditioning's features and proprioception, at the device and
        dtype of the expert's velocity projection, and set ``value_head`` in the config, so a saved policy rebuilds
        with it. Run before sharding or building an optimizer; raises when the policy has one."""
        if self.value_head is not None:
            raise ValueError("FlowExpertPolicy already has a value head")
        anchor = self.expert.velocity_proj.weight
        head = StateValueHead(
            self.adapter.feature_dim,
            self.config.value_head_widths,
            proprio_dim=self.adapter.proprio_dim,
            detach_input=self.config.detach_critic_input,
        )
        self.value_head = head.to(device=anchor.device, dtype=anchor.dtype)
        self.config.value_head = True

    def _init_weights(self, module: nn.Module) -> None:
        """Draws nothing: the backbone arrives holding its weights, which a plain module does not mark as initialized,
        and the expert and value head draw their own at construction."""

    def forward(
        self,
        noisy_actions: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        conditioning: FlowConditioning | None = None,
        actions: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        with_values: bool = False,
        **observations: torch.Tensor,
    ) -> FlowExpertOutput:
        """Encodes ``observations`` unless ``conditioning`` is given. Then, given the normalized target ``actions [B,
        chunk_size, action_dim]`` and their bool ``target_mask [B, chunk_size]``, returns :meth:`supervised_loss`; given
        fp32 ``noisy_actions`` at fp32 ``timesteps [B]``, their velocity, and under ``with_values`` each row's value.
        ``use_cache`` is the flag Halo's SFT trainer passes every forward; the policy keeps no cache. Raises on an
        observation entry that is not a tensor, such as a flag a trainer adds, which the adapter would otherwise
        receive, and under ``with_values`` without a value head or beside target actions. Raises when a grad-enabled
        call reuses a conditioning encoded without grad while the backbone trains: its gradient would be lost, and after
        an update the conditioning would be stale."""
        flags = sorted(name for name, value in observations.items() if not isinstance(value, torch.Tensor))
        if flags:
            raise ValueError(
                f"FlowExpertPolicy.forward takes observation tensors beside its own arguments, got {flags}: Halo's SFT "
                "trainer adds skip_logits, return_token_accuracy and use_token_scaling under use_liger_kernel, so set "
                "use_liger_kernel: false"
            )
        if with_values and self.value_head is None:
            raise ValueError(
                "FlowExpertPolicy.forward was asked for state values and has no value head: set value_head in its "
                "config, or call attach_value_head before sharding"
            )
        if conditioning is None:
            if not observations:
                raise ValueError(
                    "FlowExpertPolicy.forward needs the observation tensors, or the conditioning they encode"
                )
            conditioning = self._encode(observations)
        elif observations:
            raise ValueError("FlowExpertPolicy.forward takes an observation or its conditioning, not both")
        # The recorded grad mode, not the features' requires_grad: a backbone can train only parameters the adapter
        # never reads, and its features then need no grad.
        elif torch.is_grad_enabled() and not conditioning.encoded_with_grad and self.has_trainable_backbone():
            raise ValueError(
                "FlowExpertPolicy.forward: a gradient-bearing call was given a conditioning encoded without grad while "
                "the backbone trains; encode_observation again under grad for every update"
            )
        if actions is not None:
            if target_mask is None or noisy_actions is not None or timesteps is not None or with_values:
                raise ValueError(
                    "FlowExpertPolicy.forward takes target actions with their target_mask and without noisy actions "
                    "or with_values"
                )
            terms = self.supervised_terms(conditioning, actions, target_mask)
            # The loss alone in evaluation: HF's evaluation detaches every other output as a prediction tensor.
            detached = {name: term.detach() for name, term in terms.items()} if self.training else None
            return FlowExpertOutput(loss=self.supervised_loss(terms), loss_terms=detached)
        if (noisy_actions is None) != (timesteps is None):
            raise ValueError("FlowExpertPolicy.forward takes noisy_actions and timesteps together")
        velocity = None if noisy_actions is None else self.expert(noisy_actions, timesteps, conditioning)
        values = None
        if with_values:
            values = self.value_head(conditioning.features, conditioning.feature_mask, conditioning.proprio)
        return FlowExpertOutput(velocity=velocity, conditioning=conditioning, state_values=values)

    def supervised_terms(
        self, conditioning: FlowConditioning, actions: torch.Tensor, target_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The fp32 terms of the supervised loss by name: here ``flow_matching``, the flow-matching loss of the
        normalized target ``actions`` over the steps ``target_mask`` keeps, under ``conditioning``."""
        return {
            "flow_matching": flow_matching_loss(lambda x, tau: self.expert(x, tau, conditioning), actions, target_mask)
        }

    def supervised_loss(self, terms: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """The supervised loss of :meth:`supervised_terms`: here its flow-matching loss."""
        return terms["flow_matching"]

    def encode_observation(self, observations: Mapping[str, torch.Tensor]) -> FlowConditioning:
        """The conditioning of one decision per row, read by every velocity call of that decision. Runs as a call of
        this module, so FSDP2's hooks unshard and reshard around it."""
        return self(**observations).conditioning

    def state_values(self, conditioning: FlowConditioning) -> torch.Tensor:
        """The value head's fp32 ``[B]`` value of each decision's pre-action state: the masked mean of the backbone's
        features beside the proprioception through its MLP, never a sampled action or a denoising state. Runs as a call
        of this module, so FSDP2's hooks unshard and reshard around it; raises without a value head."""
        return self(conditioning=conditioning, with_values=True).state_values

    def velocity(
        self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, conditioning: FlowConditioning
    ) -> torch.Tensor:
        """The fp32 velocity ``[B, chunk_size, action_dim]`` of fp32 ``noisy_actions`` at fp32 ``timesteps [B]``. Runs
        as a call of this module, so FSDP2's hooks unshard and reshard around it and a gradient reaches every
        parameter it reads."""
        return self(noisy_actions=noisy_actions, timesteps=timesteps, conditioning=conditioning).velocity

    def decode_actions(self, normalized_actions: torch.Tensor) -> torch.Tensor:
        """A denoised chunk as the robot's fp32 actions, through the adapter."""
        return self.adapter.decode_actions(normalized_actions)

    def has_trainable_backbone(self) -> bool:
        """Whether any backbone parameter trains."""
        return any(parameter.requires_grad for parameter in self.backbone.parameters())

    def _encode(self, observations: Mapping[str, torch.Tensor]) -> FlowConditioning:
        """The adapter's conditioning; without grad while no backbone parameter trains, so a frozen backbone keeps no
        activations for a backward that never reaches it."""
        with contextlib.nullcontext() if self.has_trainable_backbone() else torch.no_grad():
            return self.adapter.encode(self.backbone, observations)
