"""The conditioning adapter Ministral 3 3B and Neso-4B share, on tiny towers under each release's own config,
processor and chat template: the per-family settings, the pinned prompt and frames, the features and mask the expert
reads, the head left as loaded, the bounds targets and decoding share, the expert saved with its conditioning and
loaded back, frozen-backbone SFT through Halo's trainer, and the calls that raise. The shared Flow-SDE contract runs
over these policies in test_flow_expert.py."""

import ast
import copy
import json
import re
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor
from transformers import Qwen3Config
from trl import SFTConfig

from halo.configs.script_arguments import CommonScriptArguments, ModelArguments
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.robotics.artifacts import ImageStore
from halo.robotics.policies.distributions.flow_sde import sample_flow_trace
from halo.robotics.policies.distributions.flow_sde_schedule import FlowSdeSchedule
from halo.robotics.policies.normalization import BoundsQ99, denormalize, normalize
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.policies.vlm_conditioning.adapter import PROPRIO_INPUT, VlmConditioningAdapter
from halo.robotics.policies.vlm_conditioning.checkpoints import (
    CONDITIONING_FILE,
    FLOW_HEADS_FILE,
    load_vlm_flow_expert,
    save_vlm_flow_expert,
)
from halo.robotics.policies.vlm_conditioning.families import (
    VLM_CONDITIONING_FAMILIES,
    VlmConditioningFamily,
    require_vlm_conditioning_family,
)
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.distributed import one_rank_gloo_mesh
from tests.common.flow_expert_backbone import tiny_flow_expert_policy
from tests.common.models import PINNED_REVISIONS
from tests.common.tiny_vlm_backbones import (
    LIBERO_ACTION_BOUNDS,
    LIBERO_ACTION_DIM,
    LIBERO_FRAME_SIDE,
    LIBERO_STATE_BOUNDS,
    VLM_RELEASES,
    libero_contexts,
    libero_observation,
    release_config,
    release_processor,
    tiny_vlm_adapter,
    tiny_vlm_backbone,
    tiny_vlm_flow_policy,
)

FAMILIES = sorted(VLM_CONDITIONING_FAMILIES)
NATIVE = FlowSdeSchedule(kind="zero", scale=0.0, num_steps=10)
INSTRUCTIONS = [
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the bowl",
    "pick up the black bowl on the stove and place it on the plate",
]
# Each release: the hidden state its 26 or 32 decoder layers are read at, its frame side and its template keywords.
RELEASE_SETTINGS = {
    "mistral3": (13, 280, {}),
    "qwen3_5": (16, 256, {"enable_thinking": False}),
}
# The image placeholders one frame takes at the pinned side: Pixtral's 280 px in 28-px merged patches, Qwen3.5's 256 px
# in 32-px ones.
IMAGE_TOKENS_PER_FRAME = {"mistral3": 100, "qwen3_5": 64}
# A side each processor resizes, against which the no-resampling check must fire.
RESAMPLED_SIDE = {"mistral3": 256, "qwen3_5": 224}
# LIBERO-Spatial task 0's demonstration libero_spatial-task00-a687471e75-000011 at step 40.
PINNED_STEP = 40
PINNED_STATE = [
    -0.04617036506533623,
    0.15380136668682098,
    0.9160969853401184,
    3.1231298446655273,
    -0.013949288055300713,
    0.06002837419509888,
    0.029829910025000572,
    -0.029886066913604736,
]
# decision_messages' parts as each template joins them: after the task (``between``) and after each frame
# (``after_frame``). A change to how it writes the parts changes these separators.
# Under prompt version 2 every text starts on a line of its own, so both templates render the same user turn.
_PINNED_USER_TURN = (
    "Task: pick up the black bowl between the plate and the ramekin and place it on the plate\nagentview at step 40:"
    "<frame>\nrobot0_eye_in_hand at step 40:<frame>\nState at step 40: robot0_eef_pos=[-0.0462, 0.1538, 0.9161]; "
    "robot0_eef_axis_angle=[3.1231, -0.0139, 0.0600]; robot0_gripper_qpos=[0.0298, -0.0299]"
)
_SYSTEM_TEXT = "You control a robot arm. Read the task, the camera images and the arm's state."
PINNED_PROMPTS = {
    "mistral3": f"<s>[SYSTEM_PROMPT]{_SYSTEM_TEXT}[/SYSTEM_PROMPT][INST]{_PINNED_USER_TURN}[/INST]",
    "qwen3_5": (
        f"<|im_start|>system\n{_SYSTEM_TEXT}<|im_end|>\n<|im_start|>user\n{_PINNED_USER_TURN}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ),
}
# One frame's run of vision tokens as the tokenizer decodes it: Pixtral's 10 rows of 10 [IMG], each closed by a break
# and the last by an end token, and Qwen3.5's 8 x 8 <|image_pad|> between its start and end tokens.
FRAME_RUN = {
    "mistral3": re.compile(r"(?:(?:\[IMG\]){10}\[IMG_BREAK\]){9}(?:\[IMG\]){10}\[IMG_END\]"),
    "qwen3_5": re.compile(r"<\|vision_start\|>(?:<\|image_pad\|>){64}<\|vision_end\|>"),
}


@pytest.fixture(params=FAMILIES)
def model_type(request) -> str:
    return request.param


@pytest.fixture
def images(tmp_path) -> ImageStore:
    return ImageStore(tmp_path / "images")


@pytest.fixture
def policy(model_type):
    return tiny_vlm_flow_policy(model_type).eval()


def _noisy_actions(policy, rows: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, policy.config.chunk_size, policy.config.action_dim, generator=generator)


def _velocity(policy, observations, actions, tau: float = 0.7) -> torch.Tensor:
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        return policy.velocity(actions, torch.full((actions.shape[0],), tau), conditioning)


def _model_inputs(observations) -> dict[str, torch.Tensor]:
    return {name: value for name, value in observations.items() if name != PROPRIO_INPUT}


def test_the_registry_reads_half_depth_and_pins_each_releases_frame_and_template(model_type):
    """Half of Ministral 3 3B's 26 layers and of Neso-4B's 32, where the read follows a full-attention layer."""
    config = release_config(model_type)
    family = require_vlm_conditioning_family(config)
    text_config = config.get_text_config()
    layer, side, template = RELEASE_SETTINGS[model_type]
    assert family.resolve_feature_layer(text_config) == layer
    assert (family.image_side, dict(family.chat_template_kwargs)) == (side, template)
    layer_types = getattr(text_config, "layer_types", None)
    assert layer_types is None or layer_types[layer - 1] == "full_attention"


def test_the_release_tables_cover_exactly_the_registered_families():
    for table in (VLM_RELEASES, RELEASE_SETTINGS, IMAGE_TOKENS_PER_FRAME, RESAMPLED_SIDE, PINNED_PROMPTS, FRAME_RUN):
        assert table.keys() == VLM_CONDITIONING_FAMILIES.keys()


def test_the_registry_refuses_an_uncovered_family_and_a_read_past_the_layers():
    with pytest.raises(ValueError, match=r"'qwen3'.*covers \['mistral3', 'qwen3_5'\]"):
        require_vlm_conditioning_family(Qwen3Config())
    family = require_vlm_conditioning_family(release_config("qwen3_5"))
    with pytest.raises(ValueError, match="outside the layer outputs 1 to 0"):
        family.resolve_feature_layer(Qwen3Config(num_hidden_layers=1))
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        VlmConditioningFamily(feature_depth=1.0, image_side=28, model_inputs=())


def _rendered_pixels(processor, frames: list[Image.Image], resize: bool) -> torch.Tensor:
    conversation = [{"role": "user", "content": [{"type": "image", "image": frame} for frame in frames]}]
    rendered = processor.apply_chat_template(
        conversation, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs={"do_resize": resize}
    )
    return rendered["pixel_values"]


def _random_frame(side: int) -> Image.Image:
    return Image.fromarray(np.random.default_rng(side).integers(0, 256, (side, side, 3), dtype=np.uint8))


def test_the_processor_resamples_no_frame_at_the_pinned_side(model_type):
    """At the pinned side the processor's pixels equal its pixels with resizing off; at a side it resizes, they differ,
    so the check can fire."""
    processor = release_processor(model_type)
    side = require_vlm_conditioning_family(release_config(model_type)).image_side
    frame = _random_frame(side)
    assert torch.equal(_rendered_pixels(processor, [frame], True), _rendered_pixels(processor, [frame], False))
    resampled = _random_frame(RESAMPLED_SIDE[model_type])
    assert (
        _rendered_pixels(processor, [resampled], True).shape != _rendered_pixels(processor, [resampled], False).shape
    )


def test_the_prompt_of_a_libero_decision_is_pinned(model_type, images):
    """The system turn, the task, each camera's label and frame, the state to four decimals and the generation prompt,
    as each release's processor and chat template render them under prompt version 2."""
    adapter = tiny_vlm_adapter(model_type, tiny_vlm_backbone(model_type))
    observation = libero_observation(images, INSTRUCTIONS[0], PINNED_STEP, PINNED_STATE, np.random.default_rng(0))
    context = DecisionContext(instruction=INSTRUCTIONS[0], observations=(observation,))
    observations = adapter.build_observations([context], images)
    ids = observations["input_ids"][0]
    text = adapter.processor.tokenizer.decode(ids, skip_special_tokens=False)
    frames = FRAME_RUN[model_type].findall(text)
    assert len(frames) == 2
    rendered = FRAME_RUN[model_type].sub("<frame>", text)
    assert rendered == PINNED_PROMPTS[model_type], f"the prompt now renders as {rendered!r}"
    assert bool(observations["attention_mask"].all())


def test_hidden_state_k_is_the_output_of_decoder_layer_k_minus_one(model_type, images):
    """The read index's meaning: ``hidden_states[k]`` is decoder layer ``k - 1``'s output below the top, and the top
    entry has passed the final norm, which is why the read stops short of it."""
    backbone = tiny_vlm_backbone(model_type).eval()
    adapter = tiny_vlm_adapter(model_type, backbone)
    layers = decoder_layers(backbone_with_layers(backbone))
    outputs = {}
    for index, layer in enumerate(layers):
        layer.register_forward_hook(lambda _m, _a, out, index=index: outputs.__setitem__(index, out))
    inputs = _model_inputs(adapter.build_observations(libero_contexts(images, INSTRUCTIONS[:2]), images))
    with torch.no_grad():
        hidden_states = backbone(**inputs, output_hidden_states=True).hidden_states
    assert len(hidden_states) == len(layers) + 1
    for index in range(1, len(layers)):
        assert torch.equal(hidden_states[index], outputs[index - 1]), index
    assert not torch.allclose(hidden_states[-1], outputs[len(layers) - 1])


def test_the_expert_reads_the_pinned_layer_over_every_kept_token_and_the_normalized_state(policy, model_type, images):
    contexts = libero_contexts(images, INSTRUCTIONS)
    observations = policy.adapter.build_observations(contexts, images)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        direct = policy.backbone(**_model_inputs(observations), output_hidden_states=True)
    layer = policy.adapter.feature_layer
    assert layer == policy.backbone.config.get_text_config().num_hidden_layers // 2
    assert torch.equal(conditioning.features, direct.hidden_states[layer])
    assert conditioning.features.shape[2] == policy.backbone.config.get_text_config().hidden_size
    mask = observations["attention_mask"].bool()
    assert torch.equal(conditioning.feature_mask, mask)
    lengths = mask.sum(dim=1)
    assert torch.equal(mask, torch.arange(mask.shape[1])[None] < lengths[:, None]), "rows are right-padded"
    assert len(set(lengths.tolist())) == len(contexts), "the instructions pad the rows to different lengths"
    image_token = policy.adapter.processor.image_token_id
    image_positions = observations["input_ids"] == image_token
    assert bool((image_positions <= mask).all())
    assert image_positions.sum(dim=1).tolist() == [2 * IMAGE_TOKENS_PER_FRAME[model_type]] * len(contexts)
    states = torch.tensor(
        [[v for key in policy.adapter.prompt.state_keys for v in c.observations[-1].state[key]] for c in contexts]
    )
    assert torch.equal(conditioning.proprio, normalize(states.float(), LIBERO_STATE_BOUNDS))
    assert conditioning.proprio.dtype == torch.float32


def test_libero_frames_reach_the_tower_at_the_pinned_side(model_type, images):
    """LIBERO's 256-px frames reach Ministral 3's tower resized bicubically to 280 px, and Neso-4B's at their own 256
    px, a grid of 16 x 16 patches; either way the processor's pixels are those of the frame at that side with its
    resizing off."""
    adapter = tiny_vlm_adapter(model_type, tiny_vlm_backbone(model_type))
    contexts = libero_contexts(images, INSTRUCTIONS[:2])
    observations = adapter.build_observations(contexts, images)
    side = RELEASE_SETTINGS[model_type][1]
    stored = [Image.fromarray(images.get(frame)) for context in contexts for frame in context.observations[-1].images]
    at_side = [
        frame.resize((side, side), Image.Resampling.BICUBIC) if frame.width != side else frame for frame in stored
    ]
    assert torch.equal(observations["pixel_values"], _rendered_pixels(adapter.processor, at_side, False))
    if model_type == "mistral3":
        assert observations["image_sizes"].tolist() == [[side, side]] * 4
        assert tuple(observations["pixel_values"].shape) == (4, 3, side, side)
    else:
        assert side == LIBERO_FRAME_SIDE
        assert observations["image_grid_thw"].tolist() == [[1, side // 16, side // 16]] * 4


def test_a_row_encodes_alike_alone_and_batched(policy, images):
    """Right padding keeps every pad after a row's real tokens, so neither causal attention nor the hybrid's recurrent
    layers let the batch reach a row."""
    contexts = libero_contexts(images, INSTRUCTIONS)
    with torch.no_grad():
        batched = policy.encode_observation(policy.adapter.build_observations(contexts, images))
        for row, context in enumerate(contexts):
            alone = policy.encode_observation(policy.adapter.build_observations([context], images))
            length = alone.features.shape[1]
            assert torch.equal(batched.feature_mask[row].nonzero().flatten(), torch.arange(length))
            torch.testing.assert_close(batched.features[row, :length], alone.features[0], rtol=1e-5, atol=1e-6)


def _with_observation(context: DecisionContext, **changes) -> DecisionContext:
    return replace(context, observations=(replace(context.observations[-1], **changes),))


def _replace_frame(context: DecisionContext, camera: str, images: ImageStore) -> DecisionContext:
    shape = (LIBERO_FRAME_SIDE, LIBERO_FRAME_SIDE, 3)
    fresh = images.put(np.random.default_rng(99).integers(0, 256, shape, dtype=np.uint8), camera)
    frames = tuple(fresh if frame.camera == camera else frame for frame in context.observations[-1].images)
    return _with_observation(context, images=frames)


def _with_state(context: DecisionContext, key: str, delta: float) -> DecisionContext:
    state = context.observations[-1].state
    return _with_observation(context, state={**state, key: tuple(v + delta for v in state[key])})


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("agentview frame", lambda c, store: _replace_frame(c, "agentview", store)),
        ("wrist frame", lambda c, store: _replace_frame(c, "robot0_eye_in_hand", store)),
        ("instruction", lambda c, store: replace(c, instruction="put the bowl away")),
        ("state", lambda c, store: _with_state(c, "robot0_eef_pos", 0.01)),
    ],
)
def test_each_input_reaches_its_rows_velocity_alone(policy, images, name, change):
    contexts = libero_contexts(images, INSTRUCTIONS)
    actions = _noisy_actions(policy, len(contexts))
    base = _velocity(policy, policy.adapter.build_observations(contexts, images), actions)
    contexts[1] = change(contexts[1], images)
    changed = _velocity(policy, policy.adapter.build_observations(contexts, images), actions)
    for row in (0, 2):
        torch.testing.assert_close(changed[row], base[row], rtol=1e-5, atol=1e-6)
    assert (changed[1] - base[1]).abs().max() > 1e-4, name


def test_the_head_stays_as_loaded_and_projects_one_position_per_row(model_type, images):
    """Joining the policy redraws no backbone weight and keeps the tied head; acting runs the head once per encode, on
    one position per row."""
    backbone = tiny_vlm_backbone(model_type)
    loaded = {name: tensor.clone() for name, tensor in backbone.state_dict().items()}
    policy = tiny_vlm_flow_policy(model_type)
    assert all(torch.equal(policy.backbone.state_dict()[name], tensor) for name, tensor in loaded.items())
    head = policy.backbone.get_output_embeddings()
    assert head.weight is policy.backbone.get_input_embeddings().weight
    logits = []
    head.register_forward_hook(lambda _m, _a, out: logits.append(out.shape))
    observations = policy.adapter.build_observations(libero_contexts(images, INSTRUCTIONS), images)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        trace = sample_flow_trace(
            lambda x, t: policy.velocity(x, t, conditioning), NATIVE, _noisy_actions(policy, len(INSTRUCTIONS))
        )
    actions = policy.decode_actions(trace.states[:, -1])
    assert logits == [(len(INSTRUCTIONS), 1, head.out_features)]
    assert actions.shape == (len(INSTRUCTIONS), policy.config.chunk_size, LIBERO_ACTION_DIM)


def test_targets_and_decoded_actions_share_the_action_bounds(policy):
    """``normalize_actions`` maps each dimension's q01..q99 onto [-1, 1] and ``decode_actions`` maps it back: a chunk
    inside the bounds comes back, and the zero chunk decodes to the midpoint of each dimension's q01 and q99."""
    low, high = torch.tensor(LIBERO_ACTION_BOUNDS.q01), torch.tensor(LIBERO_ACTION_BOUNDS.q99)
    generator = torch.Generator().manual_seed(0)
    actions = low + (high - low) * torch.rand(3, policy.config.chunk_size, LIBERO_ACTION_DIM, generator=generator)
    targets = policy.adapter.normalize_actions(actions.double())
    assert targets.dtype == torch.float32
    torch.testing.assert_close(targets, (2 * (actions - low) / (high - low) - 1).float())
    decoded = policy.decode_actions(targets)
    assert decoded.dtype == torch.float32
    torch.testing.assert_close(decoded, actions)
    torch.testing.assert_close(policy.decode_actions(torch.zeros(1, 1, LIBERO_ACTION_DIM))[0, 0], (low + high) / 2)


class _Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _demonstrations(images: ImageStore, size: int, chunk: int) -> tuple[list[DecisionContext], _Rows]:
    """Decisions over two instructions, and a row per decision naming it, as a dataset row holds plain values: each
    instruction demonstrates its own chunk, ±0.6 on every dimension once normalized, plus a little noise, and the last
    step of every fourth chunk falls past its episode's end."""
    generator = torch.Generator().manual_seed(1)
    contexts = libero_contexts(images, [INSTRUCTIONS[index % 2] for index in range(size)], seed=2)
    rows = []
    for index in range(size):
        sign = 1.0 if index % 2 == 0 else -1.0
        normalized = sign * 0.6 + 0.05 * torch.randn(chunk, LIBERO_ACTION_DIM, generator=generator)
        mask = [True] * chunk
        if index % 4 == 3:
            mask[-1] = False
        actions = denormalize(normalized, LIBERO_ACTION_BOUNDS)
        rows.append({"decision": index, "actions": actions.tolist(), "target_mask": mask})
    return contexts, _Rows(rows)


def _collator(adapter: VlmConditioningAdapter, contexts: list[DecisionContext], images: ImageStore):
    def collate(rows):
        return {
            **adapter.build_observations([contexts[row["decision"]] for row in rows], images),
            "actions": adapter.normalize_actions(torch.tensor([row["actions"] for row in rows])),
            "target_mask": torch.tensor([row["target_mask"] for row in rows]),
        }

    return collate


def _fixed_draw_loss(policy, batch) -> float:
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(7)
        return float(policy(**batch).loss)


def test_halos_sft_trainer_trains_the_expert_over_a_frozen_backbone(model_type, images, tmp_path):
    policy = tiny_vlm_flow_policy(model_type)
    configure_adapter_training(
        CommonScriptArguments(dataset="unused", freeze_layers_patterns=["backbone.*"]),
        policy,
        ModelArguments(use_peft=False),
        expected_task_type=None,
    )
    contexts, rows = _demonstrations(images, 32, policy.config.chunk_size)
    collate = _collator(policy.adapter, contexts, images)
    batch = collate(rows.rows)
    before = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
    loss_before = _fixed_draw_loss(policy, batch)
    torch.manual_seed(0)
    trainer = DistributedSFTTrainer(
        model=policy,
        args=SFTConfig(
            output_dir=str(tmp_path / "run"),
            use_cpu=True,
            bf16=False,
            gradient_checkpointing=False,
            per_device_train_batch_size=8,
            max_steps=30,
            logging_steps=10,
            learning_rate=1e-2,
            lr_scheduler_type="constant",
            save_strategy="no",
            use_liger_kernel=False,
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            label_names=["actions"],
            dataloader_num_workers=0,
            report_to="none",
            disable_tqdm=True,
            seed=0,
        ),
        train_dataset=rows,
        processing_class=policy.adapter.processor.tokenizer,
        data_collator=collate,
        parallelism_config=ParallelismConfig(),
    )
    trainer.train()
    assert _fixed_draw_loss(policy, batch) < 0.8 * loss_before
    changed = {name for name, parameter in policy.named_parameters() if not torch.equal(parameter, before[name])}
    assert not any(name.startswith("backbone.") for name in changed), "the backbone stays as loaded"
    assert {name for name in before if name.startswith("expert.")} <= changed


def _trained_expert(model_type: str):
    """A policy with a value head over a frozen tiny backbone, its expert and head moved off their draw, as training
    moves them."""
    policy = tiny_vlm_flow_policy(model_type, value_head=True, value_head_widths=(16, 8))
    policy.backbone.requires_grad_(False)
    generator = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for parameter in (*policy.expert.parameters(), *policy.value_head.parameters()):
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    return policy


def _save(policy, model_type: str, directory):
    release = VLM_RELEASES[model_type]
    return save_vlm_flow_expert(policy, directory, backbone_name=release, backbone_revision=PINNED_REVISIONS[release])


def _acts_alike(loaded, policy, images: ImageStore) -> None:
    """Both policies give the same velocity, value and decoded actions on the same decisions, bit for bit."""
    observations = policy.adapter.build_observations(libero_contexts(images, INSTRUCTIONS), images)
    actions = _noisy_actions(policy, len(INSTRUCTIONS))
    assert torch.equal(_velocity(loaded, observations, actions), _velocity(policy, observations, actions))
    with torch.no_grad():
        values = [p.state_values(p.encode_observation(observations)) for p in (loaded, policy)]
    assert torch.equal(*values)
    assert torch.equal(loaded.decode_actions(actions), policy.decode_actions(actions))


def test_a_saved_expert_loads_back_with_the_conditioning_it_trained_under(model_type, images, tmp_path):
    """Every weight outside the backbone is saved, the value head's included, beside the config and a record naming
    the backbone; over the same backbone and processor the loaded policy rebuilds the bounds and prompt, and acts,
    values and decodes bit for bit as the saved one."""
    policy = _trained_expert(model_type)
    directory = _save(policy, model_type, tmp_path / "expert")
    saved = set(load_file(directory / FLOW_HEADS_FILE))
    assert saved == {name for name in policy.state_dict() if not name.startswith("backbone.")}
    assert any(name.startswith("value_head.") for name in saved)
    record = json.loads((directory / CONDITIONING_FILE).read_text())
    release = VLM_RELEASES[model_type]
    assert (record["backbone"]["name"], record["backbone"]["revision"]) == (release, PINNED_REVISIONS[release])
    assert (record["backbone"]["dtype"], record["flow_heads_dtype"]) == ("float32", "float32")
    loaded = load_vlm_flow_expert(directory, tiny_vlm_backbone(model_type), release_processor(model_type))
    assert loaded.adapter.to_json_dict() == policy.adapter.to_json_dict()
    assert (loaded.adapter.proprio_bounds, loaded.adapter.action_bounds) == (LIBERO_STATE_BOUNDS, LIBERO_ACTION_BOUNDS)
    assert loaded.adapter.prompt == policy.adapter.prompt
    _acts_alike(loaded, policy, images)


def test_a_bf16_expert_loads_back_in_bf16(model_type, images, tmp_path):
    """The heads load at the dtype they were saved in, not the fp32 the config builds them in."""
    policy = _trained_expert(model_type)
    policy.expert.to(torch.bfloat16)
    policy.value_head.to(torch.bfloat16)
    directory = _save(policy, model_type, tmp_path / "expert")
    loaded = load_vlm_flow_expert(directory, tiny_vlm_backbone(model_type), release_processor(model_type))
    assert {parameter.dtype for parameter in (*loaded.expert.parameters(), *loaded.value_head.parameters())} == {
        torch.bfloat16
    }
    _acts_alike(loaded, policy, images)


def test_an_expert_saved_under_a_bf16_fsdp2_wrap_loads_unsharded(model_type, images, tmp_path):
    """Saving gathers the sharded expert and value head to whole tensors and fingerprints the sharded backbone as the
    unsharded one, so the checkpoint loads over a plain backbone and acts as the same policy never wrapped."""
    policy = _trained_expert(model_type)
    with one_rank_gloo_mesh(tmp_path) as mesh:
        wrap = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=False)
        apply_fsdp2_per_layer(policy, mesh, wrap, False, IdentityParamSet())
        assert any(isinstance(tensor, DTensor) for tensor in policy.expert.state_dict().values()), "premise: sharded"
        directory = _save(policy, model_type, tmp_path / "expert")
    loaded = load_vlm_flow_expert(directory, tiny_vlm_backbone(model_type), release_processor(model_type))
    _acts_alike(loaded, _trained_expert(model_type), images)


def _differing(directory, backbone, processor) -> list[str]:
    """The keys loading refuses ``directory`` over ``backbone`` and ``processor`` for."""
    with pytest.raises(ValueError, match="otherwise than it trained") as refused:
        load_vlm_flow_expert(directory, backbone, processor)
    return ast.literal_eval(re.search(r"in (\[.*?\]): load", str(refused.value)).group(1))


def _edit_json(path, **changes) -> str:
    """Rewrites the JSON file at ``path`` with ``changes`` and returns what it held."""
    held = path.read_text()
    path.write_text(json.dumps({**json.loads(held), **changes}))
    return held


def test_a_record_naming_no_prompt_version_loads_under_version_1(model_type, images, tmp_path):
    """An expert trained on version-1 prompts, saved before records named the version, loads under version 1 and acts
    as saved; read under the default version 2 it would render other prompts, which the load refuses."""
    policy = _trained_expert(model_type)
    policy.adapter.prompt = replace(policy.adapter.prompt, prompt_version=1)
    directory = _save(policy, model_type, tmp_path / "expert")
    record = json.loads((directory / CONDITIONING_FILE).read_text())
    assert record["prompt"]["prompt_version"] == 1
    _edit_json(
        directory / CONDITIONING_FILE, prompt={k: v for k, v in record["prompt"].items() if k != "prompt_version"}
    )
    loaded = load_vlm_flow_expert(directory, tiny_vlm_backbone(model_type), release_processor(model_type))
    assert loaded.adapter.prompt == policy.adapter.prompt
    _acts_alike(loaded, policy, images)
    _edit_json(directory / CONDITIONING_FILE, prompt={**record["prompt"], "prompt_version": 2})
    assert "rendered_prompt_sha256" in _differing(
        directory, tiny_vlm_backbone(model_type), release_processor(model_type)
    )


def test_a_saved_expert_refuses_a_backbone_or_processor_that_conditions_it_otherwise(model_type, tmp_path):
    """Loading names what differs: the other family's backbone; one with other weights, as another seed or training
    after the save leaves it; another attention kernel; a processor with another chat template, image setting or
    tokenizer; a family setting, read layer or width the record no longer matches."""
    policy = _trained_expert(model_type)
    directory = _save(policy, model_type, tmp_path / "expert")
    backbone, processor = tiny_vlm_backbone(model_type), release_processor(model_type)
    other = FAMILIES[1 - FAMILIES.index(model_type)]
    assert {"model_type", "family", "backbone.weights_sha256"} <= set(
        _differing(directory, tiny_vlm_backbone(other), release_processor(other))
    )
    assert _differing(directory, tiny_vlm_backbone(model_type, seed=1), processor) == ["backbone.weights_sha256"]
    trained = tiny_vlm_backbone(model_type)
    with torch.no_grad():
        trained.get_input_embeddings().weight.add_(0.01)
    assert _differing(directory, trained, processor) == ["backbone.weights_sha256"]
    sdpa = tiny_vlm_backbone(model_type, attn_implementation="sdpa")
    assert _differing(directory, sdpa, processor) == ["backbone.attn_implementation"]
    vision_sdpa = tiny_vlm_backbone(model_type, attn_implementation={"text_config": "eager", "vision_config": "sdpa"})
    assert _differing(directory, vision_sdpa, processor) == ["backbone.attn_implementation"]
    edited = copy.deepcopy(processor)
    edited.chat_template = edited.chat_template + " "
    assert _differing(directory, backbone, edited) == ["processor_sha256", "rendered_prompt_sha256"]
    edited = copy.deepcopy(processor)
    edited.image_processor.image_mean = tuple(mean + 0.01 for mean in edited.image_processor.image_mean)
    assert _differing(directory, backbone, edited) == ["processor_sha256"]
    edited = copy.deepcopy(processor)
    edited.tokenizer.add_tokens(["<probe>"])
    assert "processor_sha256" in _differing(directory, backbone, edited)
    record = json.loads((directory / CONDITIONING_FILE).read_text())
    for key, value in (
        ("family", {**record["family"], "image_side": record["family"]["image_side"] + 28}),
        ("feature_layer", record["feature_layer"] + 1),
        ("feature_dim", record["feature_dim"] * 2),
    ):
        held = _edit_json(directory / CONDITIONING_FILE, **{key: value})
        assert _differing(directory, backbone, processor) == [key]
        (directory / CONDITIONING_FILE).write_text(held)


def test_a_saved_expert_refuses_weights_its_config_does_not_rebuild_and_another_format(model_type, tmp_path):
    """The key check runs both ways: a value head the config leaves out is held beyond it, and one the weights leave
    out is lacked; a record of another format is refused before anything is read."""
    policy = _trained_expert(model_type)
    directory = _save(policy, model_type, tmp_path / "expert")
    backbone, processor = tiny_vlm_backbone(model_type), release_processor(model_type)
    held = _edit_json(directory / "config.json", value_head=False)
    with pytest.raises(ValueError, match=r"holds \['value_head\..*beyond and lacks \[\]"):
        load_vlm_flow_expert(directory, backbone, processor)
    (directory / "config.json").write_text(held)
    weights = load_file(directory / FLOW_HEADS_FILE)
    save_file({k: v for k, v in weights.items() if k.startswith("expert.")}, directory / FLOW_HEADS_FILE)
    with pytest.raises(ValueError, match=r"holds \[\] beyond and lacks \['value_head\."):
        load_vlm_flow_expert(directory, backbone, processor)
    _edit_json(directory / CONDITIONING_FILE, format="halo-vlm-flow-expert/1")
    with pytest.raises(ValueError, match="is not a halo-vlm-flow-expert/2 record"):
        load_vlm_flow_expert(directory, backbone, processor)


def test_saving_refuses_another_adapter_and_heads_of_two_dtypes(model_type, tmp_path):
    with pytest.raises(ValueError, match="saves a VlmConditioningAdapter's expert, got .*TinyAdapter"):
        save_vlm_flow_expert(
            tiny_flow_expert_policy(), tmp_path / "tiny", backbone_name="tiny", backbone_revision=None
        )
    policy = _trained_expert(model_type)
    policy.value_head.to(torch.bfloat16)
    with pytest.raises(ValueError, match=r"several dtypes, \['torch.bfloat16', 'torch.float32'\]"):
        _save(policy, model_type, tmp_path / "mixed")


def test_a_malformed_observation_or_frame_raises(policy, model_type, images):
    contexts = libero_contexts(images, INSTRUCTIONS[:2])
    observations = policy.adapter.build_observations(contexts, images)
    for broken in (
        {name: value for name, value in observations.items() if name != PROPRIO_INPUT},
        {**observations, "labels": observations["input_ids"]},
    ):
        with pytest.raises(ValueError, match="VlmConditioningAdapter.encode takes"):
            policy.encode_observation(broken)
    wide = images.put(np.zeros((256, 320, 3), dtype=np.uint8), "agentview")
    frames = (wide, *(frame for frame in contexts[0].observations[-1].images if frame.camera != "agentview"))
    stretched = _with_observation(contexts[0], images=frames)
    with pytest.raises(ValueError, match="square frames, got 320 x 256"):
        policy.adapter.build_observations([stretched], images)
    narrow = BoundsQ99(q01=(0.0,) * 7, q99=(1.0,) * 7, mask=(True,) * 7)
    adapter = VlmConditioningAdapter(
        policy.backbone.config,
        policy.adapter.processor,
        policy.adapter.prompt,
        proprio_bounds=narrow,
        action_bounds=LIBERO_ACTION_BOUNDS,
    )
    with pytest.raises(ValueError, match="hold 8 values, and proprio_bounds 7"):
        adapter.build_observations(contexts, images)
    other = FAMILIES[1 - FAMILIES.index(model_type)]
    crossed = VlmConditioningAdapter(
        policy.backbone.config,
        release_processor(other),
        policy.adapter.prompt,
        proprio_bounds=LIBERO_STATE_BOUNDS,
        action_bounds=LIBERO_ACTION_BOUNDS,
    )
    with pytest.raises(ValueError, match="not the .* family's model_inputs"):
        crossed.build_observations(contexts, images)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
