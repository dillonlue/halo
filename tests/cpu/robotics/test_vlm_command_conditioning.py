"""The command conditioning adapter and the command flow policy on tiny Ministral 3 3B and Neso-4B towers under each
release's own config, processor and chat template: the per-family tables, the prompt with tools and a feedback line, the
span's log-probabilities against a teacher-forced forward, what a span token reaches, the gradient each loss sends into
the backbone, batching, the cached draft and the encode without span logits, the sampler's recorded log-probabilities
and redrawn tokens, the loss, a carried span, and the calls that raise."""

import copy
import functools
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.robotics.artifacts import ImageStore
from halo.robotics.libero import LIBERO_CAMERAS
from halo.robotics.policies.flow_expert.command_policy import CommandFlowExpertConfig, CommandFlowExpertPolicy
from halo.robotics.policies.flow_expert.conditioning import (
    COMMAND_FEATURES_INPUT,
    SPAN_IDS_INPUT,
    SPAN_LENGTHS_INPUT,
    FlowConditioning,
    SpanDraft,
)
from halo.robotics.policies.flow_expert.config import FlowExpertConfig
from halo.robotics.policies.flow_expert.objective import flow_matching_loss
from halo.robotics.policies.libero_command_features import LIBERO_COMMAND_FEATURE_DIM
from halo.robotics.policies.libero_policy import read_libero_frames
from halo.robotics.policies.libero_tool_commands import LIBERO_TOOL_COMMAND_MAX_TOKENS
from halo.robotics.policies.robot_tools import ROBOT_TOOLS
from halo.robotics.policies.vlm_conditioning.commands import COMMAND_FLOW_TOKEN_BUDGETS, NO_FEEDBACK
from halo.robotics.policies.vlm_conditioning.families import VLM_CONDITIONING_FAMILIES
from halo.robotics.policies.vlm_conditioning.libero import LIBERO_FLOW_TOKEN_BUDGETS, build_libero_flow_observations
from tests.common.flow_expert_backbone import draw_command_projection
from tests.common.tiny_vlm_backbones import (
    LIBERO_FRAME_SIDE,
    assistant_span,
    change_span_drafts,
    libero_contexts,
    libero_payloads,
    release_processor,
    span_tensors,
    tiny_command_adapter,
    tiny_command_flow_policy,
    tiny_vlm_adapter,
    tiny_vlm_backbone,
)

FAMILIES = sorted(VLM_CONDITIONING_FAMILIES)
INSTRUCTIONS = [
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the bowl",
    "pick up the black bowl on the stove and place it on the plate",
]
# The longest LIBERO-Object or LIBERO-Spatial instruction, and the corrections RuleFeedbackWorker writes, the
# no_progress one at its longest.
LONGEST_INSTRUCTION = "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate"
RULE_FEEDBACK = (
    "The gripper closed on nothing. Open it and approach the object again.",
    "The arm has moved 0.9 cm in the last 24 steps. Move toward the target.",
    "Open the gripper to release the object.",
)
MOVE_LEFT = [{"name": "move_by", "arguments": {"eef_position_delta": [0.0, 0.05, 0.0]}}]
GRASP = [{"name": "set_gripper", "arguments": {"gripper": "close"}}]
# Each release's eos_token, and what its template writes where the user turn ends and around the tool schema.
EOS_TOKENS = {"mistral3": "</s>", "qwen3_5": "<|im_end|>"}
USER_TURN_END = {"mistral3": "[/INST]", "qwen3_5": "<|im_end|>\n<|im_start|>assistant"}
TOOLS_BLOCK = {"mistral3": "[AVAILABLE_TOOLS]", "qwen3_5": "<tools>"}
# The ids no span may hold: each release's image (and video) placeholder, and the head's ids past the tokenizer.
PLACEHOLDER_IDS = {"mistral3": (10,), "qwen3_5": (248056, 248057)}
IDS_PAST_THE_TOKENIZER = {"mistral3": 0, "qwen3_5": 243}
# Each family's projector and the vision tower below it, by parameter name.
PROJECTORS = {"mistral3": "backbone.model.multi_modal_projector.", "qwen3_5": "backbone.model.visual.merger."}
VISION_TOWERS = {"mistral3": "backbone.model.vision_tower.", "qwen3_5": "backbone.model.visual.blocks."}


@pytest.fixture(params=FAMILIES)
def model_type(request) -> str:
    return request.param


@pytest.fixture
def images(tmp_path) -> ImageStore:
    return ImageStore(tmp_path / "images")


@pytest.fixture
def policy(model_type):
    return tiny_command_flow_policy(model_type).eval()


def _spans(model_type: str) -> list[list[int]]:
    """Three assistant spans as the release's template writes them: reasoning and a move, a bare grasp, and a short
    reason and a grasp."""
    return [
        assistant_span(model_type, "The bowl sits left of the gripper.", MOVE_LEFT),
        assistant_span(model_type, "", GRASP),
        assistant_span(model_type, "Close on the bowl.", GRASP),
    ]


def _observations(adapter, images: ImageStore, contexts) -> dict[str, torch.Tensor]:
    return build_libero_flow_observations(adapter, libero_payloads(images, contexts), device="cpu")


def _with_spans(adapter, observations, spans: list[list[int]], sampled: list[bool]) -> dict[str, torch.Tensor]:
    ids, lengths = span_tensors(spans, adapter.max_span_tokens)
    return adapter.with_spans(observations, ids, lengths, sampled=torch.tensor(sampled))


def _decided(policy, images: ImageStore, spans, sampled, *, seed: int = 0):
    contexts = libero_contexts(images, INSTRUCTIONS[: len(spans)], seed)
    return _with_spans(policy.adapter, _observations(policy.adapter, images, contexts), spans, sampled)


def _command_features(rows: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(rows, LIBERO_COMMAND_FEATURE_DIM, generator=torch.Generator().manual_seed(seed))


def _noise(policy, rows: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, policy.config.chunk_size, policy.config.action_dim, generator=generator)


def _velocity(policy, conditioning, noisy_actions) -> torch.Tensor:
    with torch.no_grad():
        return policy.velocity(noisy_actions, torch.full((noisy_actions.shape[0],), 0.7), conditioning)


def _teacher_forced_log_probs(policy, observations, spans: list[list[int]]) -> list[torch.Tensor]:
    """Each span's fp32 log-probabilities under one plain forward of the backbone over every prompt with its span
    written in by hand: the final-norm states at the positions before the span's tokens, through the head, over the
    adapter's span vocabulary."""
    inputs = {name: observations[name] for name in policy.adapter.family.model_inputs}
    input_ids, attention_mask = inputs["input_ids"].clone(), inputs["attention_mask"].clone()
    starts = attention_mask.sum(dim=1).tolist()
    for row, (start, span) in enumerate(zip(starts, spans, strict=True)):
        input_ids[row, start : start + len(span)] = torch.tensor(span)
        attention_mask[row, start : start + len(span)] = 1
    inputs.update(input_ids=input_ids, attention_mask=attention_mask)
    with torch.no_grad():
        outputs = policy.backbone(**inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        final = outputs.hidden_states[-1]
        head = policy.backbone.get_output_embeddings()
        excluded = ~policy.adapter.span_vocabulary
        return [
            torch.log_softmax(
                head(final[row, start - 1 : start + len(span) - 1]).float().masked_fill(excluded, -math.inf), -1
            )
            .gather(-1, torch.tensor(span)[:, None])
            .squeeze(-1)
            for row, (start, span) in enumerate(zip(starts, spans, strict=True))
        ]


def _prompt_text(adapter, observations) -> list[str]:
    """Each row's prompt as the tokenizer decodes its attended ids."""
    return [
        adapter.processor.tokenizer.decode(ids[mask.bool()])
        for ids, mask in zip(observations["input_ids"], observations["attention_mask"], strict=True)
    ]


def test_the_command_tables_cover_exactly_the_registered_families():
    for table in (COMMAND_FLOW_TOKEN_BUDGETS, EOS_TOKENS, USER_TURN_END, TOOLS_BLOCK, PROJECTORS, PLACEHOLDER_IDS):
        assert table.keys() == VLM_CONDITIONING_FAMILIES.keys()
    assert VISION_TOWERS.keys() == IDS_PAST_THE_TOKENIZER.keys() == VLM_CONDITIONING_FAMILIES.keys()


def test_a_span_ends_at_the_eos_token_that_ends_each_templates_assistant_turn(model_type):
    """The adapter stops a span at the tokenizer's ``eos_token``: ``</s>`` for Ministral 3 and ``<|im_end|>`` for
    Neso-4B, the token the release's template writes after an assistant turn of reasoning and a tool call."""
    adapter = tiny_command_adapter(model_type, tiny_vlm_backbone(model_type))
    tokenizer = adapter.processor.tokenizer
    assert adapter.span_terminator_id == tokenizer.eos_token_id
    assert tokenizer.eos_token == EOS_TOKENS[model_type]
    for span in _spans(model_type):
        assert span[-1] == tokenizer.eos_token_id and tokenizer.eos_token_id not in span[:-1]
    assert "move_by" in tokenizer.decode(_spans(model_type)[0])


def test_a_processor_whose_eos_token_does_not_end_the_assistant_turn_is_refused():
    """Qwen3.5's template writes ``<|im_end|>`` after an assistant turn whatever the tokenizer's ``eos_token``, so a
    tokenizer whose eos is ``<|endoftext|>``, as a base checkpoint's can be, would sample every span to the bound."""
    processor = copy.deepcopy(release_processor("qwen3_5"))
    processor.tokenizer.eos_token = "<|endoftext|>"
    with pytest.raises(ValueError, match="does not end an assistant turn with its tokenizer's eos_token"):
        tiny_command_adapter("qwen3_5", tiny_vlm_backbone("qwen3_5"), processor=processor)


def test_without_tools_or_feedback_a_decision_renders_as_the_base_adapter_renders_it(model_type, images):
    """The base adapter's tensors, bit for bit, with an empty span each row has not sampled."""
    backbone = tiny_vlm_backbone(model_type)
    base = tiny_vlm_adapter(model_type, backbone)
    command = tiny_command_adapter(
        model_type,
        backbone,
        tools=None,
        show_feedback=False,
        max_span_tokens=8,
        max_length=LIBERO_FLOW_TOKEN_BUDGETS[model_type],
    )
    contexts = libero_contexts(images, INSTRUCTIONS)
    expected, rendered = (_observations(adapter, images, contexts) for adapter in (base, command))
    assert set(rendered) == command.observation_inputs
    for name, tensor in expected.items():
        assert torch.equal(rendered[name], tensor), name
    assert not rendered[SPAN_LENGTHS_INPUT].any()
    assert base.to_json_dict()["rendered_prompt_sha256"] == command.to_json_dict()["rendered_prompt_sha256"]


def test_the_prompt_lists_the_tools_and_ends_the_user_turn_at_the_feedback_line(model_type, images):
    adapter = tiny_command_adapter(model_type, tiny_vlm_backbone(model_type))
    contexts = libero_contexts(images, INSTRUCTIONS[:2])
    rows = libero_payloads(images, contexts)
    frames = {camera: read_libero_frames(rows, camera) for camera, _ in adapter.prompt.cameras}
    states = torch.tensor([row["state"] for row in rows], dtype=torch.float32)
    decisions = (INSTRUCTIONS[:2], states, frames)
    unshown = tiny_command_adapter(model_type, tiny_vlm_backbone(model_type), show_feedback=False)
    texts = [
        _prompt_text(adapter, adapter.build_observations(*decisions, feedback=[None, RULE_FEEDBACK[0]])),
        _prompt_text(unshown, unshown.build_observations(*decisions)),
    ]
    for text, shown in zip(texts[0], (NO_FEEDBACK, RULE_FEEDBACK[0]), strict=True):
        assert f"\nFeedback: {shown}{USER_TURN_END[model_type]}" in text
    for text in (*texts[0], *texts[1]):
        assert TOOLS_BLOCK[model_type] in text
        assert all(tool["function"]["name"] in text for tool in ROBOT_TOOLS)
    assert not any("Feedback:" in text for text in texts[1])
    assert unshown.to_json_dict()["rendered_prompt_sha256"] != adapter.to_json_dict()["rendered_prompt_sha256"]


def test_the_tools_prompt_with_the_longest_feedback_leaves_room_for_the_span_bound(model_type):
    """The longest instruction under the robot tools, with the longest rule feedback and a state of -12.3456 in every
    value, leaves LIBERO_TOOL_COMMAND_MAX_TOKENS positions in the family's budget; a budget one short refuses it."""
    backbone = tiny_vlm_backbone(model_type)
    adapter = tiny_command_adapter(model_type, backbone, max_span_tokens=LIBERO_TOOL_COMMAND_MAX_TOKENS)
    side = LIBERO_FRAME_SIDE
    rows = len(RULE_FEEDBACK)
    frames = {camera: np.zeros((rows, side, side, 3), dtype=np.uint8) for camera in LIBERO_CAMERAS}
    states = torch.full((rows, adapter.proprio_dim), -12.3456)
    decisions = ([LONGEST_INSTRUCTION] * rows, states, frames)
    observations = adapter.build_observations(*decisions, feedback=list(RULE_FEEDBACK))
    budget = COMMAND_FLOW_TOKEN_BUDGETS[model_type]
    assert adapter.max_length == budget == observations["input_ids"].shape[1]
    longest = int(observations["attention_mask"].sum(dim=1).max())
    assert longest + LIBERO_TOOL_COMMAND_MAX_TOKENS <= budget
    short = tiny_command_adapter(
        model_type,
        backbone,
        max_span_tokens=LIBERO_TOOL_COMMAND_MAX_TOKENS,
        max_length=longest + LIBERO_TOOL_COMMAND_MAX_TOKENS - 1,
    )
    with pytest.raises(ValueError, match=f"leaves fewer than max_span_tokens {LIBERO_TOOL_COMMAND_MAX_TOKENS} "):
        short.build_observations(*decisions, feedback=list(RULE_FEEDBACK))


def test_a_spans_log_probs_equal_a_teacher_forced_forwards(policy, model_type, images):
    """Each span, appended at the row's first pad, is attended after its prompt, and the logits the same forward gives
    at the positions before its tokens equal a plain forward's to 1e-6; the slots past a span hold nothing. The
    processor pads every per-token input, such as Qwen3.5's ``mm_token_type_ids``, with 0, so a span reads as text."""
    spans = _spans(model_type)
    observations = _decided(policy, images, spans, [True] * 3)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
    expected = _teacher_forced_log_probs(policy, observations, spans)
    prompt_lengths = observations["attention_mask"].sum(dim=1)
    pads = ~observations["attention_mask"].bool()
    for name in policy.adapter.family.model_inputs:
        if name != "input_ids" and observations[name].shape == pads.shape:
            assert not observations[name][pads].any(), f"{name} marks a pad, where a span goes, as other than text"
    log_probs = conditioning.span_log_probs(1.0)
    assert conditioning.span_logits.shape == (
        3,
        policy.adapter.max_span_tokens,
        policy.backbone.get_output_embeddings().out_features,
    )
    for row, span in enumerate(spans):
        torch.testing.assert_close(log_probs[row, : len(span)], expected[row], rtol=0, atol=1e-6)
        assert conditioning.span_ids[row, : len(span)].tolist() == span
        assert int(conditioning.feature_mask[row].sum()) == int(prompt_lengths[row]) + len(span)
        assert not conditioning.span_mask[row, len(span) :].any() and not log_probs[row, len(span) :].any()


def test_a_span_token_changes_the_velocity_and_no_prompt_feature(policy, model_type, images):
    """The prompt is causal before the span, so no prompt position sees it; the expert reads the span only through its
    own positions, and with those masked out its velocity does not depend on the span."""
    spans = _spans(model_type)
    changed = [list(span) for span in spans]
    changed[0][0] += 1
    with torch.no_grad():
        base, other = (policy.encode_observation(_decided(policy, images, s, [True] * 3)) for s in (spans, changed))
    prompt = _decided(policy, images, spans, [True] * 3)["attention_mask"].bool()
    assert torch.equal(base.features[prompt], other.features[prompt])
    noise = _noise(policy, 3)
    moved = (_velocity(policy, base, noise) - _velocity(policy, other, noise)).abs()
    assert moved[0].max() > 1e-6 and not moved[1:].any()
    blind = [_velocity(policy, replace(c, feature_mask=prompt), noise) for c in (base, other)]
    assert torch.equal(*blind)


def _grads(loss: torch.Tensor, parameters: dict[str, torch.nn.Parameter]) -> dict[str, torch.Tensor | None]:
    grads = torch.autograd.grad(loss, list(parameters.values()), allow_unused=True)
    return dict(zip(parameters, grads, strict=True))


def _reached(grads, names) -> bool:
    return any(grads[name] is not None and bool(grads[name].ne(0).any()) for name in names)


def _untouched(grads, names) -> bool:
    return all(grads[name] is None or not bool(grads[name].ne(0).any()) for name in names)


@pytest.mark.parametrize("command_features", [False, True])
def test_each_loss_reaches_the_layers_it_reads_and_the_joint_gradient_is_their_sum(
    model_type, images, command_features
):
    """In fp64, the span's cross-entropy reaches the tied embedding and head, every decoder layer, the final norm, the
    projector and the vision tower, and not the expert. The flow-matching loss reaches the expert, the projector, the
    vision tower, the embedding and every layer below the read, and sends exactly zero to the layers at and above it
    and to the final norm. The forward's joint loss has the gradient of the cross-entropy plus the weighted
    flow-matching loss, to 1e-7 of the largest gradient: even in fp64, both towers' eager attention takes its softmax,
    and Qwen3.5's linear attention its recurrence, in fp32. With command features, every weight of the command
    projection (its output layer drawn) takes the flow-matching gradient and none of the cross-entropy's, and the
    features, numbers built from sampled tokens and recorded states, carry no gradient anywhere."""
    weight = 0.5
    policy = tiny_command_flow_policy(model_type, flow_loss_weight=weight, command_features=command_features)
    policy = policy.double().eval()
    observations = _decided(policy, images, _spans(model_type), [True, True, False])
    if command_features:
        draw_command_projection(policy)
        observations[COMMAND_FEATURES_INPUT] = _command_features(3)
    actions = 0.5 * _noise(policy, 3, seed=2)
    target_mask = torch.ones(3, policy.config.chunk_size, dtype=torch.bool)
    parameters = dict(policy.named_parameters())
    token = _grads(policy.span_cross_entropy(policy.encode_observation(observations)), parameters)
    torch.manual_seed(5)
    conditioning = policy.encode_observation(observations)
    flow = _grads(
        flow_matching_loss(lambda x, tau: policy.velocity(x, tau, conditioning), actions, target_mask), parameters
    )
    torch.manual_seed(5)
    joint = _grads(policy(**observations, actions=actions, target_mask=target_mask).loss, parameters)

    names = {id(parameter): name for name, parameter in parameters.items()}

    def named(module) -> list[str]:
        return [names[id(parameter)] for parameter in module.parameters()]

    text = backbone_with_layers(policy.backbone)
    layers = [named(layer) for layer in decoder_layers(text)]
    read = policy.adapter.feature_layer
    embedding = named(policy.backbone.get_input_embeddings())
    assert embedding == named(policy.backbone.get_output_embeddings()), "premise: the head is tied"
    projector = [name for name in parameters if name.startswith(PROJECTORS[model_type])]
    tower = [name for name in parameters if name.startswith(VISION_TOWERS[model_type])]
    expert = [name for name in parameters if name.startswith("expert.")]
    projection = [name for name in expert if name.startswith("expert.command_proj.")]
    assert projector and tower and 1 <= read < len(layers) and bool(projection) == command_features
    for name in projection:
        assert _reached(flow, [name]) and _untouched(token, [name]), name
    if command_features:
        assert not policy.encode_observation(observations).command_features.requires_grad
    for group in (embedding, named(text.norm), projector, tower, *layers):
        assert _reached(token, group)
    assert _untouched(token, expert)
    for group in (expert, projector, tower, embedding, *layers[:read]):
        assert _reached(flow, group)
    for group in (named(text.norm), *layers[read:]):
        assert _untouched(flow, group)
    expected = {name: torch.zeros_like(parameter) for name, parameter in parameters.items()}
    for scale, grads in ((1.0, token), (weight, flow)):
        for name, grad in grads.items():
            if grad is not None:
                expected[name] = expected[name] + scale * grad
    largest = max(float(grad.abs().max()) for grad in expected.values())
    for name, grad in expected.items():
        received = torch.zeros_like(grad) if joint[name] is None else joint[name]
        torch.testing.assert_close(received, grad, rtol=1e-6, atol=1e-7 * largest, msg=name)


def test_the_command_features_move_the_velocity_where_a_zero_projection_leaves_the_expert_as_without_them(
    model_type, images
):
    """Built last from the same seed, the command projection leaves every other weight as an expert without it draws,
    and at its zero output the velocity is bit for bit that expert's. Once its output layer moves, each row's velocity
    follows that row's command features, and one decision twice in a batch of two moves alike in both slots, as a
    rollout's replay needs. An expert refuses a conditioning without the features it reads, or with features it does
    not, and a policy refuses an adapter that hands features its config does not read."""
    off = tiny_command_flow_policy(model_type).eval()
    on = tiny_command_flow_policy(model_type, command_features=True).eval()
    projection = {f"expert.command_proj.{name}" for name in on.expert.command_proj.state_dict()}
    assert on.state_dict().keys() - off.state_dict().keys() == projection
    assert all(torch.equal(on.state_dict()[name], tensor) for name, tensor in off.state_dict().items())
    observations = _decided(off, images, _spans(model_type), [True, True, False])
    features = _command_features(3)
    noise = _noise(off, 3)
    with torch.no_grad():
        without = off.encode_observation(observations)
        reading = on.encode_observation({**observations, COMMAND_FEATURES_INPUT: features})
    assert torch.equal(_velocity(on, reading, noise), _velocity(off, without, noise))
    draw_command_projection(on)
    moved = _velocity(on, reading, noise)
    changed = features.clone()
    changed[0] += 1.0
    other = _velocity(on, replace(reading, command_features=changed), noise)
    assert not torch.equal(other[0], moved[0]) and torch.equal(other[1:], moved[1:])
    twice = [0, 0]
    pair = FlowConditioning(
        features=reading.features[twice],
        feature_mask=reading.feature_mask[twice],
        proprio=reading.proprio[twice],
        command_features=reading.command_features[twice],
    )
    with torch.no_grad():
        slots = on.expert(noise[twice], torch.full((2,), 0.7), pair)
    assert torch.equal(slots[0], slots[1])
    with pytest.raises(
        ValueError,
        match=f"reads command features {LIBERO_COMMAND_FEATURE_DIM} wide, and the conditioning carries none",
    ):
        _velocity(on, without, noise)
    with pytest.raises(ValueError, match="reads no command features"):
        _velocity(off, reading, noise)
    with pytest.raises(ValueError, match="with command features exactly when the config reads them"):
        CommandFlowExpertPolicy(on.config, on.backbone, off.adapter)


def test_a_decision_encodes_alike_alone_and_batched_and_bit_for_bit_in_every_slot(policy, model_type, images):
    """Right padding keeps a row's features and span logits independent of its batch up to float rounding, and at
    one batch shape identical in every slot whatever the other rows hold."""
    spans = _spans(model_type)
    contexts = libero_contexts(images, INSTRUCTIONS)
    with torch.no_grad():
        batched = policy.encode_observation(
            _with_spans(policy.adapter, _observations(policy.adapter, images, contexts), spans, [True] * 3)
        )
        for row, context in enumerate(contexts):
            alone = policy.encode_observation(
                _with_spans(policy.adapter, _observations(policy.adapter, images, [context]), [spans[row]], [True])
            )
            length, span = int(alone.feature_mask.sum()), len(spans[row])
            assert torch.equal(batched.feature_mask[row].nonzero().flatten(), torch.arange(length))
            torch.testing.assert_close(
                batched.features[row, :length], alone.features[0, :length], rtol=1e-5, atol=1e-6
            )
            torch.testing.assert_close(
                batched.span_logits[row, :span], alone.span_logits[0, :span], rtol=1e-5, atol=1e-6
            )
        decision, *others = libero_contexts(images, INSTRUCTIONS * 2, seed=1)
        first_rows = _observations(policy.adapter, images, [decision, *others[:3]])
        first = policy.encode_observation(_with_spans(policy.adapter, first_rows, spans + spans[:1], [True] * 4))
        for slot in range(1, 4):
            batch = [*others[1 : slot + 1], decision, *others[slot + 1 : 4]]
            order = [spans[(slot + index) % 3] for index in range(4)]
            order[slot] = spans[0]
            encoded = policy.encode_observation(
                _with_spans(policy.adapter, _observations(policy.adapter, images, batch), order, [True] * 4)
            )
            assert torch.equal(encoded.features[slot], first.features[0]), f"slot {slot}"
            assert torch.equal(encoded.span_logits[slot], first.span_logits[0]), f"slot {slot}"


def _count_frame_encodes(policy, monkeypatch) -> list[None]:
    """A list that gains an entry per call of the backbone's ``get_image_features``."""
    calls = []
    encode = policy.backbone.model.get_image_features

    @functools.wraps(encode)
    def counted(*args, **kwargs):
        calls.append(None)
        return encode(*args, **kwargs)

    monkeypatch.setattr(policy.backbone.model, "get_image_features", counted)
    return calls


def _ending_spans(policy, temperature: float, lengths: list[int]) -> None:
    """Raises the terminator's logit at slot ``lengths[row] - 1`` of each of the first rows' span logits, so that a
    draw at ``temperature`` ends that row's span there with probability about 0.9975, and leaves every other logit, and
    a forward projecting one position, as they are."""
    head = policy.backbone.get_output_embeddings()
    rows, slots = torch.arange(len(lengths)), torch.tensor(lengths) - 1
    raised = temperature * (math.log(head.out_features) + 6)

    def raise_terminator(_module, _args, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] != policy.adapter.max_span_tokens:
            return logits
        logits = logits.clone()
        logits[rows, slots, policy.adapter.span_terminator_id] += raised
        return logits

    head.register_forward_hook(raise_terminator)


def _encode_shapes(policy) -> list[tuple[int, ...]]:
    """A list that gains the input shape of every backbone forward that projects span logits, an encode's."""
    shapes = []

    def record(_module, _args, kwargs):
        if torch.is_tensor(kwargs.get("logits_to_keep")):
            shapes.append(tuple(kwargs["input_ids"].shape))

    policy.backbone.register_forward_pre_hook(record, with_kwargs=True)
    return shapes


@pytest.mark.parametrize("temperature", [0.7, 1.0])
def test_sampled_log_probs_equal_a_re_encode_bit_for_bit(model_type, images, temperature, monkeypatch):
    """The terminator's logit, raised in the encode alone, rejects the drafted token at its slot, and the residual
    redraws the terminator there: a row stops at its terminator, or holds the bound's six tokens without one. Each
    sampler encodes its frames once and verifies at the token budget twice, the drafts and then the finished spans; a
    seed draws the same spans; and a fresh encode of the finished spans, frames included, scores each drawn token as it
    was recorded, on the features the sampler hands on, which hold no span logits."""
    policy = tiny_command_flow_policy(model_type, max_span_tokens=6).eval()
    _ending_spans(policy, temperature, [1, 2, 3, 4, 5])
    frame_calls = _count_frame_encodes(policy, monkeypatch)
    shapes = _encode_shapes(policy)
    observations = _observations(policy.adapter, images, libero_contexts(images, INSTRUCTIONS * 2))
    sampled, again = (
        policy.sample_span(observations, temperature=temperature, generator=torch.Generator().manual_seed(3))
        for _ in range(2)
    )
    lengths, ids = sampled.observations[SPAN_LENGTHS_INPUT], sampled.observations[SPAN_IDS_INPUT]
    assert torch.equal(ids, again.observations[SPAN_IDS_INPUT])
    assert lengths.tolist() == [1, 2, 3, 4, 5, 6]
    assert sampled.terminated.tolist() == [True] * 5 + [False]
    assert shapes == [(6, COMMAND_FLOW_TOKEN_BUDGETS[model_type])] * 2 * 2
    sampling_calls = len(frame_calls)
    with torch.no_grad():
        rescored = policy.encode_observation(sampled.observations)
    assert sampling_calls == 2 * (len(frame_calls) - sampling_calls) > 0, "each sampler encoded its frames once"
    assert torch.equal(rescored.span_log_probs(temperature), sampled.log_probs)
    assert torch.equal(rescored.features, sampled.conditioning.features)
    assert sampled.conditioning.span_logits is None and bool(sampled.conditioning.span_sampled.all())
    terminator = policy.adapter.span_terminator_id
    for row, length in enumerate(lengths.tolist()):
        span = ids[row, :length].tolist()
        assert (span[-1] == terminator) == (row < 5) and terminator not in span[:-1]
        assert (sampled.log_probs[row, :length] < 0).all() and not sampled.log_probs[row, length:].any()


def test_a_drafted_token_the_encode_rejects_is_redrawn_and_every_token_scores_as_recorded(model_type, images):
    """A draft that writes one id at every slot, which the encode gives almost no mass, is rejected at its first
    drafted token every round: each row is redrawn from the residual, which holds none of that id, one token per
    verifying encode, and the finished spans score as recorded, bit for bit, on the features a fresh encode gives."""
    bound = 4
    policy = tiny_command_flow_policy(model_type, max_span_tokens=bound).eval()
    pushed = policy.adapter.processor.tokenizer.convert_tokens_to_ids("the")

    def push(draft: SpanDraft) -> SpanDraft:
        logits = draft.logits.clone()
        logits[:, pushed] += 1e4
        return replace(draft, logits=logits)

    change_span_drafts(policy.adapter, push)
    shapes = _encode_shapes(policy)
    observations = _observations(policy.adapter, images, libero_contexts(images, INSTRUCTIONS))
    sampled = policy.sample_span(observations, temperature=1.0, generator=torch.Generator().manual_seed(2))
    ids, lengths = sampled.observations[SPAN_IDS_INPUT], sampled.observations[SPAN_LENGTHS_INPUT]
    assert lengths.tolist() == [bound] * 3 and not sampled.terminated.any()
    assert pushed not in ids[:, :bound].flatten().tolist()
    assert len(shapes) == bound + 1, "one token redrawn per verifying encode, then the finished spans' encode"
    with torch.no_grad():
        rescored = policy.encode_observation(sampled.observations)
    assert torch.equal(rescored.span_log_probs(1.0), sampled.log_probs)
    assert torch.equal(rescored.features, sampled.conditioning.features)


def test_the_cached_draft_predicts_each_slot_as_the_encode_does(model_type, images):
    """Over prompts of three lengths, rows holding 0, 3 and 5 tokens of their span, the prefill starts each row at
    the slot the shortest prompt and span reach, a negative slot while its own prompt goes on, and each step reads
    the row's next prompt or span token: the draft's logits at every slot equal the encode's to float rounding."""
    policy = tiny_command_flow_policy(model_type, max_span_tokens=8).eval()
    adapter, backbone = policy.adapter, policy.backbone
    observations = _observations(adapter, images, libero_contexts(images, INSTRUCTIONS))
    prompt_lengths = observations["attention_mask"].sum(dim=1)
    assert len(set(prompt_lengths.tolist())) == 3, "premise: the prompts differ in length"
    spans = torch.randint(1000, 2000, (3, 8), generator=torch.Generator().manual_seed(0))
    given = torch.tensor([0, 3, 5])
    with torch.no_grad():
        whole = adapter.with_spans(observations, spans, torch.full((3,), 8), sampled=torch.ones(3, dtype=torch.bool))
        encoded = adapter.encode(backbone, whole)
        frames = adapter.encode_frames(backbone, observations)
        prefix = adapter.with_spans(observations, spans * (torch.arange(8) < given[:, None]), given, sampled=given > 0)
        draft = adapter.prefill_span_draft(backbone, prefix, frames=frames)
        assert torch.equal(draft.slots, (prompt_lengths + given).min() - prompt_lengths)
        assert bool((draft.slots < 0).any()), "premise: a row still reads its prompt after the prefill"
        checked = 0
        while int(draft.slots.min()) < 8:
            for row, slot in enumerate(draft.slots.tolist()):
                if 0 <= slot < 8:
                    torch.testing.assert_close(draft.logits[row], encoded.span_logits[row, slot], rtol=0, atol=1e-5)
                    checked += 1
            draft = adapter.step_span_draft(backbone, draft, prefix, spans)
    first = ((prompt_lengths + given).min() - prompt_lengths).clamp(min=0)
    assert checked == int((8 - first).sum())


def test_an_encode_without_span_logits_stops_one_layer_above_the_read_one(policy, model_type, images):
    """Without span logits the decoder runs the layers up to one above the read layer, whose input is the read
    state, and gives the features the whole forward gives, bit for bit; the decoder keeps all its layers after."""
    observations = _decided(policy, images, _spans(model_type), [True, False, True])
    decoder = backbone_with_layers(policy.backbone)
    layers = decoder_layers(decoder)
    ran = []
    for index, layer in enumerate(layers):
        layer.register_forward_pre_hook(lambda _module, _args, index=index: ran.append(index))
    with torch.no_grad():
        whole = policy.adapter.encode(policy.backbone, observations)
        ran.clear()
        cut = policy.adapter.encode(policy.backbone, observations, span_logits=False)
    assert torch.equal(cut.features, whole.features) and cut.span_logits is None
    assert torch.equal(cut.feature_mask, whole.feature_mask)
    assert ran == list(range(policy.adapter.feature_layer + 1)) and len(ran) < len(layers)
    assert decoder_layers(decoder) is layers


def test_a_decision_samples_alike_packed_with_others_or_padded_at_one_shape(model_type, images):
    """Greedy spans of four decisions sampled in one forward of four rows are each decision's spans sampled alone in
    four rows, the other three padding that draw nothing: the same tokens, recorded log-probabilities and features,
    bit for bit."""
    policy = tiny_command_flow_policy(model_type, max_span_tokens=6).eval()
    adapter = policy.adapter
    contexts = libero_contexts(images, [*INSTRUCTIONS, INSTRUCTIONS[0]], seed=3)
    packed = policy.sample_span(_observations(adapter, images, contexts), temperature=1.0, greedy=True)
    for row, context in enumerate(contexts):
        alone = policy.sample_span(
            _observations(adapter, images, [context] * 4), temperature=1.0, greedy=True, drawn_rows=1
        )
        for name in (SPAN_IDS_INPUT, SPAN_LENGTHS_INPUT):
            assert torch.equal(alone.observations[name][0], packed.observations[name][row]), (row, name)
        assert torch.equal(alone.log_probs[0], packed.log_probs[row]), row
        assert torch.equal(alone.conditioning.features[0], packed.conditioning.features[row]), row
        assert not alone.observations[SPAN_LENGTHS_INPUT][1:].any()


def test_the_loss_counts_every_sampled_span_token_and_weighs_the_flow_term(policy, model_type, images, monkeypatch):
    """The cross-entropy is the mean teacher-forced loss over every token of every sampled span, its terminator
    included, and of nothing else: a carried span, the slots past a span and the prompt add nothing, and its softmax
    runs over the counted slots alone. The forward's loss adds ``flow_loss_weight`` times the flow-matching loss."""
    spans = _spans(model_type)
    observations = _decided(policy, images, spans, [True] * 3)
    expected = _teacher_forced_log_probs(policy, observations, spans)
    with torch.no_grad():
        counted = policy.span_cross_entropy(policy.encode_observation(observations))
        torch.testing.assert_close(counted, -torch.cat(expected).mean(), rtol=0, atol=1e-6)
        carried = policy.encode_observation(_decided(policy, images, spans, [True, False, True]))
        none = policy.encode_observation(_decided(policy, images, spans, [False] * 3))
        softmaxed = []
        log_softmax = torch.log_softmax
        monkeypatch.setattr(
            torch, "log_softmax", lambda x, *a, **k: softmaxed.append(x.shape) or log_softmax(x, *a, **k)
        )
        mixed = policy.span_cross_entropy(carried)
        assert policy.span_cross_entropy(none) == 0
        monkeypatch.undo()
        vocabulary = policy.backbone.get_output_embeddings().out_features
        assert softmaxed == [(len(spans[0]) + len(spans[2]), vocabulary), (0, vocabulary)]
        torch.testing.assert_close(mixed, -torch.cat([expected[0], expected[2]]).mean(), rtol=0, atol=1e-6)
        filled = dict(observations)
        filled[SPAN_IDS_INPUT] = torch.where(
            torch.arange(policy.adapter.max_span_tokens)[None] < observations[SPAN_LENGTHS_INPUT][:, None],
            observations[SPAN_IDS_INPUT],
            policy.adapter.span_terminator_id,
        )
        assert torch.equal(policy.span_cross_entropy(policy.encode_observation(filled)), counted)
    actions = 0.5 * _noise(policy, 3, seed=2)
    target_mask = torch.ones(3, policy.config.chunk_size, dtype=torch.bool)

    def loss(weight: float) -> torch.Tensor:
        policy.config.flow_loss_weight = weight
        torch.manual_seed(4)
        with torch.no_grad():
            return policy(**observations, actions=actions, target_mask=target_mask).loss

    torch.manual_seed(4)
    with torch.no_grad():
        conditioning = policy.encode_observation(observations)
        flow = flow_matching_loss(lambda x, tau: policy.velocity(x, tau, conditioning), actions, target_mask)
    assert torch.equal(loss(0.0), counted)
    torch.testing.assert_close(loss(1.0), counted + flow)
    torch.testing.assert_close(loss(2.5), counted + 2.5 * flow)


def test_a_carried_span_encodes_as_the_decision_that_sampled_it(model_type, images):
    """A later decision that keeps a span re-encodes it to the same features and logits; it only holds no token of
    its own."""
    policy = tiny_command_flow_policy(model_type, max_span_tokens=4).eval()
    observations = _observations(policy.adapter, images, libero_contexts(images, INSTRUCTIONS))
    sampled = policy.sample_span(observations, temperature=1.0, generator=torch.Generator().manual_seed(0))
    kept = policy.adapter.with_spans(
        observations,
        sampled.observations[SPAN_IDS_INPUT],
        sampled.observations[SPAN_LENGTHS_INPUT],
        sampled=torch.zeros(3, dtype=torch.bool),
    )
    with torch.no_grad():
        carried, drawn = (policy.encode_observation(o) for o in (kept, sampled.observations))
    for name in ("features", "feature_mask", "span_ids", "span_mask", "span_logits"):
        assert torch.equal(getattr(carried, name), getattr(drawn, name)), name
    for name in ("features", "feature_mask", "span_ids", "span_mask"):
        assert torch.equal(getattr(carried, name), getattr(sampled.conditioning, name)), name
    noise = _noise(policy, 3)
    assert torch.equal(_velocity(policy, carried, noise), _velocity(policy, sampled.conditioning, noise))
    assert not carried.sampled_span_mask.any() and sampled.conditioning.sampled_span_mask.any()
    assert policy.span_cross_entropy(carried) == 0


def test_a_span_carried_to_a_later_decision_reads_that_decision(model_type, images):
    """A span sampled at one decision and carried to a later one re-encodes on the later observation: its
    log-probabilities equal a teacher-forced forward there, its features are those the same span drawn there would
    give, over a prompt that encodes as with no span, and it holds no token of the later decision."""
    policy = tiny_command_flow_policy(model_type, max_span_tokens=8).eval()
    first = _observations(policy.adapter, images, libero_contexts(images, INSTRUCTIONS, seed=0))
    later = _observations(policy.adapter, images, libero_contexts(images, INSTRUCTIONS, seed=5))
    sampled = policy.sample_span(first, temperature=1.0, generator=torch.Generator().manual_seed(1))
    ids, lengths = sampled.observations[SPAN_IDS_INPUT], sampled.observations[SPAN_LENGTHS_INPUT]
    spans = [ids[row, :length].tolist() for row, length in enumerate(lengths.tolist())]
    kept = policy.adapter.with_spans(later, ids, lengths, sampled=torch.zeros(3, dtype=torch.bool))
    drawn_there = policy.adapter.with_spans(later, ids, lengths, sampled=torch.ones(3, dtype=torch.bool))
    with torch.no_grad():
        carried, drawn, bare = (policy.encode_observation(o) for o in (kept, drawn_there, later))
    expected = _teacher_forced_log_probs(policy, kept, spans)
    for row, span in enumerate(spans):
        torch.testing.assert_close(carried.span_log_probs(1.0)[row, : len(span)], expected[row], rtol=0, atol=1e-6)
    assert torch.equal(carried.features, drawn.features) and torch.equal(carried.span_logits, drawn.span_logits)
    prompt = later["attention_mask"].bool()
    assert torch.equal(carried.features[prompt], bare.features[prompt])
    span_positions = carried.feature_mask & ~prompt
    assert not torch.equal(carried.features[span_positions], sampled.conditioning.features[span_positions])
    assert policy.span_cross_entropy(carried) == 0 and policy.span_cross_entropy(drawn) > 0


def test_a_span_never_holds_a_frame_placeholder_or_an_id_past_the_tokenizer(model_type, images):
    """The softmax a span is drawn and scored from runs over the tokenizer's ids less the backbone's image and video
    placeholders, which its forward would read as frames, so even a logit raised far above the rest is never drawn;
    and a span given with such an id is refused."""
    policy = tiny_command_flow_policy(model_type, max_span_tokens=4).eval()
    tokenizer = policy.adapter.processor.tokenizer
    vocabulary = policy.backbone.get_output_embeddings().out_features
    excluded = [*PLACEHOLDER_IDS[model_type], *range(len(tokenizer), vocabulary)]
    assert len(tokenizer) + IDS_PAST_THE_TOKENIZER[model_type] == vocabulary
    assert (~policy.adapter.span_vocabulary).nonzero().flatten().tolist() == excluded
    raised = torch.zeros(vocabulary)
    raised[excluded] = 1e4
    policy.backbone.get_output_embeddings().register_forward_hook(lambda _m, _a, logits: logits + raised)
    observations = _observations(policy.adapter, images, libero_contexts(images, INSTRUCTIONS))
    sampled = policy.sample_span(observations, temperature=1.0, generator=torch.Generator().manual_seed(0))
    held = sampled.observations[SPAN_IDS_INPUT][:, :4]
    assert sampled.observations[SPAN_LENGTHS_INPUT].tolist() == [4, 4, 4]
    assert not torch.isin(held, torch.tensor(excluded)).any()
    for forbidden in (PLACEHOLDER_IDS[model_type][0], vocabulary - 1)[: 1 + bool(IDS_PAST_THE_TOKENIZER[model_type])]:
        ids, lengths = span_tensors([[forbidden], [5]], policy.adapter.max_span_tokens)
        with pytest.raises(ValueError, match=rf"the spans hold ids \[{forbidden}\], which no span may hold"):
            policy.adapter.with_spans(observations, ids, lengths, sampled=torch.ones(2, dtype=torch.bool))


def test_malformed_spans_feedback_and_settings_raise(policy, model_type, images):
    adapter = policy.adapter
    observations = _observations(adapter, images, libero_contexts(images, INSTRUCTIONS[:2]))
    ids, lengths = span_tensors(_spans(model_type)[:2], adapter.max_span_tokens)
    with pytest.raises(ValueError, match=r"span_ids \[B, 64\]"):
        adapter.with_spans(observations, ids[:, :8], lengths, sampled=torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="fall outside 0 to max_span_tokens 64"):
        adapter.with_spans(observations, ids, lengths + 64, sampled=torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="a row marked sampled holds an empty span"):
        adapter.with_spans(observations, ids, torch.tensor([3, 0]), sampled=torch.ones(2, dtype=torch.bool))
    without = {name: value for name, value in observations.items() if name != SPAN_LENGTHS_INPUT}
    with pytest.raises(ValueError, match="CommandConditioningAdapter.encode takes"):
        policy.encode_observation(without)
    decided = adapter.with_spans(observations, ids, lengths, sampled=torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="draws the span of decisions that hold none"):
        policy.sample_span(decided, temperature=1.0)
    long_instruction = " ".join([LONGEST_INSTRUCTION] * 8)
    roomy = tiny_command_adapter(model_type, policy.backbone, max_span_tokens=8, max_length=1400)
    ragged = _observations(roomy, images, libero_contexts(images, [long_instruction, INSTRUCTIONS[1]]))
    with pytest.raises(ValueError, match="a frame placeholder lies past the shortest row's"):
        roomy.prefill_span_draft(policy.backbone, ragged, frames=roomy.encode_frames(policy.backbone, ragged))
    with torch.no_grad(), pytest.raises(ValueError, match="temperature 0.0 gives no distribution"):
        policy.encode_observation(decided).span_log_probs(0.0)
    frames = {camera: np.zeros((1, 256, 256, 3), dtype=np.uint8) for camera in LIBERO_CAMERAS}
    unshown = tiny_command_adapter(model_type, policy.backbone, show_feedback=False)
    with pytest.raises(ValueError, match="built without show_feedback"):
        unshown.build_observations(["task"], torch.zeros(1, 8), frames, feedback=["move left"])
    with pytest.raises(ValueError, match="take a feedback entry each, got 2"):
        adapter.build_observations(["task"], torch.zeros(1, 8), frames, feedback=["a", "b"])
    with pytest.raises(ValueError, match="max_span_tokens must be an int from 1 to below max_length 96"):
        tiny_command_adapter(model_type, policy.backbone, max_span_tokens=96, max_length=96)
    with pytest.raises(ValueError, match="takes a CommandFlowExpertConfig and a CommandConditioningAdapterBase"):
        CommandFlowExpertPolicy(FlowExpertConfig(), policy.backbone, adapter)
    with pytest.raises(ValueError, match="takes a CommandFlowExpertConfig and a CommandConditioningAdapterBase"):
        CommandFlowExpertPolicy(
            CommandFlowExpertConfig(), policy.backbone, tiny_vlm_adapter(model_type, policy.backbone)
        )
    with pytest.raises(ValueError, match="flow_loss_weight must be a finite number >= 0"):
        CommandFlowExpertConfig(flow_loss_weight=-1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
