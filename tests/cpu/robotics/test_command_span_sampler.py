"""The command flow policy's speculative span sampler on a tiny command adapter whose draft can be set apart from the
encode that verifies it: the spans it draws are distributed as the encode's softmax, however far the draft errs, as
directly sampled spans are; a padding row draws nothing; and a greedy span is the encode's argmax, slot by slot."""

import itertools

import pytest
import torch
from scipy.stats import chisquare

from halo.robotics.policies.flow_expert.conditioning import SPAN_IDS_INPUT, SPAN_LENGTHS_INPUT
from tests.common.flow_expert_backbone import (
    TINY_SPAN_IDS,
    TINY_SPAN_TERMINATOR,
    TINY_VOCAB,
    tiny_command_observations,
    tiny_command_policy,
)

BOUND = 3
TASK = 1
# Each run draws ROWS spans per call over CALLS calls. Row 0 holds a shorter prompt than the rest, so its span is
# drawn but not counted, and the other rows start their draft one prompt token behind it.
ROWS = 200
CALLS = 30
# The draft's logit shifts, (id, shift): it favors id 1 by e^2 and the terminator by e^-1, so that the encode rejects
# most of its tokens.
DRAFT_SHIFTS = ((1, 2.0), (TINY_SPAN_TERMINATOR, -1.0))
# Every span of at most BOUND tokens: those that end at the terminator, then those the bound cuts.
SPANS = (
    *(
        (*body, TINY_SPAN_TERMINATOR)
        for length in range(BOUND)
        for body in itertools.product(TINY_SPAN_IDS, repeat=length)
    ),
    *itertools.product(TINY_SPAN_IDS, repeat=BOUND),
)


@pytest.fixture(scope="module")
def policy():
    bias = torch.zeros(TINY_VOCAB)
    for token, shift in DRAFT_SHIFTS:
        bias[token] = shift
    return tiny_command_policy(BOUND, draft_bias=bias).eval()


def _spans_of(observations) -> list[tuple[int, ...]]:
    ids, lengths = observations[SPAN_IDS_INPUT], observations[SPAN_LENGTHS_INPUT]
    return [tuple(ids[row, :length].tolist()) for row, length in enumerate(lengths.tolist())]


def _counts(policy, sample) -> torch.Tensor:
    """How often ``sample(observations)`` draws each of :data:`SPANS` over :data:`CALLS` calls, rows 1 on."""
    index = {span: position for position, span in enumerate(SPANS)}
    counts = torch.zeros(len(SPANS), dtype=torch.float64)
    for _ in range(CALLS):
        for span in sample(tiny_command_observations(policy.adapter, [TASK] * ROWS))[1:]:
            counts[index[span]] += 1
    return counts


def _span_law(policy, temperature: float, *, draft: bool = False) -> torch.Tensor:
    """The fp64 probability of each of :data:`SPANS` after the prompt of rows 1 on: the product of its tokens'
    probabilities under one encode at ``temperature``, the logits shifted by the adapter's draft bias under
    ``draft``."""
    adapter, rows = policy.adapter, len(SPANS) + 1
    ids = torch.zeros(rows, BOUND, dtype=torch.long)
    ids[0, 0] = TINY_SPAN_TERMINATOR
    for row, span in enumerate(SPANS, start=1):
        ids[row, : len(span)] = torch.tensor(span)
    lengths = torch.tensor([1, *map(len, SPANS)])
    observations = adapter.with_spans(
        tiny_command_observations(adapter, [TASK] * rows), ids, lengths, sampled=torch.ones(rows, dtype=torch.bool)
    )
    with torch.no_grad():
        conditioning = adapter.encode(policy.backbone, observations)
    logits = conditioning.span_logits + (adapter.draft_bias if draft else 0.0)
    log_probs = torch.log_softmax(logits / temperature, dim=-1).gather(-1, ids[..., None]).squeeze(-1)
    return torch.where(conditioning.span_mask, log_probs, 0.0).sum(dim=1)[1:].double().exp()


def _direct_spans(policy, observations, temperature: float, generator: torch.Generator) -> list[tuple[int, ...]]:
    """One span per row drawn slot by slot from encodes of the span so far, each token from the encode's softmax."""
    adapter = policy.adapter
    rows = len(observations[SPAN_LENGTHS_INPUT])
    ids, lengths = torch.zeros(rows, BOUND, dtype=torch.long), torch.zeros(rows, dtype=torch.long)
    open_rows = torch.ones(rows, dtype=torch.bool)
    for slot in range(BOUND):
        so_far = adapter.with_spans(observations, ids, lengths, sampled=torch.zeros(rows, dtype=torch.bool))
        with torch.no_grad():
            step = adapter.encode(policy.backbone, so_far).tempered_log_probs(temperature)[:, slot]
        drawn = torch.multinomial(step.exp(), 1, generator=generator).squeeze(1)
        ids[:, slot] = torch.where(open_rows, drawn, 0)
        lengths += open_rows.long()
        open_rows &= drawn != TINY_SPAN_TERMINATOR
    return [tuple(ids[row, :length].tolist()) for row, length in enumerate(lengths.tolist())]


def _fit(counts: torch.Tensor, law: torch.Tensor) -> float:
    """The chi-square goodness-of-fit p-value of ``counts`` over :data:`SPANS` against ``law``, the spans expected
    fewer than five times pooled into one bin."""
    expected = law / law.sum() * counts.sum()
    rare = expected < 5
    observed = torch.cat([counts[~rare], counts[rare].sum()[None]])
    expected = torch.cat([expected[~rare], expected[rare].sum()[None]])
    return float(chisquare(observed.numpy(), expected.numpy()).pvalue)


@pytest.mark.parametrize("temperature", [0.7, 1.0])
def test_spans_are_distributed_as_the_encode_s_softmax_however_far_the_draft_errs(policy, temperature, monkeypatch):
    """With a draft that favors one id and disfavors the terminator, whose rejections send rows back to be drafted
    again, the sampled spans fit the encode's span law as directly sampled spans do, and the draft's not at all."""
    verifications = []
    encode = policy.adapter.encode
    monkeypatch.setattr(policy.adapter, "encode", lambda *a, **k: verifications.append(None) or encode(*a, **k))
    generator = torch.Generator().manual_seed(0)
    speculative = _counts(
        policy,
        lambda rows: _spans_of(policy.sample_span(rows, temperature=temperature, generator=generator).observations),
    )
    monkeypatch.undo()
    direct_generator = torch.Generator().manual_seed(1)
    direct = _counts(policy, lambda rows: _direct_spans(policy, rows, temperature, direct_generator))
    law, drafted = _span_law(policy, temperature), _span_law(policy, temperature, draft=True)
    torch.testing.assert_close(float(law.sum()), 1.0, rtol=0, atol=1e-6)
    assert _fit(speculative, law) > 1e-3 and _fit(direct, law) > 1e-3
    assert _fit(speculative, drafted) < 1e-12
    assert len(verifications) > 2 * CALLS, "rows rejected in a draft are drafted and verified again"


def test_padding_rows_draw_no_token_and_the_drawn_rows_draw_as_alone(policy):
    """Rows past ``drawn_rows`` keep their empty spans, unsampled and unscored, and take no draw from the generator:
    the drawn rows' spans and the generator's state after them are those of the same rows sampled alone."""
    adapter, drawn, padded = policy.adapter, 3, 8
    tasks = [TASK, 2, 3]
    alone_generator, padded_generator = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
    alone = policy.sample_span(tiny_command_observations(adapter, tasks), temperature=1.0, generator=alone_generator)
    observations = tiny_command_observations(adapter, tasks + [tasks[-1]] * (padded - drawn))
    sampled = policy.sample_span(observations, temperature=1.0, generator=padded_generator, drawn_rows=drawn)
    assert _spans_of(sampled.observations)[:drawn] == _spans_of(alone.observations)
    assert torch.equal(alone_generator.get_state(), padded_generator.get_state())
    assert not sampled.observations[SPAN_LENGTHS_INPUT][drawn:].any()
    assert sampled.observations["span_sampled"].tolist() == [True] * drawn + [False] * (padded - drawn)
    assert not sampled.log_probs[drawn:].any() and not sampled.terminated[drawn:].any()
    with pytest.raises(ValueError, match="draws the spans of 1 to all 8 rows, got drawn_rows 9"):
        policy.sample_span(observations, temperature=1.0, drawn_rows=9)


def test_row_streams_reproduce_rejected_drafts_after_permuting_the_batch(policy, monkeypatch):
    observations = tiny_command_observations(policy.adapter, list(range(1, 5)))
    encodes = []
    encode = policy.adapter.encode
    monkeypatch.setattr(policy.adapter, "encode", lambda *a, **k: encodes.append(None) or encode(*a, **k))

    def sample(order):
        streams = [torch.Generator().manual_seed(i) for i in order]
        rows = {name: x[order] for name, x in observations.items()}
        result = policy.sample_span(rows, temperature=1.0, generator=streams)
        return {
            key: (span, streams[i].get_state())
            for i, (key, span) in enumerate(zip(order, _spans_of(result.observations), strict=True))
        }

    expected = sample([0, 1, 2, 3])
    assert len(encodes) > 1, "the biased draft should exercise rejection and redraw"
    actual = sample([3, 0, 2, 1])
    for key, (span, state) in expected.items():
        assert actual[key][0] == span
        assert torch.equal(actual[key][1], state)


def test_a_greedy_span_is_the_encode_s_argmax_however_far_the_draft_errs(policy):
    """Each greedy slot takes the encode's likeliest token after the slots before it, as a slot-by-slot argmax over
    encodes does, where the draft's likeliest is another id."""
    adapter = policy.adapter
    observations = tiny_command_observations(adapter, [TASK, 2, 3, 4])
    greedy = policy.sample_span(observations, temperature=1.0, greedy=True)
    rows = len(observations[SPAN_LENGTHS_INPUT])
    ids, lengths = torch.zeros(rows, BOUND, dtype=torch.long), torch.zeros(rows, dtype=torch.long)
    open_rows = torch.ones(rows, dtype=torch.bool)
    drafted_otherwise = False
    for slot in range(BOUND):
        so_far = adapter.with_spans(observations, ids, lengths, sampled=torch.zeros(rows, dtype=torch.bool))
        with torch.no_grad():
            logits = adapter.encode(policy.backbone, so_far).span_logits[:, slot]
        likeliest = logits.argmax(dim=-1)
        drafted_otherwise |= bool((likeliest != (logits + adapter.draft_bias).argmax(dim=-1))[open_rows].any())
        ids[:, slot] = torch.where(open_rows, likeliest, 0)
        lengths += open_rows.long()
        open_rows &= likeliest != TINY_SPAN_TERMINATOR
    assert drafted_otherwise, "premise: the draft's likeliest id is not the encode's"
    assert torch.equal(greedy.observations[SPAN_IDS_INPUT], ids)
    assert torch.equal(greedy.observations[SPAN_LENGTHS_INPUT], lengths)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
