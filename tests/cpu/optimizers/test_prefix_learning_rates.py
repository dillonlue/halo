"""PrefixLearningRates on a two-part model: each prefix's parameters in groups at its rate beside HF's weight-decay
split, and the refusals of its prefixes and rates, of a prefix no trainable parameter is named under, and of a run whose
optimizer was built without its groups."""

import pytest
import torch
from torch import nn
from transformers import TrainingArguments
from transformers.optimization import get_constant_schedule

from halo.optimizers.prefix_learning_rates import PrefixLearningRates


class _TwoParts(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.expert = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))


def _args(tmp_path, **settings) -> TrainingArguments:
    return TrainingArguments(output_dir=str(tmp_path), use_cpu=True, learning_rate=1e-5, report_to="none", **settings)


def _settings(optimizer: torch.optim.Optimizer, model: nn.Module) -> dict[str, tuple[float, float]]:
    """Each trainable parameter's learning rate and weight decay, by name."""
    held = {id(p): (group["lr"], group["weight_decay"]) for group in optimizer.param_groups for p in group["params"]}
    return {name: held[id(parameter)] for name, parameter in model.named_parameters() if parameter.requires_grad}


def test_each_prefix_steps_at_its_rate_beside_hfs_weight_decay_split(tmp_path):
    """Weights decay and biases and norms do not, as HF's stock build splits them; the expert's steps at 1e-4 and the
    backbone's at learning_rate, under the run's own optimizer class and settings."""
    model = _TwoParts()
    rates = PrefixLearningRates(_args(tmp_path, weight_decay=0.1), {"expert.": 1e-4})
    optimizer = rates.optimizer_cls_and_kwargs[0]()(model)
    assert isinstance(optimizer, torch.optim.AdamW) and optimizer.defaults["fused"]
    assert _settings(optimizer, model) == {
        "backbone.weight": (1e-5, 0.1),
        "backbone.bias": (1e-5, 0.0),
        "expert.0.weight": (1e-4, 0.1),
        "expert.0.bias": (1e-4, 0.0),
        "expert.1.weight": (1e-4, 0.0),
        "expert.1.bias": (1e-4, 0.0),
    }
    rates.on_train_begin(None, None, None, model=model, optimizer=optimizer)


@pytest.mark.parametrize(
    ("rates", "error"),
    [
        ({}, "at least one prefix"),
        ({"expert.": 0.0}, r"invalid \{'expert.': 0.0\}"),
        ({"expert.": True}, r"invalid \{'expert.': True\}"),
        ({"expert.": 1e-4, "expert.0.": 1e-3}, r"nested \[\('expert.0.', 'expert.'\)\]"),
    ],
)
def test_prefixes_and_rates_that_name_no_one_rate_per_parameter_are_refused(tmp_path, rates, error):
    with pytest.raises(ValueError, match=error):
        PrefixLearningRates(_args(tmp_path), rates)


def test_a_prefix_no_trainable_parameter_is_named_under_is_refused(tmp_path):
    model = _TwoParts()
    model.expert.requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable parameter of _TwoParts is named under 'expert.'"):
        PrefixLearningRates(_args(tmp_path), {"expert.": 1e-4}).build_optimizer(model)


def test_a_run_whose_optimizer_was_built_without_the_groups_is_refused_as_it_begins(tmp_path):
    """An optimizer the toolkit builds instead, here one AdamW at learning_rate, holds the expert at another rate; the
    check reads the rate each group's schedule started from."""
    model = _TwoParts()
    rates = PrefixLearningRates(_args(tmp_path), {"expert.": 1e-4})
    elsewhere = torch.optim.AdamW(model.parameters(), lr=1e-5)
    get_constant_schedule(elsewhere)
    with pytest.raises(ValueError, match=r"\['expert.0.bias', 'expert.0.weight', 'expert.1.bias'\] and 1 more"):
        rates.on_train_begin(None, None, None, model=model, optimizer=elsewhere)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
