import pytest
import torch

from selftrain.config import FilterConfig, StoppingConfig
from selftrain.data.splits import LabelledSet
from selftrain.filters.acceptance import Threshold, TopK
from selftrain.filters.registry import build_filter
from selftrain.loop.controller import assert_seed_retained, self_train
from selftrain.loop.signals import Signals
from selftrain.loop.stopping import StagnationRule


def _run(split, trainer, ctx, acceptance, rounds=2):
    filter_ = build_filter(FilterConfig(name="confidence"), ctx)
    stopping = StoppingConfig(max_rounds=rounds)
    return list(self_train(split, trainer, filter_, acceptance, stopping, seed=0))


def test_rounds_and_training_set_sizes(split, trainer, ctx):
    states = _run(split, trainer, ctx, TopK(50))
    assert [s.round_index for s in states] == [0, 1, 2]
    assert [s.training_size for s in states] == [100, 150, 150]
    assert states[0].proposals is None


def test_loop_is_reproducible(split, trainer, ctx):
    a, b = (_run(split, trainer, ctx, TopK(50))[-1] for _ in range(2))
    assert torch.equal(a.accepted, b.accepted)
    for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
        assert torch.equal(p, q)


def test_nothing_accepted_falls_back_to_the_seed(split, trainer, ctx):
    states = _run(split, trainer, ctx, Threshold(1.1), rounds=1)
    assert states[-1].training_size == 100
    assert states[-1].signals.accepted_class_entropy is None


def test_missing_seed_is_detected(split):
    broken = LabelledSet(split.labelled.images, split.labelled.labels.roll(1))
    with pytest.raises(AssertionError):
        assert_seed_retained(broken, split.labelled)


def _signals(agreement):
    return Signals(0.5, 0.9, 0.8, 1.0, 1.0, agreement, 0.0)


def test_stagnation_rule_waits_for_patience():
    rule = StagnationRule(StoppingConfig(min_improvement=0.01, patience=2))
    history = [None, 0.80, 0.90, 0.905, 0.95, 0.951, 0.952]
    assert [rule.update(_signals(a)) for a in history] == [False] * 6 + [True]
