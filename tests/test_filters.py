import pytest
import torch

from selftrain.config import FilterConfig
from selftrain.filters.acceptance import Threshold, TopK
from selftrain.filters.base import Proposals
from selftrain.filters.consistency import augment
from selftrain.filters.learned import LogisticRegression
from selftrain.filters.registry import FILTERS, build_filter
from selftrain.filters.softmax import ConfidenceFilter, EntropyFilter, MarginFilter
from selftrain.training.trainer import predict_probs

PROBS = torch.tensor(
    [[0.96, 0.03, 0.01], [0.50, 0.49, 0.01], [0.50, 0.25, 0.25], [0.95, 0.05, 0.0]],
    dtype=torch.float64,
)


def _gen():
    return torch.Generator().manual_seed(0)


def test_default_filter_accepts_only_above_tau(ctx):
    """R-FLT-1: strictly greater than the threshold."""
    proposals = Proposals.from_probs(PROBS)
    scores = ConfidenceFilter(ctx).score(None, PROBS, proposals)
    assert Threshold(0.95).select(scores, _gen()).tolist() == [0]


def test_margin_and_entropy_see_structure_that_confidence_does_not(ctx):
    proposals = Proposals.from_probs(PROBS)
    confidence = ConfidenceFilter(ctx).score(None, PROBS, proposals)
    margin = MarginFilter(ctx).score(None, PROBS, proposals)
    entropy = EntropyFilter(ctx).score(None, PROBS, proposals)
    assert confidence[1] == confidence[2]
    assert margin[1] < margin[2]
    assert entropy[1] > entropy[2]


def test_top_k_accepts_exactly_k_even_with_ties():
    scores = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 2.0])
    picked = TopK(3).select(scores, _gen())
    assert len(picked) == 3 and 5 in picked and 4 not in picked
    with pytest.raises(ValueError):
        TopK(7).select(scores, _gen())


def test_augment_keeps_shape_and_changes_content():
    images = torch.randint(1, 255, (16, 1, 28, 28), dtype=torch.uint8)
    out = augment(images, _gen())
    assert out.shape == images.shape and out.dtype == torch.uint8
    assert not torch.equal(out, images)
    # With no shift and no erasing, each image is itself or its mirror image.
    plain = augment(images, _gen(), max_shift=0, erase=0)
    for a, b in zip(plain, images, strict=True):
        assert torch.equal(a, b) or torch.equal(a, b.flip(-1))


@pytest.mark.parametrize("name", sorted(FILTERS))
def test_every_filter_scores_the_pool(name, ctx, split, trainer):
    model = trainer.fit(split.labelled, 1)
    proposals = Proposals.from_probs(predict_probs(model, split.pool_images))
    filter_ = build_filter(FilterConfig(name=name), ctx)
    filter_.prepare(1, model, split.labelled)
    scores = filter_.score(model, split.pool_images, proposals)
    assert scores.shape == (len(split.pool_images),)
    assert torch.isfinite(scores).all()
    filter_.after_commit(1, proposals)


def test_logistic_regression_learns_a_separable_rule():
    x = torch.randn(200, 3, dtype=torch.float64, generator=_gen())
    y = x[:, 0] > 0
    predicted = LogisticRegression(x, y, l2=1e-3).decision(x) > 0
    assert (predicted == y).double().mean() > 0.95
