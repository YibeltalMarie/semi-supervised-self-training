import math

import numpy as np
import pytest
import torch

from selftrain.loop.signals import normalised_entropy
from selftrain.measurement.metrics import auroc, expected_calibration_error, skew_ratio


def test_auroc_matches_the_pairwise_definition_including_ties():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 6, 80).astype(float)
    correct = rng.random(80) < 0.6
    pos, neg = scores[correct], scores[~correct]
    wins = (pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()
    result = auroc(torch.tensor(scores), torch.tensor(correct))
    assert result == pytest.approx(wins / (len(pos) * len(neg)))


def test_auroc_is_undefined_without_both_outcomes():
    assert auroc(torch.rand(4), torch.ones(4, dtype=torch.bool)) is None


def test_skew_metrics():
    assert normalised_entropy(torch.full((10,), 7)) == pytest.approx(1.0)
    assert normalised_entropy(torch.tensor([5, 0, 0])) == pytest.approx(0.0)
    assert normalised_entropy(torch.zeros(3)) is None
    assert skew_ratio(torch.tensor([40, 10])) == 4
    assert skew_ratio(torch.tensor([40, 0])) == 40


def test_ece_of_a_constant_overconfident_model():
    confidence = torch.full((10,), 0.9, dtype=torch.float64)
    correct = torch.tensor([True] * 5 + [False] * 5)
    assert math.isclose(expected_calibration_error(confidence, correct), 0.4, abs_tol=1e-9)
