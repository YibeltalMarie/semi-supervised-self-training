"""Pure metric functions (Section 5.2 of the specification)."""

from __future__ import annotations

import torch
from scipy.stats import rankdata
from torch import Tensor


def mean_or_none(values: Tensor) -> float | None:
    """Mean of ``values``; ``None`` (not NaN or 0) when there is nothing to average."""
    return float(values.double().mean()) if len(values) else None


def auroc(scores: Tensor, correct: Tensor) -> float | None:
    """Probability that a random correct prediction outranks a random wrong one.

    Computed from midranks, so ties count one half. Undefined if one group is empty.
    """
    positives = int(correct.sum())
    negatives = len(correct) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(scores.numpy())
    rank_sum = float(ranks[correct.numpy()].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def per_class_mean(values: Tensor, classes: Tensor, num_classes: int) -> list[float | None]:
    return [mean_or_none(values[classes == c]) for c in range(num_classes)]


def skew_ratio(counts: Tensor) -> float | None:
    """Largest over smallest per-class count; an empty class counts as one example."""
    return float(counts.max() / counts.min().clamp_min(1)) if counts.sum() else None


def expected_calibration_error(confidence: Tensor, correct: Tensor, bins: int = 15) -> float:
    """Mean |confidence - accuracy| over equal-width bins, weighted by bin size."""
    index = (confidence * bins).long().clamp_max(bins - 1)
    gap = torch.zeros(bins, dtype=torch.float64)
    gap.index_add_(0, index, confidence.double() - correct.double())
    return float(gap.abs().sum() / len(confidence))
