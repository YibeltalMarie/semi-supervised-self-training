"""Model-visible signals: candidates for a label-free early warning (R-EXT-4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from selftrain.filters.base import Proposals
from selftrain.filters.softmax import margin


@dataclass(frozen=True)
class Signals:
    """Everything here can be computed without a single withheld label."""

    acceptance_rate: float
    mean_confidence: float
    mean_margin: float
    accepted_class_entropy: float | None
    pool_class_entropy: float
    prediction_agreement: float | None
    confidence_drift: float | None


def normalised_entropy(counts: Tensor) -> float | None:
    """Entropy of a class histogram divided by its maximum: 1 is balanced, 0 is one class."""
    total = counts.sum()
    if total == 0:
        return None
    p = counts.double() / total
    return float(-torch.special.xlogy(p, p).sum() / math.log(len(counts)))


def compute_signals(proposals: Proposals, accepted: Tensor, previous: Proposals | None) -> Signals:
    classes = proposals.probs.shape[1]
    mean_confidence = float(proposals.confidence.mean())
    agreement = drift = None
    if previous is not None:
        agreement = float((proposals.labels == previous.labels).double().mean())
        drift = mean_confidence - float(previous.confidence.mean())
    return Signals(
        acceptance_rate=len(accepted) / len(proposals.labels),
        mean_confidence=mean_confidence,
        mean_margin=float(margin(proposals.probs).mean()),
        accepted_class_entropy=normalised_entropy(
            torch.bincount(proposals.labels[accepted], minlength=classes)
        ),
        pool_class_entropy=normalised_entropy(torch.bincount(proposals.labels, minlength=classes)),
        prediction_agreement=agreement,
        confidence_drift=drift,
    )
