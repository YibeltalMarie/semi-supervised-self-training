"""Filters computed from one softmax vector. They cost nothing beyond the prediction."""

from __future__ import annotations

import torch
from torch import Tensor

from selftrain.filters.base import Filter, Proposals
from selftrain.models.networks import Classifier
from selftrain.seeding import generator


def margin(probs: Tensor) -> Tensor:
    top2 = probs.topk(2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def entropy(probs: Tensor) -> Tensor:
    return -torch.special.xlogy(probs, probs).sum(dim=1)


class ConfidenceFilter(Filter):
    """Maximum softmax probability."""

    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        return proposals.confidence


class MarginFilter(Filter):
    """Gap between the two most likely classes."""

    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        return margin(proposals.probs)


class EntropyFilter(Filter):
    """Negative predictive entropy: uncertainty over all classes, not only the top two."""

    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        return -entropy(proposals.probs)


class RandomFilter(Filter):
    """Reference point with zero gap by design: a random sample of the model's own output."""

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._gen = generator(ctx.seed, "random-filter")

    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        return torch.rand(len(images), generator=self._gen, dtype=torch.float64)
