"""Acceptance rules: turn trust scores into a set of accepted pool positions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from selftrain.config import ThresholdRule, TopKRule


class AcceptanceRule(ABC):
    @abstractmethod
    def select(self, scores: Tensor, tie_break: torch.Generator) -> Tensor:
        """Return the sorted positions of the accepted examples."""


class Threshold(AcceptanceRule):
    """Accept when ``score > tau`` (the default verifier, slide 11)."""

    def __init__(self, tau: float) -> None:
        self.tau = tau

    def select(self, scores: Tensor, tie_break: torch.Generator) -> Tensor:
        return (scores > self.tau).nonzero().flatten()


class TopK(AcceptanceRule):
    """Accept the ``k`` highest scores: an equal budget for filters on different scales."""

    def __init__(self, k: int) -> None:
        self.k = k

    def select(self, scores: Tensor, tie_break: torch.Generator) -> Tensor:
        if self.k > len(scores):
            raise ValueError(f"k={self.k} exceeds the pool size {len(scores)}")
        # Ties are broken at random, not by position in the file.
        shuffle = torch.randperm(len(scores), generator=tie_break)
        order = scores[shuffle].argsort(descending=True, stable=True)
        return shuffle[order[: self.k]].sort().values


def build_acceptance(cfg: ThresholdRule | TopKRule) -> AcceptanceRule:
    return TopK(cfg.k) if isinstance(cfg, TopKRule) else Threshold(cfg.tau)
