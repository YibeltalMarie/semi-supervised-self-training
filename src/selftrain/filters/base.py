"""Filter (verifier) interface.

A filter answers one question: *how much should this pseudo-label be trusted?* It returns
one score per pool example, higher meaning more trusted. Turning scores into decisions is
the job of the acceptance rule, so every filter can be compared at the same budget.

Filters receive only model-visible information. No hook has a parameter through which a
ground-truth label of a pool example could arrive.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor

from selftrain.data.splits import LabelledSet, Split
from selftrain.filters.acceptance import AcceptanceRule
from selftrain.models.networks import Classifier
from selftrain.training.trainer import Trainer


@dataclass(frozen=True)
class Proposals:
    """The generator's output on the pool."""

    probs: Tensor
    labels: Tensor

    @classmethod
    def from_probs(cls, probs: Tensor) -> Proposals:
        return cls(probs=probs, labels=probs.argmax(dim=1))

    @property
    def confidence(self) -> Tensor:
        return self.probs.max(dim=1).values


@dataclass(frozen=True)
class FilterContext:
    """What a filter may use: the labelled seed, unlabelled images, and the trainer."""

    split: Split
    trainer: Trainer
    acceptance: AcceptanceRule
    seed: int


class Filter(ABC):
    """Base class. Only :meth:`score` is required; the hooks support stateful verifiers."""

    def __init__(self, ctx: FilterContext) -> None:
        self.ctx = ctx

    def prepare(self, round_index: int, model: Classifier, training_set: LabelledSet) -> None:
        """Called before scoring. ``training_set`` is what ``model`` was trained on."""

    @abstractmethod
    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        """Return one trust score per image."""

    def after_commit(self, round_index: int, proposals: Proposals) -> None:
        """Called once this round's pseudo-labels have been accepted."""
