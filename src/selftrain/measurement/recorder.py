"""Turns round states into log records using the Oracle. Its output is only ever logged."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor

from selftrain.config import DataConfig
from selftrain.filters.base import Proposals
from selftrain.loop.controller import RoundState
from selftrain.loop.signals import normalised_entropy
from selftrain.measurement.metrics import (
    auroc,
    expected_calibration_error,
    mean_or_none,
    per_class_mean,
    skew_ratio,
)
from selftrain.measurement.oracle import Oracle
from selftrain.models.networks import Classifier
from selftrain.training.trainer import predict_probs


def evaluate_on_test(model: Classifier, oracle: Oracle, batch: int) -> dict[str, Any]:
    test = Proposals.from_probs(predict_probs(model, oracle.test_images, batch))
    correct = test.labels == oracle.test_labels
    classes = test.probs.shape[1]
    return {
        "test_accuracy": float(correct.double().mean()),
        "test_recall_per_class": per_class_mean(correct, oracle.test_labels, classes),
        "test_mean_confidence": float(test.confidence.mean()),
        "test_mean_confidence_wrong": mean_or_none(test.confidence[~correct]),
        "test_ece": expected_calibration_error(test.confidence, correct),
    }


class Recorder:
    def __init__(self, oracle: Oracle, eval_batch_size: int) -> None:
        self._oracle = oracle
        self._batch = eval_batch_size
        self._previous: tuple[Proposals, Tensor] | None = None

    @classmethod
    def load(cls, cfg: DataConfig, pool_indices: Tensor, eval_batch_size: int) -> Recorder:
        """Build the Oracle here so that callers never hold a reference to it."""
        return cls(Oracle.load(cfg, pool_indices), eval_batch_size)

    def record(self, state: RoundState) -> dict[str, Any]:
        row: dict[str, Any] = {
            "round": state.round_index,
            "training_size": state.training_size,
            "stagnated": state.stagnated,
            **evaluate_on_test(state.model, self._oracle, self._batch),
        }
        if state.proposals is not None:
            row |= self._pseudo_label_metrics(state)
            row["signals"] = asdict(state.signals)
        return row

    def _pseudo_label_metrics(self, state: RoundState) -> dict[str, Any]:
        proposals, accepted = state.proposals, state.accepted
        correct = proposals.labels == self._oracle.pool_labels
        classes = proposals.probs.shape[1]
        accepted_labels = proposals.labels[accepted]
        counts = torch.bincount(accepted_labels, minlength=classes)
        pool_accuracy = float(correct.double().mean())
        accepted_accuracy = mean_or_none(correct[accepted])
        row = {
            "n_accepted": len(accepted),
            "pseudo_accuracy_accepted": accepted_accuracy,
            "pseudo_accuracy_pool": pool_accuracy,
            "gap_delta_acc": None
            if accepted_accuracy is None
            else accepted_accuracy - pool_accuracy,
            "gap_auroc": auroc(state.scores, correct),
            "accepted_per_class": counts.tolist(),
            "accepted_per_true_class": torch.bincount(
                self._oracle.pool_labels[accepted], minlength=classes
            ).tolist(),
            "accepted_accuracy_per_class": per_class_mean(
                correct[accepted], accepted_labels, classes
            ),
            "skew_ratio": skew_ratio(counts),
            "skew_entropy": normalised_entropy(counts),
            "pool_ece": expected_calibration_error(proposals.confidence, correct),
            "pool_confidence_correct": mean_or_none(proposals.confidence[correct]),
            "pool_confidence_wrong": mean_or_none(proposals.confidence[~correct]),
            **self._error_fate(proposals),
        }
        self._previous = (proposals, accepted)
        return row

    def _error_fate(self, proposals: Proposals) -> dict[str, float | None]:
        """What became of last round's wrong labels, split by whether they were trained on.

        ``*_repeat``: fraction for which the new model gives the *same* wrong label.
        ``*_shift``: change in the probability given to that wrong label.
        """
        keys = [f"error_{g}_{m}" for g in ("accepted", "rejected") for m in ("repeat", "shift")]
        if self._previous is None:
            return dict.fromkeys(keys)
        before, accepted = self._previous
        wrong = before.labels != self._oracle.pool_labels
        was_accepted = torch.zeros_like(wrong)
        was_accepted[accepted] = True
        repeated = proposals.labels == before.labels
        shift = proposals.probs.gather(1, before.labels[:, None]).squeeze(1) - before.confidence
        out: dict[str, float | None] = {}
        for group, mask in (("accepted", was_accepted), ("rejected", ~was_accepted)):
            out[f"error_{group}_repeat"] = mean_or_none(repeated[wrong & mask])
            out[f"error_{group}_shift"] = mean_or_none(shift[wrong & mask])
        return out
