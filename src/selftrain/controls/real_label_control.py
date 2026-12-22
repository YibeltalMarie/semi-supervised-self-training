"""R-CTL-1: the labelled seed plus M randomly drawn REAL pool labels.

This is the one place where withheld labels enter training. It is a measurement baseline
that separates "more examples helped" from "self-training helped"; it is not part of the
self-training system, and nothing on the training path imports it.
"""

from __future__ import annotations

from typing import Any

import torch

from selftrain.config import DataConfig
from selftrain.data.splits import LabelledSet, Split
from selftrain.loop.controller import model_seed
from selftrain.measurement.oracle import Oracle
from selftrain.measurement.recorder import evaluate_on_test
from selftrain.seeding import generator
from selftrain.training.trainer import Trainer


def run_control(
    data_cfg: DataConfig, split: Split, trainer: Trainer, m: int, matched_round: int, seed: int
) -> dict[str, Any]:
    """Train on seed + ``m`` real labels, sharing the matched round's initialisation."""
    if not 0 <= m <= len(split.pool_images):
        raise ValueError(f"m={m} is outside the pool")
    oracle = Oracle.load(data_cfg, split.pool_indices)
    drawn = torch.randperm(len(split.pool_images), generator=generator(seed, "control"))[:m]
    real = LabelledSet(split.pool_images[drawn], oracle.pool_labels[drawn])
    model = trainer.fit(split.labelled + real, model_seed(seed, matched_round))
    return {
        "round": matched_round,
        "n_real_labels_added": m,
        **evaluate_on_test(model, oracle, trainer.cfg.eval_batch_size),
    }
