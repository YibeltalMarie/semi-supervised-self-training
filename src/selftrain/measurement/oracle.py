"""The Oracle holds every withheld label: the pool's and the test set's.

Only ``measurement`` may import this module, with one declared exception: ``controls``,
which exists to train on real pool labels and is a measurement baseline, not part of the
self-training system. ``selftrain check-quarantine`` enforces the rule.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from selftrain.config import DataConfig
from selftrain.data.raw import read_images, read_labels


@dataclass(frozen=True)
class Oracle:
    pool_labels: Tensor
    test_images: Tensor
    test_labels: Tensor

    @classmethod
    def load(cls, cfg: DataConfig, pool_indices: Tensor) -> Oracle:
        return cls(
            pool_labels=read_labels(cfg.dataset, cfg.root, "train")[pool_indices],
            test_images=read_images(cfg.dataset, cfg.root, "test"),
            test_labels=read_labels(cfg.dataset, cfg.root, "test"),
        )
