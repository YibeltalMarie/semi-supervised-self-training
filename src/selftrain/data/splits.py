"""Labelled-seed / unlabelled-pool split.

This module reads the training labels once, to act as the annotator who labels the seed.
Everything else is dropped: :class:`Split` has no field that could carry a pool label.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from selftrain.config import DataConfig
from selftrain.data.raw import dataset_info, read_images, read_labels
from selftrain.seeding import generator


@dataclass(frozen=True)
class LabelledSet:
    """Images paired with the labels a model will be trained on (real or pseudo)."""

    images: Tensor
    labels: Tensor

    def __post_init__(self) -> None:
        if len(self.images) != len(self.labels):
            raise ValueError("images and labels must have the same length")

    def __len__(self) -> int:
        return len(self.labels)

    def __add__(self, other: LabelledSet) -> LabelledSet:
        return LabelledSet(
            torch.cat([self.images, other.images]), torch.cat([self.labels, other.labels])
        )


@dataclass(frozen=True)
class Split:
    """Everything the training path is allowed to see."""

    labelled: LabelledSet
    pool_images: Tensor
    seed_indices: Tensor
    pool_indices: Tensor
    num_classes: int


def make_split(cfg: DataConfig, seed: int) -> Split:
    """Draw a class-balanced labelled seed; the rest of the training split is the pool."""
    info = dataset_info(cfg.dataset)
    if cfg.seed_size % info.num_classes:
        raise ValueError(f"seed_size must be a multiple of {info.num_classes}")
    per_class = cfg.seed_size // info.num_classes

    images = read_images(cfg.dataset, cfg.root, "train")
    labels = read_labels(cfg.dataset, cfg.root, "train")
    order = torch.randperm(len(labels), generator=generator(seed, "split"))
    shuffled = labels[order]
    chosen = torch.cat(
        [order[(shuffled == c).nonzero().flatten()[:per_class]] for c in range(info.num_classes)]
    )
    in_seed = torch.zeros(len(labels), dtype=torch.bool)
    in_seed[chosen] = True
    pool_indices = order[~in_seed[order]]
    if cfg.pool_limit is not None:
        pool_indices = pool_indices[: cfg.pool_limit]
    pool_indices = pool_indices.sort().values

    return Split(
        labelled=LabelledSet(images[chosen], labels[chosen]),
        pool_images=images[pool_indices],
        seed_indices=chosen,
        pool_indices=pool_indices,
        num_classes=info.num_classes,
    )
