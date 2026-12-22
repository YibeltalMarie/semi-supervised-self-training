"""Hyperparameter choice by cross-validation on the labelled seed alone (R-QUA-2).

This module is on the training path: the quarantine check forbids it from reaching the
Oracle, so neither pool labels nor test labels can influence the choice.
"""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from selftrain.config import ExperimentConfig
from selftrain.data.raw import dataset_info
from selftrain.data.splits import LabelledSet, make_split
from selftrain.models.networks import resolve_device
from selftrain.seeding import derive_seed, generator
from selftrain.training.trainer import Trainer, predict_probs


def cross_validate(cfg: ExperimentConfig, seed: int, folds: int = 5) -> float:
    """Mean held-out accuracy on the labelled seed."""
    torch.set_num_threads(cfg.runtime.num_threads)
    data = make_split(cfg.data, seed).labelled
    trainer = Trainer(
        cfg.model, cfg.train, dataset_info(cfg.data.dataset), resolve_device(cfg.runtime.device)
    )
    # Stratified: the seed is stored class by class, so shuffle within each class.
    fold_of = torch.empty(len(data), dtype=torch.long)
    gen = generator(seed, "tuning-folds")
    for c in data.labels.unique():
        members = (data.labels == c).nonzero().flatten()
        fold_of[members[torch.randperm(len(members), generator=gen)]] = (
            torch.arange(len(members)) % folds
        )
    hits = 0
    for fold in range(folds):
        held = fold_of == fold
        model = trainer.fit(
            LabelledSet(data.images[~held], data.labels[~held]), derive_seed(seed, "tuning", fold)
        )
        predicted = predict_probs(model, data.images[held]).argmax(dim=1)
        hits += int((predicted == data.labels[held]).sum())
    return hits / len(data)


def grid_search(
    cfg: ExperimentConfig, seeds: list[int], lrs: list[float], dropouts: list[float], jobs: int
) -> list[dict[str, float]]:
    grid = list(itertools.product(lrs, dropouts))
    variants = [
        cfg.model_copy(
            update={
                "train": cfg.train.model_copy(update={"lr": lr}),
                "model": cfg.model.model_copy(update={"dropout": dropout}),
            }
        )
        for lr, dropout in grid
    ]
    tasks = [(variant, seed) for variant in variants for seed in seeds]
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        scores = list(pool.map(cross_validate, *zip(*tasks, strict=True)))
    n = len(seeds)
    return [
        {
            "lr": lr,
            "dropout": dropout,
            "cv_accuracy": sum(scores[i * n : (i + 1) * n]) / n,
            "per_seed": scores[i * n : (i + 1) * n],
        }
        for i, (lr, dropout) in enumerate(grid)
    ]
