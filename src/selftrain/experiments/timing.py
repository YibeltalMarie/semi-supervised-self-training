"""Times one round so that the number of runs can be planned (NFR-COM-1)."""

from __future__ import annotations

import time

from selftrain.config import ExperimentConfig, SuiteConfig
from selftrain.experiments.runner import setup_run
from selftrain.models.networks import parameter_count
from selftrain.training.trainer import predict_probs


def time_round(cfg: ExperimentConfig, seed: int = 0) -> dict[str, float]:
    """Seconds to train one model and to label the pool once. No accuracy is computed."""
    split, trainer, _ = setup_run(cfg, seed)
    start = time.perf_counter()
    model = trainer.fit(split.labelled, seed)
    trained = time.perf_counter()
    predict_probs(model, split.pool_images, cfg.train.eval_batch_size)
    return {
        "parameters": parameter_count(model),
        "train_seconds": trained - start,
        "label_pool_seconds": time.perf_counter() - trained,
    }


def suite_hours(
    suite: SuiteConfig, configs: dict[str, ExperimentConfig], timing: dict[str, float]
) -> float:
    """Single-process estimate, counting each filter's extra trainings and predictions."""
    fit, label = timing["train_seconds"], timing["label_pool_seconds"]
    total = 0.0
    for cfg in configs.values():
        rounds, params = cfg.stopping.max_rounds, cfg.filter.params
        fits, passes = rounds + 1, rounds
        if cfg.filter.name == "ensemble":
            fits += rounds * params.get("extra", 2)
            passes += rounds * params.get("extra", 2)
        elif cfg.filter.name == "consistency":
            passes += rounds * params.get("views", 4)
        elif cfg.filter.name == "cotraining":
            fits += rounds + 1
            passes += rounds
        elif cfg.filter.name == "learned":
            fits += params.get("folds", 5)
            passes += rounds
        total += fits * fit + passes * label
    total += len(suite.controls_for) * fit
    return total * len(suite.seeds) / 3600
