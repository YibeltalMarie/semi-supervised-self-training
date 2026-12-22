from __future__ import annotations

import pytest
import torch

from selftrain.config import DataConfig, ExperimentConfig, load_experiment
from selftrain.data.raw import dataset_info
from selftrain.data.splits import make_split
from selftrain.filters.acceptance import TopK
from selftrain.filters.base import FilterContext
from selftrain.training.trainer import Trainer

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def cfg() -> ExperimentConfig:
    base = load_experiment("configs/smoke.yaml")
    return base.model_copy(update={"data": DataConfig(dataset="synthetic", pool_limit=400)})


@pytest.fixture(scope="session")
def split(cfg):
    return make_split(cfg.data, seed=0)


@pytest.fixture(scope="session")
def trainer(cfg):
    return Trainer(cfg.model, cfg.train, dataset_info("synthetic"), torch.device("cpu"))


@pytest.fixture(scope="session")
def ctx(split, trainer):
    return FilterContext(split, trainer, TopK(50), seed=0)
