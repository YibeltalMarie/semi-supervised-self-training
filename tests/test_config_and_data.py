from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from selftrain.config import DataConfig, ExperimentConfig, load_experiment, load_suite
from selftrain.data.splits import make_split


@pytest.mark.parametrize(
    "path", sorted(Path("configs/suites").glob("*.yaml")), ids=lambda p: p.stem
)
def test_every_suite_loads_and_uses_three_seeds(path):
    suite, configs = load_suite(path)
    assert len(suite.seeds) >= 3 and configs


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({"name": "x", "acceptence": {"tau": 1}})


def test_threshold_sweep_changes_only_tau():
    dumps = []
    for level in ("low", "medium", "high"):
        dump = load_experiment(f"configs/core/tau_{level}.yaml").model_dump()
        del dump["name"], dump["description"]
        dumps.append((dump.pop("acceptance")["tau"], dump))
    taus, rest = zip(*dumps, strict=True)
    assert rest[0] == rest[1] == rest[2]
    assert taus[0] < taus[1] < taus[2]


def test_shootout_changes_only_the_filter():
    _, configs = load_suite("configs/suites/extension.yaml")
    rest = [c.model_dump(exclude={"name", "description", "filter"}) for c in configs.values()]
    assert all(r == rest[0] for r in rest)


def test_split_is_balanced_disjoint_and_deterministic():
    cfg = DataConfig(dataset="synthetic")
    split = make_split(cfg, 0)
    assert torch.bincount(split.labelled.labels).tolist() == [10] * 10
    assert not set(split.seed_indices.tolist()) & set(split.pool_indices.tolist())
    assert len(split.seed_indices) + len(split.pool_indices) == 2000
    assert torch.equal(split.seed_indices, make_split(cfg, 0).seed_indices)
    assert not torch.equal(split.seed_indices, make_split(cfg, 1).seed_indices)
