"""Typed, validated experiment configuration.

A config file may name a parent with ``extends``; the child is deep-merged over it.
Unknown keys are rejected so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    dataset: Literal["fashion_mnist", "synthetic"] = "fashion_mnist"
    root: str = "data"
    seed_size: int = Field(100, gt=0)
    pool_limit: int | None = Field(None, gt=0, description="Truncate the pool (tests only).")


class ModelConfig(_Strict):
    arch: Literal["cnn", "mlp"] = "cnn"
    width: int = Field(16, gt=0)
    hidden: int = Field(128, gt=0)
    dropout: float = Field(0.5, ge=0, lt=1)


class TrainConfig(_Strict):
    """A fixed *step* budget: every model gets the same optimisation effort, so runs
    differ in their data and not in how long they were trained."""

    steps: int = Field(600, gt=0)
    batch_size: int = Field(128, gt=0)
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    eval_batch_size: int = Field(1000, gt=0)


class FilterConfig(_Strict):
    name: Literal[
        "confidence",
        "margin",
        "entropy",
        "consistency",
        "ensemble",
        "learned",
        "cotraining",
        "random",
    ] = "confidence"
    params: dict[str, Any] = Field(default_factory=dict)


class ThresholdRule(_Strict):
    kind: Literal["threshold"] = "threshold"
    tau: float


class TopKRule(_Strict):
    kind: Literal["top_k"] = "top_k"
    k: int = Field(gt=0)


class StoppingConfig(_Strict):
    """Fixed round cap plus a label-free stagnation check on prediction agreement."""

    max_rounds: int = Field(8, gt=0)
    min_improvement: float = Field(0.005, ge=0)
    patience: int = Field(2, gt=0)
    enforce_stagnation: bool = False


class RuntimeConfig(_Strict):
    device: Literal["auto", "cpu", "cuda"] = "auto"
    num_threads: int = Field(1, gt=0)


class ExperimentConfig(_Strict):
    name: str
    description: str = ""
    tier: Literal["core", "extension", "test"] = "core"
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    filter: FilterConfig = FilterConfig()
    acceptance: Annotated[ThresholdRule | TopKRule, Field(discriminator="kind")] = ThresholdRule(
        tau=0.95
    )
    stopping: StoppingConfig = StoppingConfig()
    runtime: RuntimeConfig = RuntimeConfig()


class SuiteConfig(_Strict):
    """A set of experiments run over the same seeds, each with an optional matched control."""

    name: str
    seeds: list[int] = Field(min_length=1)
    experiments: list[str]
    controls_for: list[str] = Field(default_factory=list)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            # A different acceptance rule replaces its parent: tau is meaningless to top-k.
            if "kind" in value and value["kind"] != merged[key].get("kind"):
                merged[key] = value
            else:
                merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_raw(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    return _deep_merge(_load_raw(path.parent / parent), raw) if parent else raw


def load_experiment(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_load_raw(Path(path)))


def load_suite(path: str | Path) -> tuple[SuiteConfig, dict[str, ExperimentConfig]]:
    """Load a suite and its experiments, keyed by experiment name."""
    path = Path(path)
    suite = SuiteConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    configs = [load_experiment(path.parent / rel) for rel in suite.experiments]
    by_name = {cfg.name: cfg for cfg in configs}
    if len(by_name) != len(configs):
        raise ValueError(f"Duplicate experiment names in {path}")
    unknown = set(suite.controls_for) - set(by_name)
    if unknown:
        raise ValueError(f"controls_for names unknown experiments: {sorted(unknown)}")
    return suite, by_name
