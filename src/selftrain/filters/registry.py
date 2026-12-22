"""Name-to-filter mapping used by configuration files."""

from __future__ import annotations

from selftrain.config import FilterConfig
from selftrain.filters.base import Filter, FilterContext
from selftrain.filters.consistency import ConsistencyFilter
from selftrain.filters.learned import LearnedFilter
from selftrain.filters.multi_model import CoTrainingFilter, EnsembleFilter
from selftrain.filters.softmax import ConfidenceFilter, EntropyFilter, MarginFilter, RandomFilter

FILTERS: dict[str, type[Filter]] = {
    "confidence": ConfidenceFilter,
    "margin": MarginFilter,
    "entropy": EntropyFilter,
    "consistency": ConsistencyFilter,
    "ensemble": EnsembleFilter,
    "learned": LearnedFilter,
    "cotraining": CoTrainingFilter,
    "random": RandomFilter,
}


def build_filter(cfg: FilterConfig, ctx: FilterContext) -> Filter:
    return FILTERS[cfg.name](ctx, **cfg.params)
