"""Label-free stopping rule (R-STP-1, C-9)."""

from __future__ import annotations

from selftrain.config import StoppingConfig
from selftrain.loop.signals import Signals


class StagnationRule:
    """Signal a stop when round-to-round prediction agreement stops improving.

    Agreement rises while the model is still changing its mind about the pool. Once it has
    not beaten its best value by ``min_improvement`` for ``patience`` rounds in a row,
    another round only relabels the pool with the same opinions.
    """

    def __init__(self, cfg: StoppingConfig) -> None:
        self.cfg = cfg
        self._best = float("-inf")
        self._stale = 0

    def update(self, signals: Signals) -> bool:
        agreement = signals.prediction_agreement
        if agreement is None:
            return False
        if agreement > self._best + self.cfg.min_improvement:
            self._best, self._stale = agreement, 0
        else:
            self._stale += 1
        return self._stale >= self.cfg.patience
