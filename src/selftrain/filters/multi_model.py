"""Filters that ask a second model: ensemble agreement and co-training."""

from __future__ import annotations

from torch import Tensor

from selftrain.config import ModelConfig
from selftrain.data.splits import LabelledSet
from selftrain.filters.base import Filter, FilterContext, Proposals
from selftrain.models.networks import Classifier
from selftrain.seeding import derive_seed, generator
from selftrain.training.trainer import predict_probs


def support_for(probs: Tensor, labels: Tensor) -> Tensor:
    """Probability that a model gives to someone else's proposed labels."""
    return probs.gather(1, labels[:, None]).squeeze(1)


class EnsembleFilter(Filter):
    """Mean support for the proposed label over the generator and ``extra`` siblings.

    Siblings share the generator's training set and architecture and differ only in their
    random initialisation and batch order.
    """

    def __init__(self, ctx: FilterContext, extra: int = 2) -> None:
        super().__init__(ctx)
        self.extra = extra
        self._siblings: list[Classifier] = []

    def prepare(self, round_index: int, model: Classifier, training_set: LabelledSet) -> None:
        self._siblings = [
            self.ctx.trainer.fit(
                training_set, derive_seed(self.ctx.seed, "ensemble", round_index, member)
            )
            for member in range(self.extra)
        ]

    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        batch = self.ctx.trainer.cfg.eval_batch_size
        total = support_for(proposals.probs, proposals.labels)
        for sibling in self._siblings:
            total = total + support_for(predict_probs(sibling, images, batch), proposals.labels)
        return total / (1 + self.extra)


class CoTrainingFilter(Filter):
    """Two differently structured models filter each other's pseudo-labels.

    The peer (an MLP) scores the generator's labels; the generator scores the peer's. Each
    model retrains on its *own* labels that the *other* one trusted.
    """

    def __init__(self, ctx: FilterContext, hidden: int = 256) -> None:
        super().__init__(ctx)
        self._peer_cfg = ModelConfig(
            arch="mlp", hidden=hidden, dropout=ctx.trainer.model_cfg.dropout
        )
        self._peer = self._fit_peer(ctx.split.labelled, round_index=0)
        self._peer_probs: Tensor | None = None

    def _fit_peer(self, data: LabelledSet, round_index: int) -> Classifier:
        seed = derive_seed(self.ctx.seed, "peer", round_index)
        return self.ctx.trainer.fit(data, seed, self._peer_cfg)

    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        self._peer_probs = predict_probs(self._peer, images, self.ctx.trainer.cfg.eval_batch_size)
        return support_for(self._peer_probs, proposals.labels)

    def after_commit(self, round_index: int, proposals: Proposals) -> None:
        assert self._peer_probs is not None, "score() must run before after_commit()"
        peer = Proposals.from_probs(self._peer_probs)
        accepted = self.ctx.acceptance.select(
            support_for(proposals.probs, peer.labels),
            generator(self.ctx.seed, "peer-ties", round_index),
        )
        pseudo = LabelledSet(self.ctx.split.pool_images[accepted], peer.labels[accepted])
        self._peer = self._fit_peer(self.ctx.split.labelled + pseudo, round_index)
