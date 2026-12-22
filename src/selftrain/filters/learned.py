"""Learned verifier: a small model that predicts whether a prediction is correct.

It is trained only on the labelled seed. Cross-validation supplies honest examples: a
classifier fitted on four fifths of the seed is right or wrong on the remaining fifth, and
a logistic regression learns to tell the two apart from five label-free features.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from selftrain.data.splits import LabelledSet
from selftrain.filters.base import Filter, FilterContext, Proposals
from selftrain.filters.softmax import entropy, margin
from selftrain.models.networks import Classifier
from selftrain.seeding import derive_seed, generator
from selftrain.training.trainer import embed, predict_probs


def verifier_features(
    model: Classifier, images: Tensor, proposals: Proposals, anchors: LabelledSet, batch: int
) -> Tensor:
    """Softmax shape plus distance to the *real* labelled examples in embedding space."""
    centroids = embed(model, anchors.images, batch).double()
    classes = proposals.probs.shape[1]
    onehot = F.one_hot(anchors.labels, classes).double()
    centroids = F.normalize(onehot.T @ centroids, dim=1)
    similarity = F.normalize(embed(model, images, batch).double(), dim=1) @ centroids.T
    own = similarity.gather(1, proposals.labels[:, None]).squeeze(1)
    others = similarity.scatter(1, proposals.labels[:, None], -torch.inf).max(dim=1).values
    logit = torch.logit(proposals.confidence, eps=1e-12)
    return torch.stack(
        [logit, margin(proposals.probs), entropy(proposals.probs), own, own - others], dim=1
    )


class LogisticRegression:
    """L2-regularised logistic regression on standardised features (convex, LBFGS)."""

    def __init__(self, features: Tensor, targets: Tensor, l2: float) -> None:
        self.mean = features.mean(dim=0)
        self.std = features.std(dim=0).clamp_min(1e-8)
        x, y = self._standardise(features), targets.double()
        self.weight = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
        self.bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
        optimiser = torch.optim.LBFGS(
            [self.weight, self.bias], max_iter=200, line_search_fn="strong_wolfe"
        )

        def closure() -> Tensor:
            optimiser.zero_grad()
            loss = F.binary_cross_entropy_with_logits(x @ self.weight + self.bias, y)
            loss = loss + l2 * self.weight.square().sum()
            loss.backward()
            return loss

        optimiser.step(closure)

    def _standardise(self, features: Tensor) -> Tensor:
        return (features - self.mean) / self.std

    @torch.no_grad()
    def decision(self, features: Tensor) -> Tensor:
        """Log-odds of being correct (not squashed, so the ranking keeps full precision)."""
        return self._standardise(features) @ self.weight + self.bias


class LearnedFilter(Filter):
    def __init__(self, ctx: FilterContext, folds: int = 5, l2: float = 0.01) -> None:
        super().__init__(ctx)
        seed_set, trainer = ctx.split.labelled, ctx.trainer
        batch = trainer.cfg.eval_batch_size
        fold_of = torch.randperm(len(seed_set), generator=generator(ctx.seed, "folds")) % folds
        features, correct = [], []
        for fold in range(folds):
            held_out = fold_of == fold
            fit = LabelledSet(seed_set.images[~held_out], seed_set.labels[~held_out])
            model = trainer.fit(fit, derive_seed(ctx.seed, "verifier", fold))
            images = seed_set.images[held_out]
            proposals = Proposals.from_probs(predict_probs(model, images, batch))
            features.append(verifier_features(model, images, proposals, fit, batch))
            correct.append(proposals.labels == seed_set.labels[held_out])
        self.verifier = LogisticRegression(torch.cat(features), torch.cat(correct), l2)

    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        batch = self.ctx.trainer.cfg.eval_batch_size
        return self.verifier.decision(
            verifier_features(model, images, proposals, self.ctx.split.labelled, batch)
        )
