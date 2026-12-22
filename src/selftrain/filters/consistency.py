"""Augmentation consistency: does the label survive small changes to the image?"""

from __future__ import annotations

import torch
from torch import Tensor

from selftrain.filters.base import Filter, FilterContext, Proposals
from selftrain.models.networks import Classifier
from selftrain.seeding import generator
from selftrain.training.trainer import predict_probs


def augment(images: Tensor, gen: torch.Generator, max_shift: int = 3, erase: int = 8) -> Tensor:
    """Random shift, horizontal flip and a square erased patch, drawn per image."""
    n, _, height, width = images.shape
    dy = torch.randint(-max_shift, max_shift + 1, (n, 1), generator=gen)
    dx = torch.randint(-max_shift, max_shift + 1, (n, 1), generator=gen)
    flip = torch.rand(n, 1, generator=gen) < 0.5
    rows = torch.arange(height) + dy
    cols = torch.arange(width).expand(n, width)
    cols = torch.where(flip, width - 1 - cols, cols) + dx
    visible = ((rows >= 0) & (rows < height))[:, :, None] & ((cols >= 0) & (cols < width))[:, None]
    out = images[
        torch.arange(n)[:, None, None],
        :,
        rows.clamp(0, height - 1)[:, :, None],
        cols.clamp(0, width - 1)[:, None, :],
    ].permute(0, 3, 1, 2)

    top = torch.randint(0, height - erase + 1, (n, 1), generator=gen)
    left = torch.randint(0, width - erase + 1, (n, 1), generator=gen)
    r, c = torch.arange(height), torch.arange(width)
    patch = ((r >= top) & (r < top + erase))[:, :, None] & ((c >= left) & (c < left + erase))[
        :, None
    ]
    return out * (visible & ~patch)[:, None]


class ConsistencyFilter(Filter):
    """Mean probability of the proposed label over ``views`` augmented copies.

    Models are trained *without* augmentation, so these invariances ("a shifted boot is
    still a boot") are knowledge that the generator does not have.
    """

    def __init__(self, ctx: FilterContext, views: int = 4) -> None:
        super().__init__(ctx)
        self.views = views
        self._gen = generator(ctx.seed, "consistency-filter")

    def score(self, model: Classifier, images: Tensor, proposals: Proposals) -> Tensor:
        batch = self.ctx.trainer.cfg.eval_batch_size
        support = torch.zeros(len(images), dtype=torch.float64)
        for _ in range(self.views):
            for start in range(0, len(images), batch):
                chunk = slice(start, start + batch)
                probs = predict_probs(model, augment(images[chunk], self._gen), batch)
                support[chunk] += probs.gather(1, proposals.labels[chunk, None]).squeeze(1)
        return support / self.views
