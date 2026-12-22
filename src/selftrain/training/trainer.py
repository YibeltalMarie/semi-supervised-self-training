"""Ordinary supervised training. ``Trainer.fit`` is the only place weights change."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor

from selftrain.config import ModelConfig, TrainConfig
from selftrain.data.raw import DatasetInfo
from selftrain.data.splits import LabelledSet
from selftrain.models.networks import Classifier, build_model
from selftrain.seeding import derive_seed


class Trainer:
    """Builds and trains models from scratch.

    ``fit`` always starts from a fresh random initialisation: a model that continued from
    the previous round would carry forward the errors it had already memorised.
    """

    def __init__(
        self, model_cfg: ModelConfig, cfg: TrainConfig, info: DatasetInfo, device: torch.device
    ) -> None:
        self.model_cfg = model_cfg
        self.cfg = cfg
        self.info = info
        self.device = device

    def fit(
        self, data: LabelledSet, init_seed: int, model_cfg: ModelConfig | None = None
    ) -> Classifier:
        """Train a new model on ``data`` with a fixed number of optimisation steps."""
        if len(data) == 0:
            raise ValueError("Cannot train on an empty set")
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(init_seed)  # initial weights and dropout masks
            model = build_model(model_cfg or self.model_cfg, self.info).to(self.device)
            images = data.images.to(self.device)
            labels = data.labels.to(self.device)
            optimiser = torch.optim.AdamW(
                model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
            )
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, self.cfg.steps)
            model.train()
            for batch in self._batches(len(data), derive_seed(init_seed, "batches")):
                batch = batch.to(self.device)
                optimiser.zero_grad(set_to_none=True)
                F.cross_entropy(model(images[batch]), labels[batch]).backward()
                optimiser.step()
                schedule.step()
        return model.eval()

    def _batches(self, size: int, seed: int) -> Iterator[Tensor]:
        """Yield ``steps`` full batches from successive shuffles of the training set."""
        gen = torch.Generator().manual_seed(seed)
        queue = torch.empty(0, dtype=torch.long)
        for _ in range(self.cfg.steps):
            while len(queue) < self.cfg.batch_size:
                queue = torch.cat([queue, torch.randperm(size, generator=gen)])
            batch, queue = queue[: self.cfg.batch_size], queue[self.cfg.batch_size :]
            yield batch


@torch.inference_mode()
def predict_probs(model: Classifier, images: Tensor, batch_size: int = 1000) -> Tensor:
    """Softmax probabilities on CPU in float64.

    An over-fitted network saturates: in float32 thousands of examples share a probability
    of exactly 1.0 and a top-k filter could no longer rank them.
    """
    device = next(model.parameters()).device
    return torch.cat(
        [model(b.to(device)).double().softmax(dim=1).cpu() for b in images.split(batch_size)]
    )


@torch.inference_mode()
def embed(model: Classifier, images: Tensor, batch_size: int = 1000) -> Tensor:
    device = next(model.parameters()).device
    return torch.cat([model.embed(b.to(device)).cpu() for b in images.split(batch_size)])
