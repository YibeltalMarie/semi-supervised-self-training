"""Small classifiers, always randomly initialised (constraint C-2)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from selftrain.config import ModelConfig
from selftrain.data.raw import DatasetInfo


class Classifier(nn.Module):
    """Normalises ``uint8`` input, embeds it, and applies a linear head."""

    def __init__(self, body: nn.Module, hidden: int, dropout: float, info: DatasetInfo) -> None:
        super().__init__()
        self.body = body
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, info.num_classes)
        self.mean, self.std = info.mean, info.std

    def embed(self, images: Tensor) -> Tensor:
        return self.body((images.float() / 255.0 - self.mean) / self.std)

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.dropout(self.embed(images)))


def build_model(cfg: ModelConfig, info: DatasetInfo) -> Classifier:
    channels, height, width = info.shape
    if cfg.arch == "mlp":
        body: nn.Module = nn.Sequential(
            nn.Flatten(), nn.Linear(channels * height * width, cfg.hidden), nn.ReLU()
        )
    else:
        w = cfg.width
        body = nn.Sequential(
            nn.Conv2d(channels, w, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(),
            nn.Conv2d(w, 2 * w, 3, padding=1, bias=False),
            nn.BatchNorm2d(2 * w),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(2 * w * (height // 4) * (width // 4), cfg.hidden),
            nn.ReLU(),
        )
    return Classifier(body, cfg.hidden, cfg.dropout, info)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)
