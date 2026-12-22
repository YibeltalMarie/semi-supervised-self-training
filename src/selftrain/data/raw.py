"""Raw dataset access.

Images and labels are read by *separate* functions so that access to labels is explicit
and checkable. ``read_labels`` may be used in exactly two places: ``data/splits.py`` (to
draw the labelled seed) and ``measurement/oracle.py``. ``selftrain check-quarantine``
enforces this.
"""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor

Part = Literal["train", "test"]


@dataclass(frozen=True)
class DatasetInfo:
    num_classes: int
    shape: tuple[int, int, int]
    mean: float
    std: float
    class_names: tuple[str, ...]


_INFO = {
    "fashion_mnist": DatasetInfo(
        num_classes=10,
        shape=(1, 28, 28),
        mean=0.2860,
        std=0.3530,
        class_names=(
            "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
        ),
    ),
    "synthetic": DatasetInfo(
        num_classes=10,
        shape=(1, 28, 28),
        mean=0.5,
        std=0.3,
        class_names=tuple(f"class {i}" for i in range(10)),
    ),
}  # fmt: skip

_FASHION_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
)
# fmt: off
_FASHION_SHA256 = {
    "train-images-idx3-ubyte.gz":
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz":
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz":
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz":
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}
# fmt: on


def dataset_info(name: str) -> DatasetInfo:
    return _INFO[name]


def read_images(name: str, root: str | Path, part: Part) -> Tensor:
    """Return ``uint8`` images with shape ``(N, C, H, W)``."""
    if name == "synthetic":
        return _synthetic(part)[0]
    prefix = "train" if part == "train" else "t10k"
    array = _read_idx(_fetch(root, f"{prefix}-images-idx3-ubyte.gz"))
    return torch.from_numpy(array).unsqueeze(1)


def read_labels(name: str, root: str | Path, part: Part) -> Tensor:
    """Return ``int64`` labels. QUARANTINED: see the module docstring."""
    if name == "synthetic":
        return _synthetic(part)[1]
    prefix = "train" if part == "train" else "t10k"
    return torch.from_numpy(_read_idx(_fetch(root, f"{prefix}-labels-idx1-ubyte.gz"))).long()


def download(name: str, root: str | Path) -> None:
    if name == "fashion_mnist":
        for filename in _FASHION_SHA256:
            _fetch(root, filename)


def _fetch(root: str | Path, filename: str) -> Path:
    """Download once, verify the checksum, and never leave a partial file behind."""
    path = Path(root) / "fashion-mnist" / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(_FASHION_URL + filename, timeout=60) as response:
            payload = response.read()
        _verify(payload, filename)
        partial = path.with_suffix(".part")
        partial.write_bytes(payload)
        partial.replace(path)
    return path


def _verify(payload: bytes, filename: str) -> None:
    if hashlib.sha256(payload).hexdigest() != _FASHION_SHA256[filename]:
        raise RuntimeError(f"Checksum mismatch for {filename}")


def _read_idx(path: Path) -> np.ndarray:
    compressed = path.read_bytes()
    _verify(compressed, path.name)
    payload = gzip.decompress(compressed)
    ndim = payload[3]
    shape = np.frombuffer(payload, dtype=">i4", count=ndim, offset=4)
    return np.frombuffer(payload, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape).copy()


def _synthetic(part: Part) -> tuple[Tensor, Tensor]:
    """Noisy class templates: a fast, offline stand-in used by tests and the smoke suite."""
    count = 2000 if part == "train" else 500
    templates = torch.rand(10, 1, 7, 7, generator=torch.Generator().manual_seed(1234))
    templates = torch.nn.functional.interpolate(templates, size=(28, 28), mode="nearest")
    gen = torch.Generator().manual_seed(1 if part == "train" else 2)
    labels = torch.randint(0, 10, (count,), generator=gen)
    noise = torch.randn(count, 1, 28, 28, generator=gen)
    images = (0.4 * templates[labels] + 0.3 + 0.45 * noise).clamp(0, 1)
    return (images * 255).to(torch.uint8), labels
