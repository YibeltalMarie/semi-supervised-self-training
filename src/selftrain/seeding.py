"""Deterministic seed derivation.

Every random choice draws from a seed derived from ``(experiment seed, purpose)``.
Changing one component (say, adding an auxiliary model to a filter) therefore never
shifts the random stream of another, which keeps comparisons between filters paired.
"""

from __future__ import annotations

import hashlib

import torch


def derive_seed(seed: int, *tags: object) -> int:
    """Return a stable 63-bit seed for ``seed`` and a purpose described by ``tags``."""
    key = ":".join(str(part) for part in (seed, *tags))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") >> 1


def generator(seed: int, *tags: object) -> torch.Generator:
    """CPU generator, so index sampling is identical whatever the training device."""
    return torch.Generator().manual_seed(derive_seed(seed, *tags))
