"""Deterministic seed derivation: every random component uses a seed derived from 20261007."""

from __future__ import annotations

import hashlib
import random

import numpy as np

from eiipblind.constants import GLOBAL_SEED


def derive_seed(base: int, *labels: str) -> int:
    """Derive a reproducible 32-bit seed from ``base`` and string labels.

    The seed is the first 8 bytes of SHA256 of ``f"{base}|{'|'.join(labels)}"`` read as a big-endian
    integer, reduced modulo 2**32.
    """
    digest = hashlib.sha256(f"{base}|{'|'.join(labels)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def set_global_seed(seed: int = GLOBAL_SEED) -> None:
    """Seed Python's random generator and NumPy's legacy global generator."""
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be in [0, 2**32), got {seed}")
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global state seeded for third-party code


def rng(*labels: str, base: int = GLOBAL_SEED) -> np.random.Generator:
    """Return a NumPy ``Generator`` seeded with ``derive_seed(base, *labels)``."""
    return np.random.default_rng(derive_seed(base, *labels))
