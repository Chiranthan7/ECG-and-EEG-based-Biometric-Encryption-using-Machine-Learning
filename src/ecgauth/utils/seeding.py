"""Reproducible random-number handling.

Every stochastic component receives a ``numpy.random.Generator`` derived from a
master seed with ``SeedSequence`` so that independent streams never overlap and a
run is fully determined by its configuration.
"""

from __future__ import annotations

import hashlib

import numpy as np


def rng_from(seed: int | np.random.SeedSequence | np.random.Generator | None) -> np.random.Generator:
    """Return a Generator from a seed, SeedSequence or existing Generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def stable_int(*parts: object) -> int:
    """Deterministic 32-bit integer from arbitrary parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:4], "little")


def child_rng(master_seed: int, *keys: object) -> np.random.Generator:
    """Independent stream for (master_seed, *keys), e.g. (seed, 'subject', 7, 'session', 2)."""
    return np.random.default_rng(np.random.SeedSequence([master_seed, stable_int(*keys)]))
