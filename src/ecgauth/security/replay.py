"""Detection of *enrollment-data replay* (re-submitting the enrollment recording).

Scope and limits
----------------
A fresh recording of the same person is never sample-identical to the enrollment
recording: heartbeat morphology and EEG background vary from beat to beat and second to
second. Re-submitting the enrollment file (or a copy of it) therefore produces probe
features that are near-identical to stored enrollment features. This detector flags that
case using (1) the SHA-256 of the submitted file and (2) the maximum similarity between
probe samples and the stored enrollment samples.

It does **not** detect replay of any *other* recording of the victim (e.g. one captured
by an attacker): from an offline file there is no way to prove that a living person is
connected to a sensor right now. That requires live acquisition with challenge-response
or presentation-attack detection hardware, which this research prototype does not have.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


def file_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class ReplayFingerprint:
    file_digests: list[str]
    samples: np.ndarray          # enrollment samples in a modality-specific representation (rows)

    def to_dict(self) -> dict:
        return {"file_digests": self.file_digests, "samples": self.samples.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> ReplayFingerprint:
        return cls(list(d["file_digests"]), np.asarray(d["samples"], dtype=np.float64))


def _rowcorr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a = A - A.mean(axis=1, keepdims=True)
    b = B - B.mean(axis=1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    return a @ b.T


@dataclass
class ReplayCheck:
    flagged: bool
    reason: str
    max_similarity: float
    matched_fraction: float


def check(fp: ReplayFingerprint, digest: str, probe_samples: np.ndarray, sim_threshold: float = 0.9995,
          min_fraction: float = 0.5) -> ReplayCheck:
    """Flag if the file is byte-identical to an enrollment file, or if at least ``min_fraction`` of
    probe samples match some enrollment sample with correlation >= ``sim_threshold``."""
    if digest in fp.file_digests:
        return ReplayCheck(True, "identical to the enrollment file", 1.0, 1.0)
    if len(probe_samples) == 0 or len(fp.samples) == 0:
        return ReplayCheck(False, "no samples", 0.0, 0.0)
    best = _rowcorr(np.asarray(probe_samples, float), fp.samples).max(axis=1)
    frac = float(np.mean(best >= sim_threshold))
    flagged = frac >= min_fraction
    return ReplayCheck(flagged, "probe samples are near-identical to enrollment samples" if flagged else "not a replay of enrollment data",
                       float(best.max()), frac)
