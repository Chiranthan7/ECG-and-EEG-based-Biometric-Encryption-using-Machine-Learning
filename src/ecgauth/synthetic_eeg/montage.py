"""10-channel 10-20 montage used by the synthetic EEG generator.

Coordinates are approximate 2-D azimuthal projections on a unit head circle
(nose at +y). They are only used for distance-dependent volume conduction and for
locating eye and muscle artefact sources.
"""

from __future__ import annotations

import numpy as np

CHANNELS = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]

POSITIONS = {
    "Fp1": (-0.31, 0.95), "Fp2": (0.31, 0.95),
    "F3": (-0.42, 0.55), "F4": (0.42, 0.55),
    "C3": (-0.50, 0.00), "C4": (0.50, 0.00),
    "P3": (-0.42, -0.55), "P4": (0.42, -0.55),
    "O1": (-0.31, -0.95), "O2": (0.31, -0.95),
}

EYE_POSITIONS = np.array([(-0.30, 1.25), (0.30, 1.25)])

# channel names in the PhysioNet EEG Motor Movement/Imagery EDF files
EEGMMIDB_NAMES = {"Fp1": "Fp1.", "Fp2": "Fp2.", "F3": "F3..", "F4": "F4..", "C3": "C3..", "C4": "C4..",
                  "P3": "P3..", "P4": "P4..", "O1": "O1..", "O2": "O2.."}

HEMISPHERE_PAIRS = [("Fp1", "Fp2"), ("F3", "F4"), ("C3", "C4"), ("P3", "P4"), ("O1", "O2")]


def positions(channels: list[str] = CHANNELS) -> np.ndarray:
    return np.array([POSITIONS[c] for c in channels], dtype=float)


def distance_matrix(channels: list[str] = CHANNELS) -> np.ndarray:
    p = positions(channels)
    return np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))


def eye_distance(channels: list[str] = CHANNELS) -> np.ndarray:
    p = positions(channels)
    return np.min(np.sqrt(((p[:, None, :] - EYE_POSITIONS[None]) ** 2).sum(-1)), axis=1)
