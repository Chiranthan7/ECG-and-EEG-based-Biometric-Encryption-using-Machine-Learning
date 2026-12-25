"""Controlled signal degradations for robustness and attack experiments.

All functions are pure (return a new array) and take an explicit RNG so that a
degraded probe is reproducible. They operate on 1-D ECG or 2-D (channels, samples) EEG.
"""

from __future__ import annotations

import numpy as np


def add_white_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise so that signal power / noise power = ``snr_db`` (per channel)."""
    x = np.asarray(x, dtype=np.float64)
    p = np.mean((x - x.mean(axis=-1, keepdims=True)) ** 2, axis=-1, keepdims=True)
    sd = np.sqrt(p / 10 ** (snr_db / 10))
    return x + sd * rng.standard_normal(x.shape)


def scale_gain(x: np.ndarray, gain: float) -> np.ndarray:
    """Multiply by a gain (electrode placement / skin contact / amplifier changes)."""
    return np.asarray(x, dtype=np.float64) * gain


def add_baseline_wander(x: np.ndarray, fs: float, amp: float, freq_hz: float = 0.3,
                        rng: np.random.Generator | None = None) -> np.ndarray:
    t = np.arange(np.asarray(x).shape[-1]) / fs
    phase = rng.uniform(0, 2 * np.pi) if rng is not None else 0.0
    return np.asarray(x, dtype=np.float64) + amp * np.sin(2 * np.pi * freq_hz * t + phase)


def add_powerline(x: np.ndarray, fs: float, amp: float, mains_hz: float = 50.0) -> np.ndarray:
    t = np.arange(np.asarray(x).shape[-1]) / fs
    return np.asarray(x, dtype=np.float64) + amp * np.sin(2 * np.pi * mains_hz * t)


def time_reverse(x: np.ndarray) -> np.ndarray:
    """Recording manipulation: reversed playback (preserves spectrum, destroys morphology order)."""
    return np.asarray(x)[..., ::-1].copy()
