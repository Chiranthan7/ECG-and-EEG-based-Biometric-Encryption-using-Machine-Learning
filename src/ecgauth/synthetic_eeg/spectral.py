"""Spectral analysis shared by calibration, validation and EEG features.

The PSD is parameterised as an aperiodic 1/f^chi component plus Gaussian oscillatory
peaks (in the spirit of the FOOOF/specparam model, Donoghue et al. 2020), fitted here
with a deliberately simple, dependency-free procedure.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}


def psd(x: np.ndarray, fs: float, seg_s: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Median-averaged Welch PSD (robust to transient artefacts). x: (..., n) -> (f, P[..., f])."""
    nper = int(seg_s * fs)
    f, p = welch(x, fs=fs, nperseg=min(nper, x.shape[-1]), noverlap=None, average="median", axis=-1)
    return f, p


def fit_aperiodic(f: np.ndarray, p: np.ndarray, fmin: float = 2.0, fmax: float = 40.0,
                  exclude: tuple[float, float] = (6.0, 14.0)) -> tuple[np.ndarray, np.ndarray]:
    """Robust log-log line fit outside the alpha/theta region.

    Returns (offset, exponent) with log10 P(f) ~ offset - exponent * log10 f, for each row of p.
    """
    m = (f >= fmin) & (f <= fmax) & ~((f >= exclude[0]) & (f <= exclude[1]))
    lf = np.log10(f[m])
    lp = np.log10(np.maximum(np.atleast_2d(p)[:, m], 1e-12))
    a = np.vstack([np.ones_like(lf), -lf]).T
    coef, *_ = np.linalg.lstsq(a, lp.T, rcond=None)
    return coef[0], coef[1]


def peak_frequency(f: np.ndarray, p: np.ndarray, band: tuple[float, float] = (7.0, 14.0)) -> np.ndarray:
    """Frequency of the largest above-aperiodic peak within ``band`` (per row)."""
    p2 = np.atleast_2d(p)
    off, chi = fit_aperiodic(f, p2)
    flat = np.log10(np.maximum(p2, 1e-12)) - (off[:, None] - chi[:, None] * np.log10(np.maximum(f, 1e-3)))
    m = (f >= band[0]) & (f <= band[1])
    return f[m][np.argmax(flat[:, m], axis=1)]


def band_excess_db(f: np.ndarray, p: np.ndarray, bands: dict = BANDS) -> dict[str, np.ndarray]:
    """Mean power above the aperiodic fit, in dB, within each band (per row)."""
    p2 = np.atleast_2d(p)
    off, chi = fit_aperiodic(f, p2)
    ap = off[:, None] - chi[:, None] * np.log10(np.maximum(f, 1e-3))
    excess = 10 * (np.log10(np.maximum(p2, 1e-12)) - ap)
    return {b: excess[:, (f >= lo) & (f < hi)].max(axis=1) for b, (lo, hi) in bands.items()}


def relative_band_power(f: np.ndarray, p: np.ndarray, bands: dict = BANDS) -> dict[str, np.ndarray]:
    p2 = np.atleast_2d(p)
    tot = p2[:, (f >= 1) & (f < 45)].sum(axis=1)
    return {b: p2[:, (f >= lo) & (f < hi)].sum(axis=1) / tot for b, (lo, hi) in bands.items()}
