"""Per-beat ECG feature sets.

Four families are provided so that the choice can be made *empirically on development
subjects* rather than assumed (see experiments/ecg_selection):

``waveform``   Amplitude-normalised (z-scored) beat, downsampled to 100 Hz (70 values).
               Classical non-fiducial representation; invariant to gain changes.
``fiducial``   Interval and amplitude-ratio features measured from P, Q, R, S, T landmarks,
               plus local RR intervals (13 values). Interpretable; ratios are gain-invariant.
``spectral``   Relative wavelet sub-band energies, relative spectral band powers, spectral
               entropy, Higuchi fractal dimension and sample entropy (12 values).
``legacy``     The 50 features of the original v1 notebook, kept as a baseline. Several are
               gain-dependent and redundant (e.g. mean frequency == spectral centroid).
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy.signal import welch
from scipy.stats import entropy as _entropy
from scipy.stats import kurtosis

from ..signal.ecg import Beats

FEATURE_SETS = ("waveform", "fiducial", "spectral", "legacy")


# ----------------------------------------------------------------------------- helpers
def _ms(fs: float, ms: float) -> int:
    return int(round(ms * fs / 1000.0))


def sample_entropy(x: np.ndarray, m: int = 2, r_ratio: float = 0.2) -> float:
    """Sample entropy (Richman & Moorman 2000) for any embedding dimension ``m``.

    Uses the same N - m template vectors for lengths m and m+1. Returns NaN when it is
    undefined (no matching template pairs), which downstream code imputes.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    r = r_ratio * np.std(x)
    if n <= m + 1 or r == 0:
        return float("nan")

    def pairs(dim: int) -> float:
        t = np.lib.stride_tricks.sliding_window_view(x[: n - m + dim - 1] if dim == m else x, dim)[: n - m]
        d = np.max(np.abs(t[:, None, :] - t[None, :, :]), axis=2) <= r
        return (d.sum() - len(t)) / 2.0

    b, a = pairs(m), pairs(m + 1)
    return float(-np.log(a / b)) if a > 0 and b > 0 else float("nan")


def approximate_entropy(x: np.ndarray, m: int = 2, r_ratio: float = 0.2) -> float:
    """Approximate entropy (Pincus 1991); used only by the legacy feature set."""
    x = np.asarray(x, dtype=np.float64)
    r = r_ratio * np.std(x)

    def phi(dim: int) -> float:
        t = np.lib.stride_tricks.sliding_window_view(x, dim)
        c = np.mean(np.max(np.abs(t[:, None] - t[None]), axis=2) <= r, axis=0)
        return float(np.mean(np.log(c)))

    return phi(m) - phi(m + 1)


def higuchi_fd(x: np.ndarray, kmax: int = 6) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    lk = []
    for k in range(1, kmax + 1):
        lm = [np.sum(np.abs(np.diff(x[m::k]))) * (n - 1) / (k * (len(x[m::k]) - 1)) / k
              for m in range(k) if len(x[m::k]) > 1]
        lk.append(np.mean(lm))
    slope, _ = np.polyfit(np.log(np.arange(1, kmax + 1)), np.log(np.maximum(lk, 1e-12)), 1)
    return float(-slope)


def _znorm(w: np.ndarray) -> np.ndarray:
    s = w.std(axis=-1, keepdims=True)
    return (w - w.mean(axis=-1, keepdims=True)) / np.where(s > 0, s, 1.0)


# ----------------------------------------------------------------------------- families
def waveform_features(beats: Beats, target_fs: float = 100.0) -> np.ndarray:
    step = max(1, int(round(beats.fs / target_fs)))
    w = _znorm(beats.waves)
    # average over each decimation block (anti-aliased downsampling)
    n = (w.shape[1] // step) * step
    if len(w) == 0:                                   # no accepted beats: empty feature matrix
        return np.zeros((0, n // step))
    return w[:, :n].reshape(len(w), -1, step).mean(axis=2)


FIDUCIAL_NAMES = ["qrs_width_s", "q_rel", "s_rel", "r_upstroke_s", "r_downstroke_s", "t_rel", "t_latency_s",
                  "p_rel", "p_latency_s", "st_rel", "t_width_s", "rr_prev_s", "rr_next_s"]


def fiducial_features(beats: Beats) -> np.ndarray:
    fs, pre = beats.fs, beats.pre
    rows = []
    for w, rp, rn in zip(beats.waves, beats.rr_prev, beats.rr_next, strict=True):
        base = np.median(w[: _ms(fs, 60)])          # isoelectric estimate before the P wave
        v = w - base
        r = v[pre] if abs(v[pre]) > 1e-6 else 1e-6
        sign = np.sign(r)
        a = sign * v / abs(r)                          # amplitude relative to R (gain-invariant)
        # QRS width at half R amplitude within +-80 ms
        lo, hi = pre - _ms(fs, 80), pre + _ms(fs, 80)
        above = np.where(a[lo:hi] >= 0.5)[0]
        qrs_w = (above[-1] - above[0] + 1) / fs if len(above) else 0.0
        q = a[pre - _ms(fs, 60): pre].min()
        s = a[pre: pre + _ms(fs, 80)].min()
        up = (pre - (lo + above[0])) / fs if len(above) else 0.0
        down = ((lo + above[-1]) - pre) / fs if len(above) else 0.0
        t_seg = a[pre + _ms(fs, 120): pre + _ms(fs, 420)]
        t_i = int(np.argmax(np.abs(t_seg)))
        t_amp = t_seg[t_i]
        t_lat = (_ms(fs, 120) + t_i) / fs
        t_half = np.where(np.abs(t_seg) >= 0.5 * abs(t_amp))[0] if abs(t_amp) > 0 else np.array([0])
        t_width = (t_half[-1] - t_half[0] + 1) / fs
        p_seg = a[pre - _ms(fs, 240): pre - _ms(fs, 70)]
        p_i = int(np.argmax(p_seg))
        p_amp, p_lat = p_seg[p_i], (_ms(fs, 240) - p_i) / fs
        st = a[pre + _ms(fs, 100)]
        rows.append([qrs_w, q, s, up, down, t_amp, t_lat, p_amp, p_lat, st, t_width, rp, rn])
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(FIDUCIAL_NAMES))


SPECTRAL_NAMES = [f"wav_rel_{b}" for b in ("A4", "D4", "D3", "D2", "D1")] + \
                 ["bp_rel_0_5", "bp_rel_5_15", "bp_rel_15_40", "spec_entropy", "higuchi_fd", "sampen", "kurtosis"]


def spectral_features(beats: Beats) -> np.ndarray:
    rows = []
    for w in beats.waves:
        coeffs = pywt.wavedec(w, "db4", level=4)
        e = np.array([np.sum(c**2) for c in coeffs])
        e_rel = e / max(e.sum(), 1e-12)
        f, p = welch(w, fs=beats.fs, nperseg=min(256, len(w)))
        tot = max(p.sum(), 1e-12)
        bands = [p[(f >= lo) & (f < hi)].sum() / tot for lo, hi in ((0, 5), (5, 15), (15, 40))]
        rows.append([*e_rel, *bands, float(_entropy(p / tot + 1e-12, base=2)), higuchi_fd(w),
                     sample_entropy(w), float(kurtosis(w))])
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(SPECTRAL_NAMES))


def legacy_features(beats: Beats) -> np.ndarray:
    """Re-implementation of the v1 notebook's 50 features (baseline only)."""
    fs, pre = beats.fs, beats.pre
    rows = []
    for w, rp, rn in zip(beats.waves, beats.rr_prev, beats.rr_next, strict=True):
        dx = np.diff(w)
        k = 10
        time_f = [w.mean(), w.std(), w.var(), np.median(w), w.max(), w.min(), np.ptp(w), np.sqrt(np.mean(w**2)),
                  np.sum(w**2), np.sum(w[:-1] * w[1:] < 0) / len(w), dx.mean(), np.sum(dx**2), w[pre],
                  (w[pre] - w[pre - k]) / k, (w[pre + k] - w[pre]) / k]
        f, p = welch(w, fs=fs, nperseg=min(256, len(w)))
        tot = max(p.sum(), 1e-12)
        cen = float(np.sum(f * p) / tot)
        med = f[min(np.searchsorted(np.cumsum(p), tot / 2), len(f) - 1)]
        freq_f = [tot, f[np.argmax(p)], p[f < 5].sum(), p[(f >= 5) & (f < 15)].sum(), p[(f >= 15) & (f < 40)].sum(),
                  cen, cen, med, float(_entropy(p / tot + 1e-12, base=2)),
                  float(np.exp(np.mean(np.log(p + 1e-12))) / (p.mean() + 1e-12))]
        wav_f = []
        for c in pywt.wavedec(w, "db4", level=4):
            e = np.sum(c**2)
            wav_f += [c.mean(), c.var(), e, float(_entropy(c**2 / (e + 1e-12) + 1e-12, base=2))]
        nl = [approximate_entropy(w), sample_entropy(w), higuchi_fd(w), rp, rn]
        rows.append(time_f + freq_f + wav_f + nl)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 50)


def extract(beats: Beats, feature_set: str) -> np.ndarray:
    """Feature matrix (n_beats, d) for one of :data:`FEATURE_SETS` or a '+'-joined combination."""
    if len(beats) == 0:
        dims = {"waveform": 70, "fiducial": len(FIDUCIAL_NAMES), "spectral": len(SPECTRAL_NAMES), "legacy": 50}
        return np.zeros((0, sum(dims[s] for s in feature_set.split("+"))))
    parts = []
    for name in feature_set.split("+"):
        fn = {"waveform": waveform_features, "fiducial": fiducial_features,
              "spectral": spectral_features, "legacy": legacy_features}.get(name)
        if fn is None:
            raise ValueError(f"unknown ECG feature set {name!r}; choose from {FEATURE_SETS}")
        parts.append(fn(beats))
    return np.hstack(parts)
