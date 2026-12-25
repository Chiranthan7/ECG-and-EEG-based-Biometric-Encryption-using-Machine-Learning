"""EEG preprocessing, epoching and epoch-quality assessment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


def preprocess(x: np.ndarray, fs: float, mains_hz: float | None = 50.0, band: tuple[float, float] = (1.0, 45.0)) -> np.ndarray:
    """Notch + zero-phase band-pass, per channel. x: (C, N) in uV."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("EEG must be a 2-D array (channels, samples)")
    if x.shape[1] < 2 * fs:
        raise ValueError(f"EEG recording too short ({x.shape[1] / fs:.1f} s); need at least 2 s")
    if mains_hz and mains_hz < fs / 2:
        b, a = iirnotch(mains_hz, 30, fs=fs)
        x = filtfilt(b, a, x, axis=1)
    hi = min(band[1], 0.45 * fs)
    b, a = butter(4, [band[0], hi], btype="bandpass", fs=fs)
    return filtfilt(b, a, x, axis=1)


@dataclass
class Epochs:
    data: np.ndarray        # (n_epochs, C, n_samples)
    clean: np.ndarray       # bool: passes amplitude/flatness checks
    fs: float
    ch_names: list[str]

    def __len__(self) -> int:
        return len(self.data)


def epoch(x: np.ndarray, fs: float, ch_names: list[str], epoch_s: float = 4.0,
          z_max: float = 6.0, abs_max_uv: float = 500.0, min_std_uv: float = 0.5) -> Epochs:
    """Non-overlapping epochs with an artefact flag relative to each channel's own scale.

    Robust channel scale s_c = 1.4826 * MAD over the whole recording. An epoch is *not
    clean* if any channel exceeds ``z_max`` * s_c (blinks, pops, EMG bursts) or
    ``abs_max_uv``, or is flat (std below ``min_std_uv``, lead off). A fixed absolute
    threshold is avoided because resting EEG amplitude differs several-fold between people.
    """
    n = int(round(epoch_s * fs))
    k = x.shape[1] // n
    if k == 0:
        raise ValueError(f"recording shorter than one {epoch_s:.0f}-s epoch")
    scale = 1.4826 * np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1)
    ep = x[:, : k * n].reshape(x.shape[0], k, n).transpose(1, 0, 2)
    peak = np.abs(ep).max(axis=2)
    std = ep.std(axis=2)
    clean = (peak <= z_max * np.maximum(scale, 1e-6)[None, :]).all(axis=1) & (peak.max(axis=1) <= abs_max_uv) \
        & (std.min(axis=1) >= min_std_uv)
    return Epochs(ep, clean, fs, list(ch_names))


def quality_report(ep: Epochs) -> dict:
    return {"epochs": len(ep), "clean_epochs": int(ep.clean.sum()),
            "clean_fraction": float(ep.clean.mean()) if len(ep) else 0.0,
            "median_rms_uv": float(np.median(np.sqrt(np.mean(ep.data**2, axis=2)))) if len(ep) else 0.0}
