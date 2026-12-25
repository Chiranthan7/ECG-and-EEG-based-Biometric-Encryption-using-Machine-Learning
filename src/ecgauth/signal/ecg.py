"""ECG preprocessing, R-peak detection, beat segmentation and signal-quality assessment.

Pipeline (all zero-phase, so fiducial timing is not shifted):

1. 50 Hz notch (ECG-ID was recorded on a 50 Hz mains grid).
2. Baseline-wander removal with a 0.5 Hz high-pass, then 40 Hz low-pass.
3. R-peak detection: Pan-Tompkins-style energy envelope (5-15 Hz band, squared
   derivative, 120 ms moving integration), adaptive threshold, 250 ms refractory
   period, then refinement to the true extremum of the preprocessed signal.
4. Beat windows of 0.25 s before / 0.45 s after the R-peak (P wave to end of T wave).
5. Beat-level quality: correlation with the record's median beat and RR plausibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, iirnotch

PRE_S = 0.25
POST_S = 0.45


def preprocess(sig: np.ndarray, fs: float, mains_hz: float | None = 50.0,
               hp_hz: float = 0.5, lp_hz: float = 40.0) -> np.ndarray:
    """Notch + band-pass filter a raw ECG lead (mV in, mV out)."""
    x = np.asarray(sig, dtype=np.float64)
    if x.ndim != 1 or len(x) < int(fs):
        raise ValueError("ECG signal must be 1-D and at least 1 s long")
    x = x - np.median(x)
    if mains_hz and mains_hz < fs / 2:
        b, a = iirnotch(mains_hz, Q=30, fs=fs)
        x = filtfilt(b, a, x)
    b, a = butter(2, hp_hz, btype="highpass", fs=fs)
    x = filtfilt(b, a, x)
    b, a = butter(4, lp_hz, btype="lowpass", fs=fs)
    return filtfilt(b, a, x)


def _polarity(x: np.ndarray, centres: np.ndarray | None = None, fs: float = 500.0) -> float:
    """+1 if R waves point up, -1 if the lead is inverted.

    With QRS ``centres`` the decision is a per-beat vote (robust to isolated spikes);
    without them it falls back to comparing extreme percentiles of the whole record.
    """
    if centres is not None and len(centres):
        half = int(0.06 * fs)
        up = [x[max(0, c - half): c + half + 1].max() for c in centres]
        down = [-x[max(0, c - half): c + half + 1].min() for c in centres]
        return 1.0 if np.median(up) >= np.median(down) else -1.0
    return 1.0 if np.percentile(x, 99.5) >= -np.percentile(x, 0.5) else -1.0


def _energy_envelope(x: np.ndarray, fs: float) -> np.ndarray:
    b, a = butter(2, [5.0, 15.0], btype="bandpass", fs=fs)
    energy = np.gradient(filtfilt(b, a, x)) ** 2
    win = max(1, int(0.12 * fs))
    return np.convolve(energy, np.ones(win) / win, mode="same")


def _local_threshold(env: np.ndarray, fs: float, window_s: float = 4.0, frac: float = 0.3) -> np.ndarray:
    """Threshold that follows slow amplitude changes: frac x 98th percentile in a sliding window,
    floored at 10% of the median local level so flat segments do not produce noise detections."""
    step, half = int(fs), int(window_s * fs / 2)
    centres = np.arange(0, len(env), step)
    local = np.array([np.percentile(env[max(0, c - half): c + half], 98) for c in centres])
    thr = np.interp(np.arange(len(env)), centres, local)
    return frac * np.maximum(thr, 0.1 * np.median(local))


def artefact_mask(x: np.ndarray, fs: float, factor: float = 6.0) -> np.ndarray:
    """True where a preprocessed ECG has implausibly large excursions (movement, saturation).

    Reference level = median of 1-s rolling peak amplitudes; samples within 0.5 s of an
    excursion above ``factor`` x that level are masked.
    """
    w = int(fs)
    n = len(x)
    peaks = np.array([np.abs(x[i:i + w]).max() for i in range(0, max(1, n - w + 1), w // 2)])
    ref = np.median(peaks) if len(peaks) else 0.0
    bad = np.abs(x) > factor * max(ref, 1e-6)
    if bad.any():
        bad = np.convolve(bad.astype(float), np.ones(w), mode="same") > 0
    return bad


def detect_r_peaks(x: np.ndarray, fs: float, refractory_s: float = 0.25) -> np.ndarray:
    """R-peak sample indices of a *preprocessed* ECG (see :func:`preprocess`).

    Pan-Tompkins-style: energy envelope with a sliding adaptive threshold, T-wave
    rejection (a candidate within 360 ms of the previous beat with less than half its
    energy is discarded), search-back for beats missed in long RR gaps, and refinement
    to the R extremum with polarity decided by a per-beat vote.
    """
    env = _energy_envelope(x, fs)
    env[artefact_mask(x, fs)] = 0.0
    thr = _local_threshold(env, fs)
    cand, props = find_peaks(env, height=thr, distance=int(refractory_s * fs))
    heights = props["peak_heights"]
    kept: list[int] = []
    for c, h in zip(cand, heights, strict=True):
        if kept and c - kept[-1] < 0.36 * fs and h < 0.5 * env[kept[-1]]:
            continue  # probably a T wave
        kept.append(int(c))
    # search-back: look for a missed beat in gaps longer than 1.66 x the median RR
    if len(kept) >= 3:
        rr = np.median(np.diff(kept))
        extra = []
        for a, b in zip(kept[:-1], kept[1:], strict=True):
            if b - a > 1.66 * rr:
                lo, hi = a + int(refractory_s * fs), b - int(refractory_s * fs)
                if hi > lo:
                    seg = env[lo:hi]
                    i = int(np.argmax(seg))
                    if seg[i] > 0.5 * thr[lo + i]:
                        extra.append(lo + i)
        kept = sorted(kept + extra)
    centres = np.asarray(kept, dtype=int)
    sign = _polarity(x, centres, fs)
    half = int(0.06 * fs)
    peaks = [max(0, c - half) + int(np.argmax(sign * x[max(0, c - half): c + half + 1])) for c in centres]
    keep: list[int] = []
    for p in sorted(set(peaks)):  # merge refinements that collapsed onto a neighbour
        if keep and p - keep[-1] < refractory_s * fs:
            if sign * x[p] > sign * x[keep[-1]]:
                keep[-1] = p
        else:
            keep.append(p)
    return np.asarray(keep, dtype=int)


@dataclass
class Beats:
    """Segmented beats of one record (rows aligned)."""

    waves: np.ndarray        # (n, pre+post) preprocessed mV
    r_index: np.ndarray      # R-peak sample index in the record
    rr_prev: np.ndarray      # seconds (NaN at the first beat)
    rr_next: np.ndarray      # seconds (NaN at the last beat)
    quality: np.ndarray      # correlation with the record's median beat
    accepted: np.ndarray     # bool mask after quality control
    fs: float
    pre: int

    def __len__(self) -> int:
        return len(self.waves)

    def select(self, mask: np.ndarray) -> Beats:
        return Beats(self.waves[mask], self.r_index[mask], self.rr_prev[mask], self.rr_next[mask],
                     self.quality[mask], self.accepted[mask], self.fs, self.pre)

    @property
    def good(self) -> Beats:
        return self.select(self.accepted)


def segment_beats(x: np.ndarray, peaks: np.ndarray, fs: float, pre_s: float = PRE_S, post_s: float = POST_S,
                  min_corr: float = 0.80, rr_range: tuple[float, float] = (0.30, 2.0)) -> Beats:
    """Cut fixed windows around R-peaks and flag low-quality beats.

    A beat is rejected if it is incomplete at the record edges (dropped), if its
    correlation with the median beat is below ``min_corr`` (noise, ectopy, mis-detection),
    or if either adjacent RR interval is physiologically implausible.
    """
    pre, post = int(round(pre_s * fs)), int(round(post_s * fs))
    peaks = np.asarray(peaks, dtype=int)
    idx = [i for i, p in enumerate(peaks) if p - pre >= 0 and p + post <= len(x)]
    if not idx:
        empty = np.zeros((0, pre + post))
        z = np.zeros(0)
        return Beats(empty, z.astype(int), z, z, z, z.astype(bool), fs, pre)
    waves = np.stack([x[peaks[i] - pre: peaks[i] + post] for i in idx])
    rr_prev = np.array([(peaks[i] - peaks[i - 1]) / fs if i > 0 else np.nan for i in idx])
    rr_next = np.array([(peaks[i + 1] - peaks[i]) / fs if i + 1 < len(peaks) else np.nan for i in idx])
    med = np.median(waves, axis=0)
    quality = np.array([_corr(w, med) for w in waves])
    lo, hi = rr_range
    rr_ok = np.array([all(np.isnan(v) or lo <= v <= hi for v in (a, b)) for a, b in zip(rr_prev, rr_next, strict=True)])
    accepted = (quality >= min_corr) & rr_ok
    return Beats(waves, peaks[idx], rr_prev, rr_next, quality, accepted, fs, pre)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else 0.0


@dataclass
class QualityReport:
    beats_detected: int
    beats_accepted: int
    acceptance_rate: float
    mean_template_corr: float
    heart_rate_bpm: float
    snr_db: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def quality_report(x: np.ndarray, beats: Beats) -> QualityReport:
    """Record-level signal-quality summary shown to users and used to gate decisions.

    SNR is estimated as power of the median beat vs. power of the residual of accepted
    beats around it (a beat-synchronous estimate that needs no clean reference).
    """
    n = len(beats)
    good = beats.good
    if len(good) >= 2:
        med = np.median(good.waves, axis=0)
        resid = good.waves - med
        snr = 10 * np.log10(np.mean(med**2) / max(np.mean(resid**2), 1e-12))
        rr = np.concatenate([good.rr_prev, good.rr_next])
        hr = 60.0 / np.nanmedian(rr) if np.isfinite(np.nanmedian(rr)) else float("nan")
    else:
        snr, hr = float("nan"), float("nan")
    return QualityReport(n, len(good), len(good) / n if n else 0.0,
                         float(np.mean(beats.quality)) if n else 0.0, float(hr), float(snr))


def process_record(sig: np.ndarray, fs: float, **kwargs) -> tuple[np.ndarray, Beats]:
    """Raw lead -> (preprocessed signal, beats with quality flags).

    Beats whose window overlaps a flat-line (no-signal) span are rejected.
    """
    x = preprocess(sig, fs)
    flat = flat_mask(sig, fs) | artefact_mask(x, fs)
    peaks = detect_r_peaks(x, fs)
    peaks = peaks[~flat[peaks]] if len(peaks) else peaks
    beats = segment_beats(x, peaks, fs, **kwargs)
    if len(beats):
        pre = beats.pre
        post = beats.waves.shape[1] - pre
        overlaps = np.array([flat[r - pre: r + post].any() for r in beats.r_index])
        beats.accepted &= ~overlaps
    return x, beats


def flat_mask(sig: np.ndarray, fs: float, window_s: float = 0.5, min_std_mv: float = 0.005) -> np.ndarray:
    """True where the signal is flat (lead off / no signal): rolling std below ``min_std_mv``.

    Some ECG-ID records start with several seconds of zeros that still carry R-peak
    annotations; those spans are excluded from detector scoring and from beat extraction.
    """
    x = np.asarray(sig, dtype=np.float64)
    w = max(2, int(window_s * fs))
    c1 = np.convolve(x, np.ones(w) / w, mode="same")
    c2 = np.convolve(x**2, np.ones(w) / w, mode="same")
    return np.sqrt(np.maximum(c2 - c1**2, 0)) < min_std_mv


def match_peaks(detected: np.ndarray, reference: np.ndarray, fs: float, tol_s: float = 0.05) -> dict:
    """Sensitivity / positive predictive value of detected vs reference R-peaks.

    Only the span covered by the reference annotations is scored (ECG-ID annotates
    roughly the first half of each record), so unannotated beats are not counted as FP.
    """
    tol = tol_s * fs
    reference = np.asarray(reference)
    if len(reference) == 0:
        return {"tp": 0, "fn": 0, "fp": 0}
    lo, hi = reference.min() - tol, reference.max() + tol
    det = np.asarray(detected)
    det = det[(det >= lo) & (det <= hi)]
    tp = sum(np.any(np.abs(det - r) <= tol) for r in reference)
    fp = sum(not np.any(np.abs(reference - d) <= tol) for d in det)
    return {"tp": int(tp), "fn": int(len(reference) - tp), "fp": int(fp)}
