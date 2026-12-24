"""Calibrate the synthetic EEG generator from real resting-state EEG.

Reference data: PhysioNet EEG Motor Movement/Imagery database (Schalk et al. 2004,
Goldberger et al. 2000; ODC-By 1.0), baseline runs R01 (eyes open) and R02 (eyes
closed), 64 channels at 160 Hz, of which our 10-channel montage is used.

For each subject we measure the quantities that the generator controls
(aperiodic offset/exponent, individual alpha frequency, oscillatory excess per band
and channel, channel correlation vs distance) and summarise them as

* population means,
* between-subject standard deviations (-> identity strength 1.0 = real spread),
* within-recording standard deviations from two half-recordings (a lower bound on
  session-to-session variability, which this database cannot measure).

Only summary statistics are stored (``reference_stats.json``); no raw EEG is copied.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, iirnotch

from ..utils.logging import get_logger
from . import montage
from .spectral import BANDS, fit_aperiodic, peak_frequency, psd

log = get_logger(__name__)

STATES = {"eyes_open": 1, "eyes_closed": 2}
OSC_BANDS = ["theta", "alpha", "beta"]
POSTERIOR = ["P3", "P4", "O1", "O2"]


def load_reference_recording(path: str | Path) -> tuple[np.ndarray, float]:
    """10-channel (montage order) EEG in uV from an eegmmidb EDF file."""
    from wfdb.io.convert.edf import read_edf

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        rec = read_edf(str(path))
    idx = [rec.sig_name.index(montage.EEGMMIDB_NAMES[c]) for c in montage.CHANNELS]
    return rec.p_signal[:, idx].T.astype(np.float64), float(rec.fs)


def _clean(x: np.ndarray, fs: float, mains: float = 60.0) -> np.ndarray:
    b, a = iirnotch(mains, 30, fs=fs)
    x = filtfilt(b, a, x, axis=-1)
    b, a = butter(2, 1.0, btype="highpass", fs=fs)
    return filtfilt(b, a, x, axis=-1)


def measure(x: np.ndarray, fs: float) -> dict:
    """Generator-relevant quantities of one (C, n) recording."""
    f, p = psd(x, fs)
    off, chi = fit_aperiodic(f, p)
    post = [montage.CHANNELS.index(c) for c in POSTERIOR]
    iaf = float(peak_frequency(f, p[post].mean(axis=0, keepdims=True))[0])
    ap = off[:, None] - chi[:, None] * np.log10(np.maximum(f, 1e-3))
    excess = 10 * (np.log10(np.maximum(p, 1e-12)) - ap)
    osc = {b: excess[:, (f >= BANDS[b][0]) & (f < BANDS[b][1])].max(axis=1) for b in OSC_BANDS}
    b_, a_ = butter(3, [1.0, 40.0], btype="bandpass", fs=fs)
    corr = np.corrcoef(filtfilt(b_, a_, x, axis=-1))
    return {"offset": off, "exponent": chi, "iaf": iaf, "osc_db": osc, "corr": corr,
            "log_psd": np.log10(np.maximum(p.mean(axis=0), 1e-12)), "freqs": f}


def calibrate(root: str | Path, subjects: list[int] | None = None) -> dict:
    root = Path(root)
    if subjects is None:
        subjects = sorted(int(p.name[1:]) for p in root.glob("S[0-9][0-9][0-9]"))
    dist = montage.distance_matrix()
    iu = np.triu_indices(len(montage.CHANNELS), 1)
    out: dict = {"source": "PhysioNet eegmmidb 1.0.0, baseline runs R01/R02", "channels": montage.CHANNELS,
                 "subjects": len(subjects), "states": {}}
    for state, run in STATES.items():
        whole, halves = [], []
        for s in subjects:
            path = root / f"S{s:03d}" / f"S{s:03d}R{run:02d}.edf"
            if not path.exists():
                continue
            x, fs = load_reference_recording(path)
            x = _clean(x, fs)
            whole.append(measure(x, fs))
            n = x.shape[1] // 2
            halves.append((measure(x[:, :n], fs), measure(x[:, n: 2 * n], fs)))
        if not whole:
            continue

        def stack(key, items=whole):
            return np.array([m[key] for m in items])

        offset, expo, iaf = stack("offset"), stack("exponent"), stack("iaf")
        osc = {b: np.array([m["osc_db"][b] for m in whole]) for b in OSC_BANDS}

        def within_sd(fn, halves=halves):
            d = np.array([fn(h1) - fn(h2) for h1, h2 in halves])
            return np.sqrt(np.mean(d**2, axis=0) / 2.0)   # SD of a single half around the subject mean

        corr = np.array([m["corr"][iu] for m in whole]).mean(axis=0)
        (ell,), _ = curve_fit(lambda d, ell: np.exp(-d / ell), dist[iu], corr, p0=[0.5], bounds=(0.01, 10))
        st = {
            "n_subjects": len(whole), "fs": fs,
            "iaf": {"mean": float(iaf.mean()), "between_sd": float(iaf.std(ddof=1)),
                    "within_sd": float(within_sd(lambda m: m["iaf"]))},
            "exponent": {"mean": float(expo.mean()), "between_sd": float(expo.mean(axis=1).std(ddof=1)),
                         "within_sd": float(within_sd(lambda m: m["exponent"].mean())),
                         "channel_pattern": (expo.mean(axis=0) - expo.mean()).tolist()},
            "offset": {"mean": float(offset.mean()), "between_sd": float(offset.mean(axis=1).std(ddof=1)),
                       "within_sd": float(within_sd(lambda m: m["offset"].mean())),
                       "channel_pattern": (offset.mean(axis=0) - offset.mean()).tolist(),
                       "channel_between_sd": (offset - offset.mean(axis=1, keepdims=True)).std(axis=0, ddof=1).tolist()},
            "osc_db": {b: {"channel_mean": osc[b].mean(axis=0).tolist(),
                           "between_sd": float(osc[b].mean(axis=1).std(ddof=1)),
                           "channel_between_sd": (osc[b] - osc[b].mean(axis=1, keepdims=True)).std(axis=0, ddof=1).tolist(),
                           "within_sd": float(within_sd(lambda m, b=b: m["osc_db"][b].mean()))} for b in OSC_BANDS},
            "correlation": {"length_scale": float(ell), "mean_by_pair": corr.tolist(),
                            "distance_by_pair": dist[iu].tolist()},
            "psd": {"freqs": whole[0]["freqs"].tolist(),
                    "log10_median": np.median(stack("log_psd"), axis=0).tolist(),
                    "log10_q25": np.percentile(stack("log_psd"), 25, axis=0).tolist(),
                    "log10_q75": np.percentile(stack("log_psd"), 75, axis=0).tolist()},
        }
        out["states"][state] = st
        log.info("%s: %d subjects, IAF %.2f +- %.2f Hz (within %.2f), exponent %.2f, corr length %.2f",
                 state, len(whole), st["iaf"]["mean"], st["iaf"]["between_sd"], st["iaf"]["within_sd"],
                 st["exponent"]["mean"], ell)
    return out


def estimate_generator_correction(stats: dict, state: str = "eyes_closed", n_recordings: int = 60,
                                  iterations: int = 3, seed: int = 12345) -> dict:
    """Per-band, per-channel dB offsets that make *measured* synthetic peak heights match the reference.

    The Welch estimator (2-s Hann windows) broadens narrow spectral peaks, so a peak of
    g dB in the generator's analytic PSD is measured lower. We generate population-average
    recordings (identity strength 0), measure them exactly like the real data and update the
    correction by the remaining difference; three iterations converge to < 0.1 dB.
    """
    from .generator import GeneratorConfig, SyntheticEEGGenerator

    st = stats["states"][state]
    target = {b: np.asarray(st["osc_db"][b]["channel_mean"]) for b in OSC_BANDS}
    # the fitted aperiodic offset of real EEG is lifted by beta/theta peaks inside the fit range,
    # so the offset is corrected the same way (target = measured real offset per channel)
    target["offset"] = st["offset"]["mean"] + np.asarray(st["offset"]["channel_pattern"])
    corr = {b: np.zeros_like(t) for b, t in target.items()}
    for _ in range(iterations):
        stats["states"][state]["generator_correction_db"] = {b: c.tolist() for b, c in corr.items()}
        gen = SyntheticEEGGenerator(GeneratorConfig(identity_strength=0.0, artefact_scale=0.0), seed)
        gen.ref = stats["states"][state]
        gen._osc_corr = {b: np.asarray(v) for b, v in stats["states"][state]["generator_correction_db"].items()
                         if b != "offset"}
        gen._offset_corr = np.asarray(stats["states"][state]["generator_correction_db"]["offset"])
        meas = {b: [] for b in target}
        for i in range(n_recordings):
            rec = gen.generate_recording(i, 0)
            m = measure(_clean(rec.data.astype(np.float64), rec.fs, mains=gen.cfg.mains_hz), rec.fs)
            for b in OSC_BANDS:
                meas[b].append(m["osc_db"][b])
            meas["offset"].append(m["offset"])
        for b in target:
            corr[b] = corr[b] + (target[b] - np.mean(meas[b], axis=0))
    stats["states"][state]["generator_correction_db"] = {b: c.tolist() for b, c in corr.items()}
    resid = {b: float(np.mean(np.abs(target[b] - np.mean(meas[b], axis=0)))) for b in target}
    log.info("generator correction for %s: mean %s dB; residual before last update %s dB", state,
             {b: round(float(np.mean(c)), 2) for b, c in corr.items()}, {b: round(v, 2) for b, v in resid.items()})
    return stats
