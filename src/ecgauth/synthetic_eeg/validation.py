"""Validation of the synthetic EEG generator.

Checks that (1) generated spectra, alpha peaks, aperiodic exponents and channel
correlations match the real reference statistics they were calibrated on, (2) artefact
rates and SNR follow the configuration, and (3) identity information behaves as
designed across scenarios A-D: intraclass correlation (ICC) of features and
cross-session re-identification should rise monotonically with identity strength and be
at chance level for scenario A (the shortcut / negative control).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import eeg as eeg_features
from ..signal import eeg as eeg_signal
from . import montage
from .generator import SCENARIOS, GeneratorConfig, SyntheticEEGGenerator, reference_stats
from .spectral import band_excess_db, fit_aperiodic, peak_frequency, psd


def icc1(values: np.ndarray, groups: np.ndarray) -> float:
    """One-way random-effects ICC(1): share of variance explained by subject identity."""
    df = pd.DataFrame({"v": values, "g": groups})
    k = df.groupby("g").size().mean()
    grand = df.v.mean()
    msb = (df.groupby("g").v.mean().sub(grand) ** 2 * df.groupby("g").size()).sum() / (df.g.nunique() - 1)
    msw = df.groupby("g").v.var(ddof=1).mean()
    return float((msb - msw) / (msb + (k - 1) * msw)) if (msb + (k - 1) * msw) > 0 else 0.0


def snr_db(x: np.ndarray, fs: float) -> float:
    """Neural-band (1-45 Hz) power vs noise floor estimated above 55 Hz, per Hz, in dB."""
    f, p = psd(x, fs)
    sig = p[:, (f >= 1) & (f <= 45)].mean()
    floor = p[:, (f >= 55) & (f <= 0.48 * fs)].mean() if fs > 115 else np.nan
    return float(10 * np.log10(sig / floor)) if floor and np.isfinite(floor) else float("nan")


def recording_summary(rec, epoch_s: float = 4.0, mains_hz: float = 50.0) -> dict:
    from .calibration import _clean

    raw = rec.data.astype(np.float64)
    x = _clean(raw, rec.fs, mains=mains_hz)          # identical cleaning to the real reference
    f, p = psd(x, rec.fs)
    off, chi = fit_aperiodic(f, p)
    post = [rec.ch_names.index(c) for c in ("P3", "P4", "O1", "O2")]
    ex = band_excess_db(f, p)
    pre = eeg_signal.preprocess(raw, rec.fs, mains_hz=mains_hz)
    ep = eeg_signal.epoch(pre, rec.fs, rec.ch_names, epoch_s)
    feats = eeg_features.extract(ep).mean(axis=0)
    iu = np.triu_indices(len(rec.ch_names), 1)
    return {"iaf": float(peak_frequency(f, p[post].mean(axis=0, keepdims=True))[0]), "exponent": float(chi.mean()),
            "alpha_excess": ex["alpha"], "log_psd": np.log10(p.mean(axis=0)), "freqs": f, "snr_db": snr_db(raw, rec.fs),
            "corr": np.corrcoef(eeg_signal.preprocess(raw, rec.fs, mains_hz=mains_hz, band=(1, 40)))[iu], "features": feats,
            "clean_fraction": float(ep.clean.mean())}


def reidentification_accuracy(features: np.ndarray, subjects: np.ndarray, sessions: np.ndarray) -> float:
    """Nearest-centroid identification: centroids from session 0, test on later sessions (z-scored)."""
    mu, sd = features.mean(0), features.std(0) + 1e-9
    z = (features - mu) / sd
    enr = sessions == 0
    subs = np.unique(subjects)
    cent = np.stack([z[enr & (subjects == s)].mean(0) for s in subs])
    test = ~enr
    d = ((z[test][:, None, :] - cent[None]) ** 2).sum(-1)
    return float(np.mean(subs[d.argmin(1)] == subjects[test]))


def validate(n_subjects: int = 30, n_sessions: int = 3, seed: int = 0, scenarios=tuple(SCENARIOS),
             **cfg_overrides) -> dict:
    ref = reference_stats(cfg_overrides.get("state", "eyes_closed"))
    out: dict = {"n_subjects": n_subjects, "n_sessions": n_sessions, "seed": seed, "scenarios": {}}
    names = eeg_features.feature_names(montage.CHANNELS)
    for sc in scenarios:
        cfg = GeneratorConfig.scenario(sc, **cfg_overrides)
        gen = SyntheticEEGGenerator(cfg, seed)
        recs, labels = gen.generate_dataset(n_subjects, n_sessions)
        summ = [recording_summary(r) for r in recs]
        subj, sess = labels.subject.to_numpy(), labels.session.to_numpy()
        F = np.stack([s["features"] for s in summ])
        iccs = np.array([icc1(F[:, j], subj) for j in range(F.shape[1])])
        group_icc = {}
        for g in eeg_features.GROUPS:
            gn = set(eeg_features.feature_names(montage.CHANNELS, (g,)))
            idx = [i for i, n in enumerate(names) if n in gn]
            group_icc[g] = float(np.median(iccs[idx]))
        events = [e for r in recs for e in r.events]
        minutes = sum(r.duration_s for r in recs) / 60
        iaf = np.array([s["iaf"] for s in summ])
        subj_iaf = np.array([gen.subject_params(s).iaf for s in range(n_subjects)])
        out["scenarios"][sc] = {
            "identity_strength": cfg.identity_strength,
            "iaf_mean": float(iaf.mean()), "iaf_sd_between_recordings": float(iaf.std(ddof=1)),
            "iaf_subject_sd": float(subj_iaf.std(ddof=1)),
            "exponent_mean": float(np.mean([s["exponent"] for s in summ])),
            "alpha_excess_by_channel": np.mean([s["alpha_excess"] for s in summ], axis=0).tolist(),
            "snr_db_median": float(np.nanmedian([s["snr_db"] for s in summ])),
            "clean_epoch_fraction": float(np.mean([s["clean_fraction"] for s in summ])),
            "artefacts_per_min": {t: sum(e["type"] == t for e in events) / minutes for t in ("blink", "emg", "pop")},
            "icc_median": float(np.median(iccs)), "icc_by_group": group_icc,
            "reidentification_accuracy": reidentification_accuracy(F, subj, sess), "chance": 1.0 / n_subjects,
            "corr_by_pair": np.mean([s["corr"] for s in summ], axis=0).tolist(),
            "log_psd_median": np.median([s["log_psd"] for s in summ], axis=0).tolist(),
            "freqs": summ[0]["freqs"].tolist(),
        }
    # comparison with the real reference (scenario-independent spectra; uses the first scenario)
    first = out["scenarios"][scenarios[0]]
    rf, rl = np.array(ref["psd"]["freqs"]), np.array(ref["psd"]["log10_median"])
    sf, sl = np.array(first["freqs"]), np.array(first["log_psd_median"])
    band = (rf >= 1) & (rf <= 40)
    out["reference_comparison"] = {
        "psd_log10_rmse_1_40Hz": float(np.sqrt(np.mean((np.interp(rf[band], sf, sl) - rl[band]) ** 2))),
        "iaf_reference_mean": ref["iaf"]["mean"], "iaf_reference_between_sd": ref["iaf"]["between_sd"],
        "exponent_reference_mean": ref["exponent"]["mean"],
        "alpha_excess_reference_by_channel": ref["osc_db"]["alpha"]["channel_mean"],
        "corr_reference_by_pair": ref["correlation"]["mean_by_pair"],
        "corr_mae": float(np.mean(np.abs(np.array(first["corr_by_pair"]) - np.array(ref["correlation"]["mean_by_pair"])))),
        "distance_by_pair": ref["correlation"]["distance_by_pair"],
    }
    return out
