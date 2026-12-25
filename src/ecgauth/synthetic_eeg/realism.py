"""Independent realism validation of the synthetic EEG generator against *held-out* real EEG.

The generator was calibrated on eegmmidb subjects S001-S030. Here it is compared with
S031-S060 (same database, same runs R01 eyes open / R02 eyes closed, 160 Hz, same 10
channels), which were never used for calibration. Synthetic data: 30 subjects, one 60-s
recording per state, generated exactly like the real runs.

Properties compared (subject-level unless stated; real and synthetic are processed by the
same code with the same filters, except the mains notch at 60 Hz real / 50 Hz synthetic):

* PSD 1-40 Hz (median and between-subject spread), relative and absolute band power;
* temporal structure: amplitude kurtosis/skewness, autocorrelation decay, alpha-envelope
  burst duration and variability, Hjorth mobility/complexity;
* inter-channel correlation (broadband and alpha band);
* background noise floor (65-75 Hz) and SNR;
* artefacts: frontal blink-like deflections per minute (eyes open), high-frequency (EMG) share;
* recording condition: eyes-closed / eyes-open posterior alpha reactivity;
* subject-level consistency: within-recording (half vs half) and cross-state (eyes open vs
  closed) re-identification and median feature ICC, real vs synthetic at every lambda;
* classifier two-sample test (C2ST): can a classifier tell real from synthetic 4-s epochs?
  (subject-grouped cross-validation, AUC 0.5 = indistinguishable).

This is a test of the generator, not of human biometrics: real *cross-session* identity
cannot be measured here because eegmmidb has one session per subject.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.signal import butter, filtfilt, hilbert

from ..features import eeg as eeg_features
from ..signal import eeg as eeg_signal
from ..utils.logging import get_logger
from . import montage
from .calibration import _clean, load_reference_recording
from .generator import SCENARIOS, GeneratorConfig, SyntheticEEGGenerator
from .spectral import BANDS, psd, relative_band_power
from .validation import icc1

log = get_logger(__name__)
HELDOUT = range(31, 61)
STATE_RUN = {"eyes_open": 1, "eyes_closed": 2}
DUR_S = 60.0
POST = [montage.CHANNELS.index(c) for c in ("P3", "P4", "O1", "O2")]
FRONT = [montage.CHANNELS.index(c) for c in ("Fp1", "Fp2")]


def _bp(x, fs, lo, hi, order=3):
    b, a = butter(order, [lo, hi], btype="bandpass", fs=fs)
    return filtfilt(b, a, x, axis=-1)


def _acf_decay_ms(x: np.ndarray, fs: float) -> float:
    """Lag (ms) at which the autocorrelation of the 1-40 Hz signal first falls below 1/e (median over channels)."""
    out = []
    for ch in x:
        c = ch - ch.mean()
        r = np.correlate(c[: int(10 * fs)], c[: int(10 * fs)], "full")[int(10 * fs) - 1:]
        r = r / r[0]
        k = np.argmax(r < np.exp(-1))
        out.append(1e3 * k / fs)
    return float(np.median(out))


def _alpha_bursts(x: np.ndarray, fs: float) -> tuple[float, float]:
    """Posterior alpha (8-13 Hz) envelope: median burst duration (s, envelope above its 75th percentile)
    and envelope coefficient of variation."""
    env = np.abs(hilbert(_bp(x[POST], fs, 8, 13), axis=-1)).mean(axis=0)
    above = env > np.percentile(env, 75)
    edges = np.diff(np.r_[0, above.astype(int), 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    dur = (ends - starts) / fs
    return float(np.median(dur)) if len(dur) else 0.0, float(env.std() / env.mean())


def _blinks_per_min(raw: np.ndarray, fs: float, thr_uv: float = 70.0) -> float:
    """Frontal (Fp1/Fp2 mean) 0.5-8 Hz deflections exceeding thr_uv, separated by >= 0.3 s."""
    y = _bp(raw[FRONT].mean(axis=0), fs, 0.5, 8, order=2)
    idx = np.where(np.abs(y) > thr_uv)[0]
    if not len(idx):
        return 0.0
    events = 1 + int(np.sum(np.diff(idx) > 0.3 * fs))
    return events / (raw.shape[1] / fs / 60)


def _hjorth(x):
    d1, d2 = np.diff(x, axis=-1), np.diff(x, n=2, axis=-1)
    v0, v1, v2 = x.var(axis=-1), d1.var(axis=-1), d2.var(axis=-1)
    mob = np.sqrt(v1 / v0)
    return float(np.median(mob)), float(np.median(np.sqrt(v2 / v1) / mob))


def summarise(raw: np.ndarray, fs: float, mains: float) -> dict:
    raw = np.asarray(raw, np.float64)[:, : int(DUR_S * fs)]
    x = _clean(raw, fs, mains)
    f, p = psd(x, fs)
    rel = relative_band_power(f, p)
    bb = _bp(x, fs, 1, 40)
    burst, env_cv = _alpha_bursts(x, fs)
    mob, comp = _hjorth(bb)
    iu = np.triu_indices(x.shape[0], 1)
    pr = psd(raw, fs)[1]
    floor_m = (f >= 65) & (f <= 75)
    return {
        "log_psd": np.log10(np.maximum(p.mean(axis=0), 1e-12)), "freqs": f,
        "rel_power": {b: float(v.mean()) for b, v in rel.items()},
        "log_band_power": {b: float(np.log10(p[:, (f >= lo) & (f < hi)].sum(axis=1).mean())) for b, (lo, hi) in BANDS.items()},
        "posterior_alpha": float(p[POST][:, (f >= 8) & (f < 13)].sum(axis=1).mean()),
        "kurtosis": float(np.median(stats.kurtosis(bb, axis=1))), "skewness": float(np.median(stats.skew(bb, axis=1))),
        "acf_decay_ms": _acf_decay_ms(bb, fs), "alpha_burst_s": burst, "alpha_env_cv": env_cv,
        "hjorth_mobility": mob, "hjorth_complexity": comp,
        "corr_broadband": np.corrcoef(bb)[iu], "corr_alpha": np.corrcoef(_bp(x, fs, 8, 13))[iu],
        "noise_floor_log10": float(np.log10(np.mean(pr[:, floor_m]))),
        "hf_share_30_70": float(pr[:, (f >= 30) & (f <= 70)].sum() / pr[:, (f >= 1) & (f <= 70)].sum()),
        "blinks_per_min": _blinks_per_min(raw, fs),
    }


def _epoch_features(raw, fs, mains):
    pre = eeg_signal.preprocess(np.asarray(raw, np.float64)[:, : int(DUR_S * fs)], fs, mains_hz=mains)
    return eeg_features.extract(eeg_signal.epoch(pre, fs, list(montage.CHANNELS), 4.0))


def _reid(F1: np.ndarray, F2: np.ndarray) -> float:
    """Rank-1 identification: subject-mean features of part 1 as gallery, part 2 as probes (z-scored)."""
    Z = np.vstack([F1, F2])
    mu, sd = Z.mean(0), Z.std(0) + 1e-9
    a, b = (F1 - mu) / sd, (F2 - mu) / sd
    d = ((b[:, None, :] - a[None, :, :]) ** 2).sum(-1)
    return float(np.mean(d.argmin(axis=1) == np.arange(len(b))))


def _consistency(epochs_by_state: dict[str, list[np.ndarray]]) -> dict:
    """Within-recording (first vs second half, eyes closed) and cross-state (eyes open vs closed)
    re-identification, and median ICC over features (two halves as repeated measures)."""
    ec = epochs_by_state["eyes_closed"]
    h1 = np.stack([e[: len(e) // 2].mean(0) for e in ec])
    h2 = np.stack([e[len(e) // 2:].mean(0) for e in ec])
    groups = np.r_[np.arange(len(ec)), np.arange(len(ec))]
    H = np.vstack([h1, h2])
    iccs = [icc1(H[:, j], groups) for j in range(H.shape[1]) if np.std(H[:, j]) > 0]
    eo = np.stack([e.mean(0) for e in epochs_by_state["eyes_open"]])
    ecm = np.stack([e.mean(0) for e in ec])
    return {"reid_within_recording": _reid(h1, h2), "reid_cross_state": _reid(ecm, eo),
            "icc_median_within_recording": float(np.median(iccs)), "chance": 1.0 / len(ec)}


def _c2st(real: list[np.ndarray], synth: list[np.ndarray], seed: int = 0) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.vstack(real + synth)
    y = np.r_[np.zeros(sum(map(len, real))), np.ones(sum(map(len, synth)))]
    g = np.r_[np.concatenate([[i] * len(e) for i, e in enumerate(real)]),
              np.concatenate([[1000 + i] * len(e) for i, e in enumerate(synth)])]
    X = np.nan_to_num(X)
    names = eeg_features.feature_names(montage.CHANNELS)
    res = {}
    for label, cols in (("all_features", np.arange(X.shape[1])),
                        ("spectral_only", np.array([i for i, n in enumerate(names)
                                                    if n in set(eeg_features.feature_names(montage.CHANNELS, ("spectral",)))]))):
        p = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[tr][:, cols], y[tr])
            p[te] = m.predict_proba(X[te][:, cols])[:, 1]
        res[label] = float(roc_auc_score(y, p))
    return res


def run_realism(root: str = "data/raw/eegmmidb", seed: int = 0) -> dict:
    real = {s: [] for s in STATE_RUN}
    real_ep = {s: [] for s in STATE_RUN}
    subjects = []
    for sub in HELDOUT:
        paths = {st: f"{root}/S{sub:03d}/S{sub:03d}R{run:02d}.edf" for st, run in STATE_RUN.items()}
        try:
            data = {st: load_reference_recording(p) for st, p in paths.items()}
        except FileNotFoundError:
            continue
        subjects.append(sub)
        for st, (x, fs) in data.items():
            real[st].append(summarise(x, fs, 60.0))
            real_ep[st].append(_epoch_features(x, fs, 60.0))
    if len(subjects) < 10:
        raise FileNotFoundError("held-out eegmmidb subjects missing; run `ecgauth download eeg-heldout`")
    n = len(subjects)
    out = {"design": __doc__, "real_subjects": f"S{subjects[0]:03d}-S{subjects[-1]:03d} (n={n})", "synthetic": {}}
    out["real_consistency"] = _consistency(real_ep)
    for sc, lam in SCENARIOS.items():
        syn, syn_ep = {}, {}
        for st in STATE_RUN:
            gen = SyntheticEEGGenerator(GeneratorConfig.scenario(sc, duration_s=DUR_S, state=st), seed)
            recs = [gen.generate_recording(s, 0) for s in range(n)]
            syn[st] = [summarise(r.data, r.fs, 50.0) for r in recs]
            syn_ep[st] = [_epoch_features(r.data, r.fs, 50.0) for r in recs]
        entry = {"identity_strength": lam, "consistency": _consistency(syn_ep)}
        if sc == "D":           # lambda = 1 reproduces the real between-subject spread by construction
            entry["comparison"] = _compare(real, syn)
            entry["c2st_auc"] = {st: _c2st(real_ep[st], syn_ep[st], seed) for st in STATE_RUN}
        out["synthetic"][sc] = entry
        log.info("realism: scenario %s done", sc)
    return out


def _compare(real: dict, syn: dict) -> dict:
    out = {}
    for st in STATE_RUN:
        R, S = real[st], syn[st]
        f = R[0]["freqs"]
        band = (f >= 1) & (f <= 40)
        lr, ls = np.stack([r["log_psd"] for r in R]), np.stack([s["log_psd"] for s in S])
        q5, q95 = np.percentile(lr, 5, axis=0), np.percentile(lr, 95, axis=0)
        c = {"psd_log10_rmse_median_1_40Hz": float(np.sqrt(np.mean((np.median(ls, 0) - np.median(lr, 0))[band] ** 2))),
             "psd_between_subject_sd_ratio": float(np.median(ls.std(0)[band] / lr.std(0)[band])),
             "psd_fraction_synthetic_within_real_5_95": float(np.mean((ls[:, band] >= q5[band]) & (ls[:, band] <= q95[band]))),
             "freqs": f[band].tolist(), "real_log_psd_median": np.median(lr, 0)[band].tolist(),
             "synthetic_log_psd_median": np.median(ls, 0)[band].tolist(),
             "real_log_psd_q05": q5[band].tolist(), "real_log_psd_q95": q95[band].tolist()}
        scalars: dict = {}

        def cmp(name, r, s, scalars=scalars):
            r, s = np.asarray(r, float), np.asarray(s, float)
            scalars[name] = {"real_mean": float(r.mean()), "real_sd": float(r.std(ddof=1)), "synthetic_mean": float(s.mean()),
                             "synthetic_sd": float(s.std(ddof=1)), "ks_p": float(stats.ks_2samp(r, s).pvalue),
                             "standardised_diff": float((s.mean() - r.mean()) / (r.std(ddof=1) + 1e-12))}

        for b in BANDS:
            cmp(f"rel_power_{b}", [r["rel_power"][b] for r in R], [s["rel_power"][b] for s in S])
            cmp(f"log_band_power_{b}", [r["log_band_power"][b] for r in R], [s["log_band_power"][b] for s in S])
        for k in ("kurtosis", "skewness", "acf_decay_ms", "alpha_burst_s", "alpha_env_cv", "hjorth_mobility",
                  "hjorth_complexity", "noise_floor_log10", "hf_share_30_70", "blinks_per_min"):
            cmp(k, [r[k] for r in R], [s[k] for s in S])
        c["scalars"] = scalars
        for k in ("corr_broadband", "corr_alpha"):
            mr, ms = np.mean([r[k] for r in R], 0), np.mean([s[k] for s in S], 0)
            c[f"{k}_mae"] = float(np.mean(np.abs(mr - ms)))
            c[f"{k}_pattern_r"] = float(np.corrcoef(mr, ms)[0, 1])
        out[st] = c
    ra = np.array([r["posterior_alpha"] for r in real["eyes_closed"]]) / np.array([r["posterior_alpha"] for r in real["eyes_open"]])
    sa = np.array([s["posterior_alpha"] for s in syn["eyes_closed"]]) / np.array([s["posterior_alpha"] for s in syn["eyes_open"]])
    out["alpha_reactivity_ec_over_eo"] = {"real_median": float(np.median(ra)), "synthetic_median": float(np.median(sa)),
                                          "real_iqr": np.percentile(ra, [25, 75]).tolist(),
                                          "synthetic_iqr": np.percentile(sa, [25, 75]).tolist()}
    return out
