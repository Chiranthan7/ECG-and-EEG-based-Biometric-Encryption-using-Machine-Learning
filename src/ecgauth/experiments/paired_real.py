"""Track D: real *paired* ECG + EEG from the same people.

D1 (``run_paired_real``): MIT-BIH Polysomnographic Database - sleep, one EEG channel, 11 subjects.
D2 (``run_eegmat``): EEG During Mental Arithmetic Tasks - awake, 10 of 19 EEG channels + ECG,
36 subjects, run through exactly the Track C pipeline (learned verifiers, dev-calibrated fusion).

D1 details follow.

Purpose: check, on genuinely paired human recordings, (1) that the ECG and EEG pipelines and
score fusion run end to end, (2) whether real same-night EEG carries identity, and (3) whether
the Track C assumption (ECG and EEG identity are independent, so random ECG-EEG pairing is
harmless) is contradicted by naturally paired data. It is **not** a biometric benchmark:
11 male sleep-apnoea patients, one night each, one EEG channel, during sleep.

Protocol (fixed before looking at results)
------------------------------------------
* State control: only sleep-stage-2 epochs (30 s) - the most frequent stage in every record.
  Sensitivity analyses use event-free stage-2 epochs and wake epochs.
* Temporal separation: enrollment = the first ``N_ENROLL`` qualifying epochs of the night;
  probes = the last ``N_PROBE`` qualifying epochs (typically hours later, see output).
* Attempt = one 30-s epoch. ECG: first 5 accepted beats (500 Hz after resampling, same
  pipeline and waveform features as Track A). EEG: 16 log-spectral features of C3-O1.
* No learned parameters: with 11 subjects there is no separate development set, so ECG uses
  the correlation verifier and EEG the z-score verifier (feature statistics from enrollment
  epochs only); scores of each modality are z-normalised with impostor statistics from the
  *enrollment period* only, and fused with equal weights (sum), or with Fisher's method on
  impostor tail probabilities from the same enrollment-period cohort (no tuning), or with
  leave-one-subject-out logistic-regression weights. Only threshold-free metrics
  (EER, AUC) are reported, because a threshold cannot be chosen without a development set.
* Never-enrolled impostors: leave-one-subject-out (statistics recomputed without the subject).
* Pre-specified primary analysis: stage-2 epochs, equal-weight z-score sum. The Fisher and
  LOSO-logistic rules and the event-free/wake selections were added **after** the primary
  result was seen (post-hoc, exploratory); all of them are reported, none is selected.
* Chimeric control: the same fusion with ECG of subject a and EEG of subject pi(a) (random
  derangements) - the Track C construction applied to real data.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.signal import resample_poly, welch

from ..data.slpdb import EPOCH_S, RECORDS_C3O1, load_record
from ..evaluation import metrics
from ..features.ecg import waveform_features
from ..signal.ecg import process_record
from ..utils.logging import get_logger

log = get_logger(__name__)
N_ENROLL, N_PROBE, K = 10, 20, 5
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30), "gamma": (30, 45)}


def eeg_features(x: np.ndarray, fs: float) -> np.ndarray:
    """16 single-channel features: 6 log band powers, 6 relative powers, aperiodic slope/offset (2-40 Hz),
    spectral edge 90% and total log power."""
    f, p = welch(x - x.mean(), fs, nperseg=int(4 * fs))
    tot = p[(f >= 1) & (f <= 45)].sum()
    absb = [p[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS.values()]
    m = (f >= 2) & (f <= 40)
    slope, offset = np.polyfit(np.log10(f[m]), np.log10(p[m] + 1e-20), 1)
    c = np.cumsum(p[(f >= 1) & (f <= 45)])
    edge = f[(f >= 1) & (f <= 45)][np.searchsorted(c, 0.9 * c[-1])]
    return np.array([*np.log10(np.array(absb) + 1e-20), *(np.array(absb) / tot), slope, offset, edge, np.log10(tot)])


def _subject_epochs(rec, select) -> list[dict]:
    fs = rec.fs
    n = int(EPOCH_S * fs)
    out = []
    for i, (s0, st, ev) in enumerate(zip(rec.epoch_start, rec.stage, rec.events, strict=True)):
        if not select(st, ev) or s0 + n > len(rec.ecg):
            continue
        ecg = resample_poly(rec.ecg[s0:s0 + n], 2, 1)
        try:
            _, beats = process_record(ecg, 2 * fs)
        except Exception:                                    # noqa: BLE001 - skip unusable epochs
            continue
        good = beats.good
        if len(good.quality) < K:
            continue
        w = waveform_features(good)[:K]
        out.append({"epoch": i, "t_h": s0 / fs / 3600, "ecg": w, "eeg": eeg_features(rec.eeg[s0:s0 + n], fs)})
    return out


def _split(eps: list[dict]) -> tuple[list[dict], list[dict]]:
    n_e = min(N_ENROLL, len(eps) // 3)
    n_p = min(N_PROBE, len(eps) - n_e)
    return eps[:n_e], eps[len(eps) - n_p:]


def _ecg_template(eps):
    return np.vstack([e["ecg"] for e in eps]).mean(axis=0)


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _scores(data: dict, ecg_src: dict, eeg_src: dict, subjects: list[str], unknown: str | None):
    """Raw scores. ``ecg_src[s]`` / ``eeg_src[s]``: which real subject provides modality data for identity s."""
    stats_subj = [s for s in subjects if s != unknown]
    F = np.vstack([e["eeg"] for s in stats_subj for e in data[eeg_src[s]]["enroll"]])
    mu, sd = F.mean(axis=0), F.std(axis=0) + 1e-9
    T_ecg = {s: _ecg_template(data[ecg_src[s]]["enroll"]) for s in stats_subj}
    T_eeg = {s: ((np.vstack([e["eeg"] for e in data[eeg_src[s]]["enroll"]]) - mu) / sd).mean(axis=0) for s in stats_subj}

    def score(ep_ecg, ep_eeg, u):
        return (_corr(ep_ecg["ecg"].mean(axis=0), T_ecg[u]),
                -float(np.linalg.norm((ep_eeg["eeg"] - mu) / sd - T_eeg[u]) / np.sqrt(len(mu))))

    def probes(s, part):
        return list(zip(data[ecg_src[s]][part], data[eeg_src[s]][part], strict=False))

    out = {"genuine": [], "impostor": [], "genuine_owner": [], "impostor_owner": [], "impostor_user": [], "cohort": []}
    probe_subj = [unknown] if unknown else stats_subj
    for s in probe_subj:
        for pe, pg in probes(s, "probe"):
            for u in stats_subj:
                kind = "genuine" if u == s else "impostor"
                out[kind].append(score(pe, pg, u))
                out[kind + "_owner"].append(s)
                if kind == "impostor":
                    out["impostor_user"].append(u)
    # z-norm cohort: enrollment-period epochs of other subjects vs each template (no probe data)
    for s in stats_subj:
        for pe, pg in probes(s, "enroll"):
            out["cohort"] += [score(pe, pg, u) for u in stats_subj if u != s]
    return {k: np.asarray(v) for k, v in out.items()}


def _evaluate(data, ecg_src, eeg_src, subjects, n_boot=1000, seed=0) -> dict:
    enr = _scores(data, ecg_src, eeg_src, subjects, None)                      # enrolled impostors
    unk = [_scores(data, ecg_src, eeg_src, subjects, s) for s in subjects]    # never-enrolled (LOSO)
    U = np.vstack([u["impostor"] for u in unk])
    U_owner = np.concatenate([u["impostor_owner"] for u in unk])
    mu, sd = enr["cohort"].mean(axis=0), enr["cohort"].std(axis=0) + 1e-9
    lr = _loso_lr(enr, U, U_owner, mu, sd, subjects)
    coh = np.sort(enr["cohort"], axis=0)

    def fisher(S):
        """Fisher's method: sum over modalities of -log P(impostor score >= s), with the impostor
        distribution taken from the enrollment-period cohort (empirical, add-one smoothed)."""
        n = len(coh)
        tail = np.stack([(n - np.searchsorted(coh[:, m], S[:, m], side="left") + 1) / (n + 1) for m in range(2)], axis=1)
        return -np.log(tail).sum(axis=1)

    res = {"loso_lr_weights_mean": lr["weights"]}
    for name, f in {"ecg": lambda S: S[:, 0], "eeg": lambda S: S[:, 1],
                    "fusion_sum": lambda S: ((S - mu) / sd).sum(axis=1), "fusion_fisher": fisher,
                    "fusion_lr_loso": None}.items():
        if f is None:
            g, pairs = lr["genuine"], (("enrolled", lr["enrolled"], enr["impostor_owner"]), ("unknown", lr["unknown"], U_owner))
        else:
            g, pairs = f(enr["genuine"]), (("enrolled", f(enr["impostor"]), enr["impostor_owner"]), ("unknown", f(U), U_owner))
        for kind, imp, io in pairs:
            e = metrics.eer(g, imp)[0]
            wg, wi = metrics.balance_weights(enr["genuine_owner"]), metrics.balance_weights(io)
            fn = metrics.WeightedEER(g, imp)
            ci = metrics.person_bootstrap(enr["genuine_owner"], io, lambda a, b, fn=fn, wg=wg, wi=wi: fn(wg * a, wi * b),
                                          n_boot, seed)
            res[f"{name}:{kind}"] = {"eer": e, "eer_balanced": fn(wg, wi), "ci95_person_bootstrap": list(ci),
                                     "auc": metrics.roc_auc(g, imp), "n_genuine": int(len(g)), "n_impostor": int(len(imp))}
    return res


def _loso_lr(enr, U, U_owner, mu, sd, subjects) -> dict:
    """Learned fusion weights without touching the evaluated subject: for every subject j, a logistic
    regression on z-normalised (ECG, EEG) scores is fitted on all comparisons that involve neither j's
    probes nor j's template, then applied to every comparison that involves j. Only the unit-norm weight
    direction is used (fused = w_ecg z_ecg + w_eeg z_eeg)."""
    from ..fusion.fusion import _logreg

    Zg, Ze, Zu = (enr["genuine"] - mu) / sd, (enr["impostor"] - mu) / sd, (U - mu) / sd
    go, eo, eu = enr["genuine_owner"], enr["impostor_owner"], enr["impostor_user"]
    g_out, e_out, u_out = np.zeros(len(Zg)), np.zeros(len(Ze)), np.zeros(len(Zu))
    weights = []
    for j in subjects:
        tr_g, tr_e = go != j, (eo != j) & (eu != j)
        X = np.vstack([Zg[tr_g], Ze[tr_e]])
        y = np.r_[np.ones(tr_g.sum()), np.zeros(tr_e.sum())]
        w = _logreg().fit(X, y).coef_[0]
        w = w / (np.linalg.norm(w) + 1e-12)          # direction only: no per-fold intercept/scale, so pooled
        weights.append(w.tolist())                    # scores from different folds stay comparable

        def f(Z, w=w):
            return Z @ w
        g_out[go == j] = f(Zg[go == j])
        te = (eo == j) | (eu == j)
        e_out[te] = f(Ze[te])                     # each comparison involving j is scored by a model without j
        u_out[U_owner == j] = f(Zu[U_owner == j])
    return {"genuine": g_out, "enrolled": e_out, "unknown": u_out, "weights": np.mean(weights, axis=0).tolist()}


def _derangement(rng, items):
    while True:
        p = list(rng.permutation(items))
        if all(a != b for a, b in zip(items, p, strict=True)):
            return dict(zip(items, p, strict=True))


def run_paired_real(root: str = "data/raw/slpdb", n_chimeric: int = 50, seed: int = 0) -> dict:
    t0 = time.time()
    selections = {"stage2": lambda st, ev: st == "2",
                  "stage2_event_free": lambda st, ev: st == "2" and not ev,
                  "wake": lambda st, ev: st == "W"}
    out = {"design": __doc__, "dataset": {"name": "MIT-BIH Polysomnographic Database", "physionet": "slpdb 1.0.0",
                                          "license": "ODC-By 1.0", "records": list(RECORDS_C3O1)}}
    recs = {r: load_record(root, r) for r in RECORDS_C3O1}
    out["dataset"]["ages"] = {r: recs[r].age for r in recs}
    for name, sel in selections.items():
        data, info = {}, {}
        for r, rec in recs.items():
            eps = _subject_epochs(rec, sel)
            if len(eps) < 9:
                continue
            e, p = _split(eps)
            data[r] = {"enroll": e, "probe": p}
            info[r] = {"qualifying_epochs": len(eps), "enroll": len(e), "probe": len(p),
                       "gap_h": round(p[0]["t_h"] - e[-1]["t_h"], 2)}
        subjects = sorted(data)
        ident = {s: s for s in subjects}
        res = {"subjects": info, "natural_pairing": _evaluate(data, ident, ident, subjects, seed=seed)}
        rng = np.random.default_rng(seed)
        chim = []
        for _ in range(n_chimeric):
            pi = _derangement(rng, subjects)
            r = _evaluate(data, ident, pi, subjects, n_boot=1, seed=seed)
            chim.append(r["fusion_sum:unknown"]["eer"])
        nat = res["natural_pairing"]["fusion_sum:unknown"]["eer"]
        res["chimeric_control"] = {"fusion_sum_unknown_eer": {"mean": float(np.mean(chim)), "p05": float(np.quantile(chim, 0.05)),
                                                              "p95": float(np.quantile(chim, 0.95))},
                                   "natural_minus_chimeric_mean": nat - float(np.mean(chim)),
                                   "fraction_chimeric_below_natural": float(np.mean(np.array(chim) < nat)),
                                   "n": n_chimeric}
        out[name] = res
        log.info("Track D %s: %d subjects", name, len(subjects))
    out["runtime_s"] = time.time() - t0
    return out


# =============================================================================== EEGMAT (awake)
# (record key, EDF part, start (s; negative = from the end), condition)
EEGMAT_SEGMENTS = (("rec_1", 1, 0.0, "rest"), ("rec_2", 1, -60.0, "rest"), ("rec_3", 2, 0.0, "task"))
SEG_S = 60.0
MIN_REST_S = 2 * SEG_S          # two non-overlapping rest segments; subjects with shorter rest are excluded
MIN_SEGMENT_BEATS = 10          # ECG quality rule: every segment needs >= 10 beats that pass beat QC


def _eegmat_corpora(root: str, pairing: dict[str, str] | None = None):
    """Real paired corpora in the Track C data structures: ECG 'records' = 60-s segments, and the EEG
    of exactly the same 60 s (``pairing`` maps an ECG subject to the subject whose EEG is used:
    identity = natural pairing, a derangement = chimeric control)."""
    from scipy.signal import resample_poly

    from ..data.eegmat import SUBJECTS, load
    from ..features.ecg import extract
    from ..signal.ecg import quality_report
    from ..synthetic_eeg import montage
    from .data import ECGRecordFeatures, EEGCorpus, EEGSessionFeatures, session_features

    ecg, eeg_feats, used = [], {}, []
    for s in SUBJECTS:
        recs = {p: load(root, s, p) for p in (1, 2)}
        if len(recs[1].ecg) / recs[1].fs < MIN_REST_S or len(recs[2].ecg) / recs[2].fs < SEG_S:
            continue
        seg_ecg, seg_eeg = [], {}
        for key, part, t0, cond in EEGMAT_SEGMENTS:
            r = recs[part]
            start = t0 if t0 >= 0 else len(r.ecg) / r.fs + t0
            i0, i1 = int(start * r.fs), int((start + SEG_S) * r.fs)
            x, beats = process_record(r.ecg[i0:i1], r.fs)
            good = beats.good
            seg_ecg.append(ECGRecordFeatures(s, key, cond, int(key[-1]), {"waveform": extract(good, "waveform")},
                                             good.quality, quality_report(x, beats).to_dict()))
            e = resample_poly(r.eeg[:, i0:i1], 8, 25, axis=1)                           # 500 -> 160 Hz
            seg_eeg[(s, key)] = session_features(e, 160.0, list(montage.CHANNELS), 4.0, 50.0)
        if min(r.n for r in seg_ecg) < MIN_SEGMENT_BEATS:
            continue
        used.append(s)
        ecg += seg_ecg
        eeg_feats.update(seg_eeg)
    pairing = pairing or {s: s for s in used}
    idx = {s: i for i, s in enumerate(used)}
    corpus = EEGCorpus("real:eegmat", 0, {"source": "PhysioNet eegmat 1.0.0"}, aligned={}, pairing={})
    for s in used:
        src = pairing[s]
        corpus.pairing[s] = idx[s]
        for slot, (key, *_rest) in enumerate(EEGMAT_SEGMENTS):
            F, clean, q = eeg_feats[(src, key)]
            corpus.sessions[(idx[s], slot)] = EEGSessionFeatures(idx[s], slot, F, clean, q)
            corpus.aligned[f"{s}/{key}"] = (idx[s], slot)
    return ecg, corpus


def _eegmat_rows(ecg, eeg, splits, label) -> list[dict]:
    from .pipeline import evaluate_fusion, evaluate_single, run_ecg, run_eeg
    from .protocol import ProtocolBuilder
    from .stage2 import _row_single

    b = ProtocolBuilder(ecg, K, eeg)
    rows = []
    for sp in splits:
        runs = {"ecg": run_ecg(b, sp, "lda", "waveform"), "eeg": run_eeg(b, sp, "lda")}
        fus, fm = evaluate_fusion(runs)
        base = {"split": sp.seed, "master_seed": 0, "setting": label}
        rows.append({**base, "method": "ecg_only", **_row_single(evaluate_single(runs["ecg"]))})
        rows.append({**base, "method": "eeg_only", **_row_single(evaluate_single(runs["eeg"]))})
        for rule in ("sum", "weighted", "quality", "adaptive"):
            rows.append({**base, "method": f"score_{rule}", **_row_single(fus[rule])})
        for rule in ("and", "or", "sum_floor"):
            rows.append({**base, "method": f"decision_{rule}", **_row_single(fus[rule])})
        rows.append({**base, "method": "_weights", "weight_eeg": fus["weights"]["eeg"], "weight_ecg": fus["weights"]["ecg"]})
    return rows


def run_eegmat(root: str = "data/raw/eegmat", n_splits: int = 10, seed: int = 0, n_chimeric: int = 3) -> dict:
    """Track D2. Same protocol, verifiers, calibration and fusion as Track C, on real paired data.
    Probe conditions: 'same_day' in the generic output = same condition (rest, ~1-2 min after
    enrollment); 'cross_day' = cross-condition (mental arithmetic task, same session)."""
    from ..data.eegmat import SUBJECTS
    from .protocol import make_splits
    from .stage2 import aggregate, paired_tests

    t0 = time.time()
    ecg, eeg = _eegmat_corpora(root)
    used = sorted({r.person for r in ecg})
    excluded = sorted(set(SUBJECTS) - set(used))
    rpp = {s: 3 for s in used}
    splits = make_splits(rpp, n_splits, seed)
    rows = _eegmat_rows(ecg, eeg, splits, "natural_pairing")
    rng = np.random.default_rng(seed)
    for k in range(n_chimeric):
        pi = _derangement(rng, used)
        _, ceeg = _eegmat_corpora(root, pi)
        rows += _eegmat_rows(ecg, ceeg, splits, f"chimeric_{k}")
    n_tr = len(splits[0].dev_fit) + len(splits[0].dev_cal) + len(splits[0].dev_unknown)
    n_te = len(splits[0].enrolled) + len(splits[0].unknown)
    tests = {}
    for meth in ("score_sum", "score_weighted", "score_adaptive"):
        for metric in ("eer_unk", "eer_unk_bal", "eer_unk_same_day", "eer_unk_cross_day"):
            tests[f"natural:{meth}_vs_ecg_only:{metric}"] = paired_tests(rows, "natural_pairing", meth, "ecg_only", metric,
                                                                          n_tr, n_te)
    chim = [r for r in rows if r["setting"].startswith("chimeric") and r["method"] == "score_sum"]
    nat = {r["split"]: r for r in rows if r["setting"] == "natural_pairing" and r["method"] == "score_sum"}
    d = np.array([nat[r["split"]]["eer_unk"] - r["eer_unk"] for r in chim])
    tests["natural_minus_chimeric:score_sum:eer_unk"] = metrics.corrected_resampled_ttest(d, n_tr, n_te)
    ecg_q = [r.quality for r in ecg]
    return {"design": run_eegmat.__doc__, "dataset": {"name": "EEG During Mental Arithmetic Tasks", "physionet": "eegmat 1.0.0",
                                                     "license": "ODC-By 1.0", "subjects": len(used),
                                                     "excluded": {s: (f"rest recording shorter than {MIN_REST_S:.0f} s"
                                                                      if s == "Subject31" else
                                                                      f"an ECG segment has < {MIN_SEGMENT_BEATS} clean beats "
                                                                      "(flat / disconnected ECG lead)") for s in excluded},
                                                     "segments": [s[0] + f" ({s[3]}, {SEG_S:.0f} s)" for s in EEGMAT_SEGMENTS],
                                                     "median_accepted_beats_per_segment": float(np.median([r.n for r in ecg])),
                                                     "segments_with_fewer_than_10_beats": int(sum(r.n < 10 for r in ecg)),
                                                     "median_ecg_snr_db": float(np.median([q.get("snr_db", np.nan) for q in ecg_q]))},
            "splits": {"n": n_splits, "dev_fit": len(splits[0].dev_fit), "dev_cal": len(splits[0].dev_cal),
                       "dev_unknown": len(splits[0].dev_unknown), "enrolled": len(splits[0].enrolled),
                       "unknown": len(splits[0].unknown)},
            "table": aggregate(rows), "paired_tests": tests, "per_split": rows, "runtime_s": time.time() - t0}
