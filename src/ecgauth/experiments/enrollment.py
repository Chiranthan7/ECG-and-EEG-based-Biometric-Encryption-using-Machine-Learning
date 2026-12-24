"""Enrollment-method study on real ECG (ECG-ID): single vs multi-recording enrollment,
per-user templates, global vs subject-specific (cohort-normalised) thresholds and
quality-aware enrollment. Results go to ``experiments/results/enrollment.json``.

Design (identical comparisons for every method)
-----------------------------------------------
Only persons with >= 3 recordings ("eligible", 41 persons; for all of them the first two
recordings are from the same day) can be enrolled with two recordings and still be probed.
Per repetition:

* eligible persons -> ``dev_cal`` (1/3, threshold calibration) and ``eval`` (2/3);
* the other persons -> ``dev_fit`` (LDA background), ``dev_unknown`` and ``unknown``
  (never-enrolled impostors for calibration and evaluation).

Probes of an eligible person are its recordings 3, 4, ... for *every* method, so methods
differ only in how the template is built. Thresholds of every method are set on dev data
with that same method. Cohort statistics for subject-specific thresholds come from
``dev_fit`` attempts only.

A separate exploratory analysis uses the 9 persons with >= 3 recording days: two
recordings from day 1 versus one from day 1 plus one from day 2, probed on days >= 3.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..evaluation import metrics
from ..fusion.fusion import Thresholds
from ..models.verifiers import make_verifier
from ..utils.logging import get_logger
from ..utils.seeding import child_rng
from .data import ECGRecordFeatures

log = get_logger(__name__)

K = 5
QUALITY_MIN = 0.9
METHODS = ("single", "single_quality", "multi_pooled", "multi_template", "multi_quality",
           "single_znorm", "multi_pooled_znorm", "single_znorm_heldout")
LABELS = {"single": "1 recording, centroid (current)", "single_quality": "1 recording, beats with QC >= 0.9",
          "multi_pooled": "2 recordings, pooled centroid", "multi_template": "2 recordings, 2 templates (max)",
          "multi_quality": "2 recordings, beats with QC >= 0.9",
          "single_znorm": "1 recording + subject-specific threshold (Z-norm)",
          "multi_pooled_znorm": "2 recordings + subject-specific threshold (Z-norm)",
          "single_znorm_heldout": "1 recording + Z-norm, cohort not used to train the projection"}
N_HELDOUT_COHORT = 8


@dataclass
class EnrollSplit:
    seed: int
    dev_fit: list[str]
    dev_cal: list[str]
    dev_unknown: list[str]
    eval: list[str]
    unknown: list[str]


def make_enroll_splits(by_person: dict[str, list[ECGRecordFeatures]], n: int, master_seed: int = 0) -> list[EnrollSplit]:
    elig = sorted(p for p, r in by_person.items() if len(r) >= 3)
    other = sorted(p for p, r in by_person.items() if len(r) < 3)
    out = []
    for k in range(n):
        rng = child_rng(master_seed, "enroll-split", k)
        e = list(rng.permutation(elig))
        o = list(rng.permutation(other))
        n_cal = round(len(e) / 3)
        n_fit, n_du = round(0.5 * len(o)), round(0.16 * len(o))
        out.append(EnrollSplit(master_seed * 1000 + k, o[:n_fit], e[:n_cal], o[n_fit:n_fit + n_du], e[n_cal:], o[n_fit + n_du:]))
    return out


def _wins(n: int) -> list[np.ndarray]:
    return [np.arange(i, i + K) for i in range(0, n - K + 1, K)]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class _Embedder:
    def __init__(self, by_person, dev_fit, fset):
        X = np.vstack([r.features[fset] for p in dev_fit for r in by_person[p]])
        y = np.concatenate([[p] * r.n for p in dev_fit for r in by_person[p]])
        self.v = make_verifier("lda").fit_background(X, y)
        self.fset = fset
        self._cache: dict[str, np.ndarray] = {}

    def beats(self, r: ECGRecordFeatures) -> np.ndarray:
        if r.key not in self._cache:
            self._cache[r.key] = self.v.embed(self.v._impute(r.features[self.fset]))
        return self._cache[r.key]

    def attempts(self, r: ECGRecordFeatures) -> np.ndarray:
        E = self.beats(r)
        return np.stack([E[w].mean(axis=0) for w in _wins(r.n)]) if r.n >= K else np.zeros((0, E.shape[1]))


def _template(emb: _Embedder, recs: list[ECGRecordFeatures], method: str) -> np.ndarray:
    """(T, d) unit templates; score = max cosine over rows."""
    base = method.replace("_znorm_heldout", "").replace("_znorm", "")
    use = recs[:1] if base.startswith("single") else recs[:2]
    if base.endswith("quality"):
        rows = []
        for r in use:
            E, q = emb.beats(r), r.beat_quality
            keep = q >= QUALITY_MIN
            if keep.sum() < K:                              # fall back to the best K beats
                keep = np.argsort(q)[::-1][:K]
            rows.append(E[keep])
        return _unit(np.vstack(rows).mean(axis=0))[None, :]
    if base == "multi_template":
        return _unit(np.stack([emb.beats(r).mean(axis=0) for r in use]))
    return _unit(np.vstack([emb.beats(r) for r in use]).mean(axis=0))[None, :]


def _scores(A: np.ndarray, T: np.ndarray) -> np.ndarray:
    return (_unit(A) @ T.T).max(axis=1)


def _evaluate(emb, by_person, enrolled, unknown, method, cohort, probe_rec=lambda recs: recs[2:]):
    """Genuine / enrolled-impostor / unknown-impostor scores with owners and probe-day labels."""
    T = {u: _template(emb, by_person[u], method) for u in enrolled}
    norm = {}
    if "_znorm" in method:
        for u in enrolled:
            c = _scores(cohort, T[u])
            norm[u] = (c.mean(), c.std() + 1e-9)
    out = defaultdict(list)

    def add(kind, s, owner, u, cross=None):
        if u in norm:
            s = (s - norm[u][0]) / norm[u][1]
        out[kind].append(s)
        out[kind + "_owner"].append(np.full(len(s), owner))
        out[kind + "_user"].append(np.full(len(s), u))
        if cross is not None:
            out[kind + "_cross"].append(np.full(len(s), cross))

    for p in enrolled:
        enr_dates = {r.rec_date for r in by_person[p][:2]}
        for r in probe_rec(by_person[p]):
            A = emb.attempts(r)
            if not len(A):
                continue
            for u in enrolled:
                add("genuine" if u == p else "enrolled_impostor", _scores(A, T[u]), p, u, r.rec_date not in enr_dates)
    for p in unknown:
        for r in by_person[p]:
            A = emb.attempts(r)
            if len(A):
                for u in enrolled:
                    add("unknown_impostor", _scores(A, T[u]), p, u)
    return {k: np.concatenate(v) for k, v in out.items()}


def _metrics(ev: dict, dev: dict) -> dict:
    thr = Thresholds.from_scores(dev["genuine"], np.concatenate([dev["enrolled_impostor"], dev["unknown_impostor"]]))
    g, u, e = ev["genuine"], ev["unknown_impostor"], ev["enrolled_impostor"]
    res = {"eer_unk": metrics.eer(g, u)[0], "eer_enr": metrics.eer(g, e)[0],
           "eer_unk_cross_day": metrics.eer(g[ev["genuine_cross"]], u)[0] if ev["genuine_cross"].any() else float("nan")}
    wg, wu = metrics.balance_weights(ev["genuine_owner"]), metrics.balance_weights(ev["unknown_impostor_owner"])
    res["eer_unk_balanced"] = metrics.weighted_eer(g, u, wg, wu)
    for op in ("eer", "far1"):
        t = getattr(thr, op)
        res[f"frr@{op}"] = float(np.mean(g < t))
        res[f"far_unk@{op}"] = float(np.mean(u >= t))
        res[f"far_enr@{op}"] = float(np.mean(e >= t))
        per_user = [np.mean(g[ev["genuine_owner"] == p] < t) for p in np.unique(ev["genuine_owner"])]
        res[f"users_frr_over_20pct@{op}"] = float(np.mean(np.array(per_user) > 0.2))
        unk_users = [np.mean(u[ev["unknown_impostor_owner"] == p] >= t) for p in np.unique(ev["unknown_impostor_owner"])]
        res[f"worst_unknown_far@{op}"] = float(np.max(unk_users))
    return res


def _timing(emb, by_person, users, method) -> dict:
    t0 = time.perf_counter()
    T = {u: _template(emb, by_person[u], method) for u in users}
    t_enr = (time.perf_counter() - t0) / len(users)
    A = np.vstack([emb.attempts(by_person[u][-1]) for u in users])
    t0 = time.perf_counter()
    for u in users:
        _scores(A, T[u])
    t_ver = (time.perf_counter() - t0) / (len(A) * len(users))
    return {"template_ms_per_user": 1e3 * t_enr, "score_us_per_comparison": 1e6 * t_ver}


def run_enrollment_study(corpus: list[ECGRecordFeatures], n_splits: int = 10, seed: int = 0, fset: str = "waveform") -> dict:
    by_person: dict[str, list[ECGRecordFeatures]] = defaultdict(list)
    for r in corpus:
        by_person[r.person].append(r)
    for p in by_person:
        by_person[p].sort(key=lambda r: (r.rec_date, r.rec_index))
    splits = make_enroll_splits(by_person, n_splits, seed)
    rows, timing = [], []
    for sp in splits:
        emb = _Embedder(by_person, sp.dev_fit, fset)
        cohort = np.vstack([emb.attempts(r) for p in sp.dev_fit for r in by_person[p]])
        # control: Z-norm cohort that the projection was NOT trained on (projection uses fewer persons)
        emb_h = _Embedder(by_person, sp.dev_fit[:-N_HELDOUT_COHORT], fset)
        cohort_h = np.vstack([emb_h.attempts(r) for p in sp.dev_fit[-N_HELDOUT_COHORT:] for r in by_person[p]])
        for m in METHODS:
            e_m, c_m = (emb_h, cohort_h) if m.endswith("_heldout") else (emb, cohort)
            dev = _evaluate(e_m, by_person, sp.dev_cal, sp.dev_unknown, m, c_m)
            ev = _evaluate(e_m, by_person, sp.eval, sp.unknown, m, c_m)
            rows.append({"split": sp.seed, "method": m, **_metrics(ev, dev)})
            timing.append({"method": m, **_timing(e_m, by_person, sp.eval, m)})
        log.info("enrollment split %d done", sp.seed)
    n_dev = len(splits[0].dev_fit) + len(splits[0].dev_cal) + len(splits[0].dev_unknown)
    n_test = len(splits[0].eval) + len(splits[0].unknown)
    table, tests = [], {}
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        agg = {"method": m, "label": LABELS[m]}
        for k in rs[0]:
            if k not in ("split", "method"):
                mean, lo, hi = metrics.mean_ci([r[k] for r in rs])
                agg[k] = {"mean": mean, "ci95": [lo, hi]}
        t = timing_m = [x for x in timing if x["method"] == m]
        agg["timing"] = {k: float(np.mean([x[k] for x in t])) for k in timing_m[0] if k != "method"}
        table.append(agg)
        if m != "single":
            for k in ("eer_unk", "eer_unk_balanced", "eer_unk_cross_day", "frr@eer", "far_unk@eer", "frr@far1"):
                d = np.array([a[k] - b[k] for a, b in zip(rs, [r for r in rows if r["method"] == "single"], strict=True)])
                tests[f"{m}_vs_single:{k}"] = metrics.corrected_resampled_ttest(d, n_dev, n_test)
    return {"design": __doc__.split("Design")[1].strip(), "n_splits": n_splits,
            "persons": {"eligible": sum(len(v) >= 3 for v in by_person.values()), "eval_per_split": len(splits[0].eval),
                        "dev_cal_per_split": len(splits[0].dev_cal), "unknown_per_split": len(splits[0].unknown),
                        "dev_fit_per_split": len(splits[0].dev_fit)},
            "table": table, "per_split": rows, "paired_vs_single": tests,
            "multi_session": multi_session_study(by_person, fset, splits)}


def multi_session_study(by_person, fset, splits) -> dict:
    """Exploratory: 2 recordings from day 1 vs 1 recording from day 1 + 1 from day 2 (and 1 recording
    as reference), probed on days >= 3 only. Users: >= 3 recording days and >= 2 recordings on day 1,
    so every variant uses exactly the same users, probes and impostors."""

    def days(p):
        return sorted({r.rec_date for r in by_person[p]})

    users = sorted(p for p in by_person if len(days(p)) >= 3
                   and sum(r.rec_date == days(p)[0] for r in by_person[p]) >= 2)
    rows = []
    for sp in splits:
        emb = _Embedder(by_person, sp.dev_fit, fset)          # eligible persons are never in dev_fit
        impostor_persons = sp.unknown
        row = {"split": sp.seed, "n_users": len(users)}
        for name in ("day1_x1", "day1_x2", "day1_day2"):
            gen, imp = [], []
            for p in users:
                d = days(p)
                d1 = [r for r in by_person[p] if r.rec_date == d[0]]
                d2 = [r for r in by_person[p] if r.rec_date == d[1]]
                enr = {"day1_x1": d1[:1], "day1_x2": d1[:2], "day1_day2": d1[:1] + d2[:1]}[name]
                T = _unit(np.vstack([emb.beats(r) for r in enr]).mean(axis=0))[None, :]
                gen += [_scores(emb.attempts(r), T) for r in by_person[p] if r.rec_date in d[2:]]
                imp += [_scores(emb.attempts(r), T) for q in impostor_persons for r in by_person[q]]
            row[name] = metrics.eer(np.concatenate(gen), np.concatenate(imp))[0]
        rows.append(row)
    out = {"users": users, "n_users": len(users), "per_split": rows}
    for name in ("day1_x1", "day1_x2", "day1_day2"):
        m, lo, hi = metrics.mean_ci([r[name] for r in rows])
        out[name] = {"mean": m, "ci95": [lo, hi]}
    d = np.array([r["day1_day2"] - r["day1_x2"] for r in rows])
    out["day1_day2_minus_day1_x2"] = {"mean": float(d.mean()), "splits_better": int(np.sum(d < 0)), "n": len(d)}
    out["note"] = ("Exploratory only: very few users qualify, the users are the same in every split (only the "
                   "background model and impostors change), so split-to-split variation understates uncertainty.")
    return out
