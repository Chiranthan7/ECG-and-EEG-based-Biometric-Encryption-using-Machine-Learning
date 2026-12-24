"""Attempt-scoring study: mean-of-beats (default since v1) vs min-of-beats vs second-min.

Question: should the hardened rule (every beat must match) replace the mean rule that tolerates
heartbeat splicing, and at what cost to genuine users? Output: ``experiments/results/scoring.json``.

Design (all rules evaluated on *identical* splits, probes and spliced attempts)
-------------------------------------------------------------------------------
* 5 master seeds x 10 splits, fixed ECG pipeline (waveform features + LDA). Each rule is
  calibrated on its own development scores (thresholds at the development EER and FAR <= 1%),
  so a rule cannot look secure by borrowing another rule's thresholds.
* ECG-only: EER, person-balanced EER, FAR / FRR at both operating points, cross-day EER, and the
  genuine rejection rate of every evaluation person (subject-level comparison).
* Splicing: every genuine evaluation attempt with k = 1..4 of its 5 beats replaced by beats of a
  random other evaluation person (same positions and donors for every rule; beat-level, no
  boundary artefacts = attacker-favourable).
* Multimodal (Track C, scenarios C and D, independent EEG sessions): calibrated score-sum fusion of
  each ECG rule with the same synthetic EEG; spliced ECG combined with the attacker's own EEG, or with
  the victim's stolen EEG.
* Paired differences (rule - mean) over all splits: Nadeau-Bengio corrected resampled t-test.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from joblib import Parallel, delayed

from ..evaluation import metrics
from ..fusion.fusion import Thresholds
from ..models.verifiers import make_verifier
from ..utils.logging import get_logger
from .data import build_aligned_eeg_corpus
from .pipeline import _enroll_ecg, _probes, dev_impostors, evaluate_fusion, evaluate_single, run_ecg, run_eeg
from .protocol import ProtocolBuilder, make_splits

log = get_logger(__name__)
RULES = ("mean", "min", "second_min")
K = 5
SPLICE_K = (1, 2, 3, 4)
OPS = ("eer", "far1")


def _single_row(res: dict) -> dict:
    u, e = res["unknown_impostor"], res["enrolled_impostor"]
    out = {"eer_unk": u["eer"], "eer_unk_bal": u["person"]["eer_balanced"], "eer_enr": e["eer"]}
    for op in OPS:
        out[f"frr@{op}"] = u[f"op_{op}"]["frr"]
        out[f"far_unk@{op}"] = u[f"op_{op}"]["far"]
        out[f"far_enr@{op}"] = e[f"op_{op}"]["far"]
    if "cross_day_vs_unknown" in res:
        out["eer_unk_cross_day"] = res["cross_day_vs_unknown"]["eer"]
    return out


def _splices(b, sp, seed):
    """Identical splice plan for every rule: (victim row, donor row, k, positions)."""
    probes = _probes(b, sp, "eval")
    rng = np.random.default_rng([seed, 4242])
    gen_rows = [i for i, a in enumerate(probes) if a.condition != "unknown"]
    plan = []
    for i in gen_rows:
        for k in SPLICE_K:
            d = int(rng.integers(len(probes)))
            while probes[d].owner == probes[i].owner:
                d = int(rng.integers(len(probes)))
            plan.append((i, d, k, rng.choice(K, k, replace=False)))
    return probes, plan


def _split_job(corpus, sp, scenarios) -> list[dict]:
    b0 = ProtocolBuilder(corpus, K)
    probes, plan = _splices(b0, sp, sp.seed)
    samples = b0.ecg_samples(probes, "waveform")
    rows, ecg_runs, splice_scores, thr = [], {}, {}, {}
    base = {"split": sp.seed, "master_seed": sp.seed // 1000}
    for rule in RULES:
        run = run_ecg(b0, sp, "lda", "waveform", scoring=rule)
        ecg_runs[rule] = run
        res = evaluate_single(run)
        thr[rule] = Thresholds.from_scores(run.dev.values("genuine"), dev_impostors(run.dev))
        row = {**base, "track": "ecg", "rule": rule, **_single_row(res)}
        # per-person genuine rejection at the development EER threshold
        ev = run.eval
        r_g, c_g = ev.pairs()["genuine"]
        g = ev.S[r_g, c_g]
        owners = ev.owners[r_g]
        row["per_person_frr"] = {p: float(np.mean(g[owners == p] < thr[rule].eer)) for p in np.unique(owners)}
        # splicing: same verifier fit as run_ecg (deterministic), templates of the evaluation users
        v = make_verifier("lda", attempt_scoring=rule).fit_background(*b0.ecg_background(sp.dev_fit, "waveform"))
        for u, X in _enroll_ecg(b0, b0.views(sp.enrolled, True), "waveform").items():
            v.enroll(u, X)
        att = []
        for i, d, _k, pos in plan:
            X = samples[i].copy()
            X[pos] = samples[d][pos]
            att.append(X)
        s = np.concatenate([v.score(att[j:j + 500], [probes[i].owner for i, *_ in plan[j:j + 500]]).diagonal()
                            for j in range(0, len(att), 500)])
        splice_scores[rule] = s
        ks = np.array([k for _, _, k, _ in plan])
        for k in SPLICE_K:
            for op in OPS:
                row[f"splice_{k}@{op}"] = float(np.mean(s[ks == k] >= getattr(thr[rule], op)))
        rows.append(row)
    for sc, lam in scenarios:
        eeg = build_aligned_eeg_corpus(corpus, "C", seed=sp.seed, pairing_seed=sp.seed, identity_strength=lam)
        b = ProtocolBuilder(corpus, K, eeg)
        eeg_run = run_eeg(b, sp, "lda")
        col = {u: j for j, u in enumerate(eeg_run.eval.users)}
        for rule in RULES:
            fus, fm = evaluate_fusion({"ecg": ecg_runs[rule], "eeg": eeg_run})
            row = {**base, "track": f"fusion_{sc}", "rule": rule, **_single_row(fus["sum"]),
                   "eer_unk_cross_day": fus["sum"].get("cross_day_vs_unknown", {}).get("eer", float("nan"))}
            ks = np.array([k for _, _, k, _ in plan])
            e_att = np.array([eeg_run.eval.S[d, col[probes[i].owner]] for i, d, _, _ in plan])
            e_vic = np.array([eeg_run.eval.S[i, col[probes[i].owner]] for i, d, _, _ in plan])
            for name, e in (("attacker_eeg", e_att), ("stolen_eeg", e_vic)):
                for op in OPS:
                    acc = fm.decide({"ecg": splice_scores[rule], "eeg": e}, "sum", op)
                    for k in SPLICE_K:
                        row[f"splice_{k}_{name}@{op}"] = float(np.mean(acc[ks == k]))
            rows.append(row)
    return rows


def _agg(rows):
    out = []
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, int | float) and k not in ("split", "master_seed")})
    for track in sorted({r["track"] for r in rows}):
        for rule in RULES:
            rs = [r for r in rows if r["track"] == track and r["rule"] == rule]
            if not rs:
                continue
            a = {"track": track, "rule": rule, "n_splits": len(rs)}
            for k in keys:
                v = [r[k] for r in rs if k in r and np.isfinite(r[k])]
                if v:
                    m, lo, hi = metrics.mean_ci(v)
                    seeds = sorted({r["master_seed"] for r in rs})
                    per_seed = [float(np.mean([r[k] for r in rs if r["master_seed"] == s and k in r])) for s in seeds]
                    a[k] = {"mean": m, "ci95": [lo, hi], "per_seed_means": per_seed}
            out.append(a)
    return out


def run_scoring_study(corpus, n_splits: int = 10, seeds=(0, 1, 2, 3, 4), scenarios=(("C", 0.5), ("D", 1.0)),
                      n_jobs: int = 4) -> dict:
    t0 = time.time()
    rpp = defaultdict(int)
    for r in corpus:
        rpp[r.person] += 1
    splits = [sp for m in seeds for sp in make_splits(dict(rpp), n_splits, m)]
    rows = [r for rs in Parallel(n_jobs=n_jobs)(delayed(_split_job)(corpus, sp, scenarios) for sp in splits) for r in rs]
    n_tr = len(splits[0].dev_fit) + len(splits[0].dev_cal) + len(splits[0].dev_unknown)
    n_te = len(splits[0].enrolled) + len(splits[0].unknown)
    tests = {}
    metric_keys = ["eer_unk", "eer_unk_bal", "eer_unk_cross_day", "frr@eer", "far_unk@eer", "frr@far1", "far_unk@far1",
                   *[f"splice_{k}@eer" for k in SPLICE_K], *[f"splice_{k}@far1" for k in SPLICE_K]]
    for track in sorted({r["track"] for r in rows}):
        ref = {r["split"]: r for r in rows if r["track"] == track and r["rule"] == "mean"}
        for rule in ("min", "second_min"):
            cur = {r["split"]: r for r in rows if r["track"] == track and r["rule"] == rule}
            for m in metric_keys + ([f"splice_3_{n}@eer" for n in ("attacker_eeg", "stolen_eeg")] if track != "ecg" else []):
                d = np.array([cur[s][m] - ref[s][m] for s in ref if m in ref[s] and m in cur[s]])
                if len(d):
                    tests[f"{track}:{rule}_minus_mean:{m}"] = metrics.corrected_resampled_ttest(d, n_tr, n_te)
    # subject level (ECG only, development EER thresholds): who pays for the hardened rule?
    subj = {}
    for rule in ("min", "second_min"):
        diffs, worse, better, over20_mean, over20_rule = [], 0, 0, [], []
        for s in sorted({r["split"] for r in rows}):
            a = next(r for r in rows if r["split"] == s and r["track"] == "ecg" and r["rule"] == "mean")["per_person_frr"]
            c = next(r for r in rows if r["split"] == s and r["track"] == "ecg" and r["rule"] == rule)["per_person_frr"]
            for p in a:
                diffs.append(c[p] - a[p])
                worse += c[p] > a[p]
                better += c[p] < a[p]
            over20_mean.append(np.mean([v > 0.2 for v in a.values()]))
            over20_rule.append(np.mean([v > 0.2 for v in c.values()]))
        d = np.array(diffs)
        subj[rule] = {"person_split_pairs": len(d), "frr_higher": int(worse), "frr_lower": int(better),
                      "frr_unchanged": int(len(d) - worse - better), "mean_frr_change": float(d.mean()),
                      "p95_frr_change": float(np.quantile(d, 0.95)), "max_frr_change": float(d.max()),
                      "share_users_frr_over_20pct_mean_rule": float(np.mean(over20_mean)),
                      "share_users_frr_over_20pct_this_rule": float(np.mean(over20_rule))}
    for r in rows:
        r.pop("per_person_frr", None)
    return {"design": __doc__, "seeds": list(seeds), "n_splits_per_seed": n_splits,
            "table": _agg(rows), "paired_tests": tests, "subject_level": subj, "per_split": rows,
            "runtime_s": time.time() - t0}
