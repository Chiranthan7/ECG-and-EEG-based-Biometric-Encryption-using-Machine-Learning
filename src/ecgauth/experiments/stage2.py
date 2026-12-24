"""Stage-2 studies: multi-seed stability, identity-strength and session-variability sensitivity,
EEG identity controls, and the extended fusion comparison. Output: ``experiments/results/stage2.json``.

Every repetition uses the corrected Track C protocol (one synthetic EEG recording per ECG
recording, see ``build_aligned_eeg_corpus``) and the fixed pipelines selected in Stage 1
(ECG: waveform features + LDA; EEG: LDA). "Seed" means the master seed of the repetition
scheme: it changes the person splits, the ECG-EEG pairing and the EEG generator seed. The
90 ECG-ID persons are the same in every seed, so seeds measure the stability of conclusions
under protocol randomness - not sampling from a new population.

Statistics: per-split paired differences are tested with the Nadeau-Bengio corrected
resampled t-test (persons are shared between splits; the naive t-test/Wilcoxon is
anti-conservative), and per split with a paired person-level bootstrap.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from joblib import Parallel, delayed

from ..evaluation import metrics
from ..synthetic_eeg.generator import GeneratorConfig, SyntheticEEGGenerator
from ..utils.logging import get_logger
from .data import build_aligned_eeg_corpus, build_eeg_corpus
from .pipeline import (
    ModalityRun,
    cross_modal_attacks,
    evaluate_fusion,
    evaluate_single,
    paired_person_delta,
    run_ecg,
    run_eeg,
    run_eeg_standalone,
    run_feature_fusion,
)
from .protocol import ProtocolBuilder, ScoreSet, make_splits

log = get_logger(__name__)

K = 5
ECG_CFG = ("lda", "waveform")
EEG_VERIFIER = "lda"
SEEDS = (0, 1, 2, 3, 4)
SCENARIO_LAMBDA = {"A": 0.0, "B": 0.25, "C": 0.5, "D": 1.0}
LAMBDA_GRID = (0.0, 0.1, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0)
SESSION_VAR_GRID = (0.5, 1.0, 2.0, 4.0)
N_PERM = 200
N_EEG_SUBJECTS = 90            # Track B: as in Stage 1 (E2), one synthetic subject per ECG-ID person
SCORE_METHODS = ("score_sum", "score_weighted", "score_quality", "score_adaptive")
DECISION_METHODS = ("decision_and", "decision_or", "decision_sum_floor")


# ---------------------------------------------------------------------------- helpers
def _row_single(res: dict) -> dict:
    out = {}
    for kind, tag in (("unknown_impostor", "unk"), ("enrolled_impostor", "enr")):
        r = res[kind]
        if "eer" in r:
            out[f"eer_{tag}"] = r["eer"]
        if "person" in r:
            out[f"eer_{tag}_bal"] = r["person"]["eer_balanced"]
        for op in ("eer", "far1"):
            if f"op_{op}" in r:
                out[f"far_{tag}@{op}"] = r[f"op_{op}"]["far"]
                out[f"frr@{op}"] = r[f"op_{op}"]["frr"]
    for cond in ("same_day", "cross_day"):
        if f"{cond}_vs_enrolled" in res:
            out[f"eer_{cond}"] = res[f"{cond}_vs_enrolled"]["eer"]
        if f"{cond}_vs_unknown" in res:
            r = res[f"{cond}_vs_unknown"]
            out[f"eer_unk_{cond}"] = r["eer"]
            if "op_eer" in r:
                out[f"frr_{cond}@eer"] = r["op_eer"]["frr"]
    for op in ("eer", "far1"):
        if f"frr_cross_day@{op}" in res.get("unknown_impostor", {}):
            out[f"frr_cross_day@{op}"] = res["unknown_impostor"][f"frr_cross_day@{op}"]
    return out


def _permute_rows(run: ModalityRun, seed: int) -> ModalityRun:
    """Negative control: shuffle evaluation EEG attempts across attempts (EEG no longer matches the claim)."""
    ev = run.eval
    perm = np.random.default_rng(seed).permutation(len(ev.S))
    q = ev.quality[perm] if ev.quality is not None else None
    return ModalityRun(run.dev, ScoreSet(ev.S[perm], ev.owners, ev.users, ev.condition, q))


def _fusion_rows(ecg_run, eeg_run, b, sp, base: dict, full: bool) -> list[dict]:
    runs = {"ecg": ecg_run, "eeg": eeg_run}
    fus, fm = evaluate_fusion(runs)
    rows = [{**base, "method": "ecg_only", **_row_single(evaluate_single(ecg_run))},
            {**base, "method": "eeg_only", **_row_single(evaluate_single(eeg_run))}]
    for rule in ("sum", "weighted", "quality", "adaptive"):
        rows.append({**base, "method": f"score_{rule}", **_row_single(fus[rule])})
    for rule in ("and", "or", "sum_floor"):
        rows.append({**base, "method": f"decision_{rule}", **_row_single(fus[rule])})
    sc = fus["_scores"]["unknown_impostor"]
    og, oi = sc["owners"]
    d = paired_person_delta(*sc["sum"], *sc["single"]["ecg"], og, oi, n_boot=200, seed=sp.seed)
    rows[2]["delta_vs_ecg_bal"] = d["delta"]
    rows[2]["delta_vs_ecg_bal_ci"] = d["ci95"]
    rows.append({**base, "weight_eeg": fus["weights"]["eeg"], "method": "_weights",
                 "eeg_informative": float(fm.modalities["eeg"].calibrator.informative)})
    if full:
        perm, _ = evaluate_fusion({"ecg": ecg_run, "eeg": _permute_rows(eeg_run, sp.seed + 17)})
        rows.append({**base, "method": "score_sum_eeg_permuted", **_row_single(perm["sum"])})
        rows.append({**base, "method": "feature_level", **_row_single(evaluate_single(
            run_feature_fusion(b, sp, "lda", ECG_CFG[1])))})
        rows.append({**base, "method": "feature_level_eeg_permuted", **_row_single(evaluate_single(
            run_feature_fusion(b, sp, "lda", ECG_CFG[1], permute_eeg=sp.seed)))})
        for attack, res in cross_modal_attacks(runs, fm, sp.seed).items():
            rows.append({**base, "method": f"attack:{attack}", **{k: v for k, v in res.items() if k != "n"}})
    return rows


def _track_c_split(corpus, sp, settings: list[tuple[str, dict, bool]], session_mode: str = "independent") -> list[dict]:
    """settings: (label, generator overrides incl. identity_strength, full=run controls/attacks)."""
    b0 = ProtocolBuilder(corpus, K)
    ecg_run = run_ecg(b0, sp, *ECG_CFG)
    rows = []
    for label, over, full in settings:
        t = time.time()
        eeg = build_aligned_eeg_corpus(corpus, "C", seed=sp.seed, pairing_seed=sp.seed, session_mode=session_mode, **over)
        b = ProtocolBuilder(corpus, K, eeg)
        eeg_run = run_eeg(b, sp, EEG_VERIFIER)
        base = {"split": sp.seed, "master_seed": sp.seed // 1000, "setting": label, "session_mode": session_mode, **over}
        rows += _fusion_rows(ecg_run, eeg_run, b, sp, base, full)
        log.debug("track C %s split %d %.1fs", label, sp.seed, time.time() - t)
    return rows


# ---------------------------------------------------------------------------- Track B controls
def _null_permutation(run: ModalityRun, n_perm: int, seed: int) -> dict:
    """Subject-label permutation test on the evaluation score matrix: probe owners are permuted
    among enrolled subjects (unknown probes keep their role), so 'genuine' comparisons become random."""
    ev = run.eval
    obs = metrics.eer(ev.values("genuine"), ev.values("unknown_impostor"))[0]
    rng = np.random.default_rng(seed)
    users = np.array(ev.users)
    null = []
    for _ in range(n_perm):
        mapping = dict(zip(users, rng.permutation(users), strict=True))
        owners = np.array([mapping.get(o, o) for o in ev.owners])
        ss = ScoreSet(ev.S, owners, ev.users, ev.condition)
        null.append(metrics.eer(ss.values("genuine"), ss.values("unknown_impostor"))[0])
    null = np.array(null)
    return {"observed_eer": obs, "null_mean": float(null.mean()), "null_p05": float(np.quantile(null, 0.05)),
            "p_value": float((1 + np.sum(null <= obs)) / (1 + n_perm))}


def _metadata_corpus(corpus, seed: int, over: dict):
    """Generator metadata only: artefact counts and mean amplitudes per type and the recording UUID -
    information that a leaky pipeline could pick up but that must carry no identity."""
    gen = SyntheticEEGGenerator(GeneratorConfig.scenario("C", **over), seed)
    sessions = {}
    for (s, ses), v in corpus.sessions.items():
        rec = gen.generate_recording(s, ses)
        f = []
        for t in ("blink", "emg", "pop"):
            ev = [e for e in rec.events if e["type"] == t]
            f += [len(ev), float(np.mean([abs(e["amp_uv"]) for e in ev])) if ev else 0.0]
        f.append(int(rec.uid[:6], 16) / 16**6)
        sessions[(s, ses)] = replace(v, features=np.tile(f, (len(v.features), 1)).astype(float))
    return replace(corpus, sessions=sessions)


def _sqi_corpus(corpus):
    """Signal-quality index and clean flag only (SQI depends on EEG amplitude, a subject property)."""
    return replace(corpus, sessions={k: replace(v, features=np.c_[v.quality, v.clean.astype(float)])
                                     for k, v in corpus.sessions.items()})


def session_index_leakage(seed: int, n_subjects: int = 40, n_seeds: int = 6) -> dict:
    """Cross-subject similarity of recordings that share a session index vs those that do not, at
    lambda = 0. A shared per-session-index component in the generator would make the former larger."""
    from scipy import stats

    from ..models.verifiers import make_verifier

    same, diff = [], []
    for k in range(n_seeds):
        c = build_eeg_corpus("C", seed + k, n_subjects, 3, identity_strength=0.0)
        half = n_subjects // 2
        X = np.vstack([c.sessions[(s, j)].features for s in range(half) for j in range(3)])
        y = np.concatenate([[s] * len(c.sessions[(s, j)].features) for s in range(half) for j in range(3)])
        v = make_verifier("lda").fit_background(X, y)
        M = {}
        for s in range(half, n_subjects):
            for j in range(3):
                e = v.embed(v._impute(c.sessions[(s, j)].features)).mean(axis=0)
                M[(s, j)] = e / np.linalg.norm(e)
        for a in range(half, n_subjects):
            for b in range(a + 1, n_subjects):
                for ja in range(3):
                    for jb in range(3):
                        (same if ja == jb else diff).append(float(M[(a, ja)] @ M[(b, jb)]))
    p = float(stats.mannwhitneyu(same, diff).pvalue)
    return {"same_index_mean_cos": float(np.mean(same)), "different_index_mean_cos": float(np.mean(diff)),
            "n_same": len(same), "n_different": len(diff), "mannwhitney_p": p}


def _track_b_split(sp, scenario_settings: list[tuple[str, dict]], controls: bool) -> list[dict]:
    rows = []
    for label, over in scenario_settings:
        corpus = build_eeg_corpus("C", sp.seed, N_EEG_SUBJECTS, 3, **over)
        run = run_eeg_standalone(corpus, sp, EEG_VERIFIER)
        base = {"split": sp.seed, "master_seed": sp.seed // 1000 - 10_000, "setting": label, **over}   # Track B split seeds are offset by 10 000
        rows.append({**base, "method": "eeg_lda", **_row_single(evaluate_single(run))})
        if controls:
            p = _null_permutation(run, N_PERM, sp.seed)
            rows.append({**base, "method": "control:label_permutation", **p, "perm_significant": float(p["p_value"] < 0.05)})
            shuf = build_eeg_corpus("C", sp.seed, N_EEG_SUBJECTS, 3, shuffle_identity=True, **over)
            ctrl = {"control:generator_metadata_only": run_eeg_standalone(_metadata_corpus(corpus, sp.seed, over), sp, "zscore"),
                    "control:sqi_only": run_eeg_standalone(_sqi_corpus(corpus), sp, "zscore"),
                    "control:random_identity_assignment": run_eeg_standalone(shuf, sp, EEG_VERIFIER)}
            for name, r in ctrl.items():
                p = _null_permutation(r, N_PERM, sp.seed)
                rows.append({**base, "method": name, **_row_single(evaluate_single(r)), "perm_p": p["p_value"],
                             "perm_null_mean": p["null_mean"], "perm_significant": float(p["p_value"] < 0.05)})
    return rows


# ---------------------------------------------------------------------------- aggregation
def _num(rows, k):
    return [r[k] for r in rows if isinstance(r.get(k), int | float) and np.isfinite(r[k])]


def aggregate(rows: list[dict], keys=("setting", "method")) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    out = []
    for key, rs in groups.items():
        agg = dict(zip(keys, key, strict=True))
        agg["n_splits"] = len(rs)
        seeds = sorted({r["master_seed"] for r in rs})
        agg["n_seeds"] = len(seeds)
        for m in sorted({k for r in rs for k in r}):
            v = _num(rs, m)
            if m in ("split", "master_seed") or not v or m in keys:
                continue
            mean, lo, hi = metrics.mean_ci(v)
            per_seed = [float(np.mean(_num([r for r in rs if r["master_seed"] == s], m))) for s in seeds]
            agg[m] = {"mean": mean, "ci95_naive": [lo, hi], "per_seed_means": per_seed,
                      "seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                      "seed_range": [min(per_seed), max(per_seed)]}
        out.append(agg)
    return out


def paired_tests(rows: list[dict], setting: str, a: str, b: str, metric: str, n_train: int, n_test: int) -> dict:
    ra = {r["split"]: r for r in rows if r["setting"] == setting and r["method"] == a and metric in r}
    rb = {r["split"]: r for r in rows if r["setting"] == setting and r["method"] == b and metric in r}
    common = sorted(set(ra) & set(rb))
    d = np.array([ra[s][metric] - rb[s][metric] for s in common])
    out = {"all_splits": metrics.corrected_resampled_ttest(d, n_train, n_test)}
    seeds = sorted({s // 1000 for s in common})
    per = {}
    for m in seeds:
        dm = np.array([ra[s][metric] - rb[s][metric] for s in common if s // 1000 == m])
        per[str(m)] = metrics.corrected_resampled_ttest(dm, n_train, n_test)
    out["per_seed"] = per
    out["seeds_same_sign_as_overall"] = int(sum(np.sign(v["mean"]) == np.sign(out["all_splits"]["mean"]) for v in per.values()))
    out["seeds_significant"] = int(sum(v["p"] < 0.05 for v in per.values()))
    return out


# ---------------------------------------------------------------------------- driver
def run_stage2(corpus, out_path, n_splits: int = 10, seeds=SEEDS, n_jobs: int = 4, quick: bool = False) -> dict:
    from ..utils.io import write_json

    t0 = time.time()
    rpp = {}
    for r in corpus:
        rpp[r.person] = rpp.get(r.person, 0) + 1
    splits = {m: make_splits(rpp, n_splits, m) for m in seeds}
    n_train = len(splits[seeds[0]][0].dev_fit) + len(splits[seeds[0]][0].dev_cal) + len(splits[seeds[0]][0].dev_unknown)
    n_test = len(splits[seeds[0]][0].enrolled) + len(splits[seeds[0]][0].unknown)

    scen = [(f"scenario_{s}", {"identity_strength": lam}, True) for s, lam in SCENARIO_LAMBDA.items()]
    jobs = []
    for m in seeds:
        for sp in splits[m]:
            settings = list(scen)
            if m == seeds[0]:
                settings += [(f"lambda_{lam}", {"identity_strength": lam}, False) for lam in LAMBDA_GRID
                             if lam not in SCENARIO_LAMBDA.values()]
                settings += [(f"session_var_{v}", {"identity_strength": 0.5, "session_variability": v}, False)
                             for v in SESSION_VAR_GRID if v != 1.0]
            jobs.append(delayed(_track_c_split)(corpus, sp, settings))
    # sensitivity: same-day ECG recordings share one EEG session (session fingerprint), seed 0 only
    for sp in splits[seeds[0]]:
        jobs.append(delayed(_track_c_split)(corpus, sp, [(f"day_sessions_{s}", {"identity_strength": lam}, False)
                                                         for s, lam in SCENARIO_LAMBDA.items()], "day"))
    log.info("stage2: %d Track C jobs", len(jobs))
    rows_c = [r for rs in Parallel(n_jobs=n_jobs)(jobs) for r in rs]
    log.info("stage2: Track C done in %.0fs", time.time() - t0)

    subj = {str(i): 3 for i in range(N_EEG_SUBJECTS)}
    esplits = {m: make_splits(subj, n_splits, 10_000 + m) for m in seeds}
    jobs = []
    for m in seeds:
        for sp in esplits[m]:
            settings = [(f"scenario_{s}", {"identity_strength": lam}) for s, lam in SCENARIO_LAMBDA.items()]
            if m == seeds[0]:
                settings += [(f"lambda_{lam}", {"identity_strength": lam}) for lam in LAMBDA_GRID
                             if lam not in SCENARIO_LAMBDA.values()]
                settings += [(f"session_var_{v}", {"identity_strength": 0.5, "session_variability": v})
                             for v in SESSION_VAR_GRID if v != 1.0]
            jobs.append(delayed(_track_b_split)(sp, settings, controls=(m == seeds[0])))
    rows_b = [r for rs in Parallel(n_jobs=n_jobs)(jobs) for r in rs]
    log.info("stage2: Track B done in %.0fs", time.time() - t0)

    tests = {}
    for s in SCENARIO_LAMBDA:
        for metric in ("eer_unk", "eer_unk_same_day", "eer_unk_cross_day"):
            tests[f"day_sessions_{s}:score_sum_vs_ecg_only:{metric}"] = paired_tests(
                rows_c, f"day_sessions_{s}", "score_sum", "ecg_only", metric, n_train, n_test)
    for lab in [f"lambda_{lam}" for lam in LAMBDA_GRID if lam not in SCENARIO_LAMBDA.values()] + \
            [f"session_var_{v}" for v in SESSION_VAR_GRID if v != 1.0]:
        for metric in ("eer_unk", "eer_unk_cross_day"):
            tests[f"{lab}:score_sum_vs_ecg_only:{metric}"] = paired_tests(rows_c, lab, "score_sum", "ecg_only", metric,
                                                                          n_train, n_test)
    for s in SCENARIO_LAMBDA:
        st = f"scenario_{s}"
        for meth in (*SCORE_METHODS, "feature_level", "score_sum_eeg_permuted"):
            for metric in ("eer_unk", "eer_unk_bal", "eer_unk_cross_day", "eer_unk_same_day"):
                tests[f"{st}:{meth}_vs_ecg_only:{metric}"] = paired_tests(rows_c, st, meth, "ecg_only", metric, n_train, n_test)
        for metric in ("far_unk@eer", "frr@eer", "far_unk@far1", "frr@far1"):
            for meth in ("decision_sum_floor", "score_adaptive", "score_quality"):
                tests[f"{st}:{meth}_vs_score_sum:{metric}"] = paired_tests(rows_c, st, meth, "score_sum", metric, n_train, n_test)
        tests[f"{st}:feature_level_vs_eeg_permuted:eer_unk"] = paired_tests(
            rows_c, st, "feature_level", "feature_level_eeg_permuted", "eer_unk", n_train, n_test)
    person_ci = {}
    for s in SCENARIO_LAMBDA:
        rs = [r for r in rows_c if r["setting"] == f"scenario_{s}" and r["method"] == "score_sum"]
        person_ci[f"scenario_{s}"] = {"splits": len(rs),
                                      "ci_below_zero": int(sum(r["delta_vs_ecg_bal_ci"][1] < 0 for r in rs)),
                                      "ci_above_zero": int(sum(r["delta_vs_ecg_bal_ci"][0] > 0 for r in rs))}
    sweep_c = aggregate([r for r in rows_c if r["master_seed"] == seeds[0] and r.get("session_mode") == "independent"])
    sweep_b = aggregate([r for r in rows_b if r["master_seed"] == seeds[0]])
    res = {"design": __doc__, "seeds": list(seeds), "n_splits_per_seed": n_splits,
           "sweeps_seed0": {"track_c": sweep_c, "track_b": sweep_b,
                            "note": f"identity-strength and session-variability sweeps: master seed {seeds[0]} only"},
           "persons": {"n_train_dev": n_train, "n_test_eval": n_test},
           "track_c": {"table": aggregate(rows_c), "paired_tests": tests, "person_bootstrap_sum_vs_ecg": person_ci,
                       "per_split": rows_c},
           "track_b": {"table": aggregate(rows_b), "per_split": rows_b,
                       "session_index_leakage": session_index_leakage(777)},
           "runtime_s": time.time() - t0}
    write_json(out_path, res)
    return res
