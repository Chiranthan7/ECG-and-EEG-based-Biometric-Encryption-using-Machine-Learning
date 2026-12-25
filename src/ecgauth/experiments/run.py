"""Experiment runner: Tracks A (real ECG), B (synthetic EEG) and C (chimeric ECG + EEG).

Experiments (numbering follows the project plan):

E1  ECG baseline: feature-set x verifier grid, dev-based model selection, same-/cross-day,
    beats-per-attempt sweep, per-user EER, legacy v1 baseline.          (Track A)
E2  EEG baseline: verifiers x identity scenarios A-D, feature-group ablation.  (Track B)
E3  Multimodal fusion for scenarios A-D (E8-E11): ECG-only, EEG-only, feature-,
    score- (sum, weighted, quality, adaptive) and decision-level (AND, OR, sum+floor)
    fusion, EEG-permutation ablation, paired tests (naive and corrected for overlapping
    splits), same-day / cross-day breakdown.  (Track C)
E4  ECG robustness: noise, gain, baseline wander, mains on probes.      (Track A)
E5  EEG robustness: sensor noise and artefact rate on probes.           (Track B)
E6  Fusion robustness: degraded / missing modalities.                   (Track C)
E7  Cross-modal attacks: stolen ECG, stolen EEG, both stolen, zero effort. (Track C)

Track C uses one synthetic EEG recording per ECG recording, each its own EEG session
(``build_aligned_eeg_corpus``, session_mode="independent"): no EEG epoch is shared between
ECG recordings and enrollment/probe EEG never share session-level parameters, so EEG
identity comes only from lambda (see docs/methodology.md, Stage-2 corrections).

Every threshold, calibration, fusion weight and model choice is fitted on development
subjects only; evaluation subjects are never used for tuning. All results are written
with their per-split values so that confidence intervals can be recomputed.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np

from ..evaluation.metrics import corrected_resampled_ttest, mean_ci, paired_comparison
from ..features import eeg as eeg_features
from ..synthetic_eeg import montage
from ..utils.io import deep_update, load_yaml, write_json
from ..utils.logging import get_logger
from .data import build_aligned_eeg_corpus, build_degraded_ecg_corpus, build_ecg_corpus, build_eeg_corpus
from .pipeline import (
    cross_modal_attacks,
    evaluate_fusion,
    evaluate_single,
    per_user_eer,
    run_ecg,
    run_eeg,
    run_eeg_standalone,
    run_feature_fusion,
)
from .protocol import ProtocolBuilder, make_splits

log = get_logger(__name__)

DEFAULTS = {
    "seed": 0, "n_splits": 10, "k_beats": 5,
    "data": {"ecgid_root": "data/raw/ecgiddb", "cache_dir": ".cache"},
    "ecg": {"base_feature_sets": ["waveform", "fiducial", "spectral", "legacy"],
            "feature_sets": ["waveform", "fiducial", "spectral", "legacy", "waveform+fiducial", "waveform+spectral"],
            "verifiers": ["correlation", "zscore", "knn", "lda", "rf"], "k_sweep": [1, 3, 5, 10]},
    "eeg": {"n_subjects": 90, "n_sessions": 3, "epoch_s": 4.0, "scenarios": ["A", "B", "C", "D"],
            "verifiers": ["zscore", "knn", "lda"], "ablation_scenarios": ["C", "D"]},
    "fusion": {"scenarios": ["A", "B", "C", "D"], "feature_verifier": "lda", "robustness_scenario": "C"},
    "robustness": {"ecg": {"noise": [30, 20, 10, 5], "gain": [0.5, 2.0], "wander": [0.5], "mains": [0.2]},
                   "eeg": {"noise_scale": [2, 4, 8], "artefact_scale": [3, 6]},
                   "fusion": {"ecg_noise_db": 10, "eeg_noise_scale": 8}},
    "attacks": {"scenarios": ["C", "D"]},
}

KEYS = [("enrolled_impostor", "eer"), ("unknown_impostor", "eer"), ("enrolled_impostor", "auc")]
RULES = ("sum", "weighted", "quality", "adaptive", "and", "or", "sum_floor")


def _method(rule: str) -> str:
    return f"score_{rule}" if rule in ("sum", "weighted", "quality", "adaptive") else f"decision_{rule}"


def _flat(res: dict) -> dict:
    """Headline numbers of an evaluate_single / fusion result."""
    out = {}
    for kind in ("enrolled_impostor", "unknown_impostor"):
        r = res.get(kind, {})
        tag = "enr" if kind.startswith("enrolled") else "unk"
        if "eer" in r:
            out[f"eer_{tag}"] = r["eer"]
            out[f"auc_{tag}"] = r["auc"]
        for op in ("eer", "far1"):
            if f"op_{op}" in r:
                out[f"far_{tag}@{op}"] = r[f"op_{op}"]["far"]
                out[f"frr@{op}"] = r[f"op_{op}"]["frr"]
    for cond in ("same_day", "cross_day"):
        if f"{cond}_vs_enrolled" in res:
            out[f"eer_{cond}"] = res[f"{cond}_vs_enrolled"]["eer"]
        if f"{cond}_vs_unknown" in res:
            out[f"eer_unk_{cond}"] = res[f"{cond}_vs_unknown"]["eer"]
    for kind, tag in (("unknown_impostor", "unk"), ("enrolled_impostor", "enr")):
        if "person" in res.get(kind, {}):
            out[f"eer_{tag}_bal"] = res[kind]["person"]["eer_balanced"]
    for op in ("eer", "far1"):
        if f"frr_cross_day@{op}" in res.get("unknown_impostor", {}):
            out[f"frr_cross_day@{op}"] = res["unknown_impostor"][f"frr_cross_day@{op}"]
    if "dev_eer" in res:
        out["dev_eer"] = res["dev_eer"]
    return out


def _aggregate(rows: list[dict], group_keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in group_keys), []).append(r)
    out = []
    for key, rs in groups.items():
        agg = dict(zip(group_keys, key, strict=True))
        agg["n_splits"] = len(rs)
        metrics_ = sorted({k for r in rs for k in r if k not in group_keys and k != "split" and isinstance(r[k], int | float)})
        for m in metrics_:
            mean, lo, hi = mean_ci([r[m] for r in rs if m in r])
            agg[m] = {"mean": mean, "ci95": [lo, hi]}
        out.append(agg)
    return out


class Runner:
    def __init__(self, config: dict, out_dir: str | Path):
        self.cfg = deep_update(DEFAULTS, config or {})
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.results: dict = {"config": self.cfg, "timing": {}}
        self._eeg_cache: dict = {}
        self._aligned_cache: dict = {}

    # ------------------------------------------------------------------ data
    def ecg_corpus(self):
        c = self.cfg
        t = time.time()
        corpus = build_ecg_corpus(c["data"]["ecgid_root"], tuple(c["ecg"]["base_feature_sets"]), c["data"]["cache_dir"])
        self._add_combos(corpus)
        self.results["timing"]["ecg_corpus_s"] = time.time() - t
        return corpus

    def _add_combos(self, corpus):
        for r in corpus:
            for fs in self.cfg["ecg"]["feature_sets"]:
                if "+" in fs and fs not in r.features:
                    r.features[fs] = np.hstack([r.features[p] for p in fs.split("+")])

    def eeg_corpus(self, scenario: str, seed: int, **over):
        key = (scenario, seed, tuple(sorted(over.items())))
        if key not in self._eeg_cache:
            e = self.cfg["eeg"]
            self._eeg_cache[key] = build_eeg_corpus(scenario, seed, e["n_subjects"], e["n_sessions"], e["epoch_s"], **over)
        return self._eeg_cache[key]

    def aligned_eeg(self, corpus, scenario: str, seed: int, **over):
        key = (scenario, seed, tuple(sorted(over.items())))
        if key not in self._aligned_cache:
            self._aligned_cache = {k: v for k, v in self._aligned_cache.items() if k[1] == seed}   # bound memory
            self._aligned_cache[key] = build_aligned_eeg_corpus(corpus, scenario, seed=seed, pairing_seed=seed,
                                                                epoch_s=self.cfg["eeg"]["epoch_s"], **over)
        return self._aligned_cache[key]

    def _split_sizes(self, splits):
        sp = splits[0]
        return len(sp.dev_fit) + len(sp.dev_cal) + len(sp.dev_unknown), len(sp.enrolled) + len(sp.unknown)

    def save(self):
        write_json(self.out / "results.json", self.results)

    # ------------------------------------------------------------------ E1
    def e1_ecg(self, corpus, splits):
        c = self.cfg
        b = ProtocolBuilder(corpus, c["k_beats"])
        rows = []
        for sp in splits:
            for fs in c["ecg"]["feature_sets"]:
                for ver in c["ecg"]["verifiers"]:
                    if ver == "correlation" and fs != "waveform":
                        continue
                    res = evaluate_single(run_ecg(b, sp, ver, fs))
                    rows.append({"split": sp.seed, "feature_set": fs, "verifier": ver, **_flat(res)})
            log.info("E1 split %d done", sp.seed)
        # Requirement (fixed a priori, a design property rather than a measured one): a
        # deployable verifier must enroll new users without retraining and give scores that do
        # not depend on who else is enrolled. The closed-set RF violates this, so it is reported
        # as a baseline but excluded from selection. The gallery-size analysis below is reported
        # for transparency (pooled EER rises with gallery size for every verifier).
        selected = []
        for sp in splits:
            cand = [r for r in rows if r["split"] == sp.seed and r["verifier"] != "rf"]
            best = min(cand, key=lambda r: r["dev_eer"])
            selected.append(best)
        mode = Counter((r["feature_set"], r["verifier"]) for r in selected).most_common()
        final = {"feature_set": mode[0][0][0], "verifier": mode[0][0][1]}
        self.results["E1_ecg"] = {
            "grid": _aggregate(rows, ("feature_set", "verifier")), "per_split": rows,
            "selection": {"rule": "per split, minimum development EER (dev genuine vs dev enrolled + never-enrolled "
                                  "impostors) among open-set verifiers (closed-set RF excluded by requirement)",
                          "selected_per_split": [{k: r[k] for k in ("split", "feature_set", "verifier", "dev_eer")} for r in selected],
                          "selection_counts": [{"config": f"{a}/{v}", "count": n} for (a, v), n in mode],
                          "final_config": final},
            "selected_system": _aggregate([{**r, "system": "dev-selected"} for r in selected], ("system",))[0],
        }
        # beats-per-attempt sweep and per-user EER for the final configuration
        sweep = []
        for k in c["ecg"]["k_sweep"]:
            bk = ProtocolBuilder(corpus, k)
            for sp in splits:
                res = evaluate_single(run_ecg(bk, sp, final["verifier"], final["feature_set"]))
                sweep.append({"split": sp.seed, "k_beats": k, **_flat(res)})
        users = {}
        for sp in splits:
            run = run_ecg(b, sp, final["verifier"], final["feature_set"])
            for u, e in per_user_eer(run).items():
                users.setdefault(u, []).append(e)
        self.results["E1_ecg"]["k_sweep"] = _aggregate(sweep, ("k_beats",))
        # gallery-size dependence: closed-set RF vs the selected open-set verifier
        gal = []
        for sp in splits:
            rng = np.random.default_rng(sp.seed)
            for size in c["ecg"].get("gallery_sizes", [8, 16, 0]):
                sub = sp if size == 0 or size >= len(sp.enrolled) else \
                    type(sp)(sp.seed, sp.dev_fit, sp.dev_cal, sp.dev_unknown, sorted(rng.choice(sp.enrolled, size, replace=False)), sp.unknown)
                for fs_, ver in ((final["feature_set"], final["verifier"]), (final["feature_set"], "rf")):
                    res = evaluate_single(run_ecg(b, sub, ver, fs_))
                    gal.append({"split": sp.seed, "gallery": len(sub.enrolled), "gallery_label": "all" if size == 0 else str(size),
                                "verifier": ver, **_flat(res)})
        self.results["E1_ecg"]["gallery_size"] = _aggregate(gal, ("gallery_label", "verifier"))
        per_user = {u: float(np.mean(v)) for u, v in users.items()}
        vals = np.array(list(per_user.values()))
        self.results["E1_ecg"]["per_user"] = {
            "eer_by_user": per_user, "median": float(np.median(vals)), "q90": float(np.quantile(vals, 0.9)),
            "share_users_eer_le_1pct": float(np.mean(vals <= 0.01)), "share_users_eer_gt_20pct": float(np.mean(vals > 0.2))}
        self.final_ecg = final
        self.save()
        return final

    # ------------------------------------------------------------------ E2
    def e2_eeg(self):
        c, e = self.cfg, self.cfg["eeg"]
        subj = {str(i): e["n_sessions"] for i in range(e["n_subjects"])}
        esplits = make_splits(subj, c["n_splits"], c["seed"] + 1000)
        rows, abl = [], []
        names = eeg_features.feature_names(montage.CHANNELS)
        groups = {g: np.array([i for i, n in enumerate(names) if n in set(eeg_features.feature_names(montage.CHANNELS, (g,)))])
                  for g in eeg_features.GROUPS}
        for sc in e["scenarios"]:
            for sp in esplits:
                corpus = self.eeg_corpus(sc, sp.seed)
                for ver in e["verifiers"]:
                    res = evaluate_single(run_eeg_standalone(corpus, sp, ver))
                    rows.append({"split": sp.seed, "scenario": sc, "verifier": ver, **_flat(res)})
                if sc in e["ablation_scenarios"]:
                    for g, cols in groups.items():
                        res = evaluate_single(run_eeg_standalone(corpus, sp, "lda", cols=cols))
                        abl.append({"split": sp.seed, "scenario": sc, "group": g, **_flat(res)})
            log.info("E2 scenario %s done", sc)
        sel = Counter()
        for sc in e["scenarios"]:
            if sc == "A":
                continue
            for sp in esplits:
                cand = [r for r in rows if r["split"] == sp.seed and r["scenario"] == sc]
                sel[min(cand, key=lambda r: r["dev_eer"])["verifier"]] += 1
        self.final_eeg = sel.most_common(1)[0][0]
        self.results["E2_eeg"] = {"grid": _aggregate(rows, ("scenario", "verifier")), "per_split": rows,
                                  "feature_group_ablation": _aggregate(abl, ("scenario", "group")),
                                  "selection_counts": dict(sel), "final_verifier": self.final_eeg}
        self.save()

    # ------------------------------------------------------------------ E3 (E8-E11)
    def _fusion_split(self, corpus, sp, scenario, eeg_over=None, ecg_probe_corpus=None, eeg_probe_over=None):
        c = self.cfg
        eeg = self.aligned_eeg(corpus, scenario, sp.seed, **(eeg_over or {}))
        b = ProtocolBuilder(corpus, c["k_beats"], eeg)
        pb = None
        if ecg_probe_corpus is not None or eeg_probe_over:
            # same seed: the degraded EEG is the same signal with more noise / artefacts
            peeg = self.aligned_eeg(corpus, scenario, sp.seed, **(eeg_probe_over or {}))
            pb = ProtocolBuilder(ecg_probe_corpus or corpus, c["k_beats"], peeg)
        fe = self.final_ecg
        runs = {"ecg": run_ecg(b, sp, fe["verifier"], fe["feature_set"], pb), "eeg": run_eeg(b, sp, self.final_eeg, pb)}
        return b, pb, runs

    def e3_fusion(self, corpus, splits):
        c = self.cfg
        rows, weights, stats = [], [], {}
        for sc in c["fusion"]["scenarios"]:
            for sp in splits:
                b, _, runs = self._fusion_split(corpus, sp, sc)
                single = {m: evaluate_single(r) for m, r in runs.items()}
                fus, fm = evaluate_fusion(runs)
                feat = evaluate_single(run_feature_fusion(b, sp, c["fusion"]["feature_verifier"], self.final_ecg["feature_set"]))
                feat_perm = evaluate_single(run_feature_fusion(b, sp, c["fusion"]["feature_verifier"],
                                                               self.final_ecg["feature_set"], permute_eeg=sp.seed))
                base = {"split": sp.seed, "scenario": sc}
                rows.append({**base, "method": "ecg_only", **_flat(single["ecg"])})
                rows.append({**base, "method": "eeg_only", **_flat(single["eeg"])})
                rows.append({**base, "method": "feature_level", **_flat(feat)})
                rows.append({**base, "method": "feature_level_eeg_permuted", **_flat(feat_perm)})
                for rule in RULES:
                    rows.append({**base, "method": _method(rule), **_flat(fus[rule])})
                weights.append({**base, "w_ecg": fus["weights"]["ecg"], "w_eeg": fus["weights"]["eeg"],
                                "eeg_informative": float(fm.modalities["eeg"].calibrator.informative)})
            log.info("E3 scenario %s done", sc)
            n_tr, n_te = self._split_sizes(splits)

            def test(a_m, b_m, metric, sc=sc, n_tr=n_tr, n_te=n_te):
                a = [r[metric] for r in rows if r["scenario"] == sc and r["method"] == a_m]
                o = [r[metric] for r in rows if r["scenario"] == sc and r["method"] == b_m]
                out = paired_comparison(a, o)
                out["corrected"] = corrected_resampled_ttest(np.array(a) - np.array(o), n_tr, n_te)
                return out

            for metric in ("eer_unk", "eer_enr", "eer_unk_bal", "eer_unk_cross_day", "eer_unk_same_day"):
                for meth in ("score_sum", "score_weighted", "score_quality", "score_adaptive", "feature_level"):
                    for other in ("ecg_only", "eeg_only"):
                        stats[f"{sc}:{meth}_vs_{other}:{metric}"] = test(meth, other, metric)
                stats[f"{sc}:feature_level_vs_eeg_permuted:{metric}"] = test("feature_level", "feature_level_eeg_permuted",
                                                                             metric)
        self.results["E3_fusion"] = {"table": _aggregate(rows, ("scenario", "method")), "per_split": rows,
                                     "weights": _aggregate(weights, ("scenario",)), "paired_tests": stats,
                                     "ecg_config": self.final_ecg, "eeg_verifier": self.final_eeg}
        self.save()

    # ------------------------------------------------------------------ E4
    def e4_ecg_robustness(self, corpus, splits):
        c = self.cfg
        fe = self.final_ecg
        sets = tuple(fe["feature_set"].split("+"))
        rows = []
        for kind, levels in c["robustness"]["ecg"].items():
            for lvl in levels:
                deg = build_degraded_ecg_corpus(c["data"]["ecgid_root"], sets, kind, lvl, c["seed"], c["data"]["cache_dir"])
                for r in deg:
                    if "+" in fe["feature_set"]:
                        r.features[fe["feature_set"]] = np.hstack([r.features[p] for p in sets])
                b = ProtocolBuilder(corpus, c["k_beats"])
                pb = ProtocolBuilder(deg, c["k_beats"])
                for sp in splits:
                    res = evaluate_single(run_ecg(b, sp, fe["verifier"], fe["feature_set"], pb))
                    rows.append({"split": sp.seed, "degradation": kind, "level": lvl, **_flat(res)})
                log.info("E4 %s=%s done", kind, lvl)
        clean = [{"split": r["split"], "degradation": "none", "level": 0,
                  **{k: v for k, v in r.items() if k not in ("split", "feature_set", "verifier")}}
                 for r in self.results["E1_ecg"]["per_split"]
                 if r["feature_set"] == fe["feature_set"] and r["verifier"] == fe["verifier"]]
        self.results["E4_ecg_robustness"] = {"table": _aggregate(clean + rows, ("degradation", "level")), "per_split": rows}
        self.save()

    # ------------------------------------------------------------------ E5
    def e5_eeg_robustness(self):
        c, e = self.cfg, self.cfg["eeg"]
        subj = {str(i): e["n_sessions"] for i in range(e["n_subjects"])}
        esplits = make_splits(subj, c["n_splits"], c["seed"] + 1000)
        sc = c["fusion"]["robustness_scenario"]
        rows = []
        for knob, levels in c["robustness"]["eeg"].items():
            for lvl in [1, *levels]:
                for sp in esplits:
                    clean = self.eeg_corpus(sc, sp.seed)
                    deg = clean if lvl == 1 else self.eeg_corpus(sc, sp.seed, **{knob: float(lvl)})
                    res = evaluate_single(run_eeg_standalone(clean, sp, self.final_eeg, probe_corpus=deg))
                    rows.append({"split": sp.seed, "knob": knob, "level": lvl, **_flat(res)})
            log.info("E5 %s done", knob)
        self.results["E5_eeg_robustness"] = {"scenario": sc, "table": _aggregate(rows, ("knob", "level")), "per_split": rows}
        self.save()

    # ------------------------------------------------------------------ E6
    def e6_fusion_robustness(self, corpus, splits):
        c = self.cfg
        rf = c["robustness"]["fusion"]
        sc = c["fusion"]["robustness_scenario"]
        sets = tuple(self.final_ecg["feature_set"].split("+"))
        deg = build_degraded_ecg_corpus(c["data"]["ecgid_root"], sets, "noise", rf["ecg_noise_db"], c["seed"], c["data"]["cache_dir"])
        if "+" in self.final_ecg["feature_set"]:
            for r in deg:
                r.features[self.final_ecg["feature_set"]] = np.hstack([r.features[p] for p in sets])
        conditions = {"clean": (None, None), "ecg_noisy": (deg, None),
                      "eeg_noisy": (None, {"noise_scale": float(rf["eeg_noise_scale"])}),
                      "both_noisy": (deg, {"noise_scale": float(rf["eeg_noise_scale"]) / 2})}
        rows = []
        for name, (ecg_deg, eeg_deg) in conditions.items():
            for sp in splits:
                _, _, runs = self._fusion_split(corpus, sp, sc, ecg_probe_corpus=ecg_deg, eeg_probe_over=eeg_deg)
                fus, fm = evaluate_fusion(runs)
                base = {"split": sp.seed, "condition": name}
                for m in runs:
                    rows.append({**base, "method": f"{m}_only", **_flat(evaluate_single(runs[m]))})
                for rule in RULES:
                    rows.append({**base, "method": _method(rule), **_flat(fus[rule])})
                if name == "clean":
                    for missing, keep in (("eeg_missing", "ecg"), ("ecg_missing", "eeg")):
                        ev = runs[keep].eval
                        g, u = ev.values("genuine"), ev.values("unknown_impostor")
                        for op in ("eer", "far1"):
                            acc_g = fm.decide({keep: g, ("eeg" if keep == "ecg" else "ecg"): None}, "sum", op)
                            acc_u = fm.decide({keep: u, ("eeg" if keep == "ecg" else "ecg"): None}, "sum", op)
                            rows.append({"split": sp.seed, "condition": missing, "method": f"fallback_{op}",
                                         f"frr@{op}": float(1 - acc_g.mean()), f"far_unk@{op}": float(acc_u.mean())})
            log.info("E6 %s done", name)
        self.results["E6_fusion_robustness"] = {"scenario": sc, "table": _aggregate(rows, ("condition", "method")), "per_split": rows}
        self.save()

    # ------------------------------------------------------------------ E7
    def e7_attacks(self, corpus, splits):
        rows = []
        for sc in self.cfg["attacks"]["scenarios"]:
            for sp in splits:
                _, _, runs = self._fusion_split(corpus, sp, sc)
                _, fm = evaluate_fusion(runs)
                for attack, res in cross_modal_attacks(runs, fm, sp.seed).items():
                    rows.append({"split": sp.seed, "scenario": sc, "attack": attack, **res})
            log.info("E7 scenario %s done", sc)
        self.results["E7_attacks"] = {"table": _aggregate(rows, ("scenario", "attack")), "per_split": rows,
                                      "note": "acceptance rate at development thresholds; both_stolen equals genuine acceptance"}
        self.save()

    # ------------------------------------------------------------------ timing
    def timing(self, corpus, splits):
        sp = splits[0]
        b = ProtocolBuilder(corpus, self.cfg["k_beats"])
        t = time.perf_counter()
        run = run_ecg(b, sp, self.final_ecg["verifier"], self.final_ecg["feature_set"])
        dt = time.perf_counter() - t
        n_scores = run.eval.S.size + run.dev.S.size
        self.results["timing"]["ecg_protocol_run_s"] = dt
        self.results["timing"]["ecg_scores_per_s"] = n_scores / dt

    def run(self, stages=("E1", "E2", "E3", "E4", "E5", "E6", "E7")):
        t0 = time.time()
        corpus = self.ecg_corpus()
        builder = ProtocolBuilder(corpus, self.cfg["k_beats"])
        splits = make_splits(builder.records_per_person(), self.cfg["n_splits"], self.cfg["seed"])
        self.results["splits"] = [s.to_dict() for s in splits]
        self.results["dataset"] = {"records": len(corpus), "persons": len({r.person for r in corpus}),
                                   "accepted_beats": int(sum(r.n for r in corpus))}
        self.e1_ecg(corpus, splits)
        if any(s in stages for s in ("E2", "E3", "E5", "E6", "E7")):
            self.e2_eeg()
        if "E3" in stages:
            self.e3_fusion(corpus, splits)
        if "E4" in stages:
            self.e4_ecg_robustness(corpus, splits)
        if "E5" in stages:
            self.e5_eeg_robustness()
        if "E6" in stages:
            self.e6_fusion_robustness(corpus, splits)
        if "E7" in stages:
            self.e7_attacks(corpus, splits)
        self.timing(corpus, splits)
        self.results["timing"]["total_s"] = time.time() - t0
        self.save()
        log.info("all experiments finished in %.1f min", (time.time() - t0) / 60)
        return self.results


def run_from_config(path: str | Path | None, out_dir: str | Path, stages=None) -> dict:
    cfg = load_yaml(path) if path else {}
    r = Runner(cfg, out_dir)
    return r.run(stages or ("E1", "E2", "E3", "E4", "E5", "E6", "E7"))
