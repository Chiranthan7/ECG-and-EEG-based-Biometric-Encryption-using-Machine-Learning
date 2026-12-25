"""Scoring pipelines for single modalities and fusion, evaluated with development-only thresholds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..evaluation import metrics
from ..fusion.fusion import DECISION_RULES, SCORE_RULES, FusionModel, Thresholds
from ..models.verifiers import make_verifier
from .protocol import Attempt, ProtocolBuilder, ScoreSet, Split, score_views


@dataclass
class ModalityRun:
    dev: ScoreSet
    eval: ScoreSet


def _enroll_ecg(b: ProtocolBuilder, views, fset: str) -> dict[str, np.ndarray]:
    return {u: np.vstack(b.ecg_samples(att, fset)) for u, att in views.enrollment.items()}


def _enroll_eeg(b: ProtocolBuilder, views) -> dict[str, np.ndarray]:
    """EEG enrollment: every epoch of the EEG recording that goes with the ECG enrollment recording
    (aligned corpus) or of session 0 (standalone-style corpus)."""
    out = {}
    for u, att in views.enrollment.items():
        slot = att[0].eeg_session if att and b.eeg.aligned is not None else 0
        out[u] = b.eeg.sessions[(b.pairing[u], slot)].features
    return out


def _probes(pb: ProtocolBuilder, split: Split, part: str):
    enr, unk = (split.dev_cal, split.dev_unknown) if part == "dev" else (split.enrolled, split.unknown)
    return pb.views(enr, True).probes + pb.views(unk, False).probes


PARTS = (("dev", "dev_cal"), ("eval", "enrolled"))


def run_ecg(b: ProtocolBuilder, split: Split, verifier: str, fset: str, probe_builder: ProtocolBuilder | None = None,
            scoring: str = "mean") -> ModalityRun:
    """ECG-only. Background, enrollment and the dev part always use ``b`` (clean data);
    evaluation probes come from ``probe_builder`` when given (degraded signals).
    ``scoring``: attempt scoring rule (mean / min / second_min, see models.verifiers)."""
    out = {}
    for part, enr_key in PARTS:
        v = make_verifier(verifier, attempt_scoring=scoring)
        if v.requires_background:
            v.fit_background(*b.ecg_background(split.dev_fit, fset))
        pb = probe_builder if (probe_builder is not None and part == "eval") else b
        probes = _probes(pb, split, part)
        ss = score_views(v, _enroll_ecg(b, b.views(getattr(split, enr_key), True), fset), pb.ecg_samples(probes, fset), probes)
        ss.quality = pb.quality(probes, "ecg")
        out[part] = ss
    return ModalityRun(out["dev"], out["eval"])


def run_eeg(b: ProtocolBuilder, split: Split, verifier: str, probe_builder: ProtocolBuilder | None = None) -> ModalityRun:
    """EEG-only on the *same* attempts as ECG (paired synthetic subjects)."""
    out = {}
    for part, enr_key in PARTS:
        v = make_verifier(verifier)
        if v.requires_background:
            v.fit_background(*b.eeg_background(split.dev_fit))
        pb = probe_builder if (probe_builder is not None and part == "eval") else b
        probes = _probes(pb, split, part)
        ss = score_views(v, _enroll_eeg(b, b.views(getattr(split, enr_key), True)), pb.eeg_samples(probes), probes)
        ss.quality = pb.quality(probes, "eeg")
        out[part] = ss
    return ModalityRun(out["dev"], out["eval"])


def _attempt_vectors(b: ProtocolBuilder, attempts: list[Attempt], fset: str, ecg_samples=None, eeg_samples=None) -> np.ndarray:
    ecg = ecg_samples if ecg_samples is not None else b.ecg_samples(attempts, fset)
    eeg = eeg_samples if eeg_samples is not None else b.eeg_samples(attempts)
    return np.stack([np.concatenate([np.nanmean(e, axis=0), np.nanmean(g, axis=0)]) for e, g in zip(ecg, eeg, strict=True)])


def run_feature_fusion(b: ProtocolBuilder, split: Split, verifier: str, fset: str,
                       probe_builder: ProtocolBuilder | None = None, permute_eeg: int | None = None) -> ModalityRun:
    """Feature-level fusion: concatenated attempt-level ECG and EEG vectors, one verifier.

    ``permute_eeg=<seed>`` shuffles the EEG half of evaluation probes across attempts
    (ablation: if performance is unchanged, the fused model ignores EEG)."""
    out = {}
    bg = b.views(split.dev_fit, False).probes                 # all attempts of dev_fit persons
    Xbg = _attempt_vectors(b, bg, fset)
    ybg = np.array([a.owner for a in bg])
    d_ecg = b.ecg_samples(bg[:1], fset)[0].shape[1]
    for part, enr_key in PARTS:
        v = make_verifier(verifier)
        v.fit_background(Xbg, ybg)
        views = b.views(getattr(split, enr_key), True)
        pb = probe_builder if (probe_builder is not None and part == "eval") else b
        probes = _probes(pb, split, part)
        enroll = {}
        for u, att in views.enrollment.items():
            eeg_enr = [b.eeg.sessions[(b.pairing[u], a.eeg_session if b.eeg.aligned is not None else 0)].features[[a.eeg_epoch]]
                       for a in att]
            enroll[u] = _attempt_vectors(b, att, fset, eeg_samples=eeg_enr)
        Xp = _attempt_vectors(pb, probes, fset)
        if permute_eeg is not None and part == "eval":
            Xp[:, d_ecg:] = Xp[np.random.default_rng(permute_eeg).permutation(len(Xp)), d_ecg:]
        out[part] = score_views(v, enroll, [x[None, :] for x in Xp], probes)
    return ModalityRun(out["dev"], out["eval"])


# ------------------------------------------------------------------ evaluation
def dev_impostors(ss: ScoreSet) -> np.ndarray:
    return np.concatenate([ss.values("enrolled_impostor"), ss.values("unknown_impostor")])


N_BOOT = 300


def person_stats(g, i, og, oi, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Person-balanced EER (every person weighs the same) with a person-level bootstrap 95% CI."""
    wg, wi = metrics.balance_weights(og), metrics.balance_weights(oi)
    f = metrics.WeightedEER(g, i)
    e = f(wg, wi)
    lo, hi = metrics.person_bootstrap(og, oi, lambda mg, mi: f(wg * mg, wi * mi), n_boot, seed)
    return {"eer_balanced": e, "ci95": [lo, hi], "n_persons": int(len(set(og) | set(oi)))}


def paired_person_delta(ga, ia, gb, ib, og, oi, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Person-balanced EER(a) - EER(b) on identical comparisons, with a paired person-bootstrap CI."""
    wg, wi = metrics.balance_weights(og), metrics.balance_weights(oi)
    fa, fb = metrics.WeightedEER(ga, ia), metrics.WeightedEER(gb, ib)

    def delta(mg, mi):
        return fa(wg * mg, wi * mi) - fb(wg * mg, wi * mi)

    lo, hi = metrics.person_bootstrap(og, oi, delta, n_boot, seed)
    return {"delta": delta(np.ones(len(og)), np.ones(len(oi))), "ci95": [lo, hi]}


def owners_of(ss: ScoreSet, kind: str) -> np.ndarray:
    return ss.owners[ss.pairs()[kind][0]]


def evaluate_single(run: ModalityRun) -> dict:
    """Thresholds from dev (genuine vs all dev impostors, enrolled + never-enrolled), applied to evaluation."""
    dg, di = run.dev.values("genuine"), dev_impostors(run.dev)
    thr = Thresholds.from_scores(dg, di).as_dict()
    ev = run.eval
    res = {"thresholds_from_dev": thr, "dev_eer": metrics.eer(dg, di)[0]}
    g = ev.values("genuine")
    og = owners_of(ev, "genuine")
    for kind in ("enrolled_impostor", "unknown_impostor"):
        res[kind] = metrics.summarize(g, ev.values(kind), thr)
        res[kind]["person"] = person_stats(g, ev.values(kind), og, owners_of(ev, kind))
    for cond in ("same_day", "cross_day"):
        gc = ev.values("genuine", cond)
        if len(gc):
            res[f"{cond}_vs_enrolled"] = metrics.summarize(gc, ev.values("enrolled_impostor", cond), thr)
            res[f"{cond}_vs_unknown"] = metrics.summarize(gc, ev.values("unknown_impostor"), thr)
    return res


def per_user_eer(run: ModalityRun, kind: str = "enrolled_impostor") -> dict[str, float]:
    ev = run.eval
    pairs = ev.pairs()
    rg, cg = pairs["genuine"]
    ri, ci = pairs[kind]
    out = {}
    for j, u in enumerate(ev.users):
        g = ev.S[rg[cg == j], j]
        i = ev.S[ri[ci == j], j]
        if len(g) and len(i):
            out[u] = metrics.eer(g, i)[0]
    return out


def fusion_inputs(runs: dict[str, ModalityRun], part: str, kind: str):
    """Paired raw scores and qualities for the (attempt, claim) comparisons of ``kind``."""
    first = getattr(next(iter(runs.values())), part)
    r, c = first.pairs()[kind]
    scores = {m: getattr(run, part).S[r, c] for m, run in runs.items()}
    qual = {m: getattr(run, part).quality[r] for m, run in runs.items() if getattr(run, part).quality is not None}
    return scores, qual, r


def evaluate_fusion(runs: dict[str, ModalityRun], ops=("eer", "far1")) -> tuple[dict, FusionModel]:
    """Score- and decision-level fusion with calibration/weights/thresholds fitted on dev only."""
    dg, dqg, _ = fusion_inputs(runs, "dev", "genuine")
    di, dqi = {}, {}
    for kind in ("enrolled_impostor", "unknown_impostor"):
        s_, q_, _ = fusion_inputs(runs, "dev", kind)
        for m in s_:
            di[m] = np.concatenate([di.get(m, np.zeros(0)), s_[m]])
        for m in q_:
            dqi[m] = np.concatenate([dqi.get(m, np.zeros(0)), q_[m]])
    fm = FusionModel.fit({m: (dg[m], di[m]) for m in runs}, {m: (dqg[m], dqi[m]) for m in dqg})
    res = {"weights": fm.weights}
    eg, qg, rg = fusion_inputs(runs, "eval", "genuine")
    first = next(iter(runs.values())).eval
    og = first.owners[rg]
    cond_g = first.condition[rg]
    res["_scores"] = {}
    for kind in ("enrolled_impostor", "unknown_impostor"):
        ei, qi, ri = fusion_inputs(runs, "eval", kind)
        oi = first.owners[ri]
        lg, li = fm.to_llr(eg), fm.to_llr(ei)
        res["_scores"][kind] = {"owners": (og, oi), "single": {m: (lg[m], li[m]) for m in lg}}
        for rule in SCORE_RULES:
            sg, si = fm.combine(lg, rule, qg), fm.combine(li, rule, qi)
            thr = {op: getattr(fm.fused_thresholds[rule], op) for op in ops}
            res.setdefault(rule, {})[kind] = metrics.summarize(sg, si, thr)
            res[rule][kind]["person"] = person_stats(sg, si, og, oi)
            res["_scores"][kind][rule] = (sg, si)
            if kind == "unknown_impostor":
                for cond in ("same_day", "cross_day"):
                    if np.any(cond_g == cond):
                        res[rule][f"{cond}_vs_unknown"] = metrics.summarize(sg[cond_g == cond], si, thr)
        for rule in DECISION_RULES:
            d = {}
            for op in ops:
                acc_g = fm.decide(eg, rule, op)
                acc_i = fm.decide(ei, rule, op)
                d[f"op_{op}"] = metrics.OperatingPoint(float("nan"), float(np.mean(acc_i)), float(1 - np.mean(acc_g)),
                                                       len(acc_g), len(acc_i)).to_dict()
                if kind == "unknown_impostor" and np.any(cond_g == "cross_day"):
                    d[f"frr_cross_day@{op}"] = float(1 - np.mean(acc_g[cond_g == "cross_day"]))
            res.setdefault(rule, {})[kind] = d
    return res, fm


# ------------------------------------------------------------------ Track B: standalone synthetic EEG
def run_eeg_standalone(corpus, split: Split, verifier: str, probe_corpus=None, cols: np.ndarray | None = None) -> ModalityRun:
    """EEG-only protocol on synthetic subjects (ids as strings): enroll on session 0, probe with every
    epoch of later sessions (cross-session); never-enrolled subjects probe with all their sessions."""
    sel = (lambda F: F) if cols is None else (lambda F: F[:, cols])
    n_ses = 1 + max(k[1] for k in corpus.sessions)

    def feats(c, s, ses):
        return sel(c.sessions[(int(s), ses)].features)

    bg_X = np.vstack([feats(corpus, s, ses) for s in split.dev_fit for ses in range(n_ses)])
    bg_y = np.concatenate([[s] * len(feats(corpus, s, ses)) for s in split.dev_fit for ses in range(n_ses)])
    out = {}
    for part, enr_key in PARTS:
        v = make_verifier(verifier)
        if v.requires_background:
            v.fit_background(bg_X, bg_y)
        pc = probe_corpus if (probe_corpus is not None and part == "eval") else corpus
        enrolled = getattr(split, enr_key)
        unknown = split.dev_unknown if part == "dev" else split.unknown
        probes, samples = [], []
        for s in enrolled:
            for ses in range(1, n_ses):
                for j, x in enumerate(feats(pc, s, ses)):
                    probes.append(Attempt(s, f"eeg:{ses}", j, "cross_session", ses - 1))
                    samples.append(x[None, :])
        for s in unknown:
            for ses in range(n_ses):
                for j, x in enumerate(feats(pc, s, ses)):
                    probes.append(Attempt(s, f"eeg:{ses}", j, "unknown", ses))
                    samples.append(x[None, :])
        out[part] = score_views(v, {s: feats(corpus, s, 0) for s in enrolled}, samples, probes)
    return ModalityRun(out["dev"], out["eval"])


# ------------------------------------------------------------------ cross-modal attacks
def cross_modal_attacks(runs: dict[str, ModalityRun], fm: FusionModel, seed: int = 0, ops=("eer", "far1")) -> dict:
    """Acceptance rates of attacks that combine one victim modality with attacker data.

    For every enrolled victim v (column), victim probe attempts provide stolen signals and
    attacker attempts (other enrolled users and never-enrolled persons) provide the rest:
    ``stolen_ecg`` = victim ECG + attacker EEG, ``stolen_eeg`` = attacker ECG + victim EEG,
    ``both_stolen`` = victim ECG + victim EEG (replay of a genuine probe), ``zero_effort`` =
    attacker ECG + attacker EEG. Scores come from the evaluation score matrices, so the
    attacks are evaluated with exactly the deployed (development-fitted) thresholds.
    """
    rng = np.random.default_rng(seed)
    ecg, eeg = runs["ecg"].eval, runs["eeg"].eval
    col = {u: j for j, u in enumerate(ecg.users)}
    owners = ecg.owners
    combos: dict[str, dict[str, list]] = {k: {"ecg": [], "eeg": [], "q_ecg": [], "q_eeg": []}
                                          for k in ("stolen_ecg", "stolen_eeg", "both_stolen", "zero_effort")}
    for u, j in col.items():
        vic = np.where(owners == u)[0]
        att = np.where(owners != u)[0]
        if len(vic) == 0 or len(att) == 0:
            continue
        pick = rng.choice(att, size=len(vic), replace=len(att) < len(vic))
        plan = {"stolen_ecg": (vic, pick), "stolen_eeg": (pick, vic), "both_stolen": (vic, vic), "zero_effort": (pick, pick)}
        for k, (re_, rg) in plan.items():
            combos[k]["ecg"].append(ecg.S[re_, j])
            combos[k]["eeg"].append(eeg.S[rg, j])
            combos[k]["q_ecg"].append(ecg.quality[re_])
            combos[k]["q_eeg"].append(eeg.quality[rg])
    out = {}
    for k, d in combos.items():
        raw = {"ecg": np.concatenate(d["ecg"]), "eeg": np.concatenate(d["eeg"])}
        q = {"ecg": np.concatenate(d["q_ecg"]), "eeg": np.concatenate(d["q_eeg"])}
        res = {"n": int(len(raw["ecg"]))}
        for op in ops:
            res[f"ecg_only_{op}"] = float(np.mean(fm.decide({"ecg": raw["ecg"]}, "sum", op)))
            res[f"eeg_only_{op}"] = float(np.mean(fm.decide({"eeg": raw["eeg"]}, "sum", op)))
            for rule in (*SCORE_RULES, *DECISION_RULES):
                res[f"{rule}_{op}"] = float(np.mean(fm.decide(raw, rule, op, q)))
        out[k] = res
    return out
