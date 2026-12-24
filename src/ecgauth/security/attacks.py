"""Stage-2 security experiments (S5-S8).

S5  Scope of the duplicate ("replay") detector: exact and near-exact re-submission of the
    enrollment file is caught, but trivially modified copies (noise at 40-20 dB SNR, gain,
    cropping, resampling, baseline wander) are not - while the verifier still accepts them.
    The detector is a duplicate-submission check, not replay or liveness protection.
S7  Heartbeat splicing: k of the 5 beats of a victim attempt replaced by attacker beats.
    Why it works, and which defences reduce it at what cost in genuine rejections. Every
    defence threshold is set on development data only (dev genuine attempts, 1st/99th
    percentile = ~1% extra rejection target); acceptance is measured on evaluation victims.
S8  Template substitution: an attacker who can write the template store copies their own
    template into the victim's file. Plaintext store (v2.0) vs authenticated-encrypted store.
"""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import resample

from ..data.ecgid import load_signal, scan
from ..evaluation import metrics
from ..experiments.data import build_ecg_corpus
from ..experiments.pipeline import dev_impostors, run_ecg
from ..experiments.protocol import ProtocolBuilder, make_splits
from ..features.ecg import extract, waveform_features
from ..fusion.fusion import Thresholds
from ..models.verifiers import make_verifier
from ..signal.ecg import process_record
from ..utils.logging import get_logger
from . import replay

log = get_logger(__name__)
K = 5
RR = (11, 12)          # rr_prev, rr_next columns of the fiducial feature set


def _unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


# ============================================================================ S5
def _modify(sig: np.ndarray, fs: float, kind: str, rng) -> np.ndarray:
    rms = np.sqrt(np.mean((sig - sig.mean()) ** 2))
    if kind == "exact_copy" or kind == "reencoded_0.5uV":
        return sig + (rng.normal(0, 0.0005, len(sig)) if kind != "exact_copy" else 0)
    if kind.startswith("noise_"):
        snr = float(kind.split("_")[1].replace("dB", ""))
        return sig + rng.normal(0, rms / 10 ** (snr / 20), len(sig))
    if kind == "gain_1.1":
        return 1.1 * sig
    if kind == "crop_1s":
        return sig[int(fs):]
    if kind == "resample_+1pct":
        return resample(sig, int(len(sig) * 1.01))
    if kind == "baseline_wander":
        return sig + 0.1 * np.sin(2 * np.pi * 0.3 * np.arange(len(sig)) / fs)
    raise ValueError(kind)


S5_KINDS = ("exact_copy", "reencoded_0.5uV", "noise_40dB", "noise_30dB", "noise_20dB", "gain_1.1", "crop_1s",
            "resample_+1pct", "baseline_wander")


def s5_duplicate_detector_scope(ecgid_root, cache_dir=".cache", n_splits: int = 3, seed: int = 0) -> dict:
    corpus = build_ecg_corpus(ecgid_root, ("waveform",), cache_dir)
    b = ProtocolBuilder(corpus, K)
    recs = {f"{r.person_id}/{r.record}": r for r in scan(ecgid_root).records}
    rows = defaultdict(list)
    rng = np.random.default_rng(seed)
    for sp in make_splits(b.records_per_person(), n_splits, seed):
        v = make_verifier("lda").fit_background(*b.ecg_background(sp.dev_fit, "waveform"))
        run = run_ecg(b, sp, "lda", "waveform")                      # deployed threshold: dev EER (as in the app)
        thr = Thresholds.from_scores(run.dev.values("genuine"), dev_impostors(run.dev)).eer
        for p in sp.enrolled:
            enr = b.by_person[p][0]
            raw = recs[enr.key]
            sig = load_signal(raw)
            v.enroll(p, enr.features["waveform"])
            x, beats = process_record(sig, raw.fs)
            fp = replay.ReplayFingerprint([replay.file_digest(sig.tobytes())], waveform_features(beats.good))
            subs = {k: _modify(sig, raw.fs, k, rng) for k in S5_KINDS}
            fresh = load_signal(recs[b.by_person[p][1].key])
            subs["fresh_recording"] = fresh
            for kind, s in subs.items():
                _, bt = process_record(s, raw.fs)
                good = bt.good
                if len(good.quality) == 0:                 # nothing usable: rejected, not flagged
                    rows[kind].append({"flagged": False, "max_sim": 0.0, "attempts_accepted": 0.0,
                                       "recording_accepted": False})
                    continue
                digest = replay.file_digest(s.tobytes())
                chk = replay.check(fp, digest, waveform_features(good))
                X = extract(good, "waveform")
                wins = [X[i:i + K] for i in range(0, len(X) - K + 1, K)]
                acc = v.score(wins, [p])[:, 0] >= thr if wins else np.zeros(0, bool)
                rows[kind].append({"flagged": chk.flagged, "max_sim": chk.max_similarity,
                                   "attempts_accepted": float(acc.mean()) if len(acc) else 0.0,
                                   "recording_accepted": bool(acc.sum() * 2 > len(acc)) if len(acc) else False})
    out = {}
    for kind, rs in rows.items():
        fl = np.array([r["flagged"] for r in rs])
        ra = np.array([r["recording_accepted"] for r in rs])
        out[kind] = {"n": len(rs), "flagged_rate": float(fl.mean()), "flagged_ci95": metrics.wilson(int(fl.sum()), len(fl)),
                     "attempt_acceptance": float(np.mean([r["attempts_accepted"] for r in rs])),
                     "recording_acceptance": float(ra.mean()),
                     "evades_and_accepted": float(np.mean(~fl & ra)),
                     "median_max_similarity": float(np.median([r["max_sim"] for r in rs]))}
    return out


# ============================================================================ S7
def _pairwise_min(M: np.ndarray) -> float:
    C = M @ M.T
    iu = np.triu_indices(len(M), 1)
    return float(C[iu].min())


def _consistency(E: np.ndarray, W: np.ndarray, rr: np.ndarray) -> tuple[float, float, float]:
    """Template-independent attempt checks: min pairwise cosine of beat embeddings, min pairwise
    correlation of normalised beat waveforms, max |log RR / median RR|."""
    w = W - W.mean(axis=1, keepdims=True)
    r = rr[np.isfinite(rr)]
    dev = float(np.max(np.abs(np.log(r / np.median(r))))) if len(r) >= 2 else 0.0
    return _pairwise_min(_unit(E)), _pairwise_min(_unit(w)), dev


class _AttemptScorer:
    """Scores and consistency statistics of one 5-beat attempt against one template."""

    SCORERS = ("mean", "median", "min")

    def __init__(self, v):
        self.v = v

    def __call__(self, Xw, W, rr, t):
        E = self.v.embed(self.v._impute(Xw))
        per = _unit(E) @ t
        mean = float(_unit(E.mean(axis=0)) @ t)
        return {"mean": mean, "median": float(np.median(per)), "min": float(per.min())}, _consistency(E, W, rr)


def _s7_split(b, sp, mech) -> dict:
    v = make_verifier("lda").fit_background(*b.ecg_background(sp.dev_fit, "waveform"))
    sc = _AttemptScorer(v)

    def beats(a):
        r = b.records[a.record]
        return (r.features["waveform"][a.ecg_idx], r.features["waveform"][a.ecg_idx], r.features["fiducial"][a.ecg_idx][:, RR[0]])

    def templates(persons):
        views = b.views(persons, True)
        T = {u: _unit(v.embed(v._impute(np.vstack(b.ecg_samples(att, "waveform")))).mean(axis=0))
             for u, att in views.enrollment.items()}
        return views, T

    # ---------------- development: thresholds for every scorer and check
    dviews, dT = templates(sp.dev_cal)
    dunk = b.views(sp.dev_unknown, False).probes
    dg = defaultdict(list)
    di = defaultdict(list)
    dcons = []
    users = sorted(dT)
    for a in dviews.probes + dunk:
        Xw, W, rr = beats(a)
        for u in users:
            s, c = sc(Xw, W, rr, dT[u])
            tgt = dg if (a.condition != "unknown" and u == a.owner) else di
            for k_, val in s.items():
                tgt[k_].append(val)
            if tgt is dg:
                dcons.append(c)
    thr = {k_: Thresholds.from_scores(np.array(dg[k_]), np.array(di[k_])).eer for k_ in _AttemptScorer.SCORERS}
    dcons = np.array(dcons)
    cut = {"embed": np.quantile(dcons[:, 0], 0.01), "wave": np.quantile(dcons[:, 1], 0.01),
           "rr": np.quantile(dcons[:, 2], 0.99)}

    def decisions(s, c):
        ok_e, ok_w, ok_r = c[0] >= cut["embed"], c[1] >= cut["wave"], c[2] <= cut["rr"]
        return {"baseline_mean": s["mean"] >= thr["mean"], "median_of_beats": s["median"] >= thr["median"],
                "min_of_beats": s["min"] >= thr["min"],
                "mean+embedding_consistency": s["mean"] >= thr["mean"] and ok_e,
                "mean+waveform_consistency": s["mean"] >= thr["mean"] and ok_w,
                "mean+rr_consistency": s["mean"] >= thr["mean"] and ok_r,
                "mean+all_consistency_checks": s["mean"] >= thr["mean"] and ok_e and ok_w and ok_r}

    # ---------------- evaluation
    views, T = templates(sp.enrolled)
    unk = b.views(sp.unknown, False).probes
    donors = views.probes + unk
    rng = np.random.default_rng(sp.seed + 99)
    res = defaultdict(lambda: defaultdict(list))
    gen_by_victim = defaultdict(list)
    raw_g, raw_u = defaultdict(list), defaultdict(list)
    for a in views.probes:
        Xw, W, rr = beats(a)
        t = T[a.owner]
        s, c = sc(Xw, W, rr, t)
        dec = decisions(s, c)
        for name, d in dec.items():
            res[name]["genuine"].append(d)
        gen_by_victim[a.owner].append(dec)
        mech[0].append(s["mean"])
        for k_, val in s.items():
            raw_g[k_].append(val)
        for k in (1, 2, 3, 4):
            d = donors[int(rng.integers(len(donors)))]
            while d.owner == a.owner:
                d = donors[int(rng.integers(len(donors)))]
            dX, dW, drr = beats(d)
            pos = rng.choice(K, k, replace=False)
            Xs, Ws, rrs = Xw.copy(), W.copy(), rr.copy()
            Xs[pos], Ws[pos], rrs[pos] = dX[pos], dW[pos], drr[pos]
            s2, c2 = sc(Xs, Ws, rrs, t)
            mech[k].append(s2["mean"])
            for name, dd in decisions(s2, c2).items():
                res[name][f"splice_{k}"].append(dd)
    for a in unk:
        Xw, W, rr = beats(a)
        for u in rng.choice(sorted(T), 3, replace=False):
            s, c = sc(Xw, W, rr, T[u])
            for k_, val in s.items():
                raw_u[k_].append(val)
            for name, d in decisions(s, c).items():
                res[name]["zero_effort_unknown"].append(d)
    # window-based (recording-level) decisions: 3 consecutive attempts, majority vs all
    rec_level = defaultdict(list)
    for decs in gen_by_victim.values():
        for i in range(0, len(decs) - 2, 3):
            for name in ("baseline_mean",):
                vals = [decs[i + j][name] for j in range(3)]
                rec_level["genuine_majority"].append(sum(vals) >= 2)
                rec_level["genuine_all3"].append(all(vals))
    split = {"split": sp.seed, "thresholds": thr, "consistency_cut": cut,
             "eer_unknown_by_scorer": {k_: metrics.eer(np.array(raw_g[k_]), np.array(raw_u[k_]))[0] for k_ in raw_g}}
    for name, r in res.items():
        split[name] = {k_: float(np.mean(vv)) for k_, vv in r.items()}
        split[name]["frr"] = 1 - split[name]["genuine"]
    split["window_based"] = {k_: float(np.mean(vv)) for k_, vv in rec_level.items()}
    acc_k = {k_: split["baseline_mean"].get(f"splice_{k_}", float("nan")) for k_ in (1, 2, 3, 4)}
    # with independent windows, P(majority of 3 accepted) and P(all 3) for a splice in every window
    split["window_based"].update({f"splice_{k_}_majority": float(3 * p**2 * (1 - p) + p**3) for k_, p in acc_k.items()})
    split["window_based"].update({f"splice_{k_}_all3": float(p**3) for k_, p in acc_k.items()})
    return split


def s7_splicing(ecgid_root, cache_dir=".cache", n_splits: int = 5, seed: int = 0) -> dict:
    sets = ("waveform", "fiducial", "spectral", "legacy")              # same cache key as the main experiments
    corpus = build_ecg_corpus(ecgid_root, sets, cache_dir)
    b = ProtocolBuilder(corpus, K)
    per_split = []
    mech = defaultdict(list)
    for sp in make_splits(b.records_per_person(), n_splits, seed):
        per_split.append(_s7_split(b, sp, mech))
        log.info("S7 split %d done", sp.seed)
    defences = [k for k in per_split[0] if isinstance(per_split[0][k], dict) and "frr" in per_split[0][k]]
    summary = {}
    for name in defences:
        summary[name] = {}
        for key in per_split[0][name]:
            m, lo, hi = metrics.mean_ci([s[name][key] for s in per_split])
            summary[name][key] = {"mean": m, "ci95": [lo, hi]}
    wb = {}
    for key in per_split[0]["window_based"]:
        m, lo, hi = metrics.mean_ci([s["window_based"][key] for s in per_split])
        wb[key] = {"mean": m, "ci95": [lo, hi]}
    mechanism = {f"{k}_attacker_beats": {"mean_score": float(np.mean(v_)), "sd": float(np.std(v_))} for k, v_ in mech.items()}
    return {"defences": summary, "window_based": wb, "mechanism": mechanism, "per_split": per_split,
            "note": ("Beat-level splicing: donor beats are inserted with their own features and RR intervals and no "
                     "boundary artefacts (attacker-favourable). Consistency thresholds: 1st/99th percentile of "
                     "development genuine attempts. Window-based rows for splices assume independent windows.")}


# ============================================================================ S8
def s8_template_substitution(artifacts_path, demo_dir) -> dict:
    """Victim (alice) and attacker (mallory) enroll; the attacker overwrites alice's template file with
    their own and then verifies as alice with their own ECG."""
    import json
    import shutil

    from ..application.service import AuthService
    from ..application.store import TemplateStore

    demo = Path(demo_dir)
    man = json.loads((demo / "manifest.json").read_text())
    persons = sorted({f["person"] for f in man["files"]})
    victim, attacker = persons[0], persons[1]

    def f(person, kind):
        return str(demo / f"{person}_{kind}_ecg.zip")

    out = {}
    for mode in ("plaintext_store_v2.0", "sealed_store"):
        with tempfile.TemporaryDirectory() as tmp:
            svc = AuthService(artifacts_path, tmp)
            if mode.startswith("plaintext"):
                svc.store = TemplateStore(Path(tmp) / "templates")          # the v2.0 behaviour
            svc.enroll("alice", f(victim, "enroll"), secret="alice's secret")
            svc.enroll("mallory", f(attacker, "enroll"))
            before = svc.verify("alice", "ecg", f(attacker, "verify")).accepted
            shutil.copy(svc.store._path("mallory"), svc.store._path("alice"))     # attacker writes the store
            try:
                d = svc.verify("alice", "ecg", f(attacker, "verify"))
                out[mode] = {"attacker_accepted_before": before, "attacker_accepted_after": d.accepted,
                             "secret_released": d.secret is not None, "error": None}
            except Exception as e:  # noqa: BLE001 - report the failure mode
                out[mode] = {"attacker_accepted_before": before, "attacker_accepted_after": False,
                             "secret_released": False, "error": f"{type(e).__name__}: {e}"}
    return out


# ============================================================================ S9
def _write_ecg_zip(sig: np.ndarray, fs: float, path: Path) -> Path:
    import zipfile

    import wfdb

    d = path.with_suffix("")
    d.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp("rec", fs=fs, units=["mV"], sig_name=["ECG I"], p_signal=sig[:, None], fmt=["16"], write_dir=str(d))
    with zipfile.ZipFile(path, "w") as z:
        for f in d.iterdir():
            z.write(f, f.name)
    return path


def splice_signals(victim: np.ndarray, attacker: np.ndarray, fs: float, chunk_s: float, attacker_share: float) -> np.ndarray:
    """Signal-level splice: consecutive chunks of ``chunk_s`` seconds, a fraction ``attacker_share`` of
    them taken from the attacker's recording (baseline-matched by removing each chunk's median)."""
    n = min(len(victim), len(attacker))
    m = int(chunk_s * fs)
    out = victim[:n].copy()
    chunks = range(0, n - m + 1, m)
    take = {i for j, i in enumerate(chunks) if (j * attacker_share) % 1 + attacker_share >= 1 - 1e-9}
    for i in take:
        seg = attacker[i:i + m]
        out[i:i + m] = seg - np.median(seg) + np.median(victim[i:i + m])
    return out


def s9_signal_level_splicing(artifacts_path, demo_dir, chunk_s: float = 1.6, shares=(0.5, 0.6)) -> dict:
    """End-to-end through the application service: each demo user (victim) is enrolled with the
    enrollment file; the attacker uploads the victim's *verification* recording interleaved with their own
    recording. Same uploads under both security profiles. Small demonstration (5 victims x 5 attackers)."""
    import json

    from ..application.service import AuthService
    from ..data.ecgid import ECGRecord, load_signal

    demo = Path(demo_dir)
    man = json.loads((demo / "manifest.json").read_text())
    victims = sorted({f["person"] for f in man["files"] if f["role"] == "enroll"})
    people = sorted({f["person"] for f in man["files"]})
    out: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def signal(person):
            import zipfile

            d = tmp / f"src_{person}"
            with zipfile.ZipFile(demo / f"{person}_verify_ecg.zip") as z:
                z.extractall(d)
            hea = next(d.glob("*.hea"))
            return load_signal(ECGRecord(person, hea.stem, str(hea.with_suffix("")), 500, 0, None, None, None)), 500.0

        sigs = {p: signal(p) for p in people}
        for profile in ("standard", "hardened"):
            svc = AuthService(artifacts_path, tmp / f"app_{profile}", profile=profile)
            res = {"genuine_accepted": [], **{f"splice_{s}": [] for s in shares}}
            for v in victims:
                svc.enroll(v, demo / f"{v}_enroll_ecg.zip", overwrite=True)
                res["genuine_accepted"].append(svc.verify(v, "ecg", demo / f"{v}_verify_ecg.zip").accepted)
                for a in people:
                    if a == v:
                        continue
                    for s in shares:
                        sig = splice_signals(sigs[v][0], sigs[a][0], 500.0, chunk_s, s)
                        z = _write_ecg_zip(sig, 500.0, tmp / f"{profile}_{v}_{a}_{s}.zip")
                        try:
                            res[f"splice_{s}"].append(svc.verify(v, "ecg", z).accepted)
                        except Exception:  # noqa: BLE001 - unusable upload = rejected
                            res[f"splice_{s}"].append(False)
                        rec = svc.store.load(v)
                        rec.lockout = {}                      # score every splice (lockout tested separately)
                        svc.store.save(rec)
            out[profile] = {k: {"accepted": int(sum(x)), "n": len(x)} for k, x in res.items()}
    out["note"] = ("Demonstration on the 5 demo users only (n is small). Chunks of 1.6 s (about 2 beats) alternate between "
                   "victim and attacker; the lockout is reset after each attempt so that every splice is scored.")
    return out


# ============================================================================ S10
def s10_reenrollment_takeover(artifacts_path, demo_dir) -> dict:
    """Anyone may tick 'replace an existing enrollment'. The attacker re-enrolls as the victim with their
    own ECG (no secret) and then verifies as the victim. Before the fix (found in the PR review) the victim's
    secret was released; now a replaced enrollment never inherits the previous secret."""
    import json

    from ..application.service import AuthService

    demo = Path(demo_dir)
    man = json.loads((demo / "manifest.json").read_text())
    people = sorted({f["person"] for f in man["files"] if f["role"] == "enroll"})
    victim, attacker = people[0], people[-1]
    with tempfile.TemporaryDirectory() as tmp:
        svc = AuthService(artifacts_path, tmp)
        svc.enroll("alice", demo / f"{victim}_enroll_ecg.zip", secret="victim's secret")
        svc.enroll("alice", demo / f"{attacker}_enroll_ecg.zip", overwrite=True)
        d = svc.verify("alice", "ecg", demo / f"{attacker}_verify_ecg.zip")
        return {"attacker_accepted_as_victim": d.accepted, "victim_secret_released": d.secret is not None,
                "victim_secret_still_stored": svc.vault.has("alice"),
                "before_fix_observed": {"attacker_accepted_as_victim": True, "victim_secret_released": True},
                "note": "Replacing an enrollment is still possible for anyone (denial of service); it no longer "
                        "discloses the previous owner's secret. A real system must authenticate re-enrollment."}
