"""Security evaluation (S1-S8); results go to ``experiments/results/security.json``.

S1  Duplicate detection of the *enrollment recording* on real ECG (ECG-ID) and synthetic EEG:
    detection rate for a near-lossless re-encoded copy (0.5 uV noise) of the enrollment
    recording, false-flag rate for fresh genuine recordings. This measures duplicate-file
    detection only - not detection of replayed (previously captured) recordings and not
    liveness; see S5 for how easily it is evaded.
S2  Vault tamper matrix: every ciphertext/nonce/tag/wrapped-key byte class modified,
    records swapped between users, wrong passphrase - all must fail closed.
S3  Recording manipulation and perturbation of a victim's genuine ECG against the
    selected ECG verifier at the development threshold: gain change, additive noise,
    time reversal, and splicing attacker beats into victim attempts.
S4  Operating-point trade-off: FAR/FRR at the EER and FAR<=1% thresholds (the threshold
    is a security parameter, not a constant).

S5  Scope/evasion of the duplicate detector (security/attacks.py).
S6  Cross-modal attack matrix - computed in experiments E7 (results.json).
S7  Heartbeat splicing: mechanism and measured defences (security/attacks.py).
S8  Template substitution against plaintext vs sealed template stores (security/attacks.py).
S9  Signal-level heartbeat splicing through the application, standard vs hardened profile.
S10 Re-enrollment takeover (secret inheritance) - found in the PR review, fixed.

Replay of a *different* recording of the victim is accepted at the genuine rate (it *is* a
genuine recording); offline files cannot distinguish it from a live one. Live presentation
attacks need hardware and are out of scope.
"""

from __future__ import annotations

import base64
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..data.ecgid import load_signal, scan
from ..experiments.data import build_degraded_ecg_corpus, build_ecg_corpus, build_eeg_corpus
from ..experiments.pipeline import run_ecg
from ..experiments.protocol import ProtocolBuilder, make_splits
from ..features.ecg import waveform_features
from ..fusion.fusion import Thresholds
from ..models.verifiers import make_verifier
from ..signal.ecg import process_record
from ..utils.io import read_json, write_json
from ..utils.logging import get_logger
from . import replay
from .vault import ReleaseToken, Vault, VaultError

log = get_logger(__name__)


def s1_replay(ecgid_root: str | Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    byp = defaultdict(list)
    for r in scan(ecgid_root).records:
        byp[r.person_id].append(r)
    flagged_replay, flagged_fresh, fresh_max = [], [], []
    for rs in byp.values():
        if len(rs) < 2:
            continue
        rs = sorted(rs, key=lambda r: (r.rec_date, r.rec_index))
        sig = load_signal(rs[0])
        fp = replay.ReplayFingerprint(["enrollment-file"], waveform_features(process_record(sig, rs[0].fs)[1].good))
        copy = waveform_features(process_record(sig + rng.normal(0, 0.0005, len(sig)), rs[0].fs)[1].good)
        flagged_replay.append(replay.check(fp, "re-encoded", copy).flagged)
        for r in rs[1:]:
            w = waveform_features(process_record(load_signal(r), r.fs)[1].good)
            for i in range(0, len(w) - 4, 5):
                c = replay.check(fp, "fresh", w[i:i + 5])
                flagged_fresh.append(c.flagged)
                fresh_max.append(c.max_similarity)
    eeg = build_eeg_corpus("C", seed, n_subjects=30)
    e_rep, e_fresh = [], []
    for s in range(30):
        enr = eeg.sessions[(s, 0)].features
        fp = replay.ReplayFingerprint(["x"], enr)
        e_rep.append(replay.check(fp, "re-encoded", enr * (1 + 1e-7), sim_threshold=0.99999).flagged)
        for ses in (1, 2):
            e_fresh += [replay.check(fp, "fresh", f[None, :], sim_threshold=0.99999).flagged for f in eeg.sessions[(s, ses)].features]
    return {"ecg": {"replays_flagged": int(sum(flagged_replay)), "replays": len(flagged_replay),
                    "fresh_probes_flagged": int(sum(flagged_fresh)), "fresh_probes": len(flagged_fresh),
                    "fresh_max_similarity_median": float(np.median(fresh_max)),
                    "fresh_max_similarity_max": float(np.max(fresh_max)), "threshold": 0.9995},
            "eeg_synthetic": {"replays_flagged": int(sum(e_rep)), "replays": len(e_rep),
                              "fresh_probes_flagged": int(sum(e_fresh)), "fresh_probes": len(e_fresh), "threshold": 0.99999}}


def s2_vault() -> dict:
    cases = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v.json"
        v = Vault.open(path)
        v.lock("alice", "alpha secret")
        v.lock("bob", "bravo secret")
        base = json.loads(path.read_text())

        def attempt(mutator, user="alice"):
            data = json.loads(json.dumps(base))
            mutator(data)
            path.write_text(json.dumps(data))
            try:
                Vault.open(path).unlock(ReleaseToken(user, True))
                return "decrypted"
            except VaultError as e:
                return type(e).__name__

        def flip(field, part):
            def m(d):
                b = bytearray(base64.b64decode(d["records"]["alice"][field][part]))
                b[len(b) // 2] ^= 0x01
                d["records"]["alice"][field][part] = base64.b64encode(bytes(b)).decode()
            return m

        for field in ("secret", "wrapped_dek"):
            for part in ("ct", "tag", "nonce"):
                cases[f"flip_{field}_{part}"] = attempt(flip(field, part))
        cases["swap_records_alice_bob"] = attempt(lambda d: d["records"].__setitem__("alice", d["records"]["bob"]))
        cases["truncate_ciphertext"] = attempt(lambda d: d["records"]["alice"]["secret"].__setitem__("ct", ""))
        path.write_text(json.dumps(base))
        cases["unmodified_control"] = attempt(lambda d: None)
        try:
            Vault.open(path).unlock(ReleaseToken("alice", False))
            cases["rejected_decision"] = "decrypted"
        except VaultError as e:
            cases["rejected_decision"] = type(e).__name__
        pv = Path(tmp) / "p.json"
        Vault.open(pv, passphrase="right").lock("carol", "s")
        try:
            Vault.open(pv, passphrase="wrong")
            cases["wrong_passphrase"] = "opened"
        except VaultError as e:
            cases["wrong_passphrase"] = type(e).__name__
    fail_closed = all(v != "decrypted" and v != "opened" for k, v in cases.items() if k != "unmodified_control")
    return {"cases": cases, "all_attacks_fail_closed": fail_closed,
            "control_decrypts": cases["unmodified_control"] == "decrypted"}


def s3_manipulation(ecgid_root: str | Path, feature_set: str, verifier: str, n_splits: int = 5, seed: int = 0,
                    cache_dir: str = ".cache") -> dict:
    corpus = build_ecg_corpus(ecgid_root, tuple(feature_set.split("+")), cache_dir)
    b = ProtocolBuilder(corpus, 5)
    splits = make_splits(b.records_per_person(), n_splits, seed)
    out: dict = {}

    def genuine_accept(run, thr):
        g = run.eval.values("genuine")
        return float(np.mean(g >= thr))

    manips = {"none": None, "gain_x2": ("gain", 2.0), "gain_x0.5": ("gain", 0.5), "noise_20dB": ("noise", 20.0),
              "time_reversed": ("reverse", 0.0)}
    for name, spec in manips.items():
        acc = []
        pb = None
        if spec is not None:
            pb = ProtocolBuilder(build_degraded_ecg_corpus(ecgid_root, tuple(feature_set.split("+")), spec[0], spec[1],
                                                           seed, cache_dir), 5)
        for sp in splits:
            run = run_ecg(b, sp, verifier, feature_set, pb)
            thr = Thresholds.from_scores(run.dev.values("genuine"),
                                         np.concatenate([run.dev.values("enrolled_impostor"), run.dev.values("unknown_impostor")])).eer
            acc.append(genuine_accept(run, thr))
        out[name] = {"victim_attempts_accepted": float(np.mean(acc)), "per_split": acc}
    # splicing: k of 5 beats in each victim attempt replaced by beats of a random other person
    for k in (1, 2, 3, 4):
        acc = []
        for sp in splits:
            v = make_verifier(verifier).fit_background(*b.ecg_background(sp.dev_fit, feature_set))
            run = run_ecg(b, sp, verifier, feature_set)
            dg = run.dev.values("genuine")
            di = np.concatenate([run.dev.values("enrolled_impostor"), run.dev.values("unknown_impostor")])
            thr = Thresholds.from_scores(dg, di).eer
            views = b.views(sp.enrolled, True)
            for u, att in views.enrollment.items():
                v.enroll(u, np.vstack(b.ecg_samples(att, feature_set)))
            rng = np.random.default_rng(sp.seed + k)
            others = [a for a in views.probes]
            scores = []
            for a in views.probes:
                X = b.records[a.record].features[feature_set][a.ecg_idx].copy()
                donor = others[int(rng.integers(len(others)))]
                while donor.owner == a.owner:
                    donor = others[int(rng.integers(len(others)))]
                X[-k:] = b.records[donor.record].features[feature_set][donor.ecg_idx][-k:]
                scores.append(v.score([X], [a.owner])[0, 0])
            acc.append(float(np.mean(np.array(scores) >= thr)))
        out[f"splice_{k}_of_5_attacker_beats"] = {"victim_attempts_accepted": float(np.mean(acc)), "per_split": acc}
    return out


def s4_operating_points(results_path: str | Path) -> dict:
    r = read_json(results_path)
    sel = r["E1_ecg"]["selected_system"]
    return {k: sel[k] for k in sel if k.startswith(("far_", "frr@", "eer_"))}


def run_security_evaluation(ecgid_root: str | Path = "data/raw/ecgiddb", out: str | Path = "experiments/results/security.json",
                            artifacts: str | Path | None = None, results: str | Path = "experiments/results/results.json") -> dict:
    final = {"feature_set": "waveform", "verifier": "lda"}
    if Path(results).exists():
        final = read_json(results).get("E1_ecg", {}).get("selection", {}).get("final_config", final)
    res = {"ecg_config": final, "S1_replay": s1_replay(ecgid_root), "S2_vault": s2_vault()}
    log.info("S1/S2 done")
    res["S3_manipulation"] = s3_manipulation(ecgid_root, final["feature_set"], final["verifier"])
    log.info("S3 done")
    from .attacks import (
        s5_duplicate_detector_scope,
        s7_splicing,
        s8_template_substitution,
        s9_signal_level_splicing,
        s10_reenrollment_takeover,
    )

    res["S5_duplicate_detector_scope"] = s5_duplicate_detector_scope(ecgid_root)
    log.info("S5 done")
    res["S7_splicing_defences"] = s7_splicing(ecgid_root)
    log.info("S7 done")
    if artifacts and Path(artifacts).exists():
        demo = Path(artifacts).parent.parent / "demo_samples"
        res["S8_template_substitution"] = s8_template_substitution(artifacts, demo)
        res["S9_signal_level_splicing"] = s9_signal_level_splicing(artifacts, demo)
        res["S10_reenrollment_takeover"] = s10_reenrollment_takeover(artifacts, demo)
        log.info("S8-S10 done")
    if Path(results).exists():
        res["S4_operating_points"] = s4_operating_points(results)
    res["out_of_scope"] = ["liveness: distinguishing a replayed recording of the victim from a live one "
                           "(needs live acquisition with challenge-response or presentation-attack detection)",
                           "hardware presentation attacks (waveform generators, e.g. Eberz et al. NDSS 2017)",
                           "template inversion and hill-climbing on the score API",
                           "side channels and compromise of the host running the vault"]
    write_json(out, res)
    return res
