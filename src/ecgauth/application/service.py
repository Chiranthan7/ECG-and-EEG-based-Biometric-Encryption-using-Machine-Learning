"""Authentication service: enrollment, verification and biometric-gated secret release.

Decision procedure (consistent with how thresholds were calibrated)
------------------------------------------------------------------
Thresholds were calibrated on *single attempts*: 5 consecutive clean beats (ECG) and/or
one 4-s EEG epoch. A submitted recording is therefore split into attempts; every attempt
is scored, calibrated to an LLR and compared with the calibrated threshold; the claim is
accepted only if **more than half** of the attempts are accepted. (v1 averaged whole
sessions against a threshold calibrated for something else.)

Every decision also reports signal quality, per-modality evidence, the duplicate-submission
check and a plain-language reason, so a user can see *why* it was made.

Security profiles (fixed by the operator at start-up, never chosen by the claimant)
---------------------------------------------------------------------------------
``standard``  mean-of-beats ECG attempt scoring (the rule behind every published number); the
              decision shows the per-modality evidence (LLRs) for transparency.
``hardened``  min-of-beats ECG scoring with its own calibration (every beat must match: blocks
              heartbeat splicing at a measured cost in genuine rejections, see docs/security_profiles.md);
              ECG uploads with < 70 % of beats passing quality control or < 3 attempts are refused;
              numeric evidence is not shown to the claimant (no score oracle for hill-climbing);
              enrollments cannot be replaced from the app (no unauthenticated takeover / lock-out);
              ``LOCKOUT_FAILURES`` consecutive rejections lock the user for ``LOCKOUT_SECONDS``.

Duplicate-submission check (not liveness): a probe is rejected if it is byte-identical or
near-identical to the enrollment recording or to a previously *accepted* submission (the last
``HISTORY_MAX`` are kept, sealed with the templates). A different recording of the victim, or a
trivially modified copy (e.g. resampled by 1 % or with 20 dB noise), passes this check - see
``docs/security.md``. This is a research demonstration, not a security product.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from ..features import ecg as ecg_features
from ..features import eeg as eeg_features
from ..security import replay
from ..security.vault import ReleaseToken, Vault, VaultError
from ..signal import ecg as ecg_signal
from ..signal import eeg as eeg_signal
from . import artifacts as artifacts_mod
from .inputs import InputError, read_ecg_zip, read_eeg_npz, validate_user_id
from .store import TemplateStore, TemplateTamperError, UserRecord

MODES = ("ecg", "eeg", "fusion")
MIN_ENROLL_BEATS = 10
MIN_ENROLL_EPOCHS = 3
HISTORY_MAX = 20
# warning thresholds = roughly the worst 5 % of ECG-ID recordings (beat SNR 5th percentile 7.1 dB;
# 3 % of recordings have < 70 % of detected beats passing quality control)
LOW_ECG_SNR_DB = 7.0
LOW_ECG_ACCEPT_FRACTION = 0.7
LOW_EEG_CLEAN_FRACTION = 0.5
SIM_THRESHOLD = {"ecg": 0.9995, "eeg": 0.99999}
PROFILES = ("standard", "hardened")
LOCKOUT_FAILURES = 5
LOCKOUT_SECONDS = 300
# hardened profile: refuse (rather than score) ECG uploads that lose many beats in quality control or yield
# fewer than 3 attempts - typical of signal-level splices; refuses 3.5% of genuine ECG-ID recordings
HARDENED_MIN_ACCEPT_FRACTION = 0.7
HARDENED_MIN_ATTEMPTS = 3


@dataclass
class Decision:
    user_id: str
    mode: str
    accepted: bool
    attempts: int = 0
    attempts_accepted: int = 0
    rule: str = ""
    mean_llr: dict = field(default_factory=dict)
    threshold_llr: float = float("nan")
    quality: dict = field(default_factory=dict)
    replay: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reason: str = ""
    profile: str = "standard"
    secret: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class AuthService:
    def __init__(self, artifacts_path: str | Path = "artifacts/ecgauth_artifacts.joblib", data_dir: str | Path = "app_data",
                 passphrase: str | None = None, operating_point: str = "eer", fusion_rule: str = "sum",
                 profile: str = "standard"):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}")
        self.art = artifacts_mod.load(artifacts_path)
        self.profile = profile
        prof = self.art.profile(profile)
        self.fusion, self.ecg_scoring = prof["fusion"], prof["ecg_scoring"]
        self.data_dir = Path(data_dir)
        self.vault = Vault.open(self.data_dir / "vault.json", passphrase=passphrase)
        self.store = TemplateStore(self.data_dir / "templates", sealer=self.vault.sealer("templates"))
        if operating_point not in ("eer", "far1"):
            raise ValueError("operating_point must be 'eer' or 'far1'")
        self.op, self.rule = operating_point, fusion_rule

    # ------------------------------------------------------------------ signal -> samples
    def _ecg_beats(self, sig: np.ndarray, fs: float):
        x, beats = ecg_signal.process_record(sig, fs)
        return beats.good, ecg_signal.quality_report(x, beats).to_dict()

    def _eeg_epochs(self, data: np.ndarray, fs: float):
        pre = eeg_signal.preprocess(data, fs, mains_hz=self.art.eeg_config.get("mains_hz", 50.0))
        ep = eeg_signal.epoch(pre, fs, eeg_signal_channels(), self.art.epoch_s)
        return ep, eeg_signal.quality_report(ep)

    # ------------------------------------------------------------------ enrollment
    def enroll(self, user_id: str, ecg_file=None, eeg_file=None, secret: str | None = None, overwrite: bool = False) -> dict:
        uid = validate_user_id(user_id)
        if self.store.exists(uid) and overwrite and self.profile == "hardened":
            # unauthenticated replacement would let anyone lock a user out (denial of service)
            raise InputError(f"User {uid!r} is already enrolled; the hardened profile does not allow replacing an "
                             "enrollment from the app (the operator must delete the user first).")
        if self.store.exists(uid) and not overwrite:
            raise InputError(f"User {uid!r} is already enrolled (tick 'replace' to re-enroll).")
        if ecg_file is None and eeg_file is None:
            raise InputError("Provide an ECG recording, an EEG recording, or both.")
        rec = UserRecord(uid, self.art.version)
        if ecg_file is not None:
            e = read_ecg_zip(ecg_file)
            good, q = self._ecg_beats(e.signal, e.fs)
            if len(good) < MIN_ENROLL_BEATS:
                raise InputError(f"ECG enrollment needs at least {MIN_ENROLL_BEATS} clean beats; this recording has {len(good)}.")
            X = ecg_features.extract(good, self.art.ecg_feature_set)
            rec.modalities["ecg"] = {"template": self.art.ecg_verifier.compute_template(X).tolist(), "quality": q,
                                     "fingerprint": replay.ReplayFingerprint([replay.file_digest(e.digest_bytes)],
                                                                             ecg_features.waveform_features(good)).to_dict()}
        if eeg_file is not None:
            g = read_eeg_npz(eeg_file)
            ep, q = self._eeg_epochs(g.data, g.fs)
            F = eeg_features.extract(ep)[ep.clean]
            if len(F) < MIN_ENROLL_EPOCHS:
                raise InputError(f"EEG enrollment needs at least {MIN_ENROLL_EPOCHS} clean 4-s epochs; this recording has {len(F)}.")
            rec.modalities["eeg"] = {"template": self.art.eeg_verifier.compute_template(F).tolist(), "quality": q,
                                     "fingerprint": replay.ReplayFingerprint([replay.file_digest(g.digest_bytes)], F).to_dict()}
        if overwrite:
            # A replaced enrollment must never inherit the previous owner's secret: otherwise anyone could
            # re-enroll as a victim with their own signals and unlock the victim's secret (v2.0/v2.1-rc bug).
            self.vault.delete(uid)
        if secret:
            self.vault.lock(uid, secret)
        self.store.save(rec)
        return {"user_id": uid, "modalities": sorted(rec.modalities), "secret_locked": bool(secret),
                "quality": {m: v["quality"] for m, v in rec.modalities.items()},
                "warnings": [w for m, v in rec.modalities.items() for w in quality_warnings(m, v["quality"])]}

    # ------------------------------------------------------------------ verification
    def verify(self, user_id: str, mode: str, ecg_file=None, eeg_file=None) -> Decision:
        uid = validate_user_id(user_id)
        if mode not in MODES:
            raise InputError(f"Mode must be one of {MODES}.")
        if not self.store.exists(uid):
            raise InputError(f"User {uid!r} is not enrolled.")
        try:
            rec = self.store.load(uid)
        except TemplateTamperError as e:
            raise InputError(f"Security check failed: {e}. Verification refused; the stored data may have been "
                             "modified. Re-enroll this user.") from e
        if rec.artifact_version != self.art.version:
            raise InputError("This user was enrolled with a different model version; please re-enroll.")
        if self.profile == "hardened":
            until = rec.lockout.get("locked_until")
            if until and datetime.fromisoformat(until) > datetime.now(UTC):
                raise InputError(f"Too many failed attempts for {uid!r}; verification is locked until {until} (UTC).")
        d = Decision(uid, mode, False, profile=self.profile)
        need = {"ecg": ["ecg"], "eeg": ["eeg"], "fusion": ["ecg", "eeg"]}[mode]
        for m in need:
            if m not in rec.modalities:
                if mode == "fusion":
                    d.notes.append(f"{m.upper()} was not enrolled for this user; deciding on the other modality only.")
                else:
                    raise InputError(f"{m.upper()} was not enrolled for {uid!r}.")
        raw: dict[str, np.ndarray | None] = {}
        pending: dict = {}                 # fingerprints of this submission, stored only if accepted
        if "ecg" in need and "ecg" in rec.modalities:
            if ecg_file is None:
                if mode != "fusion":
                    raise InputError("Upload an ECG recording for ECG verification.")
                d.notes.append("No ECG provided: ECG treated as missing.")
            else:
                raw["ecg"] = self._score_ecg(rec, read_ecg_zip(ecg_file), d, pending)
        if "eeg" in need and "eeg" in rec.modalities:
            if eeg_file is None:
                if mode != "fusion":
                    raise InputError("Upload an EEG recording for EEG verification.")
                d.notes.append("No EEG provided: EEG treated as missing.")
            else:
                raw["eeg"] = self._score_eeg(rec, read_eeg_npz(eeg_file), d, pending)
        raw = {m: s for m, s in raw.items() if s is not None}
        if not raw:
            raise InputError("No usable modality was provided.")
        for m, q in d.quality.items():
            d.warnings += quality_warnings(m, q)
        if any(v.get("flagged") for v in d.replay.values()):
            d.reason = ("Rejected: the submission is a duplicate of stored data (" +
                        "; ".join(f"{m.upper()}: {v['reason']}" for m, v in d.replay.items() if v.get("flagged")) + ").")
            return d
        n = max(len(s) for s in raw.values())
        aligned = {m: np.resize(s, n) for m, s in raw.items()}      # pair attempt j of each modality (cycled)
        fm = self.fusion
        rule = self.rule if len(aligned) > 1 else "single"
        acc = fm.decide(aligned, self.rule, self.op)
        d.rule = rule
        d.attempts, d.attempts_accepted = int(n), int(acc.sum())
        llr = fm.to_llr(aligned)
        d.mean_llr = {m: float(np.mean(v)) for m, v in llr.items()}
        if len(aligned) == 1:
            (m,) = aligned
            d.threshold_llr = float(getattr(fm.modalities[m].thresholds, self.op))
        else:
            d.threshold_llr = float(getattr(fm.fused_thresholds[self.rule], self.op))
        d.accepted = d.attempts_accepted * 2 > d.attempts
        d.reason = _explain(d, len(aligned))
        if self.profile == "hardened":
            self._update_lockout(rec, d.accepted)
            d.mean_llr, d.threshold_llr = {}, float("nan")          # no score oracle for the claimant
            d.reason = _explain(d, len(aligned))
        if d.accepted:
            self._remember(rec, pending)
        if d.accepted and self.vault.has(uid):
            try:
                d.secret = self.vault.unlock(ReleaseToken(uid, True))
            except VaultError as e:
                d.notes.append(f"Accepted, but the stored secret could not be decrypted: {e}")
        return d

    def _score_ecg(self, rec: UserRecord, e, d: Decision, pending: dict) -> np.ndarray:
        good, q = self._ecg_beats(e.signal, e.fs)
        d.quality["ecg"] = q
        k = self.art.k_beats
        if len(good) < k:
            raise InputError(f"ECG probe has only {len(good)} clean beats; at least {k} are needed.")
        if self.profile == "hardened":
            frac = q["beats_accepted"] / max(q["beats_detected"], 1)
            if frac < HARDENED_MIN_ACCEPT_FRACTION or len(good) < HARDENED_MIN_ATTEMPTS * k:
                raise InputError(f"ECG recording refused by the hardened profile: {q['beats_accepted']}/{q['beats_detected']} "
                                 f"beats passed quality control (need {HARDENED_MIN_ACCEPT_FRACTION:.0%} and "
                                 f"{HARDENED_MIN_ATTEMPTS * k} beats). Please record again.")
        d.replay["ecg"] = self._duplicate_check(rec, "ecg", replay.file_digest(e.digest_bytes),
                                                ecg_features.waveform_features(good), pending)
        X = ecg_features.extract(good, self.art.ecg_feature_set)
        windows = [X[i:i + k] for i in range(0, len(X) - k + 1, k)]
        v = self.art.ecg_verifier
        v.attempt_scoring = self.ecg_scoring
        v.templates = {rec.user_id: np.asarray(rec.modalities["ecg"]["template"])}
        return v.score(windows, [rec.user_id])[:, 0]

    def _score_eeg(self, rec: UserRecord, g, d: Decision, pending: dict) -> np.ndarray:
        ep, q = self._eeg_epochs(g.data, g.fs)
        d.quality["eeg"] = q
        F = eeg_features.extract(ep)[ep.clean]
        if len(F) == 0:
            raise InputError("EEG probe has no clean 4-s epoch (too many artefacts).")
        d.replay["eeg"] = self._duplicate_check(rec, "eeg", replay.file_digest(g.digest_bytes), F, pending)
        v = self.art.eeg_verifier
        v.templates = {rec.user_id: np.asarray(rec.modalities["eeg"]["template"])}
        return v.score([f[None, :] for f in F], [rec.user_id])[:, 0]

    # ------------------------------------------------------------------ duplicate-submission check
    def _duplicate_check(self, rec: UserRecord, m: str, digest: str, samples: np.ndarray, pending: dict) -> dict:
        mod = rec.modalities[m]
        enr = replay.ReplayFingerprint.from_dict(mod["fingerprint"])
        c = replay.check(enr, digest, samples, sim_threshold=SIM_THRESHOLD[m])
        out = asdict(c)
        if c.flagged:
            out["reason"] = "matches the enrollment recording"
        else:
            for h in mod.get("history", []):
                hc = replay.check(replay.ReplayFingerprint.from_dict(h), digest, samples, sim_threshold=SIM_THRESHOLD[m])
                if hc.flagged:
                    out = asdict(hc)
                    out["reason"] = "matches a previously accepted submission"
                    break
        pending[m] = replay.ReplayFingerprint([digest], np.asarray(samples)).to_dict()
        return out

    def _update_lockout(self, rec: UserRecord, accepted: bool) -> None:
        if accepted:
            rec.lockout = {}
        else:
            n = int(rec.lockout.get("failures", 0)) + 1
            rec.lockout = {"failures": n}
            if n >= LOCKOUT_FAILURES:
                rec.lockout["locked_until"] = (datetime.now(UTC) + timedelta(seconds=LOCKOUT_SECONDS)).isoformat(timespec="seconds")
        self.store.save(rec)

    def _remember(self, rec: UserRecord, pending: dict) -> None:
        """Keep fingerprints of accepted submissions so that re-submitting them is rejected."""
        for m, fp in pending.items():
            hist = rec.modalities[m].setdefault("history", [])
            hist.append(fp)
            del hist[:-HISTORY_MAX]
        self.store.save(rec)

    # ------------------------------------------------------------------ admin
    def users(self) -> list[dict]:
        out = []
        for u in self.store.users():
            try:
                r = self.store.load(u)
            except TemplateTamperError:
                out.append({"user_id": u, "modalities": [], "created": "?", "secret_locked": self.vault.has(u),
                            "tampered": True})
                continue
            out.append({"user_id": u, "modalities": sorted(r.modalities), "created": r.created,
                        "secret_locked": self.vault.has(u), "tampered": False})
        return out

    def delete(self, user_id: str) -> None:
        uid = validate_user_id(user_id)
        self.store.delete(uid)
        self.vault.delete(uid)


def quality_warnings(modality: str, q: dict) -> list[str]:
    """Plain-language warnings for poor signal quality (decisions on poor signals are less reliable)."""
    w = []
    if modality == "ecg":
        if q.get("snr_db", 99) < LOW_ECG_SNR_DB:
            w.append(f"ECG is noisy (beat SNR {q['snr_db']:.1f} dB < {LOW_ECG_SNR_DB:.0f} dB).")
        det = max(q.get("beats_detected", 0), 1)
        if q.get("beats_accepted", 0) / det < LOW_ECG_ACCEPT_FRACTION:
            w.append(f"Only {q['beats_accepted']}/{q['beats_detected']} ECG beats passed quality control.")
    else:
        ep = max(q.get("epochs", 0), 1)
        if q.get("clean_epochs", 0) / ep < LOW_EEG_CLEAN_FRACTION:
            w.append(f"Only {q['clean_epochs']}/{q['epochs']} EEG epochs are free of artefacts.")
    return w


def _explain(d: Decision, n_modalities: int) -> str:
    need = d.attempts // 2 + 1
    if not d.mean_llr:                                   # hardened profile: no numeric evidence disclosed
        verdict = "Accepted" if d.accepted else "Rejected"
        return f"{verdict}: {d.attempts_accepted} of {d.attempts} attempts passed (at least {need} needed)."
    ev = ", ".join(f"{m.upper()} {v:+.2f}" for m, v in d.mean_llr.items())
    if d.accepted:
        return (f"Accepted: {d.attempts_accepted} of {d.attempts} attempts passed (at least {need} needed). "
                f"Mean evidence {ev} vs threshold {d.threshold_llr:+.2f}.")
    weak = [m.upper() for m, v in d.mean_llr.items() if v < 0]
    hint = f" Evidence against the claim from {', '.join(weak)}." if weak else ""
    return (f"Rejected: only {d.attempts_accepted} of {d.attempts} attempts passed (at least {need} needed).{hint} "
            f"Mean evidence {ev} vs threshold {d.threshold_llr:+.2f}.")


def eeg_signal_channels() -> list[str]:
    from ..synthetic_eeg import montage

    return list(montage.CHANNELS)
