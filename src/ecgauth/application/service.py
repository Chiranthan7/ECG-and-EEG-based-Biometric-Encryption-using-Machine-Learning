"""Authentication service: enrollment, verification and biometric-gated secret release.

Decision procedure (consistent with how thresholds were calibrated)
------------------------------------------------------------------
Thresholds were calibrated on *single attempts*: 5 consecutive clean beats (ECG) and/or
one 4-s EEG epoch. A submitted recording is therefore split into attempts; every attempt
is scored, calibrated to an LLR and compared with the calibrated threshold; the claim is
accepted only if **more than half** of the attempts are accepted. (v1 averaged whole
sessions against a threshold calibrated for something else.)

Every decision also reports signal quality, per-modality evidence and the replay check, so
a user can see *why* it was made. This is a research demonstration, not a security product.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
from .store import TemplateStore, UserRecord

MODES = ("ecg", "eeg", "fusion")
MIN_ENROLL_BEATS = 10
MIN_ENROLL_EPOCHS = 3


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
    secret: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class AuthService:
    def __init__(self, artifacts_path: str | Path = "artifacts/ecgauth_artifacts.joblib", data_dir: str | Path = "app_data",
                 passphrase: str | None = None, operating_point: str = "eer", fusion_rule: str = "sum"):
        self.art = artifacts_mod.load(artifacts_path)
        self.data_dir = Path(data_dir)
        self.store = TemplateStore(self.data_dir / "templates")
        self.vault = Vault.open(self.data_dir / "vault.json", passphrase=passphrase)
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
        if secret:
            self.vault.lock(uid, secret)
        self.store.save(rec)
        return {"user_id": uid, "modalities": sorted(rec.modalities), "secret_locked": bool(secret),
                "quality": {m: v["quality"] for m, v in rec.modalities.items()}}

    # ------------------------------------------------------------------ verification
    def verify(self, user_id: str, mode: str, ecg_file=None, eeg_file=None) -> Decision:
        uid = validate_user_id(user_id)
        if mode not in MODES:
            raise InputError(f"Mode must be one of {MODES}.")
        if not self.store.exists(uid):
            raise InputError(f"User {uid!r} is not enrolled.")
        rec = self.store.load(uid)
        if rec.artifact_version != self.art.version:
            raise InputError("This user was enrolled with a different model version; please re-enroll.")
        d = Decision(uid, mode, False)
        need = {"ecg": ["ecg"], "eeg": ["eeg"], "fusion": ["ecg", "eeg"]}[mode]
        for m in need:
            if m not in rec.modalities:
                if mode == "fusion":
                    d.notes.append(f"{m.upper()} was not enrolled for this user; deciding on the other modality only.")
                else:
                    raise InputError(f"{m.upper()} was not enrolled for {uid!r}.")
        raw: dict[str, np.ndarray | None] = {}
        if "ecg" in need and "ecg" in rec.modalities:
            if ecg_file is None:
                if mode != "fusion":
                    raise InputError("Upload an ECG recording for ECG verification.")
                d.notes.append("No ECG provided: ECG treated as missing.")
            else:
                raw["ecg"] = self._score_ecg(rec, read_ecg_zip(ecg_file), d)
        if "eeg" in need and "eeg" in rec.modalities:
            if eeg_file is None:
                if mode != "fusion":
                    raise InputError("Upload an EEG recording for EEG verification.")
                d.notes.append("No EEG provided: EEG treated as missing.")
            else:
                raw["eeg"] = self._score_eeg(rec, read_eeg_npz(eeg_file), d)
        raw = {m: s for m, s in raw.items() if s is not None}
        if not raw:
            raise InputError("No usable modality was provided.")
        if any(v.get("flagged") for v in d.replay.values()):
            d.notes.append("Rejected: the submission matches the enrollment data (replay of enrollment recording).")
            return d
        n = max(len(s) for s in raw.values())
        aligned = {m: np.resize(s, n) for m, s in raw.items()}      # pair attempt j of each modality (cycled)
        fm = self.art.fusion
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
        if d.accepted and self.vault.has(uid):
            try:
                d.secret = self.vault.unlock(ReleaseToken(uid, True))
            except VaultError as e:
                d.notes.append(f"Accepted, but the stored secret could not be decrypted: {e}")
        return d

    def _score_ecg(self, rec: UserRecord, e, d: Decision) -> np.ndarray:
        good, q = self._ecg_beats(e.signal, e.fs)
        d.quality["ecg"] = q
        k = self.art.k_beats
        if len(good) < k:
            raise InputError(f"ECG probe has only {len(good)} clean beats; at least {k} are needed.")
        fp = replay.ReplayFingerprint.from_dict(rec.modalities["ecg"]["fingerprint"])
        d.replay["ecg"] = asdict(replay.check(fp, replay.file_digest(e.digest_bytes), ecg_features.waveform_features(good)))
        X = ecg_features.extract(good, self.art.ecg_feature_set)
        windows = [X[i:i + k] for i in range(0, len(X) - k + 1, k)]
        v = self.art.ecg_verifier
        v.templates = {rec.user_id: np.asarray(rec.modalities["ecg"]["template"])}
        return v.score(windows, [rec.user_id])[:, 0]

    def _score_eeg(self, rec: UserRecord, g, d: Decision) -> np.ndarray:
        ep, q = self._eeg_epochs(g.data, g.fs)
        d.quality["eeg"] = q
        F = eeg_features.extract(ep)[ep.clean]
        if len(F) == 0:
            raise InputError("EEG probe has no clean 4-s epoch (too many artefacts).")
        fp = replay.ReplayFingerprint.from_dict(rec.modalities["eeg"]["fingerprint"])
        d.replay["eeg"] = asdict(replay.check(fp, replay.file_digest(g.digest_bytes), F, sim_threshold=0.99999))
        v = self.art.eeg_verifier
        v.templates = {rec.user_id: np.asarray(rec.modalities["eeg"]["template"])}
        return v.score([f[None, :] for f in F], [rec.user_id])[:, 0]

    # ------------------------------------------------------------------ admin
    def users(self) -> list[dict]:
        out = []
        for u in self.store.users():
            r = self.store.load(u)
            out.append({"user_id": u, "modalities": sorted(r.modalities), "created": r.created,
                        "secret_locked": self.vault.has(u)})
        return out

    def delete(self, user_id: str) -> None:
        uid = validate_user_id(user_id)
        self.store.delete(uid)
        self.vault.delete(uid)


def eeg_signal_channels() -> list[str]:
    from ..synthetic_eeg import montage

    return list(montage.CHANNELS)
