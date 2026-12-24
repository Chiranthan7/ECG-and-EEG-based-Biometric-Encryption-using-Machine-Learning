"""Feature corpora for experiments: real ECG (ECG-ID) and synthetic EEG.

ECG features are computed once per record and cached on disk (keyed by file hash and
code version). Degraded probes for robustness experiments are recomputed from the
perturbed signal. EEG corpora are regenerated from (scenario, seed) on demand - they are
cheap and fully determined by the configuration.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from ..data.ecgid import ECGRecord, load_signal, scan
from ..features import ecg as ecg_features
from ..features import eeg as eeg_features
from ..signal import ecg as ecg_signal
from ..signal import eeg as eeg_signal
from ..synthetic_eeg.generator import GeneratorConfig, SyntheticEEGGenerator
from ..utils.logging import get_logger

log = get_logger(__name__)
FEATURE_VERSION = "ecg-v2.0"


# ------------------------------------------------------------------------------ ECG
@dataclass
class ECGRecordFeatures:
    person: str
    record: str
    rec_date: str
    rec_index: int
    features: dict[str, np.ndarray]     # feature set -> (n_good_beats, d)
    beat_quality: np.ndarray            # correlation with the record's median beat
    quality: dict

    @property
    def key(self) -> str:
        return f"{self.person}/{self.record}"

    @property
    def n(self) -> int:
        return len(self.beat_quality)


def features_from_signal(sig: np.ndarray, fs: float, feature_sets: tuple[str, ...]) -> tuple[dict, np.ndarray, dict]:
    x, beats = ecg_signal.process_record(sig, fs)
    good = beats.good
    feats = {fs_: ecg_features.extract(good, fs_) for fs_ in feature_sets}
    return feats, good.quality, ecg_signal.quality_report(x, beats).to_dict()


def _record_hash(rec: ECGRecord) -> str:
    h = hashlib.sha256()
    for ext in (".dat", ".hea"):
        h.update(Path(rec.path + ext).read_bytes())
    return h.hexdigest()[:16]


def _record_features(path: str, fs: float, sets: tuple[str, ...], digest: str, version: str):
    """Cache key = (path, fs, feature sets, file digest, feature code version)."""
    return features_from_signal(load_signal(ECGRecord("", "", path, int(fs), 0, None, None, None)), fs, sets)


def build_ecg_corpus(root: str | Path, feature_sets: tuple[str, ...], cache_dir: str | Path = ".cache") -> list[ECGRecordFeatures]:
    _cached = joblib.Memory(Path(cache_dir) / "ecg_features", verbose=0).cache(_record_features)
    report = scan(root)
    out = []
    for rec in report.records:
        feats, q, qr = _cached(rec.path, rec.fs, tuple(feature_sets), _record_hash(rec), FEATURE_VERSION)
        out.append(ECGRecordFeatures(rec.person_id, rec.record, rec.rec_date.isoformat() if rec.rec_date else "",
                                     rec.rec_index, feats, q, qr))
    log.info("ECG corpus: %d records, %d persons, %d accepted beats", len(out), len({r.person for r in out}),
             sum(r.n for r in out))
    return out


def ecg_quality_index(beat_quality: np.ndarray) -> float:
    """Attempt-level ECG signal-quality index in [0, 1] from beat-template correlations."""
    return float(np.clip((np.mean(beat_quality) - 0.6) / 0.4, 0.0, 1.0)) if len(beat_quality) else 0.0


# ------------------------------------------------------------------------------ EEG
@dataclass
class EEGSessionFeatures:
    subject: int
    session: int
    features: np.ndarray                 # (n_epochs, d)
    clean: np.ndarray                    # bool per epoch
    quality: np.ndarray                  # SQI per epoch in [0, 1]


@dataclass
class EEGCorpus:
    scenario: str
    seed: int
    config: dict
    sessions: dict[tuple[int, int], EEGSessionFeatures] = field(default_factory=dict)

    @property
    def n_subjects(self) -> int:
        return len({k[0] for k in self.sessions})


def eeg_epoch_quality(raw_epochs: np.ndarray, fs: float, clean: np.ndarray) -> np.ndarray:
    """Per-epoch SQI: neural-band vs high-frequency noise-floor SNR mapped to [0, 1], halved if flagged."""
    from ..synthetic_eeg.spectral import psd

    f, p = psd(raw_epochs, fs)
    sig = p[..., (f >= 1) & (f <= 45)].mean(axis=(-1, -2))
    hf = (f >= 55) & (f <= min(75, 0.48 * fs))
    if not hf.any():
        return np.where(clean, 1.0, 0.5)
    snr = 10 * np.log10(sig / np.maximum(p[..., hf].mean(axis=(-1, -2)), 1e-12))
    return np.clip(snr / 15.0, 0.0, 1.0) * np.where(clean, 1.0, 0.5)


def session_features(data: np.ndarray, fs: float, ch_names: list[str], epoch_s: float = 4.0,
                     mains_hz: float = 50.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pre = eeg_signal.preprocess(data, fs, mains_hz=mains_hz)
    ep = eeg_signal.epoch(pre, fs, ch_names, epoch_s)
    n = int(round(epoch_s * fs))
    raw = np.asarray(data, dtype=np.float64)[:, : len(ep) * n].reshape(data.shape[0], len(ep), n).transpose(1, 0, 2)
    return eeg_features.extract(ep), ep.clean, eeg_epoch_quality(raw, fs, ep.clean)


def build_eeg_corpus(scenario: str, seed: int, n_subjects: int, n_sessions: int = 3, epoch_s: float = 4.0,
                     **cfg_overrides) -> EEGCorpus:
    cfg = GeneratorConfig.scenario(scenario, **cfg_overrides)
    gen = SyntheticEEGGenerator(cfg, seed)
    corpus = EEGCorpus(scenario, seed, cfg.to_dict())
    for s in range(n_subjects):
        for ses in range(n_sessions):
            rec = gen.generate_recording(s, ses)
            F, clean, q = session_features(rec.data, rec.fs, rec.ch_names, epoch_s, cfg.mains_hz)
            corpus.sessions[(s, ses)] = EEGSessionFeatures(s, ses, F, clean, q)
    return corpus


# ------------------------------------------------------------------------------ degradations
def _degrade(sig: np.ndarray, fs: float, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    from ..signal import perturb

    if kind == "noise":
        return perturb.add_white_noise(sig, level, rng)
    if kind == "gain":
        return perturb.scale_gain(sig, level)
    if kind == "wander":
        return perturb.add_baseline_wander(sig, fs, level, 0.3, rng)
    if kind == "mains":
        return perturb.add_powerline(sig, fs, level)
    if kind == "reverse":
        return perturb.time_reverse(sig)
    raise ValueError(f"unknown degradation {kind!r}")


def _degraded_record_features(path: str, fs: float, sets: tuple[str, ...], kind: str, level: float, seed: int,
                              digest: str, version: str):
    from ..utils.seeding import child_rng

    sig = load_signal(ECGRecord("", "", path, int(fs), 0, None, None, None))
    rng = child_rng(seed, "degrade", path, kind, level)
    return features_from_signal(_degrade(sig, fs, kind, level, rng), fs, sets)


def build_degraded_ecg_corpus(root: str | Path, feature_sets: tuple[str, ...], kind: str, level: float, seed: int = 0,
                              cache_dir: str | Path = ".cache") -> list[ECGRecordFeatures]:
    """Every record degraded (``noise``: SNR dB, ``gain``: factor, ``wander``: mV, ``mains``: mV)."""
    cached = joblib.Memory(Path(cache_dir) / "ecg_degraded", verbose=0).cache(_degraded_record_features)
    out = []
    for rec in scan(root).records:
        feats, q, qr = cached(rec.path, rec.fs, tuple(feature_sets), kind, float(level), seed, _record_hash(rec), FEATURE_VERSION)
        out.append(ECGRecordFeatures(rec.person_id, rec.record, rec.rec_date.isoformat() if rec.rec_date else "",
                                     rec.rec_index, feats, q, qr))
    return out
