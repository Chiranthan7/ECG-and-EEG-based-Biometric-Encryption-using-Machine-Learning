"""Build and load the application's background models ("artifacts").

The application never trains on the people who use it. Background models (feature
normalisation, LDA projections), score calibrators, fusion weights and thresholds are
fitted on ECG-ID persons that are disjoint from the demo users, and on synthetic EEG
subjects paired with those persons. Demo users' recordings are exported to
``demo_samples/`` so the app can be tried with data it has never seen.

Artifacts are pickled with joblib. Only load artifact files you built yourself or that
come from this repository: unpickling untrusted files can execute code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np

from .. import __version__
from ..experiments.data import build_aligned_eeg_corpus, build_ecg_corpus
from ..experiments.pipeline import dev_impostors, fusion_inputs, run_ecg, run_eeg
from ..experiments.protocol import ProtocolBuilder, Split
from ..fusion.fusion import FusionModel
from ..models.verifiers import Verifier, make_verifier
from ..synthetic_eeg.generator import GeneratorConfig, SyntheticEEGGenerator, save_recording
from ..utils.io import write_json
from ..utils.logging import get_logger
from ..utils.seeding import child_rng

log = get_logger(__name__)

DEMO_PERSONS = ("Person_01", "Person_04", "Person_05", "Person_09", "Person_15")   # enrolled demo users
DEMO_OUTSIDER = "Person_33"                                                            # never enrolled


@dataclass
class Artifacts:
    version: str
    created: str
    ecg_feature_set: str
    ecg_verifier: Verifier
    eeg_verifier: Verifier
    fusion: FusionModel
    k_beats: int
    epoch_s: float
    eeg_config: dict
    meta: dict = field(default_factory=dict)
    # security profiles: name -> {"ecg_scoring": attempt rule, "fusion": FusionModel calibrated for that rule}
    profiles: dict = field(default_factory=dict)

    def profile(self, name: str) -> dict:
        if name == "standard" and not self.profiles:          # artifacts built before v2.1
            return {"ecg_scoring": "mean", "fusion": self.fusion}
        if name not in self.profiles:
            raise ValueError(f"unknown security profile {name!r}; available: {sorted(self.profiles) or ['standard']}")
        return self.profiles[name]


PROFILE_SCORING = {"standard": "mean", "hardened": "min"}


def build(ecgid_root: str | Path, out_dir: str | Path = "artifacts", demo_dir: str | Path | None = "demo_samples",
          feature_set: str = "waveform", ecg_verifier: str = "lda", eeg_verifier: str = "lda",
          scenario: str = "C", seed: int = 0, k_beats: int = 5, cache_dir: str = ".cache") -> Path:
    corpus = build_ecg_corpus(ecgid_root, tuple(feature_set.split("+")), cache_dir)
    if "+" in feature_set:
        for r in corpus:
            r.features[feature_set] = np.hstack([r.features[p] for p in feature_set.split("+")])
    held_out = set(DEMO_PERSONS) | {DEMO_OUTSIDER}
    # same construction as Track C: one independent 20-s synthetic EEG session per ECG recording
    eeg = build_aligned_eeg_corpus(corpus, scenario, seed=seed, pairing_seed=seed, duration_s=20.0)
    b = ProtocolBuilder(corpus, k_beats, eeg)
    persons = sorted(p for p, n in b.records_per_person().items() if p not in held_out and n >= 2)
    rng = child_rng(seed, "artifact-split")
    perm = list(rng.permutation(persons))
    n_fit = int(0.55 * len(perm))
    fit, cal = perm[:n_fit], perm[n_fit:]
    n_unk = len(cal) // 4
    split = Split(seed, fit, cal[n_unk:], cal[:n_unk], [], [])
    eeg_run = run_eeg(b, split, eeg_verifier)
    profiles = {}
    for name, scoring in PROFILE_SCORING.items():        # each attempt-scoring rule gets its own calibration
        runs = {"ecg": run_ecg(b, split, ecg_verifier, feature_set, scoring=scoring), "eeg": eeg_run}
        dg, dqg, _ = fusion_inputs(runs, "dev", "genuine")
        dev = {m: (dg[m], dev_impostors(runs[m].dev)) for m in runs}
        qi = {m: np.concatenate([runs[m].dev.quality[runs[m].dev.pairs()[k][0]]
                                 for k in ("enrolled_impostor", "unknown_impostor")]) for m in runs}
        profiles[name] = {"ecg_scoring": scoring, "fusion": FusionModel.fit(dev, {m: (dqg[m], qi[m]) for m in runs})}
    fm = profiles["standard"]["fusion"]
    ev = make_verifier(ecg_verifier).fit_background(*b.ecg_background(fit, feature_set))
    gv = make_verifier(eeg_verifier).fit_background(*b.eeg_background(fit))
    cfg = GeneratorConfig.scenario(scenario, duration_s=20.0).to_dict()
    art = Artifacts(__version__, datetime.now(UTC).isoformat(timespec="seconds"), feature_set, ev.without_templates(),
                    gv.without_templates(), fm, k_beats, 4.0, cfg,
                    meta={"background_persons": fit, "calibration_persons": cal, "demo_persons": list(DEMO_PERSONS),
                          "demo_outsider": DEMO_OUTSIDER, "eeg_scenario": scenario, "eeg_seed": seed,
                          "ecg_verifier": ecg_verifier, "eeg_verifier": eeg_verifier,
                          "thresholds_llr": {m: mm.thresholds.as_dict() for m, mm in fm.modalities.items()},
                          "fused_thresholds_llr": {r: t.as_dict() for r, t in fm.fused_thresholds.items()},
                          "fusion_weights": fm.weights,
                          "profiles": {n: {"ecg_scoring": p["ecg_scoring"],
                                           "thresholds_llr": {m: mm.thresholds.as_dict() for m, mm in p["fusion"].modalities.items()},
                                           "fused_thresholds_llr": {r: t.as_dict() for r, t in p["fusion"].fused_thresholds.items()}}
                                       for n, p in profiles.items()}},
                    profiles=profiles)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, out / "ecgauth_artifacts.joblib", compress=3)
    write_json(out / "artifacts_meta.json", {"version": art.version, "created": art.created, "feature_set": feature_set,
                                              **art.meta})
    log.info("artifacts written to %s (background %d persons, calibration %d)", out, len(fit), len(cal))
    if demo_dir is not None:
        export_demo_samples(b, cfg, seed, demo_dir, ecgid_root)
    return out / "ecgauth_artifacts.joblib"


def export_demo_samples(b: ProtocolBuilder, cfg: dict, seed: int, demo_dir: str | Path, ecgid_root: str | Path,
                        eeg_seconds: float = 20.0) -> None:
    """ECG records (zipped WFDB) and synthetic EEG (.npz) for the held-out demo persons."""
    import zipfile

    out = Path(demo_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen = SyntheticEEGGenerator(GeneratorConfig.from_dict({**cfg, "duration_s": eeg_seconds}), seed)
    rows = []
    for person in (*DEMO_PERSONS, DEMO_OUTSIDER):
        recs = b.by_person[person]
        subj = b.pairing[person]
        for role, rec, ses in (("enroll", recs[0], 0), ("verify", recs[1], 1)):    # = Track C slots 0 and 1
            if role == "enroll" and person == DEMO_OUTSIDER:
                continue
            src = Path(ecgid_root) / person / rec.record
            with zipfile.ZipFile(out / f"{person}_{role}_ecg.zip", "w", zipfile.ZIP_DEFLATED) as z:
                for ext in (".hea", ".dat"):
                    z.write(src.with_suffix(ext), f"{rec.record}{ext}")
            save_recording(gen.generate_recording(subj, ses), out / f"{person}_{role}_eeg.npz")
            rows.append({"person": person, "role": role, "ecg_record": rec.key, "ecg_date": rec.rec_date,
                         "eeg_synthetic_subject": subj, "eeg_session": ses})
    write_json(out / "manifest.json", {"note": "ECG: PhysioNet ECG-ID (ODC-By 1.0). EEG: synthetic (ecgauth generator), "
                                               "paired with the ECG person by the artifact pairing (chimeric).",
                                       "files": rows})


def load(path: str | Path = "artifacts/ecgauth_artifacts.joblib") -> Artifacts:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"artifacts not found at {p}; run `ecgauth build-artifacts` first")
    art = joblib.load(p)
    if not isinstance(art, Artifacts):
        raise TypeError("not an ecgauth artifacts file")
    return art
