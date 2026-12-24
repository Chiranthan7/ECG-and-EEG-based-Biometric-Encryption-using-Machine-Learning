"""Open-set verification protocol: subject splits, enrollment/probe attempts and scoring.

Subject roles (disjoint, re-drawn for every repetition):

``dev_fit``    development subjects used to learn normalisation / projections;
``dev_cal``    development subjects used to calibrate scores, choose thresholds and select
               models - never used for any reported number. Like the evaluation pool it is
               split into enrolled users and never-enrolled outsiders (``dev_unknown``), so
               model selection sees the open-set condition and cannot favour closed-set models;
``enrolled``   evaluation users who enroll (one recording) and are probed with their
               other recordings (genuine) and by each other (enrolled impostors);
``unknown``    evaluation persons who never enroll and try to pass as enrolled users
               (never-enrolled / zero-effort outsider impostors).

Enrollment uses each user's earliest recording (earliest date, then lowest index); every
other recording is a probe, labelled ``same_day`` or ``cross_day`` relative to enrollment.
A probe *attempt* is K consecutive accepted beats (ECG) and/or one EEG epoch.

Track C (chimeric) pairs every ECG person with one synthetic EEG subject (random
permutation per repetition). ECG enrollment <-> EEG session 0; the r-th ECG probe
recording <-> EEG session 1 + r mod (S-1); attempt window j <-> EEG epoch j mod E.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..models.verifiers import Verifier
from ..utils.seeding import child_rng
from .data import ECGRecordFeatures, EEGCorpus, ecg_quality_index


@dataclass
class Split:
    seed: int
    dev_fit: list[str]
    dev_cal: list[str]
    dev_unknown: list[str]
    enrolled: list[str]
    unknown: list[str]

    def to_dict(self) -> dict:
        return {k: (v if k == "seed" else sorted(v)) for k, v in self.__dict__.items()}


def make_splits(records_per_person: dict[str, int], n_splits: int, master_seed: int = 0,
                f_fit: float = 0.25, f_cal: float = 0.25, f_unknown: float = 0.25) -> list[Split]:
    multi = sorted(p for p, n in records_per_person.items() if n >= 2)
    single = sorted(p for p, n in records_per_person.items() if n < 2)
    out = []
    for k in range(n_splits):
        rng = child_rng(master_seed, "split", k)
        perm = list(rng.permutation(multi))
        n_fit, n_cal = round(f_fit * len(perm)), round(f_cal * len(perm))
        fit, cal, ev = perm[:n_fit], perm[n_fit:n_fit + n_cal], perm[n_fit + n_cal:]
        n_unk, n_cu = round(f_unknown * len(ev)), round(f_unknown * len(cal))
        # split seeds are unique per (master seed, k): they also seed EEG generation and pairing
        out.append(Split(master_seed * 1000 + k, fit, cal[n_cu:], cal[:n_cu], ev[n_unk:], ev[:n_unk] + single))
    return out


@dataclass
class Attempt:
    owner: str
    record: str                 # ECG record key or "eeg:<session>"
    window: int
    condition: str              # enrollment | same_day | cross_day | unknown
    probe_rank: int
    ecg_idx: np.ndarray | None = None
    eeg_session: int | None = None
    eeg_epoch: int | None = None


@dataclass
class Views:
    """Attempt sets for one group of persons."""

    enrollment: dict[str, list[Attempt]] = field(default_factory=dict)
    probes: list[Attempt] = field(default_factory=list)


def _windows(n: int, k: int) -> list[np.ndarray]:
    return [np.arange(i, i + k) for i in range(0, n - k + 1, k)]


class ProtocolBuilder:
    """Builds attempts for ECG-only, EEG-only (paired) and multimodal evaluation."""

    def __init__(self, ecg: list[ECGRecordFeatures], k_beats: int = 5, eeg: EEGCorpus | None = None,
                 pairing_seed: int = 0):
        self.k = k_beats
        self.records = {r.key: r for r in ecg}
        self.by_person: dict[str, list[ECGRecordFeatures]] = defaultdict(list)
        for r in ecg:
            self.by_person[r.person].append(r)
        for p in self.by_person:
            self.by_person[p].sort(key=lambda r: (r.rec_date, r.rec_index))
        self.eeg = eeg
        if eeg is not None and eeg.aligned is not None:
            self.pairing = dict(eeg.pairing)
        elif eeg is not None:
            persons = sorted(self.by_person)
            if eeg.n_subjects < len(persons):
                raise ValueError(f"EEG corpus has {eeg.n_subjects} subjects for {len(persons)} ECG persons")
            perm = child_rng(pairing_seed, "pairing").permutation(eeg.n_subjects)[: len(persons)]
            self.pairing = dict(zip(persons, map(int, perm), strict=True))
            self.n_eeg_sessions = 1 + max(k[1] for k in eeg.sessions)

    def records_per_person(self) -> dict[str, int]:
        return {p: len(v) for p, v in self.by_person.items()}

    def _eeg_link(self, a: Attempt, person: str, rank: int, enrolled: bool) -> Attempt:
        if self.eeg is None:
            return a
        if self.eeg.aligned is not None:                      # one EEG recording per ECG recording
            subj, slot = self.eeg.aligned[a.record]
            a.eeg_session = slot
            a.eeg_epoch = a.window % len(self.eeg.sessions[(subj, slot)].features)
            return a
        s = self.pairing[person]
        if a.condition == "enrollment":
            ses = 0
        elif enrolled:
            ses = 1 + rank % (self.n_eeg_sessions - 1)
        else:
            ses = rank % self.n_eeg_sessions
        n_ep = len(self.eeg.sessions[(s, ses)].features)
        a.eeg_session, a.eeg_epoch = ses, a.window % n_ep
        return a

    def views(self, persons: list[str], enrolled: bool = True) -> Views:
        v = Views()
        for p in persons:
            recs = self.by_person[p]
            if enrolled:
                enr, probes = recs[0], recs[1:]
                # enrollment uses every accepted beat; if the record is shorter than one probe
                # window, a single enrollment "window" holds all of its beats
                wins = _windows(enr.n, self.k) or ([np.arange(enr.n)] if enr.n else [])
                v.enrollment[p] = [self._eeg_link(Attempt(p, enr.key, j, "enrollment", -1, w), p, -1, True)
                                   for j, w in enumerate(wins)]
                enr_date = enr.rec_date
            else:
                probes, enr_date = recs, None
            for rank, r in enumerate(probes):
                cond = "unknown" if not enrolled else ("same_day" if r.rec_date == enr_date else "cross_day")
                for j, w in enumerate(_windows(r.n, self.k)):
                    v.probes.append(self._eeg_link(Attempt(p, r.key, j, cond, rank, w), p, rank, enrolled))
        return v

    # ------------------------------------------------------------ sample matrices
    def ecg_samples(self, attempts: list[Attempt], fset: str) -> list[np.ndarray]:
        return [self.records[a.record].features[fset][a.ecg_idx] for a in attempts]

    def eeg_samples(self, attempts: list[Attempt]) -> list[np.ndarray]:
        out = []
        for a in attempts:
            ses = self.eeg.sessions[(self.pairing[a.owner], a.eeg_session)]
            out.append(ses.features[[a.eeg_epoch]])
        return out

    def ecg_background(self, persons: list[str], fset: str) -> tuple[np.ndarray, np.ndarray]:
        X = [r.features[fset] for p in persons for r in self.by_person[p]]
        y = [p for p in persons for r in self.by_person[p] for _ in range(r.n)]
        return np.vstack(X), np.array(y)

    def eeg_background(self, persons: list[str]) -> tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for p in persons:
            s = self.pairing[p]
            slots = sorted(k[1] for k in self.eeg.sessions if k[0] == s)
            for ses in slots:
                f = self.eeg.sessions[(s, ses)].features
                X.append(f)
                y += [p] * len(f)
        return np.vstack(X), np.array(y)

    def quality(self, attempts: list[Attempt], modality: str) -> np.ndarray:
        if modality == "ecg":
            return np.array([ecg_quality_index(self.records[a.record].beat_quality[a.ecg_idx]) for a in attempts])
        return np.array([self.eeg.sessions[(self.pairing[a.owner], a.eeg_session)].quality[a.eeg_epoch]
                         for a in attempts])


# ------------------------------------------------------------------ score sets
@dataclass
class ScoreSet:
    """Scores of probe attempts against enrolled users (rows: attempts, cols: users)."""

    S: np.ndarray
    owners: np.ndarray
    users: list[str]
    condition: np.ndarray
    quality: np.ndarray | None = None

    def pairs(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Index arrays (rows, cols) for genuine, enrolled-impostor and unknown-impostor comparisons."""
        col = {u: j for j, u in enumerate(self.users)}
        rows_g, cols_g, rows_e, cols_e, rows_u, cols_u = [], [], [], [], [], []
        for a, (o, c) in enumerate(zip(self.owners, self.condition, strict=True)):
            if c == "unknown":
                rows_u += [a] * len(self.users)
                cols_u += list(range(len(self.users)))
            elif o in col:
                rows_g.append(a)
                cols_g.append(col[o])
                others = [j for j in range(len(self.users)) if j != col[o]]
                rows_e += [a] * len(others)
                cols_e += others
        arr = lambda v: np.asarray(v, dtype=int)  # noqa: E731
        return {"genuine": (arr(rows_g), arr(cols_g)), "enrolled_impostor": (arr(rows_e), arr(cols_e)),
                "unknown_impostor": (arr(rows_u), arr(cols_u))}

    def values(self, kind: str, condition: str | None = None) -> np.ndarray:
        r, c = self.pairs()[kind]
        if condition is not None:
            keep = self.condition[r] == condition
            r, c = r[keep], c[keep]
        return self.S[r, c]


def score_views(verifier: Verifier, enroll_samples: dict[str, np.ndarray], probe_samples: list[np.ndarray],
                probes: list[Attempt]) -> ScoreSet:
    for u, X in enroll_samples.items():
        verifier.enroll(u, X)
    users = sorted(enroll_samples)
    S = verifier.score(probe_samples, users) if probe_samples else np.zeros((0, len(users)))
    return ScoreSet(S, np.array([a.owner for a in probes]), users, np.array([a.condition for a in probes]))
