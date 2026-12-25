"""MIT-BIH Polysomnographic Database (PhysioNet ``slpdb`` 1.0.0, ODC-By 1.0).

Real ECG and EEG recorded *simultaneously from the same person* (overnight polysomnography,
Beth Israel Hospital sleep laboratory, Ichimaru & Moody 1999; Goldberger et al. 2000).
18 records from 16 male subjects aged 32-56 with obstructive sleep apnoea, 250 Hz, one EEG
derivation per record, sleep stages scored every 30 s.

The EEG derivation differs between records (C4-A1, O2-A1 or C3-O1). Mixing derivations would
let a verifier recognise the *montage* instead of the person, so only the 11 records/subjects
with C3-O1 are used (``RECORDS_C3O1``); every subject contributes one night.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DB, VERSION = "slpdb", "1.0.0"
RECORDS_C3O1 = ("slp03", "slp04", "slp14", "slp16", "slp45", "slp48", "slp59", "slp60", "slp61", "slp66", "slp67x")
EPOCH_S = 30.0


def download_slpdb(dest: str | Path = "data/raw/slpdb") -> dict:
    from .physionet import download_files

    files = [f"{r}.{e}" for r in RECORDS_C3O1 for e in ("hea", "dat", "st")]
    return download_files(DB, VERSION, files, dest)


@dataclass
class PSGRecord:
    record: str
    fs: float
    ecg: np.ndarray            # mV
    eeg: np.ndarray            # mV, C3-O1
    epoch_start: np.ndarray    # sample index of each scored 30-s epoch
    stage: list[str]           # W, 1, 2, 3, 4, R, MT
    events: list[list[str]]    # respiratory/arousal annotations per epoch (may be empty)
    age: str


def load_record(root: str | Path, record: str) -> PSGRecord:
    import wfdb

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        rec = wfdb.rdrecord(str(Path(root) / record))
        ann = wfdb.rdann(str(Path(root) / record), "st")
    names = rec.sig_name
    eeg_idx = [i for i, n in enumerate(names) if n.startswith("EEG")]
    if names[eeg_idx[0]] != "EEG (C3-O1)":
        raise ValueError(f"{record}: EEG derivation {names[eeg_idx[0]]} (only C3-O1 records are used)")
    toks = [a.replace("\x00", "").split() for a in ann.aux_note]
    return PSGRecord(record, float(rec.fs), rec.p_signal[:, names.index("ECG")].astype(np.float64),
                     rec.p_signal[:, eeg_idx[0]].astype(np.float64), np.asarray(ann.sample, dtype=int),
                     [t[0] if t else "" for t in toks], [t[1:] for t in toks],
                     (rec.comments[0].split()[0] if rec.comments else "x"))
