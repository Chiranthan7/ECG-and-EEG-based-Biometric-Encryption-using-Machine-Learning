"""EEG During Mental Arithmetic Tasks (PhysioNet ``eegmat`` 1.0.0, ODC-By 1.0; Zyma et al. 2019).

36 healthy volunteers (students, 18-26 years), 19-channel 10-20 EEG plus one ECG channel recorded
*simultaneously* at 500 Hz in one session: ``SubjectXX_1`` = 180 s eyes-closed rest before the task,
``SubjectXX_2`` = 60 s of serial subtraction. The EEG was band-pass filtered (0.5-45 Hz), notch
filtered and cleaned with ICA by the authors; the ECG channel was not described in the paper but is
present in every EDF file ("ECG ECG", mV).
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DB, VERSION = "eegmat", "1.0.0"
SUBJECTS = tuple(f"Subject{i:02d}" for i in range(36))


def download_eegmat(dest: str | Path = "data/raw/eegmat") -> dict:
    from .physionet import download_files

    files = [f"{s}_{k}.edf" for s in SUBJECTS for k in (1, 2)] + ["subject-info.csv"]
    return download_files(DB, VERSION, files, dest)


@dataclass
class PairedRecording:
    subject: str
    part: int                  # 1 = rest, 2 = arithmetic task
    fs: float
    eeg: np.ndarray            # (10, n) uV, montage order of the synthetic generator
    ecg: np.ndarray            # (n,) mV


def load(root: str | Path, subject: str, part: int) -> PairedRecording:
    from wfdb.io.convert.edf import read_edf

    from ..synthetic_eeg import montage

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        rec = read_edf(str(Path(root) / f"{subject}_{part}.edf"))
    names = [n.replace("EEG ", "").strip() for n in rec.sig_name]
    idx = [names.index(c) for c in montage.CHANNELS]
    ecg = rec.p_signal[:, [i for i, n in enumerate(rec.sig_name) if n.startswith("ECG")][0]]
    return PairedRecording(subject, part, float(rec.fs), rec.p_signal[:, idx].T.astype(np.float64), ecg.astype(np.float64))
