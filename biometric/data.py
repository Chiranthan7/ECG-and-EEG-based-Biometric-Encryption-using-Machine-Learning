"""Loading ECG (WFDB) records and EEG feature CSVs into per-beat feature matrices."""
import logging
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from .config import FS, N_ECG_FEATURES, POST_SAMPLES, PRE_SAMPLES, RECORDS_PER_PERSON
from .features import ecg_feature_vector

log = logging.getLogger(__name__)


def extract_beats_from_record(record_path, fs=FS, pre=PRE_SAMPLES, post=POST_SAMPLES):
    """Segment a WFDB record into fixed windows around the annotated R-peaks (unchanged from the notebook)."""
    rec = wfdb.rdrecord(record_path)
    ann = wfdb.rdann(record_path, "atr")

    sig = rec.p_signal[:, 0]  # use channel 0
    r_peaks = ann.sample

    beats = []
    rr_intervals = []
    last_r_time = None

    for r in r_peaks:
        start = max(0, r - pre)
        end = min(len(sig), r + post)

        beat = sig[start:end]

        # Pad to fixed length at borders
        if len(beat) < pre + post:
            pad_left = pre - (r - start)
            pad_right = (pre + post) - len(beat) - pad_left
            beat = np.pad(beat, (pad_left, pad_right), mode="constant")

        beats.append(beat)

        if last_r_time is not None:
            rr_intervals.append((r - last_r_time) / fs)
        else:
            rr_intervals.append(np.nan)

        last_r_time = r

    return beats, r_peaks, np.array(rr_intervals)


def match_eeg_rows(eeg_matrix, n_beats):
    """Align EEG feature rows with ECG beats by truncation or repetition (unchanged from the notebook)."""
    E = np.asarray(eeg_matrix)
    if E.shape[0] == n_beats:
        return E
    elif E.shape[0] > n_beats:
        return E[:n_beats]
    else:
        reps = int(np.ceil(n_beats / E.shape[0]))
        E_rep = np.vstack([E] * reps)
        return E_rep[:n_beats]


@dataclass
class Session:
    """Per-beat features of one person's recordings."""
    ecg: np.ndarray        # (n_beats, 51)
    eeg: np.ndarray        # (n_beats, 38)
    record: np.ndarray     # (n_beats,) name of the ECG record each beat comes from

    @property
    def fused(self):
        return np.hstack([self.ecg, self.eeg])


def find_eeg_csv(folder):
    files = sorted(os.listdir(folder))
    candidates = [f for f in files if f.lower().endswith(".csv") and "eeg" in f.lower()] or \
                 [f for f in files if f.lower().endswith(".csv")]
    if not candidates:
        raise FileNotFoundError(f"No EEG CSV found in folder: {folder}")
    return os.path.join(folder, candidates[0])


def load_eeg(csv_path):
    df = pd.read_csv(csv_path)
    return df.drop(columns=["person_label"], errors="ignore").values.astype(float)


def load_session(folder, records=RECORDS_PER_PERSON, rr_scope="person"):
    """Extract per-beat ECG features from the WFDB records in `folder` and align the EEG CSV.

    rr_scope: 'person' pools the RR intervals of all records before computing the Poincare features (the original
    notebook's behaviour: every beat of a person gets the same three values); 'record' computes them per record, so a
    held-out recording never sees RR information from another recording.
    """
    if rr_scope not in ("person", "record"):
        raise ValueError("rr_scope must be 'person' or 'record'")
    per_record = []
    for name in records:
        base = os.path.join(folder, name)
        if not os.path.exists(base + ".hea"):
            log.warning("Missing %s.hea, skipping record", base)
            continue
        beats, _, rr = extract_beats_from_record(base)
        per_record.append((name, beats, rr))
    if not per_record:
        raise ValueError(f"No ECG records found in folder: {folder}")

    pooled_rr = np.concatenate([rr for _, _, rr in per_record])
    rows, names = [], []
    for name, beats, rr in per_record:
        rr_used = pooled_rr if rr_scope == "person" else rr
        rows += [ecg_feature_vector(b, rr_used) for b in beats]
        names += [name] * len(beats)
    ecg = np.asarray(rows, dtype=float).reshape(-1, N_ECG_FEATURES)
    eeg = match_eeg_rows(load_eeg(find_eeg_csv(folder)), len(ecg))
    return Session(ecg=ecg, eeg=eeg, record=np.asarray(names))


def person_folders(dataset_dir):
    """{person_id: folder} for every Person_XX folder in the dataset root."""
    out = {}
    for p in sorted(Path(dataset_dir).glob("Person_*")):
        if p.is_dir():
            out[int(p.name.split("_")[1])] = str(p)
    if not out:
        raise FileNotFoundError(f"No Person_XX folders under {dataset_dir}")
    return out


def load_dataset(dataset_dir, rr_scope="person"):
    """{person_id: Session} for the whole dataset."""
    return {pid: load_session(folder, rr_scope=rr_scope) for pid, folder in person_folders(dataset_dir).items()}


def extract_dataset_zip(zip_path, target_dir):
    """Extract the bundled dataset zip (skipping macOS metadata) and return the folder that holds Person_XX."""
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if not m.startswith("__MACOSX/") and not m.endswith(".DS_Store")]
        z.extractall(target_dir, members=members)
    return find_dataset_root(target_dir)


def find_dataset_root(directory):
    for root, dirs, _ in os.walk(directory):
        if any(d.startswith("Person_") for d in dirs):
            return root
    raise FileNotFoundError(f"No Person_XX folders found under {directory}")


def find_session_folder(directory):
    """Folder inside an uploaded, extracted zip that contains rec_1.hea (the notebook's rule), else the root."""
    for root, _, files in os.walk(directory):
        if any(f.startswith("rec_1") and f.endswith(".hea") for f in files):
            return root
    return directory
