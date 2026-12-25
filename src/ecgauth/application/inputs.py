"""Validated parsing of user uploads (ECG WFDB records, synthetic-EEG .npz recordings, user IDs).

All functions raise :class:`InputError` with a message that can be shown to the user
as-is (no stack traces, no internal paths).
"""

from __future__ import annotations

import io
import re
import tempfile
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

from ..synthetic_eeg import montage

USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_ZIP_MEMBERS = 20
ECG_FS = 500
EEG_FS = 160.0
MIN_ECG_SECONDS = 6.0
MIN_EEG_SECONDS = 8.0


class InputError(ValueError):
    pass


def validate_user_id(user_id: object) -> str:
    """User IDs are strings (letters, digits, '_', '.', '-'; max 40). They are never coerced to
    numbers, so '2.7' is a different user from '2' (the v1 float-truncation bug cannot recur)."""
    if not isinstance(user_id, str):
        raise InputError("User ID must be text.")
    uid = user_id.strip()
    if not USER_ID_RE.fullmatch(uid):
        raise InputError("User ID must be 1-40 characters: letters, digits, '_', '.', '-' (start with a letter or digit).")
    return uid


def _read_bytes(file: str | Path | bytes | None, what: str) -> tuple[bytes, str]:
    if file is None:
        raise InputError(f"No {what} file provided.")
    if isinstance(file, bytes):
        data, name = file, what
    else:
        # str/Path are paths; upload objects (e.g. Gradio's) carry the temp path in .name
        p = Path(file) if isinstance(file, str | Path) else Path(file.name)
        if not p.exists():
            raise InputError(f"{what} file not found.")
        if p.stat().st_size > MAX_UPLOAD_BYTES:
            raise InputError(f"{what} file is larger than {MAX_UPLOAD_BYTES // 2**20} MB.")
        data, name = p.read_bytes(), p.name
    if len(data) > MAX_UPLOAD_BYTES:
        raise InputError(f"{what} file is larger than {MAX_UPLOAD_BYTES // 2**20} MB.")
    return data, name


@dataclass
class ECGInput:
    signal: np.ndarray       # lead I, mV
    fs: float
    record_name: str
    digest_bytes: bytes      # .dat + .hea content, for replay fingerprints


def read_ecg_zip(file: str | Path | bytes | None) -> ECGInput:
    """A ZIP containing exactly one WFDB record (``<name>.hea`` + ``<name>.dat``) at 500 Hz."""
    data, _ = _read_bytes(file, "ECG")
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise InputError("ECG upload is not a valid ZIP file.") from None
    names = [n for n in zf.namelist() if not n.endswith("/") and not n.startswith("__MACOSX") and not Path(n).name.startswith(".")]
    if len(names) > MAX_ZIP_MEMBERS:
        raise InputError("ECG ZIP contains too many files.")
    if sum(i.file_size for i in zf.infolist()) > 5 * MAX_UPLOAD_BYTES:
        raise InputError("ECG ZIP expands to an implausibly large size.")
    heas = [n for n in names if n.lower().endswith(".hea")]
    if not heas and names and all(n.endswith(".npy") for n in names):
        raise InputError("This looks like an EEG .npz recording; upload it in the EEG field. ECG needs a ZIP with .hea + .dat.")
    if len(heas) != 1:
        raise InputError(f"ECG ZIP must contain exactly one WFDB header (.hea); found {len(heas)}.")
    stem = Path(heas[0]).name[:-4]
    dats = [n for n in names if Path(n).name == stem + ".dat"]
    if not dats:
        raise InputError(f"ECG ZIP has {stem}.hea but no matching {stem}.dat.")
    with tempfile.TemporaryDirectory(prefix="ecgauth_") as tmp:
        hea_b, dat_b = zf.read(heas[0]), zf.read(dats[0])
        (Path(tmp) / f"{stem}.hea").write_bytes(hea_b)          # written by basename only: no path traversal
        (Path(tmp) / f"{stem}.dat").write_bytes(dat_b)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rec = wfdb.rdrecord(str(Path(tmp) / stem), channels=[0])
        except Exception:  # wfdb raises many types for malformed files; report one clear message
            raise InputError("ECG record could not be read (corrupted or unsupported WFDB file).") from None
    if int(rec.fs) != ECG_FS:
        raise InputError(f"ECG sampling rate is {rec.fs:g} Hz; this system expects {ECG_FS} Hz.")
    sig = rec.p_signal[:, 0].astype(np.float64)
    if not np.all(np.isfinite(sig)):
        raise InputError("ECG signal contains invalid samples.")
    if len(sig) / rec.fs < MIN_ECG_SECONDS:
        raise InputError(f"ECG recording is {len(sig) / rec.fs:.1f} s long; at least {MIN_ECG_SECONDS:.0f} s is needed.")
    return ECGInput(sig, float(rec.fs), stem, hea_b + dat_b)


@dataclass
class EEGInput:
    data: np.ndarray         # (10, N) uV in montage order
    fs: float
    digest_bytes: bytes


def read_eeg_npz(file: str | Path | bytes | None) -> EEGInput:
    """A synthetic-EEG recording saved by ``ecgauth generate-eeg`` (.npz with data, fs, ch_names)."""
    data, _ = _read_bytes(file, "EEG")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            x, fs, ch = z["data"], float(z["fs"]), [str(c) for c in z["ch_names"]]
    except Exception:  # numpy raises several error types for non-npz input
        raise InputError("EEG upload must be a .npz file with arrays 'data', 'fs' and 'ch_names'.") from None
    if x.ndim != 2 or x.shape[0] != len(ch):
        raise InputError("EEG 'data' must have shape (channels, samples) matching 'ch_names'.")
    missing = [c for c in montage.CHANNELS if c not in ch]
    if missing:
        raise InputError(f"EEG recording is missing channels: {', '.join(missing)}.")
    if abs(fs - EEG_FS) > 1e-6:
        raise InputError(f"EEG sampling rate is {fs:g} Hz; this system expects {EEG_FS:g} Hz.")
    x = np.asarray(x, dtype=np.float64)[[ch.index(c) for c in montage.CHANNELS]]
    if not np.all(np.isfinite(x)):
        raise InputError("EEG data contains invalid samples.")
    if x.shape[1] / fs < MIN_EEG_SECONDS:
        raise InputError(f"EEG recording is {x.shape[1] / fs:.1f} s long; at least {MIN_EEG_SECONDS:.0f} s is needed.")
    return EEGInput(x, fs, data)
