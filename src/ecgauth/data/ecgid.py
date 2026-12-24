"""ECG-ID database: discovery, validation, loading and exclusion reporting.

The ECG-ID database (Lugovaya 2005, PhysioNet, ODC-By 1.0) holds 310 lead-I ECG
recordings of 20 s at 500 Hz from 90 volunteers, 2-20 recordings per person, some
collected on different days over up to six months. Each header carries the
recording date, which defines a *session* (one person, one day).
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import wfdb

from ..utils.logging import get_logger

log = get_logger(__name__)

EXPECTED_FS = 500
MIN_SECONDS = 10.0


@dataclass(frozen=True)
class ECGRecord:
    """One ECG recording and its metadata (no signal data)."""

    person_id: str          # e.g. "Person_07"
    record: str             # e.g. "rec_3"
    path: str               # path without extension
    fs: int
    n_samples: int
    rec_date: date | None
    age: int | None
    sex: str | None

    @property
    def seconds(self) -> float:
        return self.n_samples / self.fs

    @property
    def session_key(self) -> str:
        return f"{self.person_id}@{self.rec_date.isoformat() if self.rec_date else 'unknown'}"

    @property
    def rec_index(self) -> int:
        return int(self.record.split("_")[-1])


@dataclass
class ScanReport:
    records: list[ECGRecord] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        persons = sorted({r.person_id for r in self.records})
        sessions = {r.session_key for r in self.records}
        multi_day = [p for p in persons if len({r.rec_date for r in self.records if r.person_id == p}) > 1]
        return {
            "records": len(self.records), "persons": len(persons), "sessions": len(sessions),
            "persons_with_multiple_days": len(multi_day), "excluded": self.excluded,
        }


def _parse_comments(comments: list[str]) -> dict[str, str]:
    out = {}
    for c in comments:
        c = c.strip().lstrip("#").strip()
        if ":" in c:
            k, v = c.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _parse_date(text: str | None) -> date | None:
    if not text:
        return None
    for fmt in ("%d.%m.%Y", "%d.%m.%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def read_header(path_no_ext: str | Path) -> ECGRecord:
    path_no_ext = Path(path_no_ext)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = wfdb.rdheader(str(path_no_ext))
    meta = _parse_comments(h.comments or [])
    age = meta.get("age")
    return ECGRecord(
        person_id=path_no_ext.parent.name, record=path_no_ext.name, path=str(path_no_ext),
        fs=int(h.fs), n_samples=int(h.sig_len), rec_date=_parse_date(meta.get("ecg date")),
        age=int(age) if age and age.isdigit() else None, sex=meta.get("sex"),
    )


def scan(root: str | Path, expected_fs: int = EXPECTED_FS, min_seconds: float = MIN_SECONDS) -> ScanReport:
    """Find and validate all records under ``root`` (``Person_XX/rec_N.hea``).

    A record is excluded (and reported) if the header or signal cannot be read, the
    sampling rate is unexpected, it is too short, or the signal contains non-finite values.
    """
    root = Path(root)
    report = ScanReport()
    for hea in sorted(root.glob("Person_*/rec_*.hea"), key=lambda p: (p.parent.name, int(p.stem.split("_")[1]))):
        base = hea.with_suffix("")
        try:
            rec = read_header(base)
            if not base.with_suffix(".dat").exists():
                raise ValueError("missing .dat file")
            if rec.fs != expected_fs:
                raise ValueError(f"sampling rate {rec.fs} Hz != {expected_fs} Hz")
            if rec.seconds < min_seconds:
                raise ValueError(f"too short ({rec.seconds:.1f} s)")
            sig = load_signal(rec)
            if not np.all(np.isfinite(sig)):
                raise ValueError("non-finite samples")
        except Exception as e:  # any unreadable/invalid record is excluded with a reason, never silently
            report.excluded.append({"record": f"{base.parent.name}/{base.name}", "reason": str(e)})
            continue
        report.records.append(rec)
    if report.excluded:
        log.warning("excluded %d records: %s", len(report.excluded), report.excluded[:3])
    return report


def load_signal(rec: ECGRecord, channel: int = 0) -> np.ndarray:
    """Lead-I signal in mV. Channel 0 is the raw signal; channel 1 is ECG-ID's own filtered copy.

    We always use the raw channel and apply our own documented preprocessing.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = wfdb.rdrecord(rec.path, channels=[channel])
    return r.p_signal[:, 0].astype(np.float64)


def load_r_annotations(rec: ECGRecord) -> np.ndarray:
    """Sample indices of annotated R-peaks (symbol 'N'); ECG-ID also marks T-waves ('t')."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = wfdb.rdann(rec.path, "atr")
    return np.asarray(a.sample)[np.asarray(a.symbol) == "N"]


def records_table(records: list[ECGRecord]) -> list[dict]:
    rows = []
    for r in records:
        d = asdict(r)
        d["rec_date"] = r.rec_date.isoformat() if r.rec_date else None
        d["session_key"] = r.session_key
        rows.append(d)
    return rows
