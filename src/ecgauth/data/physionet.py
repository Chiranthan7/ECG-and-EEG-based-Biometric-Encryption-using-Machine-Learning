"""Download PhysioNet open-access databases with checksum verification.

Files are fetched from PhysioNet's official open-data mirror on AWS
(``physionet-open`` bucket, AWS Registry of Open Data), which serves the same files
as physionet.org. Every file is verified against the database's published
``SHA256SUMS.txt``; existing files with a matching hash are skipped (resumable).
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from ..utils.io import sha256_file
from ..utils.logging import get_logger

log = get_logger(__name__)

MIRRORS = (
    "https://physionet-open.s3.amazonaws.com/{db}/{version}/",
    "https://physionet.org/files/{db}/{version}/",
)


class DownloadError(RuntimeError):
    pass


def _fetch(url: str, retries: int = 4, timeout: float = 60.0) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:  # network hiccup: back off
            last = e
            time.sleep(2**attempt)
    raise DownloadError(f"could not download {url}: {last}")


def _base_url(db: str, version: str) -> str:
    errors = []
    for tmpl in MIRRORS:
        base = tmpl.format(db=db, version=version)
        try:
            _fetch(base + "SHA256SUMS.txt", retries=1, timeout=20)
            return base
        except DownloadError as e:
            errors.append(str(e))
    raise DownloadError("no PhysioNet mirror reachable:\n" + "\n".join(errors))


def read_checksums(text: str) -> dict[str, str]:
    """Parse ``SHA256SUMS.txt`` ("<hash> <relative path>" per line)."""
    out = {}
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            out[parts[1].lstrip("*")] = parts[0]
    return out


def download_files(db: str, version: str, files: Iterable[str] | None, dest: str | Path) -> dict:
    """Download (a subset of) a PhysioNet database into ``dest``; returns a manifest dict.

    ``files=None`` downloads every file listed in SHA256SUMS.txt.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    base = _base_url(db, version)
    sums = read_checksums(_fetch(base + "SHA256SUMS.txt").decode())
    (dest / "SHA256SUMS.txt").write_text("\n".join(f"{h} {p}" for p, h in sums.items()) + "\n")
    wanted = sorted(sums) if files is None else sorted(set(files))
    missing = [f for f in wanted if f not in sums]
    if missing:
        raise DownloadError(f"{len(missing)} files not in {db} checksums, e.g. {missing[:3]}")
    fetched = skipped = 0
    for rel in wanted:
        target = dest / rel
        if target.exists() and sha256_file(target) == sums[rel]:
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        data = _fetch(base + rel)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        if sha256_file(tmp) != sums[rel]:
            tmp.unlink()
            raise DownloadError(f"checksum mismatch for {rel}")
        tmp.replace(target)
        fetched += 1
    log.info("%s %s: %d files verified (%d downloaded, %d already present) from %s",
             db, version, len(wanted), fetched, skipped, base)
    return {"database": db, "version": version, "source": base, "files": len(wanted),
            "downloaded": fetched, "already_present": skipped}


def download_ecgid(dest: str | Path = "data/raw/ecgiddb") -> dict:
    """Full ECG-ID database (310 records, 90 persons, about 12.5 MB)."""
    return download_files("ecgiddb", "1.0.0", None, dest)


def download_eegmmidb_baseline(dest: str | Path = "data/raw/eegmmidb", subjects: Iterable[int] = range(1, 21),
                               runs: Iterable[int] = (1, 2)) -> dict:
    """Resting-state baseline runs (R01 eyes open, R02 eyes closed) of the EEG Motor
    Movement/Imagery database, used only to calibrate the synthetic EEG generator."""
    files = [f"S{s:03d}/S{s:03d}R{r:02d}.edf" for s in subjects for r in runs]
    return download_files("eegmmidb", "1.0.0", files, dest)
