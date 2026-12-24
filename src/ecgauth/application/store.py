"""Persistent per-user templates (JSON). Raw signals are never stored (data minimisation).

What *is* stored per enrolled modality: the verifier template (a short vector in the
background model's space), a replay fingerprint (per-beat normalised waveforms or
per-epoch features of the enrollment recording plus its SHA-256), quality metrics and
the artifact version the template belongs to. These are still biometric data and must be
protected like the raw recordings (see docs/threat_model.md).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class UserRecord:
    user_id: str
    artifact_version: str
    created: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    modalities: dict = field(default_factory=dict)


class TemplateStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, user_id: str) -> Path:
        return self.root / f"{user_id}.json"

    def exists(self, user_id: str) -> bool:
        return self._path(user_id).exists()

    def save(self, rec: UserRecord) -> None:
        self.root.mkdir(parents=True, exist_ok=True)      # tolerate the directory being removed while running
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(rec.__dict__, f)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._path(rec.user_id))

    def load(self, user_id: str) -> UserRecord:
        if not self.exists(user_id):
            raise KeyError(user_id)
        return UserRecord(**json.loads(self._path(user_id).read_text()))

    def users(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))

    def delete(self, user_id: str) -> None:
        self._path(user_id).unlink(missing_ok=True)
