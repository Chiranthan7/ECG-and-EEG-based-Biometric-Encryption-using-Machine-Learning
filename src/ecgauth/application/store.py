"""Persistent per-user templates. Raw signals are never stored (data minimisation).

What *is* stored per enrolled modality: the verifier template (a short vector in the
background model's space), a duplicate-submission fingerprint (per-beat normalised
waveforms or per-epoch features of the enrollment recording and of previously accepted
submissions, plus their SHA-256), quality metrics and the artifact version. These are
biometric data.

Format ``ecgauth-template/2`` (used by the app): the JSON record is encrypted and
authenticated with AES-256-GCM under a subkey of the vault KEK, with the user ID as
associated data. Copying another user's file onto a victim's (template substitution),
editing it, or replacing it with an unsealed file fails closed with
:class:`TemplateTamperError`. Without a sealer (tests, legacy v2.0 behaviour) records are
plain JSON.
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
    lockout: dict = field(default_factory=dict)        # hardened profile: consecutive failures / locked-until


FORMAT = "ecgauth-template/2"


class TemplateTamperError(Exception):
    """A stored template failed authentication (modified, copied from another user, or unsealed)."""


class TemplateStore:
    def __init__(self, root: str | Path, sealer=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sealer = sealer

    def _path(self, user_id: str) -> Path:
        return self.root / f"{user_id}.json"

    def exists(self, user_id: str) -> bool:
        return self._path(user_id).exists()

    def save(self, rec: UserRecord) -> None:
        self.root.mkdir(parents=True, exist_ok=True)      # tolerate the directory being removed while running
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        payload = rec.__dict__
        if self.sealer is not None:
            payload = {"format": FORMAT, "box": self.sealer.seal(rec.user_id, json.dumps(rec.__dict__).encode())}
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._path(rec.user_id))

    def load(self, user_id: str) -> UserRecord:
        if not self.exists(user_id):
            raise KeyError(user_id)
        data = json.loads(self._path(user_id).read_text())
        if self.sealer is None:
            return UserRecord(**data)
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise TemplateTamperError(f"template of {user_id!r} is not sealed; refusing to use it (re-enroll)")
        try:
            rec = UserRecord(**json.loads(self.sealer.open(user_id, data["box"])))
        except Exception as e:                       # noqa: BLE001 - any failure means: do not trust it
            raise TemplateTamperError(f"template of {user_id!r} failed authentication") from e
        if rec.user_id != user_id:
            raise TemplateTamperError(f"template of {user_id!r} belongs to another user")
        return rec

    def users(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))

    def delete(self, user_id: str) -> None:
        self._path(user_id).unlink(missing_ok=True)
