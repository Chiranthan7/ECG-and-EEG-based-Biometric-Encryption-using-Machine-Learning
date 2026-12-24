"""Biometric-gated secret vault (AES-256-GCM with key wrapping).

What this is
------------
*Biometric-gated key release.* Each secret is encrypted with its own random 256-bit
data-encryption key (DEK). DEKs are wrapped (AES-256-GCM) under a key-encryption key
(KEK) that is either derived from an operator passphrase with scrypt or read from a
local random key file. The vault releases (unwraps) a DEK only when it is handed a
positive verification decision for exactly that user.

What this is not
----------------
It is **not biometric key derivation**: no key is computed from ECG/EEG signals. Anyone
who obtains the vault file *and* the KEK (passphrase or key file) can decrypt every
secret without any biometric. The biometric check is an access-control gate inside a
trusted process; it adds no cryptographic protection against an attacker who controls
that process or its storage. Turning noisy biometrics into stable keys requires fuzzy
extractors / fuzzy commitment schemes, which are out of scope (see docs/threat_model.md).

Cryptographic details
---------------------
* AES-256-GCM, 96-bit random nonce per encryption (never reused with a key: every DEK
  encrypts exactly one secret, and the KEK wraps each DEK with a fresh nonce), 128-bit tag.
* Associated data binds ciphertexts to their purpose and user: ``b"ecgauth/dek/v1|" +
  user`` for wrapped keys and ``b"ecgauth/secret/v1|" + user`` for secrets, so a record
  copied to another user, or a DEK used for another purpose, fails authentication.
* scrypt (N=2^15, r=8, p=1) with a random 16-byte salt stored in the vault header.
* Any authentication failure raises :class:`VaultTamperError`; plaintext is never returned
  from a ciphertext that fails verification.
* :meth:`Vault.sealer` derives purpose-specific subkeys from the KEK with HKDF-SHA256
  (e.g. for the template store), so templates are encrypted and authenticated at rest and
  bound to their user ID: a template file copied onto another user fails authentication.

Key management
--------------
* Passphrase mode (``ECGAUTH_VAULT_PASSPHRASE``): the KEK exists only in memory while the
  app runs; the vault and template files alone reveal nothing. Security = passphrase strength.
* Key-file mode (default for the demo): the KEK is a random 32-byte file stored next to the
  vault with 0600 permissions. Anyone who can read that directory can decrypt everything;
  this protects only against accidental disclosure of the vault file on its own.
* There is no key rotation, HSM/TPM storage or rate limiting of verification attempts.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from Crypto.Cipher import AES
from Crypto.Hash import SHA256
from Crypto.Protocol.KDF import HKDF, scrypt
from Crypto.Random import get_random_bytes

FORMAT = "ecgauth-vault/1"
_DEK_AAD = b"ecgauth/dek/v1|"
_SECRET_AAD = b"ecgauth/secret/v1|"
_CHECK_AAD = b"ecgauth/key-check/v1"
MAX_SECRET_BYTES = 4096


class VaultError(Exception):
    pass


class VaultLockedError(VaultError):
    """Verification did not succeed, so the key was not released."""


class VaultTamperError(VaultError):
    """A stored ciphertext or wrapped key failed authentication (modified, corrupted or wrong key)."""


@dataclass(frozen=True)
class ReleaseToken:
    """Minimal proof of a positive decision that the vault accepts (produced by the auth service)."""

    user_id: str
    accepted: bool


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def _unb64(s: str) -> bytes:
    return base64.b64decode(s.encode())


def _seal(key: bytes, plaintext: bytes, aad: bytes) -> dict:
    nonce = get_random_bytes(12)
    c = AES.new(key, AES.MODE_GCM, nonce=nonce, mac_len=16)
    c.update(aad)
    ct, tag = c.encrypt_and_digest(plaintext)
    return {"nonce": _b64(nonce), "ct": _b64(ct), "tag": _b64(tag)}


def _open(key: bytes, box: dict, aad: bytes) -> bytes:
    try:
        c = AES.new(key, AES.MODE_GCM, nonce=_unb64(box["nonce"]), mac_len=16)
        c.update(aad)
        return c.decrypt_and_verify(_unb64(box["ct"]), _unb64(box["tag"]))
    except (ValueError, KeyError, TypeError) as e:
        raise VaultTamperError("stored data failed authentication; it was modified or the key is wrong") from e


class Sealer:
    """Authenticated encryption of small blobs bound to (purpose, user)."""

    def __init__(self, key: bytes, purpose: str):
        self._key, self.purpose = key, purpose

    def _aad(self, user_id: str) -> bytes:
        return f"ecgauth/{self.purpose}/v1|".encode() + user_id.encode()

    def seal(self, user_id: str, plaintext: bytes) -> dict:
        return _seal(self._key, plaintext, self._aad(user_id))

    def open(self, user_id: str, box: dict) -> bytes:
        return _open(self._key, box, self._aad(user_id))


class Vault:
    def __init__(self, path: str | Path, kek: bytes, header: dict, records: dict):
        if len(kek) != 32:
            raise VaultError("KEK must be 32 bytes")
        self.path = Path(path)
        self._kek = kek
        self.header = header
        self.records = records

    # ------------------------------------------------------------------ open / create
    @classmethod
    def open(cls, path: str | Path, passphrase: str | None = None, key_file: str | Path | None = None) -> Vault:
        """Open (or create) a vault. With a passphrase the KEK is derived by scrypt; otherwise a
        random key file next to the vault is used (created with 0600 permissions)."""
        path = Path(path)
        data = json.loads(path.read_text()) if path.exists() else {"format": FORMAT, "header": {}, "records": {}}
        if data.get("format") != FORMAT:
            raise VaultError(f"unsupported vault format {data.get('format')!r}")
        header = data["header"]
        if passphrase is not None:
            if "salt" not in header:
                header = {"kdf": "scrypt", "n": 2**15, "r": 8, "p": 1, "salt": _b64(get_random_bytes(16))}
            if header.get("kdf") != "scrypt":
                raise VaultError("vault was created with a key file, not a passphrase")
            kek = scrypt(passphrase.encode(), _unb64(header["salt"]), 32, N=header["n"], r=header["r"], p=header["p"])
        else:
            kf = Path(key_file) if key_file else path.with_suffix(".key")
            if header.get("kdf") == "scrypt":
                raise VaultError("vault requires its passphrase")
            if not kf.exists():
                kf.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(kf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(get_random_bytes(32))
            kek = kf.read_bytes()
            header = {**header, "kdf": "keyfile"}
        v = cls(path, kek, header, data["records"])
        # key-check value: a wrong passphrase / key file fails here, even when no secret is stored yet
        # (otherwise it would surface later as "tampered" templates sealed under the right key)
        if "key_check" in header:
            try:
                _open(v._kek, header["key_check"], _CHECK_AAD)
            except VaultTamperError as e:
                raise VaultError("wrong passphrase or key file for this vault") from e
        else:
            if v.records:                               # legacy vault: check against a stored record
                any_user = next(iter(v.records))
                try:
                    _open(v._kek, v.records[any_user]["wrapped_dek"], _DEK_AAD + any_user.encode())
                except VaultTamperError as e:
                    raise VaultError("wrong passphrase or key file for this vault") from e
            v.header = {**header, "key_check": _seal(v._kek, b"ecgauth", _CHECK_AAD)}
            v.save()
        return v

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump({"format": FORMAT, "header": self.header, "records": self.records}, f, indent=1)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)

    def sealer(self, purpose: str) -> Sealer:
        """AES-256-GCM sealer with a subkey HKDF(KEK, info="ecgauth/<purpose>/v1")."""
        return Sealer(HKDF(self._kek, 32, b"ecgauth-subkey", SHA256, context=f"ecgauth/{purpose}/v1".encode()), purpose)

    # ------------------------------------------------------------------ operations
    def lock(self, user_id: str, secret: str | bytes) -> None:
        data = secret.encode() if isinstance(secret, str) else bytes(secret)
        if not data:
            raise VaultError("secret is empty")
        if len(data) > MAX_SECRET_BYTES:
            raise VaultError(f"secret longer than {MAX_SECRET_BYTES} bytes")
        dek = get_random_bytes(32)
        uid = user_id.encode()
        self.records[user_id] = {"wrapped_dek": _seal(self._kek, dek, _DEK_AAD + uid),
                                 "secret": _seal(dek, data, _SECRET_AAD + uid)}
        self.save()

    def has(self, user_id: str) -> bool:
        return user_id in self.records

    def delete(self, user_id: str) -> None:
        if self.records.pop(user_id, None) is not None:
            self.save()

    def unlock(self, token: ReleaseToken) -> str:
        """Return the plaintext only for a positive decision about the same user."""
        if not token.accepted:
            raise VaultLockedError("verification failed: key not released")
        rec = self.records.get(token.user_id)
        if rec is None:
            raise VaultError(f"no secret stored for {token.user_id!r}")
        uid = token.user_id.encode()
        dek = _open(self._kek, rec["wrapped_dek"], _DEK_AAD + uid)
        return _open(dek, rec["secret"], _SECRET_AAD + uid).decode("utf-8", errors="replace")
