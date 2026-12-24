import json

import numpy as np
import pytest

from ecgauth.security import replay
from ecgauth.security.vault import ReleaseToken, Vault, VaultError, VaultLockedError, VaultTamperError


def test_lock_unlock_roundtrip_and_persistence(tmp_path):
    v = Vault.open(tmp_path / "v.json")
    v.lock("alice", "top secret")
    assert Vault.open(tmp_path / "v.json").unlock(ReleaseToken("alice", True)) == "top secret"
    assert oct((tmp_path / "v.key").stat().st_mode & 0o777) == "0o600"


def test_rejected_decision_releases_nothing(tmp_path):
    v = Vault.open(tmp_path / "v.json")
    v.lock("alice", "s")
    with pytest.raises(VaultLockedError):
        v.unlock(ReleaseToken("alice", False))


def test_tampering_is_detected(tmp_path):
    v = Vault.open(tmp_path / "v.json")
    v.lock("alice", "s")
    data = json.loads((tmp_path / "v.json").read_text())
    ct = bytearray(__import__("base64").b64decode(data["records"]["alice"]["secret"]["ct"]))
    ct[0] ^= 1
    data["records"]["alice"]["secret"]["ct"] = __import__("base64").b64encode(bytes(ct)).decode()
    (tmp_path / "v.json").write_text(json.dumps(data))
    with pytest.raises(VaultTamperError):
        Vault.open(tmp_path / "v.json").unlock(ReleaseToken("alice", True))


def test_record_moved_to_another_user_fails_authentication(tmp_path):
    v = Vault.open(tmp_path / "v.json")
    v.lock("alice", "s")
    v.records["mallory"] = v.records["alice"]                         # associated data binds the user id
    with pytest.raises(VaultTamperError):
        v.unlock(ReleaseToken("mallory", True))


def test_passphrase_vault_and_wrong_passphrase(tmp_path):
    v = Vault.open(tmp_path / "p.json", passphrase="correct horse")
    v.lock("bob", "s")
    assert Vault.open(tmp_path / "p.json", passphrase="correct horse").unlock(ReleaseToken("bob", True)) == "s"
    with pytest.raises(VaultError, match="wrong passphrase"):
        Vault.open(tmp_path / "p.json", passphrase="wrong")
    with pytest.raises(VaultError):
        Vault.open(tmp_path / "p.json")                              # needs its passphrase


def test_wrong_passphrase_is_detected_even_without_secrets(tmp_path):
    Vault.open(tmp_path / "e.json", passphrase="right")                  # empty vault, key-check value only
    with pytest.raises(VaultError, match="wrong passphrase"):
        Vault.open(tmp_path / "e.json", passphrase="wrong")
    Vault.open(tmp_path / "k.json")
    assert "key_check" in __import__("json").loads((tmp_path / "k.json").read_text())["header"]


def test_nonces_are_unique_and_secret_limits(tmp_path):
    v = Vault.open(tmp_path / "v.json")
    for i in range(20):
        v.lock(f"u{i}", "same secret")
    nonces = [r[k]["nonce"] for r in v.records.values() for k in ("wrapped_dek", "secret")]
    assert len(set(nonces)) == len(nonces)
    with pytest.raises(VaultError):
        v.lock("x", "")
    with pytest.raises(VaultError):
        v.lock("x", "a" * 5000)


def test_replay_detector():
    rng = np.random.default_rng(0)
    enr = rng.normal(size=(20, 70))
    fp = replay.ReplayFingerprint(["abc"], enr)
    assert replay.check(fp, "abc", enr[:5]).flagged                               # same file
    assert replay.check(fp, "other", enr[:5] + 1e-6).flagged                     # re-encoded copy
    assert not replay.check(fp, "other", enr[:5] + 0.3 * rng.normal(size=(5, 70))).flagged
    assert replay.ReplayFingerprint.from_dict(fp.to_dict()).samples.shape == (20, 70)
