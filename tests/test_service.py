"""Integration tests of the application service on held-out demo users (never seen in training)."""

import pytest

from ecgauth.application.inputs import InputError
from ecgauth.application.service import AuthService

PEOPLE = ["Person_01", "Person_04", "Person_05"]


@pytest.fixture(scope="module")
def service(artifacts_path, demo_dir, tmp_path_factory):
    s = AuthService(artifacts_path, tmp_path_factory.mktemp("app"))
    for p in PEOPLE:
        s.enroll(p, demo_dir / f"{p}_enroll_ecg.zip", demo_dir / f"{p}_enroll_eeg.npz", secret=f"secret-{p}")
    return s


def files(demo_dir, p, role="verify"):
    return demo_dir / f"{p}_{role}_ecg.zip", demo_dir / f"{p}_{role}_eeg.npz"


@pytest.mark.parametrize("mode", ["ecg", "eeg", "fusion"])
def test_genuine_users_unlock_their_secret(service, demo_dir, mode):
    for p in PEOPLE:
        d = service.verify(p, mode, *files(demo_dir, p))
        assert d.accepted and d.secret == f"secret-{p}" and d.attempts >= 3


def test_impostors_and_outsider_are_rejected(service, demo_dir):
    for claimed in PEOPLE:
        for actual in [*PEOPLE, "Person_33"]:
            if actual != claimed:
                d = service.verify(claimed, "fusion", *files(demo_dir, actual))
                assert not d.accepted and d.secret is None


def test_enrollment_replay_rejected(service, demo_dir):
    d = service.verify("Person_04", "fusion", *files(demo_dir, "Person_04", "enroll"))
    assert not d.accepted and any("replay" in n for n in d.notes)


def test_missing_modality_falls_back(service, demo_dir):
    ecg, _ = files(demo_dir, "Person_04")
    d = service.verify("Person_04", "fusion", ecg, None)
    assert d.accepted and set(d.mean_llr) == {"ecg"} and any("missing" in n for n in d.notes)


def test_errors_are_clear(service, demo_dir):
    ecg, eeg = files(demo_dir, "Person_04")
    with pytest.raises(InputError, match="not enrolled"):
        service.verify("2.7", "ecg", ecg, None)
    with pytest.raises(InputError, match="Upload an ECG"):
        service.verify("Person_04", "ecg", None, None)
    with pytest.raises(InputError, match="already enrolled"):
        service.enroll("Person_04", ecg)
    with pytest.raises(InputError, match="Provide"):
        service.enroll("newbie")
    with pytest.raises(InputError, match="Mode"):
        service.verify("Person_04", "face", ecg, eeg)


def test_users_listing_and_delete(service, demo_dir):
    ecg, eeg = files(demo_dir, "Person_09", "enroll")
    service.enroll("tmp_user", ecg, eeg)
    assert "tmp_user" in [u["user_id"] for u in service.users()]
    service.delete("tmp_user")
    assert "tmp_user" not in [u["user_id"] for u in service.users()]


def test_store_survives_directory_removal(artifacts_path, demo_dir, tmp_path):
    import shutil

    s = AuthService(artifacts_path, tmp_path / "app")
    shutil.rmtree(tmp_path / "app" / "templates")
    ecg, eeg = files(demo_dir, "Person_05", "enroll")
    assert s.enroll("Person_05", ecg, eeg)["user_id"] == "Person_05"
