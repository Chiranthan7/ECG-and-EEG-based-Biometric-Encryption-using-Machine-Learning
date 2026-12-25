"""Integration tests of the application service on held-out demo users (never seen in training)."""

import pytest

from ecgauth.application.inputs import InputError
from ecgauth.application.service import AuthService

PEOPLE = ["Person_01", "Person_04", "Person_05"]


@pytest.fixture()
def service(artifacts_path, demo_dir, tmp_path_factory):
    """Fresh service per test: accepted submissions are remembered (duplicate check)."""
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


def test_enrollment_resubmission_rejected(service, demo_dir):
    d = service.verify("Person_04", "fusion", *files(demo_dir, "Person_04", "enroll"))
    assert not d.accepted and "duplicate" in d.reason and "enrollment" in d.reason


def test_resubmitting_an_accepted_probe_is_rejected(service, demo_dir):
    first = service.verify("Person_05", "ecg", *files(demo_dir, "Person_05"))
    again = service.verify("Person_05", "ecg", *files(demo_dir, "Person_05"))
    assert first.accepted and not again.accepted and again.secret is None
    assert "previously accepted" in again.reason


def test_decisions_explain_themselves(service, demo_dir):
    ok = service.verify("Person_01", "fusion", *files(demo_dir, "Person_01"))
    bad = service.verify("Person_01", "fusion", *files(demo_dir, "Person_04"))
    assert ok.reason.startswith("Accepted") and bad.reason.startswith("Rejected")
    assert "attempts passed" in bad.reason


def test_template_substitution_fails_closed(service, demo_dir):
    """An attacker with write access copies their own template onto the victim's file."""
    import shutil

    service.enroll("mallory", *files(demo_dir, "Person_09", "enroll"))
    shutil.copy(service.store._path("mallory"), service.store._path("Person_01"))
    with pytest.raises(InputError, match="Security check failed"):
        service.verify("Person_01", "ecg", *files(demo_dir, "Person_09"))
    assert [u for u in service.users() if u["user_id"] == "Person_01"][0]["tampered"]


def test_templates_are_not_stored_in_plaintext(service):
    raw = service.store._path("Person_01").read_text()
    assert '"template"' not in raw and "ecgauth-template/2" in raw


def test_quality_warnings_for_noisy_ecg(service, demo_dir, tmp_path):
    import zipfile

    import numpy as np
    import wfdb

    ecg, _ = files(demo_dir, "Person_04")
    with zipfile.ZipFile(ecg) as z:
        z.extractall(tmp_path / "x")
    hea = next((tmp_path / "x").rglob("*.hea"))
    rec = wfdb.rdrecord(str(hea.with_suffix("")))
    sig = rec.p_signal[:, :1] + np.random.default_rng(0).normal(0, 0.5, (rec.sig_len, 1))
    out = tmp_path / "noisy"
    out.mkdir()
    wfdb.wrsamp("noisy", fs=rec.fs, units=["mV"], sig_name=["ECG I"], p_signal=sig, fmt=["16"], write_dir=str(out))
    with zipfile.ZipFile(tmp_path / "noisy.zip", "w") as z:
        for f in out.iterdir():
            z.write(f, f.name)
    try:
        d = service.verify("Person_04", "ecg", tmp_path / "noisy.zip", None)
        assert any("noisy" in w or "quality control" in w for w in d.warnings)
    except InputError as e:                 # too few clean beats is also an acceptable, explicit outcome
        assert "clean beats" in str(e)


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


def test_reenrollment_never_inherits_the_previous_secret(service, demo_dir):
    """Account-takeover regression: anyone may tick 'replace', so a replaced enrollment must not
    release the previous owner's secret."""
    service.enroll("Person_01", *files(demo_dir, "Person_09", "enroll"), overwrite=True)   # attacker replaces
    d = service.verify("Person_01", "fusion", *files(demo_dir, "Person_09"))
    assert d.accepted and d.secret is None and not service.vault.has("Person_01")


# ------------------------------------------------------------------ security profiles
@pytest.fixture()
def hardened(artifacts_path, demo_dir, tmp_path_factory):
    s = AuthService(artifacts_path, tmp_path_factory.mktemp("hard"), profile="hardened")
    for p in PEOPLE:
        s.enroll(p, demo_dir / f"{p}_enroll_ecg.zip", demo_dir / f"{p}_enroll_eeg.npz", secret=f"secret-{p}")
    return s


@pytest.mark.parametrize("mode", ["ecg", "fusion"])
def test_hardened_profile_accepts_genuine_and_hides_scores(hardened, demo_dir, mode):
    for p in PEOPLE:
        d = hardened.verify(p, mode, *files(demo_dir, p))
        assert d.accepted and d.secret == f"secret-{p}" and d.profile == "hardened"
        assert d.mean_llr == {} and "evidence" not in d.reason          # no score oracle


def test_hardened_profile_rejects_impostors_and_locks_out(hardened, demo_dir):
    from ecgauth.application import service as svc_mod

    for k in range(svc_mod.LOCKOUT_FAILURES):
        actual = ["Person_04", "Person_05", "Person_33"][k % 3]
        assert not hardened.verify("Person_01", "ecg", *files(demo_dir, actual)).accepted
    with pytest.raises(InputError, match="locked"):
        hardened.verify("Person_01", "ecg", *files(demo_dir, "Person_01"))     # even the genuine user, for a while


def test_hardened_profile_blocks_a_signal_level_splice_that_standard_accepts(service, hardened, demo_dir, tmp_path):
    import zipfile

    from ecgauth.data.ecgid import ECGRecord, load_signal
    from ecgauth.security.attacks import _write_ecg_zip, splice_signals

    def sig(p):
        with zipfile.ZipFile(demo_dir / f"{p}_verify_ecg.zip") as z:
            z.extractall(tmp_path / p)
        h = next((tmp_path / p).glob("*.hea"))
        return load_signal(ECGRecord(p, h.stem, str(h.with_suffix("")), 500, 0, None, None, None))

    spliced = _write_ecg_zip(splice_signals(sig("Person_05"), sig("Person_04"), 500.0, 1.6, 0.5), 500.0, tmp_path / "s.zip")
    assert service.verify("Person_05", "ecg", spliced).accepted                  # standard (mean of beats)
    try:
        assert not hardened.verify("Person_05", "ecg", spliced).accepted
    except InputError as e:                                                       # refused by the quality gate
        assert "refused by the hardened profile" in str(e)


def test_standard_profile_is_the_default_and_profiles_are_validated(artifacts_path, tmp_path):
    assert AuthService(artifacts_path, tmp_path / "a").profile == "standard"
    with pytest.raises(ValueError):
        AuthService(artifacts_path, tmp_path / "b", profile="paranoid")


def test_hardened_profile_refuses_unauthenticated_reenrollment(hardened, demo_dir):
    with pytest.raises(InputError, match="does not allow replacing"):
        hardened.enroll("Person_01", *files(demo_dir, "Person_09", "enroll"), overwrite=True)
