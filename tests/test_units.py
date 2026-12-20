"""Unit tests that need no dataset."""
import numpy as np
import pytest

from biometric.config import BEAT_LEN, N_ECG_FEATURES
from biometric.crypto import build_person_templates, decrypt_message, encrypt_message, template_to_key
from biometric.data import match_eeg_rows
from biometric.features import ecg_feature_vector, poincare_features
from biometric.model import Vault, authenticate_and_decrypt, session_decision, train_classifier


def synthetic_beat(seed=0):
    t = np.linspace(-0.4, 0.4, BEAT_LEN)
    rng = np.random.default_rng(seed)
    return np.exp(-(t / 0.01) ** 2) + 0.1 * np.sin(8 * t) + 0.01 * rng.standard_normal(BEAT_LEN)


def test_feature_vector_has_51_finite_values():
    rr = np.array([np.nan, 0.80, 0.82, 0.79, 0.81, 0.83])
    v = ecg_feature_vector(synthetic_beat(), rr)
    assert len(v) == N_ECG_FEATURES
    assert np.all(np.isfinite(v))


def test_poincare_sd2_never_nan_for_short_irregular_series():
    # 2*var(rr) - 0.5*var(diff) < 0 here; previously sqrt of a negative number -> NaN
    rr = np.array([0.6, 1.2, 0.6, 1.2, 0.6])
    sd1, sd2, ratio = poincare_features(rr)
    assert np.isfinite(sd1) and sd2 == 0.0 and np.isfinite(ratio)


def test_poincare_needs_three_intervals():
    assert all(np.isnan(v) for v in poincare_features([np.nan, 0.8, 0.9]))


def test_match_eeg_rows_truncates_and_repeats():
    E = np.arange(10).reshape(5, 2)
    assert match_eeg_rows(E, 3).shape == (3, 2)
    rep = match_eeg_rows(E, 12)
    assert rep.shape == (12, 2) and (rep[5] == E[0]).all()


def test_key_is_deterministic_256_bit_and_template_specific():
    t = np.linspace(0, 1, 89)
    assert len(template_to_key(t)) == 32
    assert template_to_key(t) == template_to_key(t.copy())
    assert template_to_key(t) != template_to_key(t[::-1])


def test_encrypt_decrypt_round_trip_and_wrong_key_fails():
    k1, k2 = template_to_key(np.arange(5.0)), template_to_key(np.arange(5.0)[::-1])
    iv, ct = encrypt_message(k1, "secret")
    assert decrypt_message(iv, ct, k1) == "secret"
    with pytest.raises(ValueError):
        decrypt_message(iv, ct, k2)  # wrong key: padding check fails (or garbage that is not the secret)


def toy_data():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(loc=3 * p, size=(30, 4)) for p in (1, 2, 3)])
    y = np.repeat([1, 2, 3], 30)
    return X, y


def test_session_decision_accepts_genuine_and_rejects_impostor():
    X, y = toy_data()
    clf = train_classifier(X, y, n_estimators=50)
    genuine = session_decision(clf, X[y == 2], 2)
    impostor = session_decision(clf, X[y == 2], 3)
    assert genuine["accepted"] and genuine["predicted_id"] == 2
    assert not impostor["accepted"] and impostor["predicted_id"] == 2


def test_secret_is_released_only_after_acceptance():
    X, y = toy_data()
    clf = train_classifier(X, y, n_estimators=50)
    vault = Vault.enroll(X, y)
    assert set(vault.keys) == {1, 2, 3}
    ok = authenticate_and_decrypt(clf, vault, X[y == 1], 1)
    assert ok["decryption_success"] and ok["decrypted_message"].endswith("person 1.")
    bad = authenticate_and_decrypt(clf, vault, X[y == 1], 2)
    assert not bad["accepted"] and bad["decrypted_message"] is None


def test_templates_are_class_means():
    X, y = toy_data()
    t = build_person_templates(X, y)
    assert np.allclose(t[3], X[y == 3].mean(axis=0))
