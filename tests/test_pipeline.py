"""End-to-end tests on the bundled 5-person dataset."""
import shutil
import zipfile

import numpy as np

from biometric.data import load_dataset, load_session, person_folders
from biometric.evaluate import cross_record, random_beat_split


def test_dataset_shapes(dataset_dir):
    ds = load_dataset(dataset_dir)
    assert sorted(ds) == [1, 2, 3, 4, 5]
    for s in ds.values():
        assert s.ecg.shape == (40, 51) and s.eeg.shape == (40, 38) and s.fused.shape == (40, 89)
        assert set(s.record) == {"rec_1", "rec_2"}
        assert np.isfinite(s.ecg).all()


def test_record_scope_features_are_finite(dataset_dir):
    for s in load_dataset(dataset_dir, rr_scope="record").values():
        assert np.isfinite(s.ecg).all()


def test_original_protocol_is_reproduced(dataset_dir):
    # the notebook reported 100 % on the random 70/30 beat split (60 test beats)
    r = random_beat_split(load_dataset(dataset_dir))["fused"]
    assert r["n_test"] == 60 and r["beat_accuracy"] == 1.0


def test_cross_record_rejects_every_impostor(dataset_dir):
    r = cross_record(load_dataset(dataset_dir, rr_scope="record"))["fused"]
    assert r["impostor_sessions_accepted"] == "0/40"
    assert r["n_test_beats"] == 200


def test_demo_app_authenticates_uploaded_zip(dataset_dir, tmp_path):
    from app import BiometricSystem, format_result
    system = BiometricSystem(dataset_dir)
    folder = person_folders(dataset_dir)[2]
    zip_path = tmp_path / "person2.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in sorted(__import__("os").listdir(folder)):
            z.write(f"{folder}/{f}", f"Person_02/{f}")
    genuine = system.authenticate_zip(2, zip_path)
    assert genuine["accepted"] and genuine["decrypted_message"].endswith("person 2.")
    impostor = system.authenticate_zip(3, zip_path)
    assert not impostor["accepted"] and impostor["decrypted_message"] is None
    assert "FAILED" in format_result(impostor)
