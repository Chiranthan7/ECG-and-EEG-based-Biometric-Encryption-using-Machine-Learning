import io
import zipfile

import numpy as np
import pytest

from ecgauth.application.inputs import InputError, read_ecg_zip, read_eeg_npz, validate_user_id
from ecgauth.synthetic_eeg import montage


def _zip(files: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, d in files.items():
            z.writestr(n, d)
    return b.getvalue()


@pytest.fixture
def record_bytes(bundled_ecg_root):
    d = bundled_ecg_root / "Person_02"
    return (d / "rec_1.hea").read_bytes(), (d / "rec_1.dat").read_bytes()


@pytest.mark.parametrize("uid", ["alice", "Person_01", "2.7", "a-b_c.d"])
def test_valid_user_ids_are_kept_as_text(uid):
    assert validate_user_id(uid) == uid            # '2.7' stays '2.7' (no float truncation)


@pytest.mark.parametrize("uid", ["", " ", "../etc", "a/b", "x" * 41, 2.7, None, "-start"])
def test_invalid_user_ids(uid):
    with pytest.raises(InputError):
        validate_user_id(uid)


def test_valid_ecg_zip(record_bytes):
    hea, dat = record_bytes
    e = read_ecg_zip(_zip({"rec_1.hea": hea, "rec_1.dat": dat}))
    assert e.fs == 500 and len(e.signal) == 10000


@pytest.mark.parametrize("files,msg", [
    ({"readme.txt": b"x"}, "exactly one WFDB header"),
    ({"a.hea": b"x", "b.hea": b"y"}, "exactly one WFDB header"),
    ({"rec_1.hea": b"rec_1 1 500 10"}, "no matching"),
    ({"data.npy": b"x"}, "EEG .npz"),
])
def test_invalid_ecg_zips(files, msg):
    with pytest.raises(InputError, match=msg):
        read_ecg_zip(_zip(files))


def test_not_a_zip_and_path_traversal(record_bytes):
    with pytest.raises(InputError, match="not a valid ZIP"):
        read_ecg_zip(b"hello")
    hea, dat = record_bytes
    e = read_ecg_zip(_zip({"../../rec_1.hea": hea, "../../rec_1.dat": dat}))     # names reduced to basenames
    assert e.record_name == "rec_1"


def test_wrong_sampling_rate_and_too_short(record_bytes):
    hea, dat = record_bytes
    with pytest.raises(InputError, match="500 Hz"):
        read_ecg_zip(_zip({"rec_1.hea": hea.replace(b" 500 ", b" 250 "), "rec_1.dat": dat}))
    short = hea.replace(b" 10000", b" 1000")
    with pytest.raises(InputError, match="at least"):
        read_ecg_zip(_zip({"rec_1.hea": short, "rec_1.dat": dat[:4000]}))


def _npz(data, fs=160.0, ch=montage.CHANNELS) -> bytes:
    b = io.BytesIO()
    np.savez(b, data=data, fs=np.array(fs), ch_names=np.array(ch))
    return b.getvalue()


def test_eeg_npz_validation():
    ok = read_eeg_npz(_npz(np.zeros((10, 1600)) + np.random.default_rng(0).normal(size=(10, 1600))))
    assert ok.data.shape == (10, 1600)
    with pytest.raises(InputError, match="missing channels"):
        read_eeg_npz(_npz(np.zeros((9, 1600)), ch=montage.CHANNELS[:9]))
    with pytest.raises(InputError, match="160 Hz"):
        read_eeg_npz(_npz(np.zeros((10, 2560)), fs=256.0))
    with pytest.raises(InputError, match="at least"):
        read_eeg_npz(_npz(np.zeros((10, 160))))
    with pytest.raises(InputError, match=".npz"):
        read_eeg_npz(b"garbage")
    bad = np.zeros((10, 1600))
    bad[0, 0] = np.nan
    with pytest.raises(InputError, match="invalid"):
        read_eeg_npz(_npz(bad))
