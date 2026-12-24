import numpy as np

from ecgauth.data.ecgid import load_r_annotations, load_signal, scan
from ecgauth.signal import ecg


def test_detects_all_r_peaks_on_synthetic_ecg(synthetic_ecg):
    x_raw, truth = synthetic_ecg(noise_mv=0.02)
    x = ecg.preprocess(x_raw, 500)
    m = ecg.match_peaks(ecg.detect_r_peaks(x, 500), truth, 500)
    assert m["fn"] == 0 and m["fp"] == 0


def test_detects_inverted_lead(synthetic_ecg):
    x_raw, truth = synthetic_ecg(gain=-1.0)
    x = ecg.preprocess(x_raw, 500)
    m = ecg.match_peaks(ecg.detect_r_peaks(x, 500), truth, 500)
    assert m["fn"] == 0 and m["fp"] == 0


def test_flat_and_artefact_masks(synthetic_ecg):
    x, _ = synthetic_ecg()
    x[:2000] = 0.0
    assert ecg.flat_mask(x, 500)[:1500].all()
    _, beats = ecg.process_record(x, 500)
    assert not any(r < 2000 for r in beats.r_index[beats.accepted])
    y = ecg.preprocess(synthetic_ecg()[0], 500)
    y[5000:5100] += 50.0                       # impossible 50 mV excursion
    assert ecg.artefact_mask(y, 500)[5050]


def test_segmentation_drops_edge_beats_and_flags_quality(synthetic_ecg):
    x, truth = synthetic_ecg(noise_mv=0.01)
    xp, beats = ecg.process_record(x, 500)
    assert beats.waves.shape[1] == int(0.25 * 500) + int(0.45 * 500)
    assert beats.accepted.mean() > 0.9
    q = ecg.quality_report(xp, beats)
    assert 60 < q.heart_rate_bpm < 85 and q.snr_db > 10


def test_too_short_signal_rejected():
    import pytest

    with pytest.raises(ValueError):
        ecg.preprocess(np.zeros(100), 500)


def test_real_ecgid_records_match_annotations(bundled_ecg_root):
    rep = scan(bundled_ecg_root)
    assert len(rep.records) == 10 and not rep.excluded
    tot = {"tp": 0, "fn": 0, "fp": 0}
    for r in rep.records:
        m = ecg.match_peaks(ecg.detect_r_peaks(ecg.preprocess(load_signal(r), r.fs), r.fs), load_r_annotations(r), r.fs)
        for k in tot:
            tot[k] += m[k]
    assert tot["tp"] / (tot["tp"] + tot["fn"]) >= 0.98
    assert tot["tp"] / (tot["tp"] + tot["fp"]) >= 0.98
