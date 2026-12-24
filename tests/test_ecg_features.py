import numpy as np
import pytest

from ecgauth.features import ecg as F
from ecgauth.signal import ecg


@pytest.fixture
def beats(synthetic_ecg):
    return ecg.process_record(synthetic_ecg(noise_mv=0.01)[0], 500)[1].good


@pytest.mark.parametrize("name,dim", [("waveform", 70), ("fiducial", 13), ("spectral", 12), ("legacy", 50),
                                      ("waveform+fiducial", 83)])
def test_feature_shapes(beats, name, dim):
    X = F.extract(beats, name)
    assert X.shape == (len(beats), dim)


def test_empty_beats_give_consistent_dimension(beats):
    assert F.extract(beats.select(np.zeros(len(beats), bool)), "waveform+fiducial").shape == (0, 83)


def test_unknown_feature_set():
    with pytest.raises(ValueError):
        F.extract(ecg.Beats(np.zeros((1, 350)), np.zeros(1, int), np.zeros(1), np.zeros(1), np.ones(1),
                            np.ones(1, bool), 500, 125), "nope")


def test_waveform_and_fiducial_ratios_are_gain_invariant(synthetic_ecg):
    b1 = ecg.process_record(synthetic_ecg(seed=3)[0], 500)[1].good
    b2 = ecg.process_record(2.5 * synthetic_ecg(seed=3)[0], 500)[1].good
    np.testing.assert_allclose(F.waveform_features(b1), F.waveform_features(b2), atol=1e-9)
    f1, f2 = F.fiducial_features(b1), F.fiducial_features(b2)
    np.testing.assert_allclose(f1[:, :11], f2[:, :11], atol=1e-6)     # ratios and intervals


def test_sample_entropy_edge_cases():
    assert np.isnan(F.sample_entropy(np.ones(100)))                   # zero tolerance -> undefined
    assert np.isnan(F.sample_entropy(np.array([1.0, 2.0])))            # too short
    rng = np.random.default_rng(0)
    noise, sine = F.sample_entropy(rng.normal(size=400)), F.sample_entropy(np.sin(np.linspace(0, 30, 400)))
    assert noise > 1.5 and sine < 0.5
    assert np.isfinite(F.sample_entropy(rng.normal(size=400), m=3))   # other embedding dimensions work


def test_legacy_mean_frequency_duplicates_centroid(beats):
    X = F.legacy_features(beats)
    np.testing.assert_allclose(X[:, 20], X[:, 21])   # documented v1 redundancy


def test_waveform_features_of_an_empty_beat_set_is_empty():
    import numpy as np

    from ecgauth.features.ecg import waveform_features
    from ecgauth.signal.ecg import Beats

    b = Beats(np.zeros((0, 350)), np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, bool), 500.0, 125)
    assert waveform_features(b).shape == (0, 70)
