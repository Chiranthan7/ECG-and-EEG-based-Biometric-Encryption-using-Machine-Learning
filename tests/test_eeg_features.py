import numpy as np
import pytest

from ecgauth.features import eeg as F
from ecgauth.signal import eeg as S
from ecgauth.synthetic_eeg import montage
from ecgauth.synthetic_eeg.generator import GeneratorConfig, SyntheticEEGGenerator


@pytest.fixture
def epochs():
    r = SyntheticEEGGenerator(GeneratorConfig.scenario("C", duration_s=20, artefact_scale=0.0), 0).generate_recording(0, 0)
    return S.epoch(S.preprocess(r.data, r.fs), r.fs, r.ch_names)


def test_feature_dimension_matches_names(epochs):
    X = F.extract(epochs)
    assert X.shape == (5, len(F.feature_names(montage.CHANNELS))) and np.isfinite(X).all()


def test_group_subsets(epochs):
    assert F.extract(epochs, ("peaks",)).shape == (5, 3)


def test_blink_epoch_is_flagged():
    r = SyntheticEEGGenerator(GeneratorConfig.scenario("C", duration_s=20, artefact_scale=0.0), 0).generate_recording(0, 0)
    x = S.preprocess(r.data, r.fs)
    x[0, 700:740] += 400.0                                   # large frontal blink in epoch 1
    ep = S.epoch(x, r.fs, r.ch_names)
    assert not ep.clean[1] and ep.clean[0]


def test_preprocess_rejects_bad_shapes():
    with pytest.raises(ValueError):
        S.preprocess(np.zeros(100), 160)
    with pytest.raises(ValueError):
        S.preprocess(np.zeros((10, 100)), 160)
