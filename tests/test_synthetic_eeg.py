import numpy as np
import pytest

from ecgauth.synthetic_eeg import montage
from ecgauth.synthetic_eeg.generator import (
    GeneratorConfig,
    SyntheticEEGGenerator,
    load_recording,
    save_recording,
)
from ecgauth.synthetic_eeg.spectral import fit_aperiodic, peak_frequency, psd
from ecgauth.synthetic_eeg.validation import icc1, reidentification_accuracy, validate


def gen(sc="C", seed=0, **kw):
    return SyntheticEEGGenerator(GeneratorConfig.scenario(sc, **kw), seed)


def test_reproducible_and_seed_dependent():
    a, b = gen(seed=1).generate_recording(3, 1), gen(seed=1).generate_recording(3, 1)
    assert np.array_equal(a.data, b.data) and a.uid == b.uid
    assert not np.array_equal(a.data, gen(seed=2).generate_recording(3, 1).data)


def test_shape_units_and_config():
    r = gen(duration_s=10, fs=128).generate_recording(0, 0)
    assert r.data.shape == (10, 1280) and r.data.dtype == np.float32
    assert 5 < r.data.std() < 100                      # microvolt scale
    with pytest.raises(ValueError):
        GeneratorConfig.scenario("Z")


def test_scenario_a_has_no_subject_differences():
    g = gen("A")
    p0, p1 = g.subject_params(0), g.subject_params(1)
    assert p0.iaf == p1.iaf and np.allclose(p0.offset, p1.offset)


def test_identity_strength_scales_between_subject_spread():
    sd = {sc: np.std([gen(sc).subject_params(s).iaf for s in range(200)]) for sc in "BCD"}
    assert sd["B"] < sd["C"] < sd["D"]
    assert sd["D"] / sd["B"] == pytest.approx(4.0, rel=0.05)


def test_spectrum_has_alpha_peak_near_subject_iaf_and_1_over_f():
    g = gen("D", artefact_scale=0.0)
    rec = g.generate_recording(5, 0)
    f, p = psd(rec.data.astype(float), rec.fs)
    post = [montage.CHANNELS.index(c) for c in ("O1", "O2", "P3", "P4")]
    target = g.session_params(5, 0)[0].iaf
    assert abs(peak_frequency(f, p[post].mean(0, keepdims=True))[0] - target) <= 1.0
    _, chi = fit_aperiodic(f, p)
    assert 0.5 < chi.mean() < 2.5


def test_uids_carry_no_label_and_order_is_shuffled():
    recs, labels = gen().generate_dataset(6, 2)
    assert len({r.uid for r in recs}) == 12 and all(len(r.uid) == 32 for r in recs)
    assert list(labels.subject) != sorted(labels.subject)            # file order does not reveal subjects
    by_subject = sorted(zip(labels.subject, (r.uid for r in recs), strict=True))
    assert [u for _, u in by_subject] != sorted(u for _, u in by_subject)   # uid order is unrelated to subject


def test_artefact_events_follow_rates():
    g = gen(duration_s=600, artefact_scale=2.0)
    ev = g.generate_recording(0, 0).events
    blinks = sum(e["type"] == "blink" for e in ev) / 10.0
    assert 4 <= blinks <= 13                            # 8 per minute expected


def test_save_load_roundtrip(tmp_path):
    r = gen(duration_s=5).generate_recording(0, 0)
    save_recording(r, tmp_path / "x.npz")
    r2 = load_recording(tmp_path / "x.npz")
    assert np.array_equal(r.data, r2.data) and r2.ch_names == montage.CHANNELS and r2.fs == r.fs


def test_icc_and_reidentification_helpers():
    rng = np.random.default_rng(0)
    subj = np.repeat(np.arange(20), 3)
    assert icc1(rng.normal(size=60), subj) < 0.2
    assert icc1(np.repeat(rng.normal(size=20), 3) + 0.01 * rng.normal(size=60), subj) > 0.95
    ses = np.tile(np.arange(3), 20)
    F = np.repeat(rng.normal(size=(20, 5)), 3, axis=0) + 0.01 * rng.normal(size=(60, 5))
    assert reidentification_accuracy(F, subj, ses) == 1.0


@pytest.mark.slow
def test_validation_negative_control_and_monotonic_identity():
    v = validate(n_subjects=15, n_sessions=3, seed=0, scenarios=("A", "D"))
    a, d = v["scenarios"]["A"], v["scenarios"]["D"]
    assert a["reidentification_accuracy"] <= 3 * a["chance"]          # no shortcut in scenario A
    assert d["icc_median"] > a["icc_median"] + 0.4
    assert v["reference_comparison"]["psd_log10_rmse_1_40Hz"] < 0.2
