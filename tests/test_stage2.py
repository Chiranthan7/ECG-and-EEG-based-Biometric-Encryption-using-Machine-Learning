"""Tests of the Stage-2 additions: person-level statistics, corrected repeated-split test, aligned
Track C pairing, new fusion rules, EEG identity controls, sealed storage and Track D features."""

import collections

import numpy as np
import pytest

from ecgauth.evaluation import metrics
from ecgauth.experiments.data import build_aligned_eeg_corpus, build_ecg_corpus, build_eeg_corpus
from ecgauth.experiments.protocol import ProtocolBuilder, make_splits
from ecgauth.fusion.fusion import FusionModel


# ------------------------------------------------------------------ statistics
def test_weighted_eer_matches_unweighted_and_handles_ties():
    rng = np.random.default_rng(0)
    g, i = rng.normal(2, 1, 800), rng.normal(0, 1, 2400)
    assert metrics.weighted_eer(g, i, np.ones(800), np.ones(2400)) == pytest.approx(metrics.eer(g, i)[0], abs=1e-9)
    g, i = np.round(g, 1), np.round(i, 1)
    assert metrics.weighted_eer(g, i, np.ones(800), np.ones(2400)) == pytest.approx(metrics.eer(g, i)[0], abs=1e-9)
    assert metrics.weighted_eer(np.array([2.0, 3]), np.array([0.0, 1]), np.ones(2), np.ones(2)) == 0.0


def test_person_balancing_removes_dominance_of_one_heavy_person():
    rng = np.random.default_rng(1)
    owners = np.r_[np.zeros(900), np.arange(1, 101)]                 # person 0 has 900 easy attempts
    g = np.r_[rng.normal(5, 0.5, 900), rng.normal(1, 1, 100)]
    i = rng.normal(0, 1, 3000)
    io = rng.integers(0, 101, 3000)
    pooled = metrics.eer(g, i)[0]
    balanced = metrics.weighted_eer(g, i, metrics.balance_weights(owners), metrics.balance_weights(io))
    assert balanced > 2 * pooled
    lo, hi = metrics.person_bootstrap(owners, io, lambda a, b: metrics.weighted_eer(
        g, i, metrics.balance_weights(owners) * a, metrics.balance_weights(io) * b), 100)
    assert lo < balanced < hi


def test_corrected_resampled_ttest_is_more_conservative_than_naive():
    d = np.array([-0.012, -0.015, -0.010, -0.018, -0.011, -0.014, -0.009, -0.016, -0.013, -0.012])
    naive = metrics.paired_comparison(d, np.zeros_like(d))
    corr = metrics.corrected_resampled_ttest(d, n_train=44, n_test=46)
    half_naive = naive["ci_high"] - naive["mean_diff"]
    half_corr = corr["ci95"][1] - corr["mean"]
    assert half_corr > 3 * half_naive and corr["p"] > 1e-4


def test_split_seeds_depend_on_master_seed():
    rpp = {f"P{i}": 3 for i in range(40)}
    assert [s.seed for s in make_splits(rpp, 3, 0)] == [0, 1, 2]
    assert {s.seed for s in make_splits(rpp, 3, 1)}.isdisjoint({s.seed for s in make_splits(rpp, 3, 0)})


# ------------------------------------------------------------------ aligned Track C
@pytest.fixture(scope="module")
def corpus(bundled_ecg_root, tmp_path_factory):
    return build_ecg_corpus(bundled_ecg_root, ("waveform",), tmp_path_factory.mktemp("cache"))


@pytest.mark.parametrize("mode", ["independent", "day"])
def test_aligned_eeg_corpus_has_one_recording_per_ecg_recording(corpus, mode):
    eeg = build_aligned_eeg_corpus(corpus, "C", seed=3, pairing_seed=4, duration_s=20.0, session_mode=mode)
    assert len(eeg.sessions) == len(corpus) and set(eeg.aligned) == {r.key for r in corpus}
    assert sorted(eeg.pairing.values()) == list(range(len({r.person for r in corpus})))
    b = ProtocolBuilder(corpus, 5, eeg)
    persons = sorted(b.by_person)
    v = b.views(persons[:3], True)
    use = collections.Counter((a.owner, a.eeg_session, a.eeg_epoch) for a in v.probes)
    assert max(use.values()) <= 2                       # no EEG epoch reused across ECG recordings
    for a in v.probes:                                  # EEG of an attempt comes from its own ECG recording
        assert eeg.aligned[a.record][1] == a.eeg_session


def test_independent_sessions_remove_the_session_fingerprint(corpus):
    """At lambda = 0, enrollment and probe EEG must not share session parameters in the main protocol."""
    from ecgauth.synthetic_eeg.generator import GeneratorConfig, SyntheticEEGGenerator

    gen = SyntheticEEGGenerator(GeneratorConfig.scenario("A"), 0)
    p_a, g_a = gen.session_params(0, 0)
    p_b, g_b = gen.session_params(0, 1)
    assert not np.allclose(g_a, g_b) and p_a.iaf != p_b.iaf


def test_scenario_override_of_identity_strength():
    from ecgauth.synthetic_eeg.generator import GeneratorConfig

    assert GeneratorConfig.scenario("C", identity_strength=0.1).identity_strength == 0.1


def test_shuffled_identity_control_breaks_subject_consistency():
    c = build_eeg_corpus("D", 0, 6, 2, duration_s=12.0, shuffle_identity=True)
    d = build_eeg_corpus("D", 0, 6, 2, duration_s=12.0)
    same = lambda cc: np.mean([np.linalg.norm(cc.sessions[(s, 0)].features.mean(0) - cc.sessions[(s, 1)].features.mean(0))  # noqa: E731
                               for s in range(6)])
    assert same(c) > same(d)


# ------------------------------------------------------------------ fusion rules
def _scores(n, sep_a, sep_b, seed=0):
    rng = np.random.default_rng(seed)
    g = {"ecg": rng.normal(sep_a, 1, n), "eeg": rng.normal(sep_b, 1, n)}
    i = {"ecg": rng.normal(0, 1, 5 * n), "eeg": rng.normal(0, 1, 5 * n)}
    return g, i


def test_sum_floor_blocks_a_contradicting_modality_and_adaptive_rule_runs():
    g, i = _scores(2000, 2.5, 2.5)
    q = {m: (np.ones(2000), np.ones(10000)) for m in g}
    fm = FusionModel.fit({m: (g[m], i[m]) for m in g}, q)
    stolen = {"ecg": np.full(500, 6.0), "eeg": np.full(500, -2.0)}       # victim ECG + attacker EEG
    assert fm.decide(stolen, "sum", "eer").mean() > 0.9
    assert fm.decide(stolen, "sum_floor", "eer").mean() < 0.05
    gen = fm.decide({m: g[m] for m in g}, "sum_floor", "eer").mean()
    assert gen > 0.8
    assert set(fm.adaptive_coef) == {"ecg", "eeg"}
    assert np.isfinite(fm.combine(fm.to_llr({m: g[m] for m in g}), "adaptive", {m: q[m][0] for m in g})).all()


# ------------------------------------------------------------------ sealed storage
def test_sealer_binds_user_and_detects_tampering(tmp_path):
    from ecgauth.security.vault import Vault, VaultTamperError

    v = Vault.open(tmp_path / "v.json")
    s = v.sealer("templates")
    box = s.seal("alice", b"payload")
    assert s.open("alice", box) == b"payload"
    with pytest.raises(VaultTamperError):
        s.open("bob", box)
    other = v.sealer("other-purpose")
    with pytest.raises(VaultTamperError):
        other.open("alice", box)


def test_store_refuses_unsealed_records(tmp_path):
    import json

    from ecgauth.application.store import TemplateStore, TemplateTamperError, UserRecord
    from ecgauth.security.vault import Vault

    st = TemplateStore(tmp_path / "t", sealer=Vault.open(tmp_path / "v.json").sealer("templates"))
    st.save(UserRecord("alice", "x", modalities={"ecg": {"template": [1.0]}}))
    assert st.load("alice").modalities["ecg"]["template"] == [1.0]
    st._path("alice").write_text(json.dumps(UserRecord("alice", "x").__dict__))      # downgrade to plaintext
    with pytest.raises(TemplateTamperError):
        st.load("alice")


# ------------------------------------------------------------------ Track D features
def test_single_channel_eeg_features_are_finite_and_alpha_sensitive():
    from ecgauth.experiments.paired_real import eeg_features

    fs = 250.0
    t = np.arange(int(30 * fs)) / fs
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, len(t))
    a = eeg_features(base, fs)
    b = eeg_features(base + 3 * np.sin(2 * np.pi * 10 * t), fs)
    assert a.shape == (16,) and np.isfinite(a).all()
    assert b[2] > a[2] + 0.5                             # log alpha power rises
