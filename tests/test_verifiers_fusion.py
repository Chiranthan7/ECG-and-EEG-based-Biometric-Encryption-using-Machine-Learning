import numpy as np
import pytest

from ecgauth.fusion.fusion import FusionModel, ScoreCalibrator
from ecgauth.models.verifiers import make_verifier


def clusters(n_subj=12, n=20, d=8, sep=3.0, seed=0):
    rng = np.random.default_rng(seed)
    centres = sep * rng.normal(size=(n_subj, d))
    X = np.vstack([c + rng.normal(size=(n, d)) for c in centres])
    y = np.repeat([f"s{i}" for i in range(n_subj)], n)
    return X, y


@pytest.mark.parametrize("name", ["correlation_z", "zscore", "knn", "lda", "rf"])
def test_genuine_scores_exceed_impostor_scores(name):
    X, y = clusters()
    v = make_verifier(name)
    bg = np.isin(y, [f"s{i}" for i in range(6)])
    if v.requires_background:
        v.fit_background(X[bg], y[bg])
    users = [f"s{i}" for i in range(6, 12)]
    for u in users:
        v.enroll(u, X[y == u][:10])
    attempts = [X[y == u][10:15] for u in users]
    S = v.score(attempts, users)
    assert (np.diag(S)[:, None] > S + np.eye(len(users)) * -1e9).sum() >= len(users) * (len(users) - 1) * 0.95


def test_enrolling_a_user_does_not_change_other_scores():
    X, y = clusters()
    v = make_verifier("lda").fit_background(X[:120], y[:120])
    v.enroll("s6", X[y == "s6"][:10])
    a = v.score([X[y == "s6"][10:15]], ["s6"])
    v.enroll("s7", X[y == "s7"][:10])
    assert v.score([X[y == "s6"][10:15]], ["s6"]) == pytest.approx(a)


def test_unknown_user_and_degenerate_background():
    X, y = clusters()
    v = make_verifier("zscore").fit_background(X, y)
    with pytest.raises(KeyError):
        v.score([X[:5]], ["nobody"])
    with pytest.raises(ValueError):
        make_verifier("lda").fit_background(X[:20], np.array(["a"] * 20))
    with pytest.raises(ValueError):
        make_verifier("nope")


def test_nan_features_are_imputed():
    X, y = clusters()
    X[::7, 0] = np.nan
    v = make_verifier("lda").fit_background(X, y)
    v.enroll("s0", X[y == "s0"])
    assert np.isfinite(v.score([X[y == "s0"][:5]], ["s0"])).all()


def test_calibrator_monotone_and_uninformative():
    rng = np.random.default_rng(0)
    c = ScoreCalibrator().fit(rng.normal(2, 1, 500), rng.normal(0, 1, 500))
    assert c.informative and c.llr(np.array([2.0]))[0] > c.llr(np.array([0.0]))[0]
    u = ScoreCalibrator().fit(rng.normal(0, 1, 500), rng.normal(0.2, 1, 500))
    assert not u.informative and np.all(u.llr(np.array([5.0, -5.0])) == 0)


def _fm(eeg_useful=True, seed=0):
    rng = np.random.default_rng(seed)
    n = 2000
    dev = {"ecg": (rng.normal(2, 1, n), rng.normal(0, 1, n)),
           "eeg": (rng.normal(1.5 if eeg_useful else 0, 1, n), rng.normal(0, 1, n))}
    return FusionModel.fit(dev), rng


def test_fusion_beats_single_modality_with_independent_informative_scores():
    from ecgauth.evaluation.metrics import eer

    fm, rng = _fm()
    g = {"ecg": rng.normal(2, 1, 4000), "eeg": rng.normal(1.5, 1, 4000)}
    i = {"ecg": rng.normal(0, 1, 4000), "eeg": rng.normal(0, 1, 4000)}
    fused = eer(fm.combine(fm.to_llr(g), "sum"), fm.combine(fm.to_llr(i), "sum"))[0]
    assert fused < eer(g["ecg"], i["ecg"])[0] - 0.03


def test_uninformative_modality_contributes_negligible_evidence_and_missing_fallback():
    fm, rng = _fm(eeg_useful=False)
    # with no true information, sampling noise may leave a tiny positive slope; its evidence must be negligible
    span = fm.modalities["eeg"].calibrator.llr(np.array([-3.0, 3.0]))
    assert np.abs(span).max() < 0.25 and fm.weights["eeg"] < 0.25
    g = rng.normal(2, 1, 1000)
    acc_missing = fm.decide({"ecg": g, "eeg": None}, "sum")
    thr = fm.modalities["ecg"].thresholds.eer
    assert np.array_equal(acc_missing, fm.modalities["ecg"].calibrator.llr(g) >= thr)


def test_and_or_rules():
    fm, rng = _fm()
    raw = {"ecg": np.array([10.0, 10.0, -10.0]), "eeg": np.array([10.0, -10.0, -10.0])}
    assert fm.decide(raw, "and").tolist() == [True, False, False]
    assert fm.decide(raw, "or").tolist() == [True, True, False]
    with pytest.raises(ValueError):
        fm.decide({}, "sum")


def test_attempt_scoring_rules():
    import numpy as np
    import pytest

    from ecgauth.models.verifiers import make_verifier

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(300, 6)), np.repeat(np.arange(30), 10)
    clean, mixed = X[:5], X[[0, 1, 2, 3, 200]]            # mixed: one sample from another subject
    s = {}
    for rule in ("mean", "min", "second_min"):
        v = make_verifier("lda", attempt_scoring=rule).fit_background(X, y)
        v.enroll("a", X[:10])
        s[rule] = v.score([clean, mixed], ["a"])[:, 0]
    per_sample = make_verifier("lda").fit_background(X, y)
    per_sample.enroll("a", X[:10])
    singles = per_sample.score([x[None, :] for x in mixed], ["a"])[:, 0]
    assert s["min"][1] == pytest.approx(singles.min())                   # min = worst single sample
    assert s["second_min"][1] == pytest.approx(np.sort(singles)[1])
    assert s["min"][1] <= s["second_min"][1]
    knn = make_verifier("knn", attempt_scoring="min").fit_background(X, y)
    knn.enroll("a", X[:10])
    with pytest.raises(ValueError, match="mean"):
        knn.score([clean], ["a"])
    with pytest.raises(ValueError):
        make_verifier("lda", attempt_scoring="max")
