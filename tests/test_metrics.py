import numpy as np
import pytest
from scipy import stats

from ecgauth.evaluation import metrics


def test_eer_matches_theory_for_gaussian_scores():
    rng = np.random.default_rng(0)
    g, i = rng.normal(2, 1, 40000), rng.normal(0, 1, 40000)
    e, thr = metrics.eer(g, i)
    assert e == pytest.approx(stats.norm.cdf(-1), abs=0.005)
    assert thr == pytest.approx(1.0, abs=0.05)


def test_eer_perfect_separation_and_identical():
    assert metrics.eer(np.array([2.0, 3.0]), np.array([0.0, 1.0]))[0] == 0.0
    e, _ = metrics.eer(np.ones(50), np.ones(50))
    assert 0.4 <= e <= 0.6


def test_threshold_at_far_respects_target():
    i = np.random.default_rng(1).normal(size=10000)
    thr = metrics.threshold_at_far(i, 0.01)
    assert np.mean(i >= thr) <= 0.01


def test_auc_and_wilson():
    assert metrics.roc_auc(np.array([1.0, 2.0]), np.array([0.0])) == 1.0
    lo, hi = metrics.wilson(0, 80)
    assert lo == 0.0 and 0.04 < hi < 0.05


def test_paired_comparison_detects_consistent_improvement():
    a = np.array([0.05, 0.04, 0.06, 0.05, 0.03, 0.04, 0.05, 0.06, 0.04, 0.05])
    r = metrics.paired_comparison(a, a + 0.02)
    assert r["mean_diff"] == pytest.approx(-0.02)
    assert r["wilcoxon_p"] < 0.01 and r["a_better_in"] == 10
