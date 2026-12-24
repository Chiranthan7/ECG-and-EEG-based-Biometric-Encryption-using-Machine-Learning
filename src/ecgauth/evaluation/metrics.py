"""Verification metrics with uncertainty.

Conventions: scores are *similarities* (higher = more likely genuine); an attempt is
accepted when ``score >= threshold``. FAR = accepted impostor attempts / impostor
attempts, FRR = rejected genuine attempts / genuine attempts (ISO/IEC 19795 terms:
FMR/FNMR at attempt level).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy import stats


def far_frr(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> tuple[float, float]:
    g, i = np.asarray(genuine), np.asarray(impostor)
    far = float(np.mean(i >= threshold)) if len(i) else float("nan")
    frr = float(np.mean(g < threshold)) if len(g) else float("nan")
    return far, frr


def roc(genuine: np.ndarray, impostor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(thresholds, FAR, FRR) at every distinct score, thresholds descending."""
    g, i = np.sort(np.asarray(genuine)), np.sort(np.asarray(impostor))
    thr = np.unique(np.concatenate([g, i, [np.inf]]))[::-1]
    far = 1.0 - np.searchsorted(i, thr, side="left") / max(len(i), 1)
    frr = np.searchsorted(g, thr, side="left") / max(len(g), 1)
    return thr, far, frr


def eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """(EER, threshold) with linear interpolation between the two ROC points that bracket FAR = FRR."""
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan"), float("nan")
    thr, far, frr = roc(genuine, impostor)
    d = far - frr                       # thresholds descend, so d rises from -1 (accept nobody) to +1
    j = int(np.argmax(d >= 0))          # first index where FAR >= FRR (thresholds descending)
    if j == 0:
        return float((far[0] + frr[0]) / 2), float(thr[0])
    d0, d1 = d[j - 1], d[j]
    w = d0 / (d0 - d1) if d0 != d1 else 0.5
    e = (1 - w) * (far[j - 1] + frr[j - 1]) / 2 + w * (far[j] + frr[j]) / 2
    t_hi, t_lo = thr[j - 1], thr[j]
    t = t_lo if not np.isfinite(t_hi) else (1 - w) * t_hi + w * t_lo
    return float(e), float(t)


def threshold_at_far(impostor: np.ndarray, target_far: float) -> float:
    """Smallest threshold whose FAR does not exceed ``target_far``."""
    i = np.sort(np.asarray(impostor))
    if len(i) == 0:
        return float("nan")
    k = int(np.floor(target_far * len(i)))       # number of impostors allowed above threshold
    return float(np.nextafter(i[-1], np.inf)) if k == 0 else float(i[len(i) - k])


def roc_auc(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Probability that a random genuine score exceeds a random impostor score (ties count 1/2)."""
    g, i = np.asarray(genuine), np.asarray(impostor)
    if len(g) == 0 or len(i) == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([g, i]))
    return float((ranks[: len(g)].sum() - len(g) * (len(g) + 1) / 2) / (len(g) * len(i)))


def d_prime(genuine: np.ndarray, impostor: np.ndarray) -> float:
    g, i = np.asarray(genuine), np.asarray(impostor)
    s = sqrt((g.var(ddof=1) + i.var(ddof=1)) / 2) if len(g) > 1 and len(i) > 1 else float("nan")
    return float((g.mean() - i.mean()) / s) if s and np.isfinite(s) and s > 0 else float("nan")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def mean_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-interval over independent repetitions (e.g. subject splits / seeds)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    if len(v) < 2:
        return m, float("nan"), float("nan")
    h = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / sqrt(len(v))
    return m, m - h, m + h


def paired_comparison(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired difference a - b over repetitions: mean, 95% t-CI and Wilcoxon signed-rank p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    m, lo, hi = mean_ci(d)
    try:
        p = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    return {"mean_diff": m, "ci_low": lo, "ci_high": hi, "wilcoxon_p": p, "n": int(len(d)),
            "a_better_in": int(np.sum(d < 0)), "b_better_in": int(np.sum(d > 0))}


@dataclass
class OperatingPoint:
    threshold: float
    far: float
    frr: float
    n_genuine: int
    n_impostor: int

    def to_dict(self) -> dict:
        far_ci = wilson(round(self.far * self.n_impostor), self.n_impostor)
        frr_ci = wilson(round(self.frr * self.n_genuine), self.n_genuine)
        return {"threshold": self.threshold, "far": self.far, "far_ci": far_ci, "frr": self.frr, "frr_ci": frr_ci,
                "n_genuine": self.n_genuine, "n_impostor": self.n_impostor}


def summarize(genuine: np.ndarray, impostor: np.ndarray, thresholds: dict[str, float] | None = None) -> dict:
    """All attempt-level metrics; ``thresholds`` are fixed in advance (from development data)."""
    e, t = eer(genuine, impostor)
    out = {"eer": e, "eer_threshold_on_this_data": t, "auc": roc_auc(genuine, impostor),
           "d_prime": d_prime(genuine, impostor), "n_genuine": int(len(genuine)), "n_impostor": int(len(impostor))}
    for name, thr in (thresholds or {}).items():
        far, frr = far_frr(genuine, impostor, thr)
        out[f"op_{name}"] = OperatingPoint(thr, far, frr, len(genuine), len(impostor)).to_dict()
    return out
