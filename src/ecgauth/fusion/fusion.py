"""Score calibration and multimodal fusion (score-, decision- and feature-level).

Raw scores of different verifiers live on different scales, so before fusing they are
mapped to calibrated log-likelihood ratios (LLR) with logistic regression fitted on
*development* genuine/impostor scores (Brümmer & du Preez 2006 style calibration).
On the LLR scale the score-level rules are principled:

``sum``        LLR_ecg + LLR_eeg (optimal if modalities are independent and calibrated).
``weighted``   w_ecg * LLR_ecg + w_eeg * LLR_eeg with weights learned by logistic
               regression on development LLRs (reliability-based weighting).
``quality``    as ``weighted`` but each weight is multiplied by the probe's signal-quality
               index in [0, 1] (dynamic down-weighting of a degraded modality).
``adaptive``   logistic regression on [LLR_m, q_m * LLR_m] fitted on development data: the
               weight of each modality becomes a learned linear function of its quality index.
``and`` / ``or``  decision-level rules with per-modality thresholds set on development data.
``sum_floor``  accept if the LLR sum passes its threshold *and* every modality's LLR is at
               least a floor (5th percentile of that modality's development genuine LLRs), so a
               strong stolen modality cannot carry a contradicting one (single-modality
               compromise), at a bounded cost of about 5% genuine rejections per modality.

Missing modality: the fused score falls back to the available modality's LLR and its own
development threshold, so verification degrades gracefully instead of failing.
Feature-level fusion (concatenated representations, then a verifier) is built in the
experiment pipeline because it needs aligned attempt vectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..evaluation.metrics import eer, threshold_at_far

SCORE_RULES = ("sum", "weighted", "quality", "adaptive")


def _logreg() -> LogisticRegression:
    """Weakly regularised, class-balanced logistic regression across scikit-learn versions
    (``C`` is deprecated in favour of ``alpha = 1/C`` from 1.10)."""
    import inspect

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(class_weight="balanced", alpha=1e-3)
    return LogisticRegression(class_weight="balanced", C=1e3)
DECISION_RULES = ("and", "or", "sum_floor")


class ScoreCalibrator:
    """Monotone map raw score -> LLR (balanced prior) learned on development scores.

    If development genuine scores are not higher than impostor scores (an uninformative
    modality, e.g. synthetic EEG without identity), the slope is clamped to 0 and the
    calibrated LLR is 0 everywhere: the modality is then ignored by score fusion instead
    of being allowed to *invert* evidence.
    """

    informative: bool = True

    def fit(self, genuine: np.ndarray, impostor: np.ndarray) -> ScoreCalibrator:
        s = np.concatenate([genuine, impostor]).reshape(-1, 1)
        y = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
        lr = _logreg().fit(s, y)
        self.slope, self.intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        if self.slope <= 0:
            self.slope, self.intercept, self.informative = 0.0, 0.0, False
        return self

    def llr(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        return (self.slope * s + self.intercept).reshape(s.shape)


@dataclass
class Thresholds:
    eer: float
    far1: float              # FAR <= 1% on development impostors

    @classmethod
    def from_scores(cls, genuine: np.ndarray, impostor: np.ndarray) -> Thresholds:
        return cls(eer(genuine, impostor)[1], threshold_at_far(impostor, 0.01))

    def as_dict(self) -> dict:
        return {"eer": self.eer, "far1": self.far1}


@dataclass
class ModalityModel:
    calibrator: ScoreCalibrator
    thresholds: Thresholds   # on the LLR scale


@dataclass
class FusionModel:
    """Everything fitted on development data that the fused decision needs."""

    modalities: dict[str, ModalityModel] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    fused_thresholds: dict[str, Thresholds] = field(default_factory=dict)   # per score rule
    adaptive_coef: dict[str, tuple[float, float]] = field(default_factory=dict)   # m -> (a_m, b_m)
    floors: dict[str, float] = field(default_factory=dict)
    floor_quantile: float = 0.05

    @classmethod
    def fit(cls, dev_scores: dict[str, tuple[np.ndarray, np.ndarray]],
            dev_quality: dict[str, tuple[np.ndarray, np.ndarray]] | None = None) -> FusionModel:
        """``dev_scores[m] = (genuine, impostor)`` raw development scores, *paired across modalities*
        (element k of every modality belongs to the same attempt/claim)."""
        fm = cls()
        llr = {}
        for m, (g, i) in dev_scores.items():
            cal = ScoreCalibrator().fit(g, i)
            lg, li = cal.llr(g), cal.llr(i)
            fm.modalities[m] = ModalityModel(cal, Thresholds.from_scores(lg, li))
            llr[m] = (lg, li)
        mods = list(dev_scores)
        gen = np.stack([llr[m][0] for m in mods], axis=1)
        imp = np.stack([llr[m][1] for m in mods], axis=1)
        lr = _logreg().fit(np.vstack([gen, imp]), np.concatenate([np.ones(len(gen)), np.zeros(len(imp))]))
        w = np.maximum(lr.coef_[0], 0.0)
        w = w / w.sum() * len(mods) if w.sum() > 0 else np.ones(len(mods))
        fm.weights = dict(zip(mods, map(float, w), strict=True))
        for m in mods:
            fm.floors[m] = float(np.quantile(llr[m][0], fm.floor_quantile))
        if dev_quality:
            qg = np.stack([dev_quality[m][0] for m in mods], axis=1)
            qi = np.stack([dev_quality[m][1] for m in mods], axis=1)
            Xa = np.vstack([np.hstack([gen, qg * gen]), np.hstack([imp, qi * imp])])
            ya = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])
            ca = _logreg().fit(Xa, ya).coef_[0]
            fm.adaptive_coef = {m: (float(ca[k]), float(ca[len(mods) + k])) for k, m in enumerate(mods)}
        else:
            fm.adaptive_coef = {m: (fm.weights[m], 0.0) for m in mods}
        for rule in SCORE_RULES:
            qg = qi = None
            if rule in ("quality", "adaptive") and dev_quality:
                qg = {m: dev_quality[m][0] for m in mods}
                qi = {m: dev_quality[m][1] for m in mods}
            fg = fm.combine({m: llr[m][0] for m in mods}, rule, qg)
            fi = fm.combine({m: llr[m][1] for m in mods}, rule, qi)
            fm.fused_thresholds[rule] = Thresholds.from_scores(fg, fi)
        return fm

    def to_llr(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {m: self.modalities[m].calibrator.llr(s) for m, s in raw.items() if s is not None}

    def combine(self, llr: dict[str, np.ndarray], rule: str, quality: dict[str, np.ndarray] | None = None) -> np.ndarray:
        if rule not in SCORE_RULES:
            raise ValueError(f"unknown score rule {rule!r}")
        out = 0.0
        for m, s in llr.items():
            q = np.clip(quality[m], 0.0, 1.0) if (quality is not None and m in quality) else 1.0
            if rule == "adaptive":
                a, b = self.adaptive_coef.get(m, (1.0, 0.0))
                out = out + (a + b * q) * s
                continue
            w = 1.0 if rule == "sum" else self.weights.get(m, 1.0)
            if rule == "quality":
                w = w * q
            out = out + w * s
        return np.asarray(out, dtype=np.float64)

    def decide(self, raw: dict[str, np.ndarray | None], rule: str, op: str = "eer",
               quality: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Accept/reject decisions. Handles a missing modality (value ``None``) by falling back
        to the available modality with its own development threshold."""
        llr = self.to_llr(raw)
        if not llr:
            raise ValueError("no modality available")
        if len(llr) == 1:
            (m, s), = llr.items()
            return s >= getattr(self.modalities[m].thresholds, op)
        if rule == "sum_floor":
            ok = self.combine(llr, "sum") >= getattr(self.fused_thresholds["sum"], op)
            for m, v in llr.items():
                ok &= v >= self.floors.get(m, -np.inf)
            return ok
        if rule in DECISION_RULES:
            dec = [llr[m] >= getattr(self.modalities[m].thresholds, op) for m in llr]
            return np.logical_and.reduce(dec) if rule == "and" else np.logical_or.reduce(dec)
        return self.combine(llr, rule, quality) >= getattr(self.fused_thresholds[rule], op)
