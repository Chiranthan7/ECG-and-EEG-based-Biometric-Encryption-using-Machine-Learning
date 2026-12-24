"""Open-set biometric verifiers with a common interface.

Every verifier follows the standard biometric protocol:

1. ``fit_background(X, y)`` learns normalisation/projections on *development* subjects
   who are disjoint from everyone enrolled or tested;
2. ``enroll(user, X)`` stores a template from that user's enrollment samples only —
   adding a user never retrains anything (except the closed-set baseline);
3. ``score(attempts, users)`` returns similarity scores (higher = more similar) of each
   probe attempt (a small set of beats or epochs) against each claimed user's template.

Implemented:

``correlation``  Pearson correlation of the attempt's mean vector with the template
                 (signal-averaged beat for ECG waveforms). No learning.
``zscore``       Negative Euclidean distance after z-scoring with development statistics.
``knn``          Negative mean distance to the k nearest enrollment samples (z-scored).
``lda``          Shrinkage LDA projection learned on development subjects, then cosine
                 similarity to the length-normalised template ("LDA + cosine", as in
                 speaker verification). Learns *which directions separate people* from
                 other people, then applies that to new, never-seen users.
``rf``           Closed-set Random Forest (v1 design) trained on the enrolled users'
                 enrollment data; score = mean P(claimed user). Baseline only: it must be
                 retrained whenever a user is added and cannot represent outsiders.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier


class Verifier(ABC):
    name = "base"
    requires_background = True

    def __init__(self) -> None:
        self.templates: dict[str, np.ndarray] = {}
        self._median: np.ndarray | None = None

    # ------------------------------------------------------------------ helpers
    def _impute(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self._median is None:
            return np.nan_to_num(X)
        return np.where(np.isfinite(X), X, self._median)

    def fit_background(self, X: np.ndarray, y: np.ndarray) -> Verifier:
        X = np.asarray(X, dtype=np.float64)
        med = np.nanmedian(X, axis=0)
        self._median = np.where(np.isfinite(med), med, 0.0)
        self._fit(self._impute(X), np.asarray(y))
        return self

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:  # noqa: B027 - optional hook
        pass

    @abstractmethod
    def embed(self, X: np.ndarray) -> np.ndarray: ...

    def enroll(self, user: str, X: np.ndarray) -> None:
        self.templates[user] = self.compute_template(X)

    def compute_template(self, X: np.ndarray) -> np.ndarray:
        """Template from enrollment samples (what the application persists; no raw signal)."""
        if len(X) == 0:
            raise ValueError("no enrollment samples")
        return self._make_template(self.embed(self._impute(X)))

    def without_templates(self) -> Verifier:
        """Shallow copy holding only the background model (for persisting/sharing)."""
        import copy

        v = copy.copy(self)
        v.templates = {}
        return v

    def _make_template(self, E: np.ndarray) -> np.ndarray:
        return E.mean(axis=0)

    def attempt_vectors(self, attempts: Sequence[np.ndarray]) -> np.ndarray:
        return np.stack([self.embed(self._impute(a)).mean(axis=0) for a in attempts])

    @abstractmethod
    def _similarity(self, A: np.ndarray, T: np.ndarray) -> np.ndarray:
        """(n_attempts, d) x (n_users, d) -> (n_attempts, n_users)."""

    def score(self, attempts: Sequence[np.ndarray], users: Sequence[str]) -> np.ndarray:
        missing = [u for u in users if u not in self.templates]
        if missing:
            raise KeyError(f"not enrolled: {missing[:3]}")
        A = self.attempt_vectors(attempts)
        T = np.stack([self.templates[u] for u in users])
        return self._similarity(A, T)


def _zfit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = X.mean(axis=0), X.std(axis=0)
    return mu, np.where(sd > 1e-12, sd, 1.0)


def _pearson(A: np.ndarray, T: np.ndarray) -> np.ndarray:
    a = A - A.mean(axis=1, keepdims=True)
    t = T - T.mean(axis=1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return a @ t.T


class CorrelationVerifier(Verifier):
    name = "correlation"

    def __init__(self, standardize: bool = False):
        super().__init__()
        self.standardize = standardize
        self.mu = self.sd = None

    def _fit(self, X, y):
        if self.standardize:
            self.mu, self.sd = _zfit(X)

    def embed(self, X):
        return (X - self.mu) / self.sd if self.standardize and self.mu is not None else X

    def _similarity(self, A, T):
        return _pearson(A, T)


class ZScoreVerifier(Verifier):
    name = "zscore"

    def _fit(self, X, y):
        self.mu, self.sd = _zfit(X)

    def embed(self, X):
        return (X - self.mu) / self.sd

    def _similarity(self, A, T):
        d = np.sqrt(((A[:, None, :] - T[None, :, :]) ** 2).sum(-1))
        return -d / np.sqrt(A.shape[1])


class KNNVerifier(ZScoreVerifier):
    name = "knn"

    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k

    def _make_template(self, E):
        return E                                   # keep all enrollment samples

    def score(self, attempts, users):
        A = self.attempt_vectors(attempts)
        out = np.empty((len(A), len(users)))
        for j, u in enumerate(users):
            T = self.templates[u]
            d = np.sqrt(((A[:, None, :] - T[None, :, :]) ** 2).sum(-1))
            k = min(self.k, T.shape[0])
            out[:, j] = -np.sort(d, axis=1)[:, :k].mean(axis=1) / np.sqrt(A.shape[1])
        return out

    def _similarity(self, A, T):  # pragma: no cover - score() is overridden
        raise NotImplementedError


class LDAVerifier(Verifier):
    name = "lda"

    def __init__(self, max_components: int = 64):
        super().__init__()
        self.max_components = max_components

    def _fit(self, X, y):
        self.mu, self.sd = _zfit(X)
        Z = (X - self.mu) / self.sd
        n_comp = int(min(self.max_components, len(np.unique(y)) - 1, X.shape[1]))
        if n_comp < 1:
            raise ValueError("LDA needs at least two development subjects")
        self.lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=n_comp).fit(Z, y)
        self.center = self.lda.transform(Z).mean(axis=0)

    def embed(self, X):
        return self.lda.transform((X - self.mu) / self.sd) - self.center

    def _make_template(self, E):
        t = E.mean(axis=0)
        return t / (np.linalg.norm(t) + 1e-12)

    def _similarity(self, A, T):
        a = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
        return a @ T.T


class RandomForestVerifier(Verifier):
    """Closed-set baseline (v1 design). ``enroll`` collects data; the forest is (re)trained lazily."""

    name = "rf"
    requires_background = False

    def __init__(self, n_estimators: int = 300, seed: int = 42):
        super().__init__()
        self.n_estimators, self.seed = n_estimators, seed
        self._data: dict[str, np.ndarray] = {}
        self._model = None

    def embed(self, X):
        return X

    def enroll(self, user, X):
        if len(X) == 0:
            raise ValueError(f"no enrollment samples for {user!r}")
        self._data[user] = self._impute(X)
        self.templates[user] = np.zeros(1)
        self._model = None

    def _train(self):
        users = sorted(self._data)
        X = np.vstack([self._data[u] for u in users])
        y = np.concatenate([[u] * len(self._data[u]) for u in users])
        self._model = RandomForestClassifier(self.n_estimators, random_state=self.seed, n_jobs=-1).fit(X, y)

    def score(self, attempts, users):
        if self._model is None:
            self._train()
        cls = list(self._model.classes_)
        sizes = [len(a) for a in attempts]
        P = self._model.predict_proba(self._impute(np.vstack(attempts)))
        idx = np.cumsum([0, *sizes])
        Pa = np.stack([P[idx[i]: idx[i + 1]].mean(axis=0) for i in range(len(attempts))])
        return np.stack([Pa[:, cls.index(u)] for u in users], axis=1)

    def _similarity(self, A, T):  # pragma: no cover - score() is overridden
        raise NotImplementedError


def make_verifier(name: str, **kwargs) -> Verifier:
    table = {"correlation": lambda: CorrelationVerifier(**kwargs),
             "correlation_z": lambda: CorrelationVerifier(standardize=True),
             "zscore": lambda: ZScoreVerifier(), "knn": lambda: KNNVerifier(**kwargs),
             "lda": lambda: LDAVerifier(**kwargs), "rf": lambda: RandomForestVerifier(**kwargs)}
    if name not in table:
        raise ValueError(f"unknown verifier {name!r}; choose from {sorted(table)}")
    return table[name]()
