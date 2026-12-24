"""Shared fixtures. Tests run offline: they use the 5 bundled ECG-ID persons
(data/ECG_EEG_DATASET.zip), a synthetic ECG with known R-peaks, the synthetic EEG
generator and the committed demo artifacts."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def bundled_ecg_root(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("ecg")
    with zipfile.ZipFile(ROOT / "data" / "ECG_EEG_DATASET.zip") as z:
        z.extractall(out)
    return out / "ECG_EEG_DATASET"


def make_ecg(fs: float = 500.0, seconds: float = 20.0, hr_bpm: float = 72.0, noise_mv: float = 0.0,
             gain: float = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic lead-I ECG (sum of Gaussian P, Q, R, S, T waves) and its true R-peak indices."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    rr = 60.0 / hr_bpm
    r_times = np.arange(0.6, seconds - 0.6, rr) + rng.normal(0, 0.01, len(np.arange(0.6, seconds - 0.6, rr)))
    waves = [(-0.20, 0.025, 0.12), (-0.03, 0.010, -0.10), (0.0, 0.010, 1.0), (0.03, 0.010, -0.25), (0.28, 0.045, 0.30)]
    x = np.zeros(n)
    for rt in r_times:
        for dt, w, a in waves:
            x += a * np.exp(-((t - rt - dt) ** 2) / (2 * w**2))
    x = gain * x + 0.05 * np.sin(2 * np.pi * 0.25 * t) + noise_mv * rng.standard_normal(n)
    return x, np.round(r_times * fs).astype(int)


@pytest.fixture
def synthetic_ecg():
    return make_ecg


@pytest.fixture(scope="session")
def artifacts_path() -> Path:
    p = ROOT / "artifacts" / "ecgauth_artifacts.joblib"
    if not p.exists():
        pytest.skip("artifacts not built")
    return p


@pytest.fixture(scope="session")
def demo_dir() -> Path:
    return ROOT / "demo_samples"
