"""Per-epoch EEG features.

Feature groups (for the 10-channel montage, 135 values):

``spectral``     log10 relative band power (delta..gamma) per channel and log10 total
                 power per channel (60).
``peaks``        individual alpha frequency (posterior channels), mean aperiodic
                 exponent and offset (3).
``asymmetry``    log alpha power left minus right for 5 homologous pairs (5).
``hjorth``       Hjorth mobility and complexity per channel (20).
``connectivity`` Fisher-z channel correlations (upper triangle, 45).

Spectra use median-averaged Welch estimates, which are robust to short artefacts.
"""

from __future__ import annotations

import numpy as np

from ..signal.eeg import Epochs
from ..synthetic_eeg import montage
from ..synthetic_eeg.spectral import BANDS, fit_aperiodic, peak_frequency, psd

GROUPS = ("spectral", "peaks", "asymmetry", "hjorth", "connectivity")


def _hjorth(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = x.var(axis=-1), d1.var(axis=-1), d2.var(axis=-1)
    mob = np.sqrt(v1 / np.maximum(v0, 1e-12))
    comp = np.sqrt(v2 / np.maximum(v1, 1e-12)) / np.maximum(mob, 1e-12)
    return mob, comp


def feature_names(ch_names: list[str], groups: tuple[str, ...] = GROUPS) -> list[str]:
    names: list[str] = []
    if "spectral" in groups:
        names += [f"relpow_{b}_{c}" for c in ch_names for b in BANDS] + [f"logpow_{c}" for c in ch_names]
    if "peaks" in groups:
        names += ["iaf", "aperiodic_exponent", "aperiodic_offset"]
    if "asymmetry" in groups:
        names += [f"alpha_asym_{a}_{b}" for a, b in montage.HEMISPHERE_PAIRS if a in ch_names and b in ch_names]
    if "hjorth" in groups:
        names += [f"hjorth_{k}_{c}" for c in ch_names for k in ("mob", "comp")]
    if "connectivity" in groups:
        names += [f"corr_{ch_names[i]}_{ch_names[j]}" for i in range(len(ch_names)) for j in range(i + 1, len(ch_names))]
    return names


def extract(ep: Epochs, groups: tuple[str, ...] = GROUPS) -> np.ndarray:
    """Feature matrix (n_epochs, d)."""
    if len(ep) == 0:
        return np.zeros((0, len(feature_names(ep.ch_names, groups))))
    ch = ep.ch_names
    post = [ch.index(c) for c in ("P3", "P4", "O1", "O2") if c in ch] or list(range(len(ch)))
    f, p = psd(ep.data, ep.fs)                         # (E, C, F)
    rows = []
    iu = np.triu_indices(len(ch), 1)
    for e in range(len(ep)):
        pe = p[e]
        parts = []
        tot = pe[:, (f >= 1) & (f < 45)].sum(axis=1)
        if "spectral" in groups:
            rel = np.stack([pe[:, (f >= lo) & (f < hi)].sum(axis=1) / np.maximum(tot, 1e-12)
                            for lo, hi in BANDS.values()], axis=1)
            parts += [np.log10(np.maximum(rel, 1e-6)).ravel(), np.log10(np.maximum(tot, 1e-6))]
        if "peaks" in groups:
            off, chi = fit_aperiodic(f, pe)
            parts.append(np.array([peak_frequency(f, pe[post].mean(axis=0, keepdims=True))[0], chi.mean(), off.mean()]))
        if "asymmetry" in groups:
            a = pe[:, (f >= 8) & (f < 13)].sum(axis=1)
            parts.append(np.array([np.log10(a[ch.index(l_)] / a[ch.index(r_)]) for l_, r_ in montage.HEMISPHERE_PAIRS
                                   if l_ in ch and r_ in ch]))
        if "hjorth" in groups:
            mob, comp = _hjorth(ep.data[e])
            parts.append(np.stack([mob, comp], axis=1).ravel())
        if "connectivity" in groups:
            r = np.corrcoef(ep.data[e])[iu]
            parts.append(np.arctanh(np.clip(r, -0.999, 0.999)))
        rows.append(np.concatenate(parts))
    return np.asarray(rows)
