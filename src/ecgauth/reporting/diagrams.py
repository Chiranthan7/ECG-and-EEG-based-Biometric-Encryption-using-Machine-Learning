"""System architecture diagram (``python -m ecgauth.reporting.diagrams``). A drawing, not data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, MUTED = "#191919", "#666666"
FILL = {"real": ("#e8f0fc", "#257de0"), "synthetic": ("#fff3e0", "#d28e05"), "proc": ("#f2f2f2", "#8a8a8a"),
        "model": ("#ece8fc", "#6a4ce2"), "sec": ("#fde8e8", "#c62828"), "app": ("#e5f3e7", "#008a17")}


def _box(ax, x, y, w, h, title, body, kind):
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.08", fc=fc, ec=ec, lw=1.5))
    ax.text(x + 0.12, y + h - 0.16, title, fontsize=9.6, fontweight="bold", color=INK, va="top")
    ax.text(x + 0.12, y + h - 0.47, body, fontsize=8.1, color=INK, va="top", linespacing=1.35)


def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.2, "mutation_scale": 12})


def draw(out: str | Path = "docs/figures/architecture.png") -> Path:
    fig, ax = plt.subplots(figsize=(15, 8.4))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    ax.text(0.1, 8.15, "ecgauth v2.1: multimodal ECG + EEG verification research pipeline", fontsize=14, fontweight="bold", color=INK)
    # sources
    _box(ax, 0.1, 5.75, 3.3, 1.95, "Real ECG: PhysioNet ECG-ID",
         "90 persons, 310 lead-I records, 20 s, 500 Hz\n124 recording days (20 persons multi-day)\nAWS open-data mirror, SHA-256 verified", "real")
    _box(ax, 0.1, 3.4, 3.3, 1.95, "Real EEG reference: eegmmidb",
         "S001-S030: 60 resting recordings (R01/R02),\n10 channels -> summary statistics only\n-> calibration of the generator\nS031-S060 held out -> realism validation", "real")
    _box(ax, 0.1, 0.9, 3.3, 2.1, "Synthetic EEG generator",
         "1/f + Gaussian rhythm peaks, correlated\nchannels, session drift, blinks / EMG / pops\nidentity strength lambda: A 0, B .25,\nC .5, D 1 (= real between-subject spread)", "synthetic")
    _arrow(ax, 1.75, 3.4, 1.75, 3.0)
    # processing
    _box(ax, 3.9, 5.75, 3.4, 1.95, "ECG processing",
         "notch 50 Hz, 0.5-40 Hz band-pass\nPan-Tompkins-style R-peaks (99.2% sens.)\nflat / artefact masks, beat QC\nwaveform | fiducial | spectral | legacy", "proc")
    _box(ax, 3.9, 0.9, 3.4, 2.1, "EEG processing",
         "notch, 1-45 Hz band-pass, 4-s epochs\nrobust artefact flag (6 x MAD)\n135 features: band power, IAF, 1/f,\nasymmetry, Hjorth, connectivity", "proc")
    _arrow(ax, 3.4, 6.7, 3.9, 6.7)
    _arrow(ax, 3.4, 1.95, 3.9, 1.95)
    # chimeric pairing
    ax.text(5.6, 4.55, "Track C: chimeric pairing\n(ECG person <-> synthetic subject, random\nper repetition; one independent EEG\nsession per ECG recording)", ha="center", fontsize=8.3,
            color=MUTED, style="italic")
    # models
    _box(ax, 7.8, 3.3, 3.5, 4.4, "Open-set verification",
         "background on dev_fit subjects only\nLDA + cosine | z-score | kNN | correlation\n(closed-set RF = v1 baseline)\n\nlogistic calibration -> LLR (dev_cal)\n\nfusion:  feature-level (concat + LDA)\n             score: sum | learned | quality | adaptive\n             decision: AND | OR | sum + floor\nthresholds fixed on dev (EER, FAR<=1%)\n\nattempt = 5 beats and/or one epoch\nsession = majority of attempts", "model")
    _arrow(ax, 7.3, 6.7, 7.8, 6.2)
    _arrow(ax, 7.3, 1.95, 7.8, 3.9)
    # evaluation
    _box(ax, 11.8, 5.15, 3.1, 2.55, "Evaluation (Tracks A/B/C/D)",
         "10 splits x 5 seeds\ndev_fit | dev_cal | dev_unknown |\nenrolled | never-enrolled\nFAR, FRR, EER, person bootstrap,\ncorrected repeated-split t-test,\nrobustness, attacks, controls", "model")
    _arrow(ax, 11.3, 6.3, 11.8, 6.3)
    # security + app
    _box(ax, 11.8, 2.1, 3.1, 2.6, "Security",
         "duplicate check (not liveness)\nAES-256-GCM vault + sealed templates\nscrypt/keyfile KEK, user-bound AAD\n= biometric-gated key RELEASE\n(not key derivation)", "sec")
    _box(ax, 7.8, 0.9, 3.5, 2.0, "Application (local)",
         "Gradio UI -> AuthService\nenroll / verify (ECG | EEG | fusion)\ntemplates sealed (AES-GCM), no raw signals\nartifacts trained on disjoint persons", "app")
    _arrow(ax, 9.55, 3.3, 9.55, 2.9)
    _arrow(ax, 11.3, 1.9, 11.8, 2.6)
    ax.text(0.1, 0.35, "Blue: real data   Orange: synthetic data   Track A = real ECG,  Track B = synthetic EEG,  Track C = real ECG + "
            "synthetic EEG (chimeric),  Track D = real paired ECG + EEG (one session)", fontsize=8.5, color=MUTED)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(draw())
