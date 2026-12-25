"""Figures generated from experiment outputs and real/synthetic signals (``ecgauth figures``).

Every plotted number comes from ``experiments/results/*.json`` or is computed here from
the ECG-ID recordings and the synthetic EEG generator; nothing is illustrative.
Colours follow one fixed categorical order so a method keeps its colour in every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..utils.io import read_json  # noqa: E402
from ..utils.logging import get_logger  # noqa: E402

log = get_logger(__name__)

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#8a6d3b", "#4d4d4d"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
METHODS = ["ecg_only", "eeg_only", "feature_level", "score_sum", "score_weighted", "score_quality", "decision_and", "decision_or",
           "score_adaptive", "decision_sum_floor"]
METHOD_LABEL = {"ecg_only": "ECG only", "eeg_only": "EEG only", "feature_level": "Feature-level", "score_sum": "Score sum",
                "score_weighted": "Score weighted", "score_quality": "Score quality-weighted", "decision_and": "Decision AND",
                "decision_or": "Decision OR", "feature_level_eeg_permuted": "Feature-level, EEG permuted",
                "score_adaptive": "Score adaptive (quality-dependent)", "decision_sum_floor": "Sum + per-modality floor"}
METHOD_COLOR = dict(zip(METHODS, PALETTE, strict=True))
VERIFIERS = ["correlation", "zscore", "knn", "lda", "rf"]
VER_COLOR = dict(zip(VERIFIERS, PALETTE, strict=False))
SCEN_LABEL = {"A": "A · no identity", "B": "B · weak", "C": "C · moderate", "D": "D · strong"}


def _style():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.titlesize": 10.5,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": MUTED,
                         "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "legend.frameon": False, "lines.linewidth": 2.0})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("figure %s", name)


def _m(row, key):
    v = row.get(key)
    if isinstance(v, dict):
        return v["mean"], v["ci95"][0], v["ci95"][1]
    return (np.nan, np.nan, np.nan)


def _err(mean, lo, hi):
    """Error-bar half-widths; intervals of rates are clipped to [0, 1]."""
    lo = max(lo, 0.0) if np.isfinite(lo) else lo
    hi = min(hi, 1.0) if np.isfinite(hi) else hi
    return np.array([[max(mean - lo, 0) if np.isfinite(lo) else 0], [max(hi - mean, 0) if np.isfinite(hi) else 0]])


# ---------------------------------------------------------------------------- signals
def fig_ecg_pipeline(ecgid_root: str | Path, out: Path):
    from ..data.ecgid import load_r_annotations, load_signal, scan
    from ..signal import ecg

    recs = {f"{r.person_id}/{r.record}": r for r in scan(ecgid_root).records}
    r = recs["Person_13/rec_2"] if "Person_13/rec_2" in recs else next(iter(recs.values()))
    raw = load_signal(r)
    x, beats = ecg.process_record(raw, r.fs)
    t = np.arange(len(raw)) / r.fs
    fig = plt.figure(figsize=(11, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[2.2, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, raw - np.median(raw), color=MUTED, lw=0.8, label="raw lead I")
    ax.plot(t, x - 1.2, color=PALETTE[0], lw=1.0, label="filtered (notch, 0.5-40 Hz)")
    ok = beats.r_index[beats.accepted]
    bad = beats.r_index[~beats.accepted]
    ax.plot(ok / r.fs, x[ok] - 1.2, "o", ms=6, mfc="none", mec=TEXT, mew=1.3, label="R-peak, beat accepted")
    ax.plot(bad / r.fs, x[bad] - 1.2, "x", ms=7, color=PALETTE[7], mew=1.6, label="R-peak, beat rejected (quality)")
    ann = load_r_annotations(r)
    ax.plot(ann / r.fs, np.full(len(ann), ax.get_ylim()[1] * 0.9), "|", color=PALETTE[1], ms=10, mew=1.5,
            label="ECG-ID annotation (N)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mV (offset for clarity)")
    ax.set_title(f"ECG-ID {r.person_id} {r.record}: preprocessing, R-peak detection and beat quality control")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8.5)
    tb = (np.arange(beats.waves.shape[1]) - beats.pre) / r.fs * 1000
    ax2 = fig.add_subplot(gs[1, 0])
    for w in beats.waves[beats.accepted]:
        ax2.plot(tb, w, color=PALETTE[0], alpha=0.25, lw=0.8)
    ax2.plot(tb, np.median(beats.waves[beats.accepted], 0), color=TEXT, lw=2, label="median beat")
    ax2.set_xlabel("ms from R-peak")
    ax2.set_ylabel("mV")
    ax2.set_title(f"{int(beats.accepted.sum())} accepted beats (0.25 s before, 0.45 s after R)")
    ax2.legend(loc="upper left")
    # waveform representation used by the selected verifier
    from ..features.ecg import waveform_features

    W = waveform_features(beats.good)
    ax3 = fig.add_subplot(gs[1, 1:])
    ax3.plot(np.arange(W.shape[1]) * 10 - 250, W.T, color=PALETTE[6], alpha=0.25, lw=0.8)
    ax3.set_xlabel("ms from R-peak (100 Hz)")
    ax3.set_ylabel("z-score")
    ax3.set_title("Waveform features: z-normalised, 70 samples")
    fig.tight_layout()
    _save(fig, out, "ecg_pipeline.png")


def fig_synthetic_eeg(out: Path):
    from ..synthetic_eeg.generator import GeneratorConfig, SyntheticEEGGenerator

    gen = SyntheticEEGGenerator(GeneratorConfig.scenario("C", duration_s=40, blink_rate_per_min=8, emg_rate_per_min=4), 7)
    rec = gen.generate_recording(3, 0)
    # show the 12-s window that contains the most distinct artefact types (all are ground-truth events)
    starts = np.arange(0, rec.duration_s - 12 + 1e-9, 1.0)
    best = max(starts, key=lambda a: (len({e["type"] for e in rec.events if a <= e["t"] <= a + 11.5}),
                                      sum(a <= e["t"] <= a + 11.5 for e in rec.events)))
    seg = slice(int(best * rec.fs), int((best + 12) * rec.fs))
    t = np.arange(rec.data.shape[1])[seg] / rec.fs
    fig, ax = plt.subplots(figsize=(11, 5.2))
    off = 120
    for i, ch in enumerate(rec.ch_names):
        ax.plot(t, rec.data[i, seg] - i * off, color=PALETTE[0], lw=0.7)
        ax.text(t[0] - 0.2, -i * off, ch, ha="right", va="center", color=TEXT, fontsize=9)
    colors = {"blink": PALETTE[1], "emg": PALETTE[2], "pop": PALETTE[7]}
    shown = set()
    for e in rec.events:
        if t[0] <= e["t"] <= t[-1]:
            ax.axvspan(e["t"] - 0.15, e["t"] + e.get("dur_s", 0.3), color=colors[e["type"]], alpha=0.15,
                       label=None if e["type"] in shown else f"{e['type']} artefact (ground truth)")
            shown.add(e["type"])
    ax.set_yticks([])
    ax.set_xlabel("time (s)")
    ax.set_xlim(t[0] - 0.5, t[-1])
    ax.set_title("Synthetic EEG (scenario C, 10 channels, 160 Hz, channel spacing 120 µV): rhythms and simulated artefacts "
                 "(artefact rates raised for illustration)")
    ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    ax.text(0.0, -0.08, "Simulated signal - not human EEG", transform=ax.transAxes, color=MUTED, fontsize=8.5)
    _save(fig, out, "synthetic_eeg_waveforms.png")


def fig_eeg_validation(validation: dict, out: Path):
    sc = validation["scenarios"]
    rc = validation["reference_comparison"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axes[0]
    from ..synthetic_eeg.generator import reference_stats

    ref = reference_stats()["psd"]
    rf = np.array(ref["freqs"])
    ax.fill_between(rf, 10 ** np.array(ref["log10_q25"]), 10 ** np.array(ref["log10_q75"]), color=MUTED, alpha=0.2,
                    label="real EEG (eegmmidb), IQR")
    ax.plot(rf, 10 ** np.array(ref["log10_median"]), color=TEXT, lw=2, label="real EEG, median")
    for i, s in enumerate(("A", "D")):
        ax.plot(sc[s]["freqs"], 10 ** np.array(sc[s]["log_psd_median"]), color=PALETTE[i], lw=1.6, ls="--" if i else "-",
                label=f"synthetic, scenario {s}")
    ax.set_yscale("log")
    ax.set_xlim(1, 45)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz), channel mean")
    ax.set_title(f"Spectrum vs real reference (log10 RMSE {rc['psd_log10_rmse_1_40Hz']:.2f})")
    ax.legend(fontsize=8)
    ax = axes[1]
    d = np.array(rc["distance_by_pair"])
    ax.scatter(d, rc["corr_reference_by_pair"], s=18, color=TEXT, label="real EEG")
    ax.scatter(d, sc["A"]["corr_by_pair"], s=18, color=PALETTE[0], marker="^", label="synthetic")
    ax.set_xlabel("inter-electrode distance (head radius)")
    ax.set_ylabel("channel correlation (1-40 Hz)")
    ax.set_title(f"Volume conduction (MAE {rc['corr_mae']:.2f})")
    ax.legend(fontsize=8)
    ax = axes[2]
    names = list(sc)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [sc[s]["icc_median"] for s in names], 0.38, color=PALETTE[6], label="median feature ICC")
    ax.bar(x + 0.2, [sc[s]["reidentification_accuracy"] for s in names], 0.38, color=PALETTE[2],
           label="cross-session re-identification")
    ax.axhline(sc[names[0]]["chance"], color=PALETTE[7], lw=1.2, ls=":", label="chance (1/30)")
    ax.set_xticks(x, [SCEN_LABEL[s] for s in names], rotation=15)
    ax.set_ylim(0, 1)
    ax.set_title("Identity information by scenario")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, out, "synthetic_eeg_validation.png")


def fig_eeg_subjects(out: Path):
    from ..synthetic_eeg.calibration import _clean
    from ..synthetic_eeg.generator import GeneratorConfig, SyntheticEEGGenerator
    from ..synthetic_eeg.spectral import psd

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, sc in zip(axes, ("A", "D"), strict=True):
        g = SyntheticEEGGenerator(GeneratorConfig.scenario(sc, artefact_scale=0.0), 4)
        for s in range(3):
            for ses in range(3):
                r = g.generate_recording(s, ses)
                f, p = psd(_clean(r.data.astype(float), r.fs, 50.0)[[8, 9]], r.fs)
                ax.plot(f, p.mean(0), color=PALETTE[s], lw=1.3, alpha=0.9, label=f"subject {s + 1}" if ses == 0 else None)
        ax.set_yscale("log")
        ax.set_xlim(2, 30)
        ax.set_xlabel("frequency (Hz)")
        ax.set_title(f"Scenario {SCEN_LABEL[sc]}: 3 subjects x 3 sessions (O1/O2)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("PSD (µV²/Hz)")
    fig.tight_layout()
    _save(fig, out, "synthetic_eeg_subjects_sessions.png")


# ---------------------------------------------------------------------------- results
def fig_ecg_grid(r: dict, out: Path):
    e1 = r["E1_ecg"]
    rows = e1["grid"]
    fsets = list(dict.fromkeys(x["feature_set"] for x in rows))
    vers = VERIFIERS
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, key, title in ((axes[0], "eer_enr", "vs enrolled impostors"), (axes[1], "eer_unk", "vs never-enrolled impostors")):
        for j, v in enumerate(vers):
            for i, fs in enumerate(fsets):
                row = next((x for x in rows if x["feature_set"] == fs and x["verifier"] == v), None)
                if row is None:
                    continue
                m, lo, hi = _m(row, key)
                ax.errorbar(i + (j - 2) * 0.13, m, yerr=_err(m, lo, hi), fmt="o", ms=6, color=VER_COLOR[v], capsize=2,
                            label=v if i == 0 or (v == "correlation") else None)
        ax.set_xticks(range(len(fsets)), fsets, rotation=20)
        ax.set_title(f"ECG EER {title}")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("EER (mean over 10 splits, 95% CI)")
    h, lab = axes[0].get_legend_handles_labels()
    uniq = dict(zip(lab, h, strict=True))
    axes[1].legend(uniq.values(), uniq.keys(), title="verifier", loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
    fc = e1["selection"]["final_config"]
    fig.suptitle(f"Track A (real ECG, ECG-ID, 90 persons). Dev-selected: {fc['feature_set']} + {fc['verifier']}",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "ecg_verifier_comparison.png")


def fig_ecg_extra(r: dict, out: Path):
    e1 = r["E1_ecg"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ks = sorted(e1["k_sweep"], key=lambda x: x["k_beats"])
    for key, col, lab in (("eer_enr", PALETTE[0], "enrolled impostors"), ("eer_unk", PALETTE[1], "never-enrolled")):
        mm = [_m(x, key) for x in ks]
        ax.errorbar([x["k_beats"] for x in ks], [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]),
                    marker="o", color=col, capsize=3, label=lab)
    ax.set_xlabel("beats per attempt (about 0.8 s each)")
    ax.set_ylabel("EER")
    ax.set_title("Error falls from 1 to 3 beats, then plateaus")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax = axes[1]
    g = e1.get("gallery_size", [])
    labels = ["8", "16", "all"]
    fc = e1["selection"]["final_config"]
    for j, v in enumerate((fc["verifier"], "rf")):
        mm = [_m(next((x for x in g if x["gallery_label"] == L and x["verifier"] == v), {}), "eer_unk") for L in labels]
        ax.errorbar(np.arange(3) + (j - 0.5) * 0.12, [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]), marker="o",
                    color=VER_COLOR[v], capsize=3,
                    label=f"{v} (open-set)" if v != "rf" else "rf (closed-set, v1 design)")
    ax.set_xticks(range(3), ["8 users", "16 users", "all (~34)"])
    ax.set_ylabel("EER vs never-enrolled")
    ax.set_title("Pooled EER rises with gallery size; RF worse at every size")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.5)
    ax = axes[2]
    pu = np.array(list(e1["per_user"]["eer_by_user"].values()))
    ax.hist(pu, bins=np.linspace(0, max(0.5, pu.max()), 26), color=PALETTE[0], edgecolor="white")
    ax.axvline(np.median(pu), color=TEXT, ls="--", lw=1.2)
    ax.text(np.median(pu), ax.get_ylim()[1] * 0.92, f" median {np.median(pu):.3f}", color=TEXT, fontsize=9)
    ax.set_xlabel("per-user EER (mean over splits)")
    ax.set_ylabel("users")
    ax.set_title("Errors concentrate in few users")
    fig.tight_layout()
    _save(fig, out, "ecg_attempt_gallery_users.png")


def fig_eeg_results(r: dict, out: Path):
    e2 = r["E2_eeg"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    ax = axes[0]
    scen = ["A", "B", "C", "D"]
    for j, v in enumerate(["zscore", "knn", "lda"]):
        mm = [_m(next((x for x in e2["grid"] if x["scenario"] == s and x["verifier"] == v), {}), "eer_unk") for s in scen]
        ax.errorbar(np.arange(4) + (j - 1) * 0.12, [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]), marker="o",
                    capsize=3, color=VER_COLOR[v], label=v)
    ax.axhline(0.5, color=PALETTE[7], ls=":", lw=1.2, label="chance")
    ax.set_xticks(range(4), [SCEN_LABEL[s] for s in scen])
    ax.set_ylabel("EER vs never-enrolled (95% CI)")
    ax.set_title("Track B: synthetic EEG verification vs identity strength")
    ax.set_ylim(0, 0.6)
    ax.legend(fontsize=8.5)
    ax = axes[1]
    ab = e2["feature_group_ablation"]
    groups = list(dict.fromkeys(x["group"] for x in ab))
    for j, s in enumerate(sorted({x["scenario"] for x in ab})):
        mm = [_m(next(x for x in ab if x["scenario"] == s and x["group"] == g), "eer_unk") for g in groups]
        ax.bar(np.arange(len(groups)) + (j - 0.5) * 0.38, [m[0] for m in mm], 0.36, yerr=np.hstack([_err(*m) for m in mm]),
               color=PALETTE[2 + j * 4], capsize=2, label=f"scenario {s}")
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel("EER (LDA, single feature group)")
    ax.set_title("EEG feature-group ablation")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    _save(fig, out, "eeg_verification.png")


def fig_fusion(r: dict, out: Path):
    e3 = r["E3_fusion"]
    rows = e3["table"]
    scen = [s for s in ("A", "B", "C", "D") if any(x["scenario"] == s for x in rows)]
    fig, axes = plt.subplots(1, len(scen), figsize=(3.3 * len(scen), 4.3), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), scen, strict=True):
        for i, m in enumerate(METHODS):
            row = next((x for x in rows if x["scenario"] == s and x["method"] == m), None)
            if row is None:
                continue
            key = "far_unk@eer" if m.startswith("decision") else "eer_unk"
            mean, lo, hi = _m(row, key)
            if m.startswith("decision"):
                frr = _m(row, "frr@eer")[0]
                mean = (mean + frr) / 2          # half total error at the dev threshold for decision rules
                lo = hi = np.nan
            ax.barh(i, mean, xerr=_err(mean, lo, hi), color=METHOD_COLOR[m], capsize=2, height=0.7)
            right = max(mean, min(hi, 1.0)) if np.isfinite(hi) else mean
            ax.text(right + 0.006, i, f"{mean:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(range(len(METHODS)), [METHOD_LABEL[m] for m in METHODS])
        ax.invert_yaxis()
        ax.set_title(f"Scenario {SCEN_LABEL[s]}")
        ax.set_xlabel("EER vs never-enrolled")
        ax.set_xlim(0, 0.55 if s == "A" else max(0.3, ax.get_xlim()[1]))
    fig.suptitle("Track C (real ECG + synthetic EEG, chimeric, independent EEG sessions): does fusion help?  Decision rules: half total error "
                 "(FAR+FRR)/2 at the development threshold", x=0.01, ha="left", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "fusion_comparison.png")
    # weights
    w = e3["weights"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    sc = [x["scenario"] for x in w]
    ax.bar(np.arange(len(sc)) - 0.18, [_m(x, "w_ecg")[0] for x in w], 0.34, color=METHOD_COLOR["ecg_only"], label="ECG weight")
    ax.bar(np.arange(len(sc)) + 0.18, [_m(x, "w_eeg")[0] for x in w], 0.34, color=METHOD_COLOR["eeg_only"], label="EEG weight")
    ax.set_xticks(range(len(sc)), [SCEN_LABEL[s] for s in sc], rotation=10)
    ax.set_ylabel("learned fusion weight (sum = 2)")
    ax.set_title("Learned weights follow EEG informativeness")
    ax.legend()
    _save(fig, out, "fusion_weights.png")


def fig_robustness(r: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    ax = axes[0]
    t4 = r["E4_ecg_robustness"]["table"]
    noise = sorted([x for x in t4 if x["degradation"] == "noise"], key=lambda x: -x["level"])
    clean = next(x for x in t4 if x["degradation"] == "none")
    xs = ["clean"] + [f"{x['level']:g} dB" for x in noise]
    for key, col, lab in (("frr@eer", PALETTE[0], "FRR (genuine rejected)"), ("far_unk@eer", PALETTE[1], "FAR (never-enrolled)")):
        mm = [_m(clean, key)] + [_m(x, key) for x in noise]
        ax.errorbar(range(len(xs)), [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]), marker="o", capsize=3, color=col, label=lab)
    ax.set_xticks(range(len(xs)), xs)
    ax.set_xlabel("ECG probe SNR (white noise)")
    ax.set_ylabel("rate at the development threshold")
    ax.set_title("ECG robustness: noise")
    ax.legend(fontsize=8.5, loc="upper left")
    other = [x for x in t4 if x["degradation"] in ("gain", "wander", "mains")]
    if other:
        txt = "\n".join(f"{x['degradation']} {x['level']:g}: FRR {_m(x, 'frr@eer')[0]:.3f}, FAR {_m(x, 'far_unk@eer')[0]:.3f}"
                        for x in other)
        ax.text(0.0, -0.24, "Other degradations (at the development threshold):\n" + txt, transform=ax.transAxes,
                va="top", fontsize=7.5, color=TEXT)
    ax = axes[1]
    t5 = r["E5_eeg_robustness"]["table"]
    for j, knob in enumerate(("noise_scale", "artefact_scale")):
        rows = sorted([x for x in t5 if x["knob"] == knob], key=lambda x: x["level"])
        mm = [_m(x, "eer_unk") for x in rows]
        ax.errorbar([x["level"] for x in rows], [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]), marker="o",
                    capsize=3, color=PALETTE[2 + j * 4], label=knob.replace("_", " ") + " x")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("degradation factor on EEG probes")
    ax.set_ylabel("EER vs never-enrolled")
    ax.set_title(f"EEG robustness (scenario {r['E5_eeg_robustness']['scenario']})")
    ax.legend(fontsize=8.5)
    ax = axes[2]
    t6 = r["E6_fusion_robustness"]["table"]
    conds = ["clean", "ecg_noisy", "eeg_noisy", "both_noisy"]
    meths = ["ecg_only", "eeg_only", "score_sum", "score_weighted", "score_quality"]
    for j, m in enumerate(meths):
        vals = [_m(next((x for x in t6 if x["condition"] == c and x["method"] == m), {}), "eer_unk")[0] for c in conds]
        ax.bar(np.arange(4) + (j - 2) * 0.16, vals, 0.15, color=METHOD_COLOR[m], label=METHOD_LABEL[m])
    ax.set_xticks(range(4), ["clean", "ECG noisy\n(10 dB)", "EEG noisy\n(x8)", "both noisy"])
    ax.set_ylabel("EER vs never-enrolled")
    ax.set_title("Fusion when one modality degrades")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    _save(fig, out, "robustness.png")


def fig_attacks(r: dict, out: Path):
    t = r["E7_attacks"]["table"]
    scen = sorted({x["scenario"] for x in t})
    attacks = ["zero_effort", "stolen_eeg", "stolen_ecg", "both_stolen"]
    systems = [("ecg_only_eer", "ECG only", METHOD_COLOR["ecg_only"]), ("eeg_only_eer", "EEG only", METHOD_COLOR["eeg_only"]),
               ("sum_eer", "Score sum", METHOD_COLOR["score_sum"]), ("weighted_eer", "Score weighted", METHOD_COLOR["score_weighted"]),
               ("and_eer", "Decision AND", METHOD_COLOR["decision_and"]), ("or_eer", "Decision OR", METHOD_COLOR["decision_or"]),
               ("sum_floor_eer", "Sum + floor", METHOD_COLOR["decision_sum_floor"])]
    fig, axes = plt.subplots(1, len(scen), figsize=(6.4 * len(scen), 4.0), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), scen, strict=True):
        for j, (key, lab, col) in enumerate(systems):
            vals = [_m(next(x for x in t if x["scenario"] == s and x["attack"] == a), key)[0] for a in attacks]
            ax.bar(np.arange(4) + (j - 3) * 0.12, vals, 0.11, color=col, label=lab)
        ax.set_xticks(range(4), ["zero effort", "stolen EEG\n(+attacker ECG)", "stolen ECG\n(+attacker EEG)", "both stolen\n(replay)"])
        ax.set_title(f"Scenario {SCEN_LABEL[s]}: attack acceptance at dev threshold")
        ax.set_ylim(0, 1.05)
    np.atleast_1d(axes)[0].set_ylabel("share of attack attempts accepted")
    np.atleast_1d(axes)[-1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, out, "cross_modal_attacks.png")


def fig_roc(ecgid_root: str | Path, results: dict, out: Path):
    """ROC/DET curves and score distributions for one representative split (scenario C)."""
    from ..evaluation.metrics import roc
    from ..experiments.data import build_ecg_corpus, build_eeg_corpus
    from ..experiments.pipeline import evaluate_fusion, fusion_inputs, run_ecg, run_eeg
    from ..experiments.protocol import ProtocolBuilder, make_splits

    fc = results["E1_ecg"]["selection"]["final_config"]
    corpus = build_ecg_corpus(ecgid_root, tuple(fc["feature_set"].split("+")))
    eeg = build_eeg_corpus("C", 0, n_subjects=90)
    b = ProtocolBuilder(corpus, 5, eeg, pairing_seed=0)
    sp = make_splits(b.records_per_person(), 1, 0)[0]
    runs = {"ecg": run_ecg(b, sp, fc["verifier"], fc["feature_set"]), "eeg": run_eeg(b, sp, results["E2_eeg"]["final_verifier"])}
    _, fm = evaluate_fusion(runs)
    g, _, _ = fusion_inputs(runs, "eval", "genuine")
    i, _, _ = fusion_inputs(runs, "eval", "unknown_impostor")
    lg, li = fm.to_llr(g), fm.to_llr(i)
    curves = {"ecg_only": (lg["ecg"], li["ecg"]), "eeg_only": (lg["eeg"], li["eeg"]),
              "score_sum": (fm.combine(lg, "sum"), fm.combine(li, "sum"))}
    from scipy.stats import norm

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for m, (gg, ii) in curves.items():
        _, far, frr = roc(gg, ii)
        keep = (far > 0) & (frr > 0) & (far < 1) & (frr < 1)
        axes[0].plot(norm.ppf(far[keep]), norm.ppf(frr[keep]), color=METHOD_COLOR[m], label=METHOD_LABEL[m])
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    axes[0].set_xticks(norm.ppf(ticks), [f"{t:g}" for t in ticks])
    axes[0].set_yticks(norm.ppf(ticks), [f"{t:g}" for t in ticks])
    axes[0].set_xlabel("FAR (never-enrolled impostors)")
    axes[0].set_ylabel("FRR")
    axes[0].set_title("DET curves, split 0, scenario C")
    axes[0].legend(fontsize=8.5)
    for ax, m in zip(axes[1:], ("ecg_only", "score_sum"), strict=True):
        gg, ii = curves[m]
        bins = np.linspace(min(ii.min(), gg.min()), max(ii.max(), gg.max()), 50)
        ax.hist(ii, bins=bins, color=MUTED, alpha=0.6, density=True, label=f"never-enrolled impostor (n={len(ii)})")
        ax.hist(gg, bins=bins, color=METHOD_COLOR[m], alpha=0.75, density=True, label=f"genuine (n={len(gg)})")
        thr = fm.modalities["ecg"].thresholds.eer if m == "ecg_only" else fm.fused_thresholds["sum"].eer
        ax.axvline(thr, color=TEXT, ls="--", lw=1.2, label="dev threshold")
        ax.set_xlabel("calibrated LLR")
        ax.set_title(f"Score distributions: {METHOD_LABEL[m]}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out, "det_and_scores.png")


def make_all(results_dir: str | Path = "experiments/results", out_dir: str | Path = "docs/figures",
             ecgid_root: str | Path = "data/raw/ecgiddb"):
    _style()
    rd, out = Path(results_dir), Path(out_dir)
    r = read_json(rd / "results.json")
    if Path(ecgid_root).exists():
        fig_ecg_pipeline(ecgid_root, out)
        fig_roc(ecgid_root, r, out)
    fig_synthetic_eeg(out)
    fig_eeg_subjects(out)
    if (rd / "eeg_validation.json").exists():
        fig_eeg_validation(read_json(rd / "eeg_validation.json"), out)
    fig_ecg_grid(r, out)
    fig_ecg_extra(r, out)
    if "E2_eeg" in r:
        fig_eeg_results(r, out)
    if "E3_fusion" in r:
        fig_fusion(r, out)
    if all(k in r for k in ("E4_ecg_robustness", "E5_eeg_robustness", "E6_fusion_robustness")):
        fig_robustness(r, out)
    if "E7_attacks" in r:
        fig_attacks(r, out)
    from .figures_stage2 import make_stage2

    make_stage2(rd, out)
