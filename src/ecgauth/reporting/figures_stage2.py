"""Stage-2 figures, drawn only from ``experiments/results/{stage2,enrollment,paired_real,eeg_realism,security}.json``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils.io import read_json
from ..utils.logging import get_logger
from .figures import MUTED, PALETTE, TEXT, _err, _save, _style, plt

log = get_logger(__name__)
C_ECG, C_EEG, C_SUM, C_ALT, C_GREY = PALETTE[0], PALETTE[1], PALETTE[3], PALETTE[6], "#9a9a9a"


def _row(table, **kw):
    return next((r for r in table if all(r.get(k) == v for k, v in kw.items())), None)


def _mci(row, key, ci="ci95_naive"):
    v = (row or {}).get(key)
    if not isinstance(v, dict):
        return np.nan, np.nan, np.nan
    lo, hi = v.get(ci, v.get("ci95", [np.nan, np.nan]))
    return v["mean"], lo, hi


# ------------------------------------------------------------------ identity strength
def fig_lambda(s2: dict, out: Path):
    sw = s2.get("sweeps_seed0", {})
    tc, tb = sw.get("track_c", s2["track_c"]["table"]), sw.get("track_b", s2["track_b"]["table"])
    lam_settings = []
    for r in tc:
        if r["method"] == "score_sum" and (r["setting"].startswith("lambda_") or r["setting"].startswith("scenario_")):
            lam = r.get("identity_strength")
            lam = lam["mean"] if isinstance(lam, dict) else lam
            lam_settings.append((lam, r["setting"]))
    lam_settings = sorted(set(lam_settings))
    lams = [x[0] for x in lam_settings]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    ax = axes[0]
    for key, tab, meth, col, lab in (("eer_unk", tb, "eeg_lda", C_GREY, "Track B: synthetic EEG only (cross-session)"),
                                     ("eer_unk", tc, "eeg_only", C_EEG, "Track C: EEG only on the ECG attempts")):
        mm = [_mci(_row(tab, setting=s, method=meth), key) for _, s in lam_settings]
        ax.errorbar(lams, [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]), marker="o", capsize=3, color=col, label=lab)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("identity strength lambda (0 = no stable subject information, 1 = real between-subject spread)")
    ax.set_ylabel("EER vs never-enrolled")
    ax.set_title("EEG alone: error falls smoothly with lambda (seed 0, 10 splits per point)")
    ax.legend(fontsize=8)
    ax = axes[1]
    for meth, key, col, lab in (("ecg_only", "eer_unk", C_ECG, "ECG only (all probes)"),
                                ("score_sum", "eer_unk", C_SUM, "Score-sum fusion (all probes)"),
                                ("ecg_only", "eer_unk_cross_day", C_ECG, "ECG only (cross-day probes)"),
                                ("score_sum", "eer_unk_cross_day", C_SUM, "Score-sum fusion (cross-day probes)")):
        mm = [_mci(_row(tc, setting=s, method=meth), key) for _, s in lam_settings]
        ls = "--" if "cross" in key else "-"
        ax.errorbar(lams, [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]), marker="o", capsize=3, color=col,
                    ls=ls, label=lab)
    day = [(_row(tc, setting=f"day_sessions_{s}", method="score_sum"), lam) for s, lam in (("A", 0), ("B", .25), ("C", .5), ("D", 1))]
    if all(d[0] for d in day):
        ax.plot([d[1] for d in day], [_mci(d[0], "eer_unk")[0] for d in day], "x", color=C_ALT, ms=8, mew=2,
                label="Fusion, sensitivity variant with same-day EEG sessions\n(session fingerprint, not identity)")
    ax.set_xlabel("identity strength lambda")
    ax.set_ylabel("EER vs never-enrolled")
    ax.set_title("Track C: fusion only helps once synthetic EEG carries identity")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    _save(fig, out, "s2_identity_strength.png")


def fig_multiseed(s2: dict, out: Path):
    tc = s2["track_c"]["table"]
    tests = s2["track_c"]["paired_tests"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    ax = axes[0]
    scen = ["A", "B", "C", "D"]
    for j, (meth, col, lab) in enumerate((("ecg_only", C_ECG, "ECG only"), ("eeg_only", C_EEG, "EEG only"),
                                          ("score_sum", C_SUM, "Score sum"), ("score_adaptive", C_ALT, "Adaptive"))):
        for i, s in enumerate(scen):
            r = _row(tc, setting=f"scenario_{s}", method=meth)
            if r is None:
                continue
            seeds = r["eer_unk"]["per_seed_means"]
            ax.scatter(np.full(len(seeds), i + (j - 1.5) * 0.18), seeds, s=14, color=col, label=lab if i == 0 else None, zorder=3)
            ax.plot([i + (j - 1.5) * 0.18 - 0.07, i + (j - 1.5) * 0.18 + 0.07], [r["eer_unk"]["mean"]] * 2, color=col, lw=2)
    ax.set_xticks(range(4), [f"scenario {s}" for s in scen])
    ax.set_ylabel("EER vs never-enrolled (one dot = mean of 10 splits of one seed)")
    ax.set_title(f"Stability across {len(s2['seeds'])} master seeds x {s2['n_splits_per_seed']} splits")
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1]
    for j, (meth, col, lab) in enumerate((("score_sum", C_SUM, "Score sum"), ("score_adaptive", C_ALT, "Adaptive"),
                                          ("score_sum_eeg_permuted", C_GREY, "Score sum, EEG permuted (control)"))):
        for i, s in enumerate(scen):
            for k, metric, mk in ((0, "eer_unk", "o"), (1, "eer_unk_cross_day", "s")):
                t = tests.get(f"scenario_{s}:{meth}_vs_ecg_only:{metric}")
                if not t:
                    continue
                a = t["all_splits"]
                x = i + (j - 1) * 0.25 + (k - 0.5) * 0.1
                ax.errorbar(x, a["mean"], yerr=[[a["mean"] - a["ci95"][0]], [a["ci95"][1] - a["mean"]]], fmt=mk, color=col,
                            capsize=3, label=(lab + (" (all probes)" if k == 0 else " (cross-day)")) if i == 0 else None)
    ax.axhline(0, color=TEXT, lw=0.8)
    ax.set_xticks(range(4), [f"scenario {s}" for s in scen])
    ax.set_ylabel("EER(fusion) - EER(ECG only)  [< 0: fusion better]")
    ax.set_title("Paired difference, corrected repeated-split 95% CI (all 50 splits)")
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    _save(fig, out, "s2_multiseed_fusion.png")


def fig_controls(s2: dict, out: Path):
    tb = s2.get("sweeps_seed0", {}).get("track_b", s2["track_b"]["table"])
    scen = ["A", "B", "C", "D"]
    items = [("eeg_lda", "EEG features (LDA)", C_EEG, "eer_unk"), ("control:sqi_only", "Signal-quality index only", C_ALT, "eer_unk"),
             ("control:generator_metadata_only", "Generator metadata only", C_GREY, "eer_unk"),
             ("control:random_identity_assignment", "Random identity per recording", "#bbbbbb", "eer_unk"),
             ("control:label_permutation", "Label-permutation null (mean)", TEXT, "null_mean")]
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    for j, (meth, lab, col, key) in enumerate(items):
        vals = [_mci(_row(tb, setting=f"scenario_{s}", method=meth), key) for s in scen]
        x = np.arange(4) + (j - 2) * 0.16
        ax.bar(x, [v[0] for v in vals], 0.15, color=col, label=lab)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xticks(range(4), [f"scenario {s}" for s in scen])
    ax.set_ylabel("EER vs never-enrolled (Track B, seed 0, 10 splits)")
    ax.set_title("Shortcut controls: only genuine subject-level EEG structure identifies people")
    ax.legend(fontsize=7.5, ncol=3, loc="lower left")
    ax.set_ylim(0, 0.62)
    fig.tight_layout()
    _save(fig, out, "s2_identity_controls.png")


def fig_session_var(s2: dict, out: Path):
    sw = s2.get("sweeps_seed0", {})
    tc, tb = sw.get("track_c", s2["track_c"]["table"]), sw.get("track_b", s2["track_b"]["table"])
    vs = [0.5, 1.0, 2.0, 4.0]
    lab = lambda v: "scenario_C" if v == 1.0 else f"session_var_{v}"  # noqa: E731
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for tab, meth, key, col, name in ((tb, "eeg_lda", "eer_unk", C_GREY, "Track B: EEG only"),
                                      (tc, "eeg_only", "eer_unk", C_EEG, "Track C: EEG only"),
                                      (tc, "ecg_only", "eer_unk", C_ECG, "Track C: ECG only"),
                                      (tc, "score_sum", "eer_unk", C_SUM, "Track C: score sum")):
        mm = [_mci(_row(tab, setting=lab(v), method=meth), key) for v in vs]
        ax.errorbar(vs, [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]), marker="o", capsize=3, color=col, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("session variability (x real within-recording SD; 1 = default assumption)")
    ax.set_ylabel("EER vs never-enrolled")
    ax.set_title("An uncalibrated assumption moves EEG results as much as lambda (lambda = 0.5)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    _save(fig, out, "s2_session_variability.png")


# ------------------------------------------------------------------ enrollment
def fig_enrollment(en: dict, out: Path):
    t = en["table"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True)
    for ax, (key, title) in zip(axes, (("eer_unk", "EER vs never-enrolled"), ("eer_unk_cross_day", "EER, cross-day probes"),
                                       ("frr@far1", "Genuine rejected at dev FAR=1% threshold")), strict=True):
        for i, r in enumerate(t):
            m, lo, hi = _mci(r, key, "ci95")
            col = C_ECG if r["method"] == "single" else (C_GREY if "heldout" in r["method"] else C_SUM)
            ax.barh(i, m, xerr=_err(m, lo, hi), color=col, capsize=2, height=0.7)
            ax.text((hi if np.isfinite(hi) else m) + 0.005, i, f"{m:.3f}", va="center", fontsize=7.5)
        ax.set_title(title)
        ax.set_yticks(range(len(t)), [r["label"] for r in t])
        ax.invert_yaxis()
    fig.suptitle("Enrollment methods on real ECG (41 persons with >= 3 recordings, 10 splits; identical probes for all methods). "
                 "Smaller background set than Track A, so absolute EERs are higher than in the main protocol.",
                 x=0.01, ha="left", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "s2_enrollment.png")


# ------------------------------------------------------------------ security
def fig_splicing(sec: dict, out: Path):
    s7 = sec["S7_splicing_defences"]["defences"]
    names = list(s7)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for j, n in enumerate(names):
        vals = [s7[n][f"splice_{k}"]["mean"] for k in (1, 2, 3, 4)]
        ax.plot([1, 2, 3, 4], vals, marker="o", color=PALETTE[j % len(PALETTE)], label=n.replace("_", " "))
    ax.axhline(s7["baseline_mean"]["zero_effort_unknown"]["mean"], color=MUTED, ls=":", lw=1,
               label="zero-effort impostor acceptance (baseline)")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("attacker beats in a 5-beat victim attempt")
    ax.set_ylabel("spliced attempts accepted (dev EER threshold)")
    ax.set_title("Heartbeat splicing: acceptance by defence")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    frr = [s7[n]["frr"]["mean"] for n in names]
    s3 = [s7[n]["splice_3"]["mean"] for n in names]
    for j, n in enumerate(names):
        ax.scatter(frr[j], s3[j], color=PALETTE[j % len(PALETTE)], s=40, zorder=3)
        ax.annotate(n.replace("_", " "), (frr[j], s3[j]), fontsize=6.5, xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("genuine attempts rejected (FRR)")
    ax.set_ylabel("3-of-5 splices accepted")
    ax.set_title("Cost vs benefit")
    fig.tight_layout()
    _save(fig, out, "s2_splicing_defences.png")


def fig_duplicates(sec: dict, out: Path):
    s5 = sec["S5_duplicate_detector_scope"]
    kinds = list(s5)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(kinds))
    ax.bar(x - 0.2, [s5[k]["flagged_rate"] for k in kinds], 0.38, color=C_ALT, label="flagged by the duplicate check")
    ax.bar(x + 0.2, [s5[k]["recording_acceptance"] for k in kinds], 0.38, color=C_SUM, label="accepted by the verifier")
    ax.set_xticks(x, [k.replace("_", "\n") for k in kinds], fontsize=7.5)
    ax.set_ylabel("share of victims")
    ax.set_ylim(0, 1.08)
    ax.set_title("The duplicate check catches copies of the enrollment file - not modified copies or other recordings")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    _save(fig, out, "s2_duplicate_detector.png")


# ------------------------------------------------------------------ realism and real paired data
def fig_realism(rz: dict, out: Path):
    D = rz["synthetic"]["D"]["comparison"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, st in zip(axes[:2], ("eyes_closed", "eyes_open"), strict=True):
        c = D[st]
        f = np.array(c["freqs"])
        ax.fill_between(f, c["real_log_psd_q05"], c["real_log_psd_q95"], color=C_GREY, alpha=0.35, label="real S031-S060, 5-95%")
        ax.plot(f, c["real_log_psd_median"], color=TEXT, label="real median")
        ax.plot(f, c["synthetic_log_psd_median"], color=C_EEG, label="synthetic (lambda=1) median")
        ax.set_xlabel("Hz")
        ax.set_ylabel("log10 PSD (uV^2/Hz), channel mean")
        ax.set_title(f"Held-out real vs synthetic, {st.replace('_', ' ')}")
        ax.legend(fontsize=7.5)
    ax = axes[2]
    sc = D["eyes_closed"]["scalars"]
    keys = [k for k in sc if not k.startswith("log_band")]
    d = [sc[k]["standardised_diff"] for k in keys]
    cols = [C_SUM if sc[k]["ks_p"] < 0.05 else C_GREY for k in keys]
    ax.barh(range(len(keys)), d, color=cols)
    ax.axvline(0, color=TEXT, lw=0.8)
    ax.set_yticks(range(len(keys)), [k.replace("_", " ") for k in keys], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("(synthetic - real) / real SD   (orange: KS p < 0.05)")
    auc = rz["synthetic"]["D"]["c2st_auc"]["eyes_closed"]
    ax.set_title(f"Subject-level properties (eyes closed); real-vs-synthetic classifier AUC {auc['all_features']:.3f}")
    fig.tight_layout()
    _save(fig, out, "s2_eeg_realism.png")


def fig_track_d(pr: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
    ax = axes[0]
    d1 = pr["D1_slpdb"]
    sels = ["stage2", "stage2_event_free", "wake"]
    meths = [("ecg", C_ECG, "ECG"), ("eeg", C_EEG, "EEG"), ("fusion_sum", C_SUM, "Sum (pre-specified)"),
             ("fusion_fisher", C_ALT, "Fisher (post hoc)"), ("fusion_lr_loso", C_GREY, "LOSO weights (post hoc)")]
    for j, (m, col, lab) in enumerate(meths):
        for i, s in enumerate(sels):
            r = d1[s]["natural_pairing"].get(f"{m}:unknown")
            if r is None:
                continue
            lo, hi = r["ci95_person_bootstrap"]
            ax.bar(i + (j - 2) * 0.16, r["eer"], 0.15, yerr=[[max(r["eer"] - lo, 0)], [max(hi - r["eer"], 0)]], color=col,
                   capsize=2, label=lab if i == 0 else None)
    ax.set_xticks(range(3), ["sleep stage 2", "stage 2, no events", "wake"])
    ax.set_ylabel("EER vs never-enrolled (95% person bootstrap)")
    ax.set_title(f"D1 sleep PSG (slpdb, {len(d1['stage2']['subjects'])} subjects, one night)")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax = axes[1]
    t = pr["D2_eegmat"]["table"]
    ms = [("ecg_only", C_ECG, "ECG only"), ("eeg_only", C_EEG, "EEG only"), ("score_sum", C_SUM, "Score sum"),
          ("score_adaptive", C_ALT, "Adaptive")]
    for j, (m, col, lab) in enumerate(ms):
        for i, (key, _) in enumerate((("eer_unk", "all"), ("eer_unk_same_day", "same"), ("eer_unk_cross_day", "cross"))):
            r = _row(t, setting="natural_pairing", method=m)
            mm = _mci(r, key)
            ax.bar(i + (j - 1.5) * 0.2, mm[0], 0.19, yerr=_err(*mm), color=col, capsize=2, label=lab if i == 0 else None)
    ax.set_xticks(range(3), ["all probes", "same condition (rest)", "cross-condition (task)"])
    ax.set_ylabel("EER vs never-enrolled (95% CI over splits)")
    ax.set_title(f"D2 awake EEG + ECG (eegmat, {pr['D2_eegmat']['dataset']['subjects']} subjects, one session)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    _save(fig, out, "s2_real_paired.png")


def fig_scoring(sc: dict, out: Path):
    t = sc["table"]
    cols = {"mean": C_ECG, "min": C_SUM, "second_min": C_ALT}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    ax = axes[0]
    for rule, col in cols.items():
        r = _row(t, track="ecg", rule=rule)
        mm = [_mci(r, f"splice_{k}@eer", "ci95") for k in (1, 2, 3, 4)]
        ax.errorbar([1, 2, 3, 4], [m[0] for m in mm], yerr=np.hstack([_err(*m) for m in mm]), marker="o", capsize=3,
                    color=col, label=f"{rule}")
    ax.axhline(_mci(_row(t, track="ecg", rule="mean"), "far_unk@eer", "ci95")[0], color=MUTED, ls=":", lw=1,
               label="zero-effort FAR (mean rule)")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("attacker beats in a 5-beat attempt")
    ax.set_ylabel("spliced attempts accepted (dev EER threshold)")
    ax.set_title("Splicing (ECG only, 5 seeds x 10 splits)")
    ax.legend(fontsize=8)
    for ax, (keys, title) in zip(axes[1:], ((("eer_unk", "eer_unk_bal", "frr@eer", "far_unk@eer"),
                                              "Error rates (EER threshold)"),
                                             (("frr@far1", "far_unk@far1"), "Strict operating point (FAR <= 1%)")),
                                 strict=True):
        for j, (rule, col) in enumerate(cols.items()):
            r = _row(t, track="ecg", rule=rule)
            mm = [_mci(r, k, "ci95") for k in keys]
            ax.bar(np.arange(len(keys)) + (j - 1) * 0.27, [m[0] for m in mm], 0.26, yerr=np.hstack([_err(*m) for m in mm]),
                   color=col, capsize=2, label=rule)
        ax.set_xticks(range(len(keys)), [k.replace("_unk", "").replace("@", "\n@") for k in keys], fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=8)
    axes[1].set_ylabel("rate")
    fig.suptitle("Security profiles: min-of-beats blocks splicing but costs genuine users (each rule with its own calibration)",
                 x=0.01, ha="left", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    _save(fig, out, "s2_scoring_profiles.png")


def make_stage2(results_dir: str | Path = "experiments/results", out_dir: str | Path = "docs/figures"):
    _style()
    rd, out = Path(results_dir), Path(out_dir)
    if (rd / "stage2.json").exists():
        s2 = read_json(rd / "stage2.json")
        fig_lambda(s2, out)
        fig_multiseed(s2, out)
        fig_controls(s2, out)
        fig_session_var(s2, out)
    if (rd / "enrollment.json").exists():
        fig_enrollment(read_json(rd / "enrollment.json"), out)
    if (rd / "scoring.json").exists():
        fig_scoring(read_json(rd / "scoring.json"), out)
    if (rd / "security.json").exists():
        sec = read_json(rd / "security.json")
        if "S7_splicing_defences" in sec:
            fig_splicing(sec, out)
        if "S5_duplicate_detector_scope" in sec:
            fig_duplicates(sec, out)
    if (rd / "eeg_realism.json").exists():
        fig_realism(read_json(rd / "eeg_realism.json"), out)
    if (rd / "paired_real.json").exists():
        fig_track_d(read_json(rd / "paired_real.json"), out)
