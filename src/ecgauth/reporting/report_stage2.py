"""Render ``docs/results_stage2.md`` from the Stage-2 result files (every number is generated)."""

from __future__ import annotations

from pathlib import Path

from ..utils.io import read_json


def _pct(x, d=1):
    return "–" if x is None or x != x else f"{100 * x:.{d}f}"


def _ci(v, key="ci95_naive", d=1):
    if not isinstance(v, dict):
        return "–"
    lo, hi = v.get(key, v.get("ci95", [None, None]))
    return f"{_pct(v['mean'], d)} [{_pct(lo, d)}, {_pct(hi, d)}]"


def _row(table, **kw):
    return next((r for r in table if all(r.get(k) == v for k, v in kw.items())), None)


def _test(t):
    if not t:
        return "–"
    a = t["all_splits"]
    return (f"{100 * a['mean']:+.2f} pp [{100 * a['ci95'][0]:+.2f}, {100 * a['ci95'][1]:+.2f}], p={a['p']:.3g}; "
            f"same sign in {t['seeds_same_sign_as_overall']}/{len(t['per_seed'])} seeds, p<0.05 in {t['seeds_significant']}")


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def section_stage2(s2) -> list[str]:
    tc, tb, tests = s2["track_c"]["table"], s2["track_b"]["table"], s2["track_c"]["paired_tests"]
    L = ["## Synthetic EEG alone (Track B): multi-seed, identity strength, controls", "",
         f"{len(s2['seeds'])} master seeds x {s2['n_splits_per_seed']} splits; 90 synthetic subjects, enrollment session 0, "
         "probes sessions 1-2 (cross-session). Mean EER vs never-enrolled [naive 95% CI over all splits]; "
         "range of the per-seed means.", ""]
    rows = []
    for s in "ABCD":
        r = _row(tb, setting=f"scenario_{s}", method="eeg_lda")
        if r:
            rows.append([s, _ci(r["eer_unk"]), f"{_pct(r['eer_unk']['seed_range'][0])}–{_pct(r['eer_unk']['seed_range'][1])}",
                         _ci(r.get("eer_enr"))])
    L += [_table(["scenario", "EER vs never-enrolled %", "per-seed range %", "EER vs enrolled impostors %"], rows), ""]
    L += ["**Identity-strength sweep** and **session-variability sweep** (lambda = 0.5); both use master seed 0 "
          "only (10 splits per row), so every row has the same splits:", ""]
    sw = s2.get("sweeps_seed0", {})
    tb_all, tc_all = tb, tc
    tb, tc = sw.get("track_b", tb), sw.get("track_c", tc)
    rows = []
    for r in sorted([r for r in tb if r["method"] == "eeg_lda" and (r["setting"].startswith(("lambda_", "scenario_")))],
                    key=lambda r: (r["identity_strength"]["mean"] if isinstance(r.get("identity_strength"), dict)
                                   else r.get("identity_strength", 0))):
        lam = r["identity_strength"]["mean"] if isinstance(r.get("identity_strength"), dict) else r.get("identity_strength")
        c = _row(tc, setting=r["setting"], method="eeg_only")
        f = _row(tc, setting=r["setting"], method="score_sum")
        e = _row(tc, setting=r["setting"], method="ecg_only")
        rows.append([f"{lam:g}", _ci(r["eer_unk"]), _ci((c or {}).get("eer_unk")), _ci((f or {}).get("eer_unk")),
                     _ci((f or {}).get("eer_unk_cross_day")), _ci((e or {}).get("eer_unk_cross_day"))])
    L += [_table(["lambda", "Track B EEG %", "Track C EEG %", "Track C fusion (sum) %", "fusion, cross-day %",
                  "ECG only, cross-day %"], rows), ""]
    rows = []
    for v in (0.5, 1.0, 2.0, 4.0):
        st = "scenario_C" if v == 1.0 else f"session_var_{v}"
        b, c = _row(tb, setting=st, method="eeg_lda"), _row(tc, setting=st, method="score_sum")
        e = _row(tc, setting=st, method="ecg_only")
        rows.append([f"{v:g}", _ci((b or {}).get("eer_unk")), _ci((c or {}).get("eer_unk")), _ci((e or {}).get("eer_unk"))])
    L += [_table(["session variability (x default)", "Track B EEG %", "Track C fusion %", "Track C ECG only %"], rows), ""]
    tb, tc = tb_all, tc_all
    L += ["**Shortcut and leakage controls** (seed 0, 10 splits; share of splits whose own label-permutation test "
          "has p < 0.05 - about 5% expected when there is no information):", ""]
    rows = []
    for s in "ABCD":
        g = lambda m, s=s: _row(sw.get("track_b", tb), setting=f"scenario_{s}", method=m) or {}  # noqa: E731
        lp = g("control:label_permutation")
        rows.append([s, _ci(g("eeg_lda").get("eer_unk")),
                     f"{_pct(lp.get('null_mean', {}).get('mean'))} / {_pct(lp.get('perm_significant', {}).get('mean'), 0)}%",
                     f"{_pct(g('control:generator_metadata_only').get('eer_unk', {}).get('mean'))} / "
                     f"{_pct(g('control:generator_metadata_only').get('perm_significant', {}).get('mean'), 0)}%",
                     f"{_pct(g('control:random_identity_assignment').get('eer_unk', {}).get('mean'))} / "
                     f"{_pct(g('control:random_identity_assignment').get('perm_significant', {}).get('mean'), 0)}%",
                     f"{_pct(g('control:sqi_only').get('eer_unk', {}).get('mean'))} / "
                     f"{_pct(g('control:sqi_only').get('perm_significant', {}).get('mean'), 0)}%"])
    L += [_table(["scenario", "EEG features EER %", "permutation null EER % / identity detected", "generator metadata only",
                  "random identity per recording", "signal-quality index only"], rows), ""]
    lk = s2["track_b"].get("session_index_leakage")
    if lk:
        L += [f"Session-index leakage test (lambda = 0, cross-subject cosine similarity): same session index "
              f"{lk['same_index_mean_cos']:.4f} vs different {lk['different_index_mean_cos']:.4f}, Mann-Whitney "
              f"p = {lk['mannwhitney_p']:.2f} (no shared per-session component).", ""]

    L += ["## Simulated multimodal (Track C: real ECG + synthetic EEG, chimeric), multi-seed", "",
          "Independent EEG sessions (main protocol). EER vs never-enrolled impostors; mean over all splits [naive 95% CI]. "
          "Decision rules have no EER: FAR/FRR at the development EER threshold.", ""]
    meths = ["ecg_only", "eeg_only", "score_sum", "score_weighted", "score_quality", "score_adaptive", "feature_level",
             "feature_level_eeg_permuted", "score_sum_eeg_permuted", "decision_and", "decision_or", "decision_sum_floor"]
    for s in "ABCD":
        rows = []
        for m in meths:
            r = _row(tc, setting=f"scenario_{s}", method=m)
            if not r:
                continue
            rows.append([m, _ci(r.get("eer_unk")), _ci(r.get("eer_unk_same_day")), _ci(r.get("eer_unk_cross_day")),
                         _ci(r.get("frr@eer")), _ci(r.get("far_unk@eer")), _ci(r.get("frr@far1")), _ci(r.get("far_unk@far1"))])
        L += [f"**Scenario {s}**", "",
              _table(["method", "EER %", "EER same-day %", "EER cross-day %", "FRR@EER-thr %", "FAR@EER-thr %",
                      "FRR@FAR1-thr %", "FAR@FAR1-thr %"], rows), ""]
    L += ["**Paired differences vs ECG only** (EER, all splits; corrected resampled t-test, 95% CI):", ""]
    rows = []
    for s in "ABCD":
        for m in ("score_sum", "score_adaptive", "feature_level", "score_sum_eeg_permuted"):
            for metric in ("eer_unk", "eer_unk_cross_day"):
                t = tests.get(f"scenario_{s}:{m}_vs_ecg_only:{metric}")
                if t:
                    rows.append([s, m, metric, _test(t)])
    L += [_table(["scenario", "method", "metric", "difference (fusion - ECG)"], rows), ""]
    pb = s2["track_c"].get("person_bootstrap_sum_vs_ecg", {})
    if pb:
        L += ["Per split, paired person-bootstrap CI of the person-balanced EER difference (score sum - ECG): "
              + "; ".join(f"{k.split('_')[1]}: below 0 in {v['ci_below_zero']}/{v['splits']}, above 0 in {v['ci_above_zero']}"
                          for k, v in pb.items()) + ".", ""]
    rows = []
    for s in "ABCD":
        for m in ("decision_sum_floor", "score_adaptive"):
            for metric in ("frr@eer", "far_unk@eer"):
                t = tests.get(f"scenario_{s}:{m}_vs_score_sum:{metric}")
                if t:
                    rows.append([s, m, metric, _test(t)])
    L += ["**Alternative rules vs score sum** (at the development EER threshold):", "",
          _table(["scenario", "rule", "metric", "difference (rule - sum)"], rows), ""]
    rows = []
    for s in "ABCD":
        for att in ("zero_effort", "stolen_ecg", "stolen_eeg", "both_stolen"):
            r = _row(tc, setting=f"scenario_{s}", method=f"attack:{att}")
            if r:
                rows.append([s, att] + [_pct(r.get(k, {}).get("mean")) for k in
                                        ("ecg_only_eer", "sum_eer", "adaptive_eer", "and_eer", "sum_floor_eer", "or_eer")])
    L += ["**Attack acceptance** (all seeds; share of attempts accepted at the development EER threshold):", "",
          _table(["scenario", "attack", "ECG only", "sum", "adaptive", "AND", "sum + floor", "OR"], rows), ""]
    rows = []
    for s in "ABCD":
        r, e = _row(tc, setting=f"day_sessions_{s}", method="score_sum"), _row(tc, setting=f"day_sessions_{s}", method="eeg_only")
        if r:
            t = tests.get(f"day_sessions_{s}:score_sum_vs_ecg_only:eer_unk")
            rows.append([s, _ci(e.get("eer_unk")), _ci(e.get("eer_unk_same_day")), _ci(r.get("eer_unk")), _test(t)])
    if rows:
        L += ["**Sensitivity: same-day ECG recordings share one EEG session** (seed 0). EEG then matches the session "
              "even without identity (scenario A), which inflates fusion - why the main protocol uses independent sessions:", "",
              _table(["scenario", "EEG only %", "EEG only, same-day %", "fusion (sum) %", "fusion - ECG"], rows), ""]
    return L


def section_enrollment(en) -> list[str]:
    p = en["persons"]
    L = ["## Enrollment methods (real ECG)", "",
         f"{p['eligible']} ECG-ID persons have >= 3 recordings (their first two are always from the same day). Per split: "
         f"{p['eval_per_split']} of them are enrolled for evaluation and {p['dev_cal_per_split']} for threshold calibration; "
         f"{p['dev_fit_per_split']} other persons train the LDA projection and {p['unknown_per_split']} act as never-enrolled "
         f"impostors. Every method is probed with the same recordings (3rd onward); {en['n_splits']} splits. The smaller "
         "background set makes absolute EERs higher than in Track A.", ""]
    rows = []
    for r in en["table"]:
        rows.append([r["label"], _ci(r["eer_unk"], "ci95"), _ci(r["eer_unk_balanced"], "ci95"), _ci(r["eer_unk_cross_day"], "ci95"),
                     _ci(r["frr@eer"], "ci95"), _ci(r["far_unk@eer"], "ci95"), _ci(r["frr@far1"], "ci95"),
                     _ci(r["users_frr_over_20pct@eer"], "ci95"), f"{r['timing']['template_ms_per_user']:.3f}",
                     f"{r['timing']['score_us_per_comparison']:.2f}"])
    L += [_table(["method", "EER %", "person-balanced EER %", "cross-day EER %", "FRR@EER-thr %", "FAR@EER-thr %",
                  "FRR@FAR1-thr %", "users with FRR > 20 % (%)", "template ms/user", "score us/comparison"], rows), ""]
    rows = []
    for k, t in en["paired_vs_single"].items():
        m, metric = k.split(":")
        if metric in ("eer_unk", "eer_unk_cross_day", "frr@far1"):
            rows.append([m.replace("_vs_single", ""), metric, f"{100 * t['mean']:+.2f} pp [{100 * t['ci95'][0]:+.2f}, "
                         f"{100 * t['ci95'][1]:+.2f}], p={t['p']:.2g}, better in {t['wins']}/10 splits"])
    L += ["Paired vs single-recording enrollment (corrected resampled t-test):", "", _table(["method", "metric", "difference"], rows), ""]
    ms = en["multi_session"]
    L += [f"Multi-session (exploratory, {ms['n_users']} users with >= 3 days, cross-day probes from day 3 on): "
          f"1 recording {_ci(ms['day1_x1'], 'ci95')} %, 2 recordings same day {_ci(ms['day1_x2'], 'ci95')} %, "
          f"day 1 + day 2 {_ci(ms['day1_day2'], 'ci95')} % EER; day1+day2 better than 2-same-day in "
          f"{ms['day1_day2_minus_day1_x2']['splits_better']}/{ms['day1_day2_minus_day1_x2']['n']} splits.", ""]
    return L


def section_scoring(sc) -> list[str]:
    L = ["## Attempt scoring: mean-of-beats vs min-of-beats (security profiles)", "",
         f"{len(sc['seeds'])} master seeds x {sc['n_splits_per_seed']} splits; every rule calibrated on its own development "
         "scores; identical probes and splices for every rule. Mean over splits [naive 95% CI].", ""]
    keys = [("eer_unk", "EER"), ("eer_unk_bal", "person-balanced EER"), ("eer_unk_cross_day", "cross-day EER"),
            ("frr@eer", "FRR @EER-thr"), ("far_unk@eer", "FAR @EER-thr"), ("frr@far1", "FRR @FAR1-thr"),
            ("far_unk@far1", "FAR @FAR1-thr")]
    for track in ("ecg", "fusion_C", "fusion_D"):
        rows = []
        for rule in ("mean", "min", "second_min"):
            r = _row(sc["table"], track=track, rule=rule)
            if r:
                rows.append([rule] + [_ci(r.get(k), "ci95") for k, _ in keys])
        title = {"ecg": "ECG only (real ECG)", "fusion_C": "Score-sum fusion, synthetic EEG scenario C",
                 "fusion_D": "Score-sum fusion, synthetic EEG scenario D"}[track]
        L += [f"**{title}** (%)", "", _table(["rule"] + [n for _, n in keys], rows), ""]
    rows = []
    for rule in ("mean", "min", "second_min"):
        r = _row(sc["table"], track="ecg", rule=rule)
        rows.append([rule] + [_ci(r.get(f"splice_{k}@{op}"), "ci95") for op in ("eer", "far1") for k in (1, 2, 3, 4)])
    L += ["**Heartbeat splicing, ECG only** (share of spliced attempts accepted, %; k of 5 beats from the attacker):", "",
          _table(["rule"] + [f"{k}/5 @{op}" for op in ("EER-thr", "FAR1-thr") for k in (1, 2, 3, 4)], rows), ""]
    rows = []
    for track in ("fusion_C", "fusion_D"):
        for rule in ("mean", "min", "second_min"):
            r = _row(sc["table"], track=track, rule=rule)
            rows.append([track, rule] + [_ci(r.get(f"splice_{k}_{n}@eer"), "ci95") for n in ("attacker_eeg", "stolen_eeg")
                                         for k in (1, 3)])
    L += ["**Splicing against fusion** (EER threshold; spliced ECG + attacker's own EEG, or + the victim's stolen EEG, %):", "",
          _table(["fusion", "rule", "1/5 + attacker EEG", "3/5 + attacker EEG", "1/5 + stolen EEG", "3/5 + stolen EEG"], rows), ""]
    rows = []
    for k, t in sc["paired_tests"].items():
        track, comp, metric = k.split(":")
        if comp == "min_minus_mean" and metric in ("eer_unk", "eer_unk_bal", "frr@eer", "far_unk@eer", "frr@far1",
                                                   "splice_3@eer", "splice_3_attacker_eeg@eer"):
            rows.append([track, metric, f"{100 * t['mean']:+.2f} pp [{100 * t['ci95'][0]:+.2f}, {100 * t['ci95'][1]:+.2f}], "
                         f"p={t['p']:.2g}; min higher in {t['losses']}/{t['n']} splits"])
    L += ["**Paired difference min - mean** (corrected resampled t-test):", "", _table(["track", "metric", "difference"], rows), ""]
    sl = sc["subject_level"]
    L += ["**Who pays?** (ECG only, development EER threshold, person x split pairs): "
          + "; ".join(f"{rule}: genuine rejection higher for {v['frr_higher']}/{v['person_split_pairs']}, lower for "
                      f"{v['frr_lower']}, 95th percentile change {100 * v['p95_frr_change']:+.0f} pp; users with FRR > 20%: "
                      f"{100 * v['share_users_frr_over_20pct_mean_rule']:.1f}% (mean) vs {100 * v['share_users_frr_over_20pct_this_rule']:.1f}%"
                      for rule, v in sl.items()) + ".", ""]
    return L


def section_paired(pr) -> list[str]:
    L = ["## Real paired ECG + EEG (Track D)", ""]
    d1 = pr["D1_slpdb"]
    L += ["### D1: MIT-BIH Polysomnographic Database (sleep, one night, C3-O1, 11 subjects)", "",
          "EER vs never-enrolled (leave-one-subject-out), [95% person bootstrap]. Pre-specified: stage 2 + sum; others post hoc.", ""]
    rows = []
    for sel in ("stage2", "stage2_event_free", "wake"):
        x = d1[sel]["natural_pairing"]
        rows.append([sel] + [f"{_pct(x[f'{m}:unknown']['eer'])} [{_pct(x[f'{m}:unknown']['ci95_person_bootstrap'][0])}, "
                             f"{_pct(x[f'{m}:unknown']['ci95_person_bootstrap'][1])}]" for m in
                             ("ecg", "eeg", "fusion_sum", "fusion_fisher", "fusion_lr_loso")]
                    + [f"{100 * d1[sel]['chimeric_control']['natural_minus_chimeric_mean']:+.1f} pp"])
    L += [_table(["epochs", "ECG", "EEG", "fusion sum", "fusion Fisher", "fusion LOSO-LR", "natural - chimeric (sum)"], rows), ""]
    d2 = pr["D2_eegmat"]
    ds = d2["dataset"]
    L += [f"### D2: EEG During Mental Arithmetic Tasks (awake, {ds['subjects']} subjects, 10 EEG channels + ECG)", "",
          f"Excluded: {', '.join(f'{k} ({v})' for k, v in ds['excluded'].items())}. Splits per repetition: {d2['splits']}. "
          "Same pipeline as Track C; 'same' = rest probe 1-2 min after enrollment, 'cross' = arithmetic task.", ""]
    rows = []
    for m in ("ecg_only", "eeg_only", "score_sum", "score_weighted", "score_quality", "score_adaptive", "decision_and",
              "decision_sum_floor"):
        r = _row(d2["table"], setting="natural_pairing", method=m)
        if r:
            rows.append([m, _ci(r.get("eer_unk")), _ci(r.get("eer_unk_same_day")), _ci(r.get("eer_unk_cross_day")),
                         _ci(r.get("frr@eer")), _ci(r.get("far_unk@eer"))])
    L += [_table(["method", "EER %", "same condition %", "cross-condition %", "FRR@EER-thr %", "FAR@EER-thr %"], rows), ""]
    rows = [[k, f"{100 * t['all_splits']['mean']:+.2f} pp [{100 * t['all_splits']['ci95'][0]:+.2f}, "
                f"{100 * t['all_splits']['ci95'][1]:+.2f}], p={t['all_splits']['p']:.2g}"]
            for k, t in d2["paired_tests"].items() if "all_splits" in t and k.endswith((":eer_unk", ":eer_unk_cross_day"))]
    t = d2["paired_tests"].get("natural_minus_chimeric:score_sum:eer_unk")
    if t:
        rows.append(["natural - chimeric pairing (score sum, EER)",
                     f"{100 * t['mean']:+.2f} pp [{100 * t['ci95'][0]:+.2f}, {100 * t['ci95'][1]:+.2f}], p={t['p']:.2g}"])
    L += [_table(["comparison", "difference (corrected t-test)"], rows), ""]
    return L


def section_realism(rz) -> list[str]:
    L = ["## Synthetic EEG vs held-out real EEG", "", f"Real: eegmmidb {rz['real_subjects']} (never used for calibration).", ""]
    D = rz["synthetic"]["D"]
    for st in ("eyes_closed", "eyes_open"):
        c = D["comparison"][st]
        L += [f"**{st.replace('_', ' ')}**: PSD log10 RMSE (median, 1-40 Hz) {c['psd_log10_rmse_median_1_40Hz']:.3f}; "
              f"between-subject PSD SD ratio (synthetic/real) {c['psd_between_subject_sd_ratio']:.2f}; synthetic PSD points "
              f"inside the real 5-95% band {_pct(c['psd_fraction_synthetic_within_real_5_95'], 0)}%; channel-correlation "
              f"MAE {c['corr_broadband_mae']:.3f} (pattern r {c['corr_broadband_pattern_r']:.2f}), alpha-band MAE "
              f"{c['corr_alpha_mae']:.3f}; classifier real-vs-synthetic AUC {D['c2st_auc'][st]['all_features']:.3f} "
              f"(spectral features only {D['c2st_auc'][st]['spectral_only']:.3f}).", ""]
        rows = [[k, f"{v['real_mean']:.3g} ± {v['real_sd']:.2g}", f"{v['synthetic_mean']:.3g} ± {v['synthetic_sd']:.2g}",
                 f"{v['standardised_diff']:+.2f}", f"{v['ks_p']:.2g}"] for k, v in c["scalars"].items()]
        L += [_table(["property (subject level)", "real", "synthetic (lambda=1)", "std. diff", "KS p"], rows), ""]
    a = D["comparison"]["alpha_reactivity_ec_over_eo"]
    L += [f"Alpha reactivity (posterior alpha eyes closed / eyes open): real median {a['real_median']:.2f}, synthetic "
          f"{a['synthetic_median']:.2f}.", ""]
    rows = [["real (held-out)", _pct(rz["real_consistency"]["reid_within_recording"]),
             _pct(rz["real_consistency"]["reid_cross_state"]), f"{rz['real_consistency']['icc_median_within_recording']:.2f}"]]
    for s, v in rz["synthetic"].items():
        c = v["consistency"]
        rows.append([f"synthetic {s} (lambda={v['identity_strength']:g})", _pct(c["reid_within_recording"]),
                     _pct(c["reid_cross_state"]), f"{c['icc_median_within_recording']:.2f}"])
    L += ["Subject-level consistency (rank-1 identification among 30, chance 3.3%):", "",
          _table(["data", "within recording (half vs half) %", "eyes open vs eyes closed %", "median feature ICC"], rows), ""]
    return L


def section_security(sec) -> list[str]:
    L = ["## Security (Stage 2)", ""]
    s5 = sec.get("S5_duplicate_detector_scope")
    if s5:
        rows = [[k, v["n"], _pct(v["flagged_rate"]), _pct(v["recording_acceptance"]), _pct(v["evades_and_accepted"]),
                 f"{v['median_max_similarity']:.5f}"] for k, v in s5.items()]
        L += ["**S5 - what the duplicate check does and does not catch** (victim's enrollment recording, modified):", "",
              _table(["submission", "n", "flagged %", "accepted by verifier %", "not flagged and accepted %",
                      "median max similarity"], rows), ""]
    s7 = sec.get("S7_splicing_defences")
    if s7:
        rows = []
        for n, v in s7["defences"].items():
            rows.append([n, _ci(v["frr"], "ci95")] + [_ci(v[f"splice_{k}"], "ci95") for k in (1, 2, 3, 4)]
                        + [_ci(v["zero_effort_unknown"], "ci95")])
        L += ["**S7 - heartbeat splicing** (k attacker beats in a 5-beat victim attempt; thresholds from development data):", "",
              _table(["defence", "FRR %", "1 of 5 %", "2 of 5 %", "3 of 5 %", "4 of 5 %", "zero-effort impostor %"], rows), ""]
        m = s7["mechanism"]
        L += ["Mean cosine score of the attempt vs the victim template by number of attacker beats: "
              + ", ".join(f"{k.split('_')[0]}: {v['mean_score']:.2f}" for k, v in m.items()) + ".", ""]
        wb = s7["window_based"]
        L += ["Window-based decision (3 consecutive attempts, assuming the attacker splices every window): genuine accepted "
              f"{_pct(wb['genuine_majority']['mean'])}% (majority) / {_pct(wb['genuine_all3']['mean'])}% (all 3); 3-of-5 splices "
              f"accepted {_pct(wb['splice_3_majority']['mean'])}% / {_pct(wb['splice_3_all3']['mean'])}%.", ""]
        per = s7["per_split"]
        L += ["EER vs never-enrolled by attempt scorer (mean over splits): "
              + ", ".join(f"{k}: {_pct(sum(p['eer_unknown_by_scorer'][k] for p in per) / len(per))}%"
                          for k in per[0]["eer_unknown_by_scorer"]) + ".", ""]
    s8 = sec.get("S8_template_substitution")
    if s8:
        rows = [[k, v["attacker_accepted_before"], v["attacker_accepted_after"], v["secret_released"], v["error"] or ""]
                for k, v in s8.items()]
        L += ["**S8 - template substitution** (attacker overwrites the victim's template file with their own):", "",
              _table(["store", "attacker accepted before", "after substitution", "victim's secret released", "outcome"], rows), ""]
    s9 = sec.get("S9_signal_level_splicing")
    if s9:
        rows = [[p] + [f"{v[k]['accepted']}/{v[k]['n']}" for k in v] for p, v in s9.items() if p != "note"]
        hdr = list(next(v for p, v in s9.items() if p != "note"))
        L += ["**S9 - signal-level splicing through the app** (demo users; uploads accepted):", "",
              _table(["profile"] + hdr, rows), "", s9["note"], ""]
    s10 = sec.get("S10_reenrollment_takeover")
    if s10:
        L += [f"**S10 - re-enrollment takeover**: attacker accepted as the victim after replacing the enrollment: "
              f"{s10['attacker_accepted_as_victim']}; victim's secret released: {s10['victim_secret_released']} "
              f"(before the fix: {s10['before_fix_observed']['victim_secret_released']}). {s10['note']}", ""]
    return L


def write(results_dir: str | Path = "experiments/results", out: str | Path = "docs/results_stage2.md") -> Path:
    rd = Path(results_dir)
    L = ["# Stage-2 results (generated)", "",
         "Generated by `ecgauth report` from `experiments/results/*.json`; do not edit by hand. "
         "Narrative and interpretation: [stage2_report.md](stage2_report.md).", ""]
    if (rd / "enrollment.json").exists():
        L += section_enrollment(read_json(rd / "enrollment.json"))
    if (rd / "stage2.json").exists():
        L += section_stage2(read_json(rd / "stage2.json"))
    if (rd / "scoring.json").exists():
        L += section_scoring(read_json(rd / "scoring.json"))
    if (rd / "paired_real.json").exists():
        L += section_paired(read_json(rd / "paired_real.json"))
    if (rd / "eeg_realism.json").exists():
        L += section_realism(read_json(rd / "eeg_realism.json"))
    if (rd / "security.json").exists():
        L += section_security(read_json(rd / "security.json"))
    p = Path(out)
    p.write_text("\n".join(L) + "\n")
    return p
