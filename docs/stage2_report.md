# Stage 2 report: verification, research rigor, security and the final audit

All numbers below are generated in [results_stage2.md](results_stage2.md) and [results.md](results.md)
from `experiments/results/*.json`. This page interprets them.

## 1. Independent verification of Stage 1 (Phase 1)

Dataset facts were re-derived from the raw files (not from the package): **90 persons, 310 records,
all 500 Hz × 10,000 samples, 20 multi-day persons, 1 single-record person, all 999 SHA-256 sums
match**. The 30 calibration subjects are eegmmidb S001-S030 (60 EDF files, 65 signals each, 160 Hz,
all 10 montage channels present). Every split was checked for disjoint roles and complete coverage; the
aggregated CIs were recomputed from per-split values; a split's EER was recomputed with scikit-learn
(6.40% vs 6.32%, interpolation difference only). Eleven problems were found; they are listed with their
fixes in [methodology.md §8](methodology.md#8-stage-2-verification-errors-found-and-how-they-were-corrected).

### A. Replay detection – what the two numbers measured

* **"89/89 detected"** (S1): the victim's *enrollment recording*, re-encoded with 0.5 µV noise, was
  re-submitted. It measures **duplicate-file detection** of stored enrollment data.
* **"Replay of both signals always succeeds"** (E7 `both_stolen`): a *different* genuine recording of the
  victim (probe data) is presented. It is a genuine recording, so it is accepted at the genuine rate.
* These are different properties. Neither is liveness. Stage 2 renamed the mechanism (duplicate-submission
  check), extended it to previously accepted submissions (repeated submissions), and measured evasion:
  resampling the enrollment file by 1% or adding 20 dB noise defeats it while the verifier still accepts
  (S5). Real replay protection needs live acquisition with challenge-response; this is documented as out of scope.

### B. Reproducibility – determinism vs stability

Identical numbers in two runs with the same configuration demonstrate **deterministic execution**, not
stability. Stage 2 adds 5 master seeds × 10 splits (persons, pairings and generator seeds change). The
fixed ECG pipeline varies between seeds (EER 6.2-8.1% per seed; seed 0, used in Stage 1, was the least
favourable); Track B scenario EERs vary by ≤ 2.2 pp; fusion differences keep their sign in all 5 seeds for
scenarios C and D but are not significant in any single seed after correction. A bug was found on the way:
split seeds did not depend on the master seed, so "different seeds" would have reused the same EEG
generation and pairing.

### C. EEG calibration provenance

PhysioNet **EEG Motor Movement/Imagery Database** 1.0.0 (Schalk et al. 2004; ODC-By 1.0). **30
participants (S001-S030), 60 recordings** (R01 eyes open, R02 eyes closed, 1 min each), 64 channels at
160 Hz, of which Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2 are used. Preprocessing: 60 Hz notch, 1 Hz
high-pass, median Welch PSD (2-s windows), 1-40 Hz band-pass for correlations. The data provide
population means, between-subject SDs (→ λ = 1) and half-recording within-subject SDs (→ session
variability, an assumption) of aperiodic offset/exponent, IAF, band peak heights per channel and the
correlation length; only these summary statistics are stored. **Leakage check:** no per-subject values are
stored (verified in `reference_stats.json`); synthetic subjects are random draws from population
distributions, never copies of a real subject; evaluation uses synthetic subjects only, and the held-out
realism validation uses different real subjects (S031-S060).

### D. Evaluation methodology

| Check | Verdict |
|---|---|
| Enrollment and test recordings separated | yes – the earliest recording enrolls and never appears as a probe (code + test) |
| Never-enrolled impostors unseen | yes – disjoint from dev_fit/dev_cal/enrolled in every split; never in a background model |
| Thresholds without test data | yes – thresholds, calibration, fusion weights and model selection use development persons only |
| Statistical unit | **no** (Stage 1): attempt-level pooling and t-intervals over overlapping splits. Fixed: person-balanced EER, person bootstrap, corrected resampled t-test |
| Repeated splits | handled as independent in Stage 1 – corrected |
| Fusion comparisons paired fairly | per split yes; but Track C reused EEG epochs and ignored ECG days – corrected |
| Tests support the claims | Stage 1 "significant fusion gains" (p = 0.004 / 0.002) are **not** supported after correction (p = 0.58 / 0.24); the direction is consistent |

## 2. Enrollment (Phase 2)

On the 41 persons with ≥ 3 recordings (identical probes for all methods), a second enrollment recording,
two templates, or quality filtering changed EER by ≤ 0.4 pp (corrected CIs include 0). Their second
recording is always from the same day, which explains why it adds little. Z-norm subject-specific
thresholds lowered EER by 1.3-1.8 pp but made the development thresholds unreliable (FRR at the FAR 1%
threshold 69% instead of 36%), and the gain disappeared when the cohort was not the projection's training
set. Multi-session enrollment could be tested only on 9 persons (exploratory, no gain). Template and
scoring costs are microseconds; signal processing dominates. **Decision: keep single-recording enrollment and
a global threshold.**

## 3. Synthetic EEG rigor (Phase 3)

See [synthetic_eeg.md §8-11](synthetic_eeg.md#8-independent-validation-against-held-out-real-eeg-stage-2).
The generator matches the statistics it was calibrated on for *new* real people, but it is Gaussian, its
artefacts are simplified, its eyes-closed/open contrast is too strong and a classifier separates it from
real EEG (AUC 0.98-0.995). All shortcut controls pass; the signal-quality index legitimately carries some
identity; a same-session fingerprint exists at any λ (hence independent EEG sessions in Track C); and the
uncalibrated session variability moves results as much as λ. Identity strength behaves monotonically.

## 4. Fusion (Phase 4)

* Same protocol for every method, 50 splits, paired tests. Score-level fusion helps only when EEG carries
  identity; gains are consistent in direction for C and D (41/50 and 46/50 splits), larger on cross-day
  probes, and not significant under the corrected test.
* Learned, quality and **adaptive** weights were never better than the plain calibrated sum → **sum kept**.
* Feature-level fusion is comparable to score sum; its Stage-1 "artefact at λ = 0" disappeared with the
  corrected pairing.
* Unreliable modality: noisy EEG makes the sum worse than ECG (9.1% vs 8.1%); quality weighting limits it
  (8.4%); a broken EEG stream (permuted) costs +3.0 / +9.5 pp. Missing modality: fallback equals the single
  modality.
* Compromised modality: **sum + floor** halves stolen-ECG acceptance (79 → 49% in C, 50 → 22% in D) at
  +9-10 pp FRR; AND is stronger but rejects far more genuine users. Not adopted as default; documented as a
  security operating option.
* Real paired data (Track D) do **not** reproduce a fusion gain.

## 5. Security (Phase 5)

See [threat_model.md](threat_model.md). Highlights: duplicate check scope/evasion (S5); splicing explained
(mean-of-embeddings keeps the victim's direction) and six defences measured, with **min-of-beats** reducing
3-of-5 splices from 39% to 8% at +1.2 pp FRR (S7); template substitution demonstrated against the v2.0 store
and fixed by sealing templates (S8); vault tamper matrix unchanged (10/10). Key management is documented,
including that key-file mode offers no protection against someone who can read the data directory.

## 6. Real paired data (Phase 6)

See [paired_data.md](paired_data.md). Two open datasets with simultaneous ECG + EEG were used as Track D
(EEGMAT, 31 awake people; MIT-BIH PSG, 11 sleeping people). Fusion did not beat ECG alone; natural vs
chimeric pairing made no detectable difference. No open multi-day paired dataset exists among those
surveyed; restricted datasets were not requested.

## 7. Reproducibility, tests and CI (Phase 7)

* Complete lock file (93 packages) verified in clean virtual environments on Python 3.12 and 3.13
  (`pip install --no-deps`, `pip check`).
* CI: `locked` (3.12, 3.13: lint, 106 fast tests, slow test, Gradio UI build), `latest` (3.12, 3.13) and
  `smoke` (downloads ECG-ID, runs generator, validation, quick experiments, enrollment study and report).
* Determinism re-checked: Track D and realism outputs regenerated through the CLI match the exploratory
  runs in all 9,207 and 1,078 values; the main suite's E1 matches Stage 1 exactly (250 values); the main
  suite's E3 equals the seed-0 rows of the multi-seed study (320 values, two code paths).
* 107 tests at the end of Stage 2 (19 new; 116 after the PR review): statistics, aligned pairing, session-fingerprint guard, new fusion rules, sealed
  store, template substitution, repeat-submission rejection, decision explanations, quality warnings.

## 8. Application (Phase 8)

All three modes work (tests and screenshots). Changes: sealed template store, repeat-submission check,
plain-language decision reasons, quality warnings (thresholds at the worst ~5% of ECG-ID recordings),
security-error messages for tampered templates, honest About text, Gradio analytics disabled (the app made
blocked outbound calls before), artifacts rebuilt with the corrected Track C design (demo files unchanged).
Multi-session enrollment was not added because Phase 2 showed no benefit.

## 9. Final technical acceptance audit (Phase 10)

| Check | Result |
|---|---|
| Documented features exist | yes – every CLI command, fusion rule, study and app feature named in the README exists and is exercised by tests or CI |
| Major experiments execute | yes – main suite (92.6 min under contention), Stage-2 studies, Track D, realism, security all ran end to end from the CLI |
| Published numbers match generated results | README/doc numbers were cross-checked against the JSON files with a script (see below); results.md / results_stage2.md are generated |
| Test suite | 106 passed + 1 slow passed locally; CI green (see final report) |
| Exposed credentials | none – repository scan for keys/tokens/private keys found nothing; the vault key file is created at runtime in the git-ignored `app_data/` |
| Sensitive biometric data | only public ODC-By data: the bundled 5-person ECG-ID subset and demo ECG-ID records; synthetic EEG; no app data committed |
| README as installation guide | the locked install and documented commands were executed in CI (smoke job) |
| Synthetic EEG reproducible | yes – deterministic from config + seed; validation outputs identical on re-run |
| Multimodal findings honest | Track C labelled simulation; Track D negative result stated; corrected statistics used |
| Security claims match tests | duplicate check, splicing, substitution, vault: each claim has a test or an S-experiment |

### Issue register (remaining problems)

| # | Severity | Issue | Status / mitigation |
|---|---|---|---|
| 1 | High (scientific) | No real multi-day paired ECG + EEG; multimodal gains exist only in simulation and were not reproduced on real single-session data | open – future data collection ([paired_data.md](paired_data.md)) |
| 2 | High (scientific) | Synthetic EEG is distinguishable from real EEG; session variability uncalibrated | documented; sensitivity analysis provided |
| 3 | High (security) | No liveness / replay protection; full replay accepted | documented; needs hardware |
| 4 | Medium (security) | Heartbeat splicing accepted (35-39% at 3 of 5) with the default mean-of-beats score | mitigated optionally: hardened profile (8%), at a measured cost ([security_profiles.md](security_profiles.md)) |
| 5 | Medium (security) | Key-file mode stores the KEK next to the vault; no rate limiting, lockout, key rotation or audit log | documented; passphrase mode recommended |
| 6 | Medium (statistics) | 90 persons, 20 multi-day; corrected tests are approximate and conservative; results describe this population | documented |
| 7 | Medium (usability) | FRR 36% at FAR ≤ 1% | operating-point trade-off documented |
| 8 | Low | Artifacts are pickled (joblib): loading an untrusted artifacts file executes code | documented; only repository artifacts are loaded |
| 9 | Low | Templates are not cancelable; file names reveal enrolled user IDs | documented |
| 10 | Low | Track D1 extra fusion rules are post hoc | labelled as such |
| 11 | Low | `stage2.json` is 5.4 MB (per-split rows kept so CIs can be recomputed) | accepted |
| 12 | Info | GitHub "About" description/topics must be set by the owner (this environment cannot change repository settings) | text provided in the final report |
| 13 | Fixed (review) | Re-enrollment takeover: replacing an enrollment kept the previous owner's secret | fixed + regression test; hardened refuses replacement |
| 14 | Medium (security) | Sealed templates/vault records can be rolled back to an older version of the same user | open, documented |
| 15 | Low | Standard profile discloses LLR evidence (score oracle) and has no attempt limit | hardened profile only |
