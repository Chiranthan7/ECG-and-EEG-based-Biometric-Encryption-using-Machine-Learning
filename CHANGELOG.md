# Changelog

## Unreleased: repository presentation (branch `portfolio-polish`)

No code, result or experiment changed. Presentation and documentation only:
* README rewritten as a 25-section landing page; every number re-checked against `experiments/results/*.json`.
* `docs/architecture.md`: seven Mermaid diagrams drawn from the source code (system, ECG pipeline, EEG generator,
  EEG pipeline, fusion, enrollment / verification workflow, security).
* `docs/README.md` (documentation index) and `docs/limitations.md` (limitations and future research in one place).
* New static screenshots of the real app (ECG-only, EEG-only, fusion under both security profiles, outsider rejected,
  signal-quality warning, duplicate rejected, enrollment, about); the old screenshots and the animated GIF were removed.
* `data/README.md` lists all five data folders; `.gitignore` covers virtual environments, key files and logs;
  LICENSE reformatted so GitHub recognises MIT (same licence and holders); project URLs and keywords in `pyproject.toml`.

## 2.1.0: Stage 2 - verification, corrected statistics, real paired data, security fixes

Stage 2 started with an independent re-verification of 2.0.0. It found and corrected methodological
errors, so **several 2.0.0 numbers are superseded** (listed below). Full list and reasoning:
[docs/methodology.md, section 8](docs/methodology.md#8-stage-2-verification-errors-found-and-how-they-were-corrected);
narrative report: [docs/stage2_report.md](docs/stage2_report.md).

### Corrected
* **Track C pairing**: one synthetic EEG recording per ECG recording, each an independent EEG session
  (2.0.0 reused EEG epochs up to 11 times and ignored the ECG day). A same-day-session variant is kept
  only as a sensitivity analysis because it creates a session fingerprint at lambda = 0.
* **Split seeds** now depend on the master seed.
* **Statistics**: person-balanced EER, person-level bootstrap, Nadeau-Bengio corrected resampled t-test.
  The 2.0.0 fusion p-values (0.004 / 0.002, Wilcoxon over overlapping splits) were anti-conservative;
  with the corrected test the fusion gains in scenarios C and D are consistent in direction (41/50 and
  46/50 splits, all 5 seeds) but not statistically significant.
* The 2.0.0 claim that feature-level fusion gains at lambda = 0 are a "representation artefact" no longer
  holds under the corrected pairing (no gain at lambda = 0).
* "Enrollment-replay detection" renamed **duplicate-submission check**; its scope is documented and its
  evasion measured.
* EEG calibration provenance stated precisely (60 recordings of 30 subjects).
* Lock file: complete transitive pins (93 packages), installable with `--no-deps` on Python 3.12 and 3.13.

### Added
* **Enrollment study**: single vs two-recording, multi-template, quality-aware, Z-norm subject-specific
  thresholds (with a held-out-cohort control), exploratory multi-session; timing.
* **Multi-seed study** (5 seeds x 10 splits) for Tracks B and C; identity-strength sweep (8 values);
  session-variability sweep; EEG shortcut controls (label permutation, random identity assignment,
  generator metadata, signal-quality index, session-index leakage).
* **Held-out realism validation** of the EEG generator against eegmmidb S031-S060 (PSD, band powers,
  temporal statistics, correlations, artefacts, alpha reactivity, consistency, classifier two-sample test).
* **Track D: real paired ECG + EEG** - D1 MIT-BIH Polysomnographic Database (sleep, 11 subjects),
  D2 EEG During Mental Arithmetic Tasks (awake, 31 subjects, full Track C pipeline), with chimeric
  re-pairing controls; survey of paired datasets ([docs/paired_data.md](docs/paired_data.md)).
* Fusion rules: **adaptive** (quality-dependent learned weights) and **sum + per-modality floor**
  (against single-modality compromise); permuted-EEG score-fusion control; cross-day breakdowns.
* Security S5 (duplicate-check evasion), S7 (heartbeat splicing: mechanism and 6 defences), S8 (template
  substitution).
* CLI: `stage2`, `paired-real`, `validate-eeg-heldout`; downloads `eeg-heldout`, `eegmat`, `slpdb`.
* Generated report `docs/results_stage2.md` and 9 Stage-2 figures.
* 19 new tests (107 in total).

### Security fixes
* Templates, duplicate-check fingerprints and submission history are **sealed with AES-256-GCM** under an
  HKDF subkey of the vault KEK, bound to the user ID. In 2.0.0 an attacker with write access to the data
  directory could copy their own template onto a victim's file and unlock the victim's secret (S8).
* Re-submitting a previously accepted probe is rejected (duplicate check over the last 20 accepted submissions).
* The app reports quality warnings and a plain-language reason for every decision.

### PR #3 review follow-up
* **Attempt-scoring study** (`ecgauth stage2 scoring`, `scoring.json`): mean vs min vs second-min of beats, 5 seeds
  x 10 splits, each rule with its own calibration, ECG-only and fused, subject level and splicing.
  Min-of-beats cuts 3-of-5 splices from 35% to 8% but raises EER by 1.7 pp and genuine rejection at FAR <= 1% by
  16.8 pp. Decision and numbers: [docs/security_profiles.md](docs/security_profiles.md).
* **Security profiles** in the app (`--profile standard|hardened`, operator-selected); `standard` unchanged and default.
* **Fixed: re-enrollment takeover.** Anyone could tick "replace", re-enroll as a victim and unlock the victim's
  secret. A replaced enrollment now destroys the old secret; the hardened profile refuses replacement (S10).
* **Fixed: wrong passphrase on a vault without secrets** surfaced as "tampered templates"; a key-check value now
  fails immediately. Key-file mode no longer rewrites the header on every open.
* S9: signal-level splicing through the app; `requires-python` corrected to >= 3.12 (the tested versions).
* 9 new tests (116 in total).

### Decided against (evidence in results_stage2.md)
* Multi-recording enrollment and subject-specific thresholds in the app: no meaningful gain / unstable
  operating points.
* Adaptive weights as default fusion: never better than the plain calibrated sum.
* Min-of-beats as the *only* or default scoring: it is offered as the hardened profile instead, because it costs
  genuine users and raises zero-effort FAR at the EER threshold (see PR #3 review follow-up).

## 2.0.0: research and engineering upgrade (branch `project-quality-upgrade`)

The v1 notebook, its results, figures and demo files are preserved unchanged in
[`legacy/v1/`](legacy/v1/). The earlier unmerged branch `improve/reproducible-pipeline`
(which packaged the v1 pipeline including its known errors) was left untouched and not used.

### Research direction
* Reframed as a rigorous **multimodal ECG + EEG verification research prototype** with three
  strictly separated tracks: A real ECG, B synthetic EEG, C chimeric real ECG + synthetic EEG.
* Research question: when does ECG + EEG fusion help, not help, or hurt?

### Data
* Full **PhysioNet ECG-ID** (90 persons, 310 records) instead of 5 persons. Checksum-verified
  downloader using PhysioNet's official AWS open-data mirror; validation and exclusion
  report (0 records excluded). The bundled 5-person subset was verified to be
  byte-identical to ECG-ID Persons 01-05 and is kept for offline tests.
* EEG reference statistics from 30 subjects of the PhysioNet EEG Motor Movement/Imagery
  database (summary statistics only).

### Synthetic EEG (new, replaces random feature rows)
* Calibrated multichannel time-series generator: 1/f background + Gaussian rhythm peaks,
  correlated channels, temporal modulation, session/recording hierarchy, blinks, EMG, pops,
  mains and drift; identity-strength scenarios A-D; shortcut prevention; export to `.npz`.
* Estimator-matched calibration and a validation suite: spectra vs reference, ICC,
  cross-session re-identification, and a negative control (scenario A at chance).

### ECG processing
* Notch + band-pass; Pan-Tompkins-style R-peak detection with adaptive threshold, T-wave
  rejection, search-back and per-beat polarity vote; flat-line and artefact masks; beat
  quality control. Validated: 99.2% sensitivity, 99.1% PPV on 3,059 annotations.
* Feature families (waveform, fiducial, spectral, legacy v1) chosen empirically on development data.

### Verification and fusion
* Open-set verifiers that enroll without retraining (LDA + cosine, z-score, kNN,
  correlation); the closed-set Random Forest (v1 design) remains as a baseline.
* Logistic score calibration to LLRs; score-level (sum, learned weights, quality weights),
  decision-level (AND, OR) and feature-level fusion; missing-modality fallback.

### Evaluation
* Repeated subject splits with development-fit, development-calibration (including
  never-enrolled persons), enrolled and never-enrolled evaluation groups. No test-set tuning.
* Experiments E1-E7: ECG grid and selection, attempt length, gallery size, per-user error;
  EEG by scenario plus feature-group ablation; fusion across scenarios A-D with EEG-permutation
  ablation and paired Wilcoxon tests; ECG, EEG and fusion robustness; cross-modal attacks.
* Security evaluation S1-S4: replay detection, vault tamper matrix, recording manipulation,
  operating points.

### Security
* AES-256-GCM vault with per-secret random keys wrapped under a scrypt/keyfile KEK,
  user-bound associated data and tamper detection. No hard-coded secrets. Documented as
  biometric-gated key **release**, not key derivation.
* Enrollment-replay detector, with its limits documented in a threat model.

### Engineering
* `src/ecgauth` package with CLI (`ecgauth ...`), YAML configs, structured logging and type hints.
* 88 pytest tests (signal processing, features, generator, verifiers, fusion, protocol, vault,
  replay, inputs, service integration), GitHub Actions on Python 3.12/3.13, `ruff`.
* Pinned `requirements-lock.txt`, verified in a clean virtual environment.

### Application
* Gradio app with enroll / verify / users / limitations tabs; ECG, EEG and fusion modes;
  persistent templates (no raw signals); held-out demo users; local-only by default.

### Bugs fixed (from the audit)
* Float user-ID truncation: IDs are validated text.
* Minimum recording length: explicit checks with clear messages.
* Threshold calibration vs session length: per-attempt calibrated decisions and a majority vote.
* Missing beats or no beats: the clear error "at least N clean beats".
* Feature-dimension mismatch on empty input fixed.
* Sample entropy generalised to any embedding dimension; undefined cases return NaN and are imputed.
* Cryptic errors replaced by user-facing messages.
* Corrupt, wrong-rate, too-short and wrong-type uploads are rejected with clear messages.

### Corrections made during this upgrade
* Development calibration initially contained only enrolled impostors, which favoured
  closed-set models. Never-enrolled development persons were added.
* The hypothesis that RF's development advantage came from a smaller gallery was not
  supported by the gallery-size analysis. RF is excluded from selection by a design
  requirement only.
* Calibrator crash on uninformative modalities fixed (LLR clamped to 0).
* The K = 10 beat sweep crashed on short enrollment records. Enrollment now always uses all clean beats.
* Path objects were mistaken for upload objects (Path.name is only the file name); found by the tests.
* The template store crashed if its directory was removed while the app ran; it now recreates it, and
  the UI shows a clear message instead of a stack trace for unexpected errors.
* A "0 / 0 attempts" line was shown for rejected replays; it is now hidden.
