# Changelog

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
