# Multimodal ECG + EEG Biometric Verification

**Real ECG, calibrated synthetic EEG, open-set evaluation, fusion, robustness and security analysis.**

[![tests](https://github.com/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning/actions/workflows/tests.yml/badge.svg)](https://github.com/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-lightgrey)

A research prototype that asks: **when does combining ECG and EEG actually improve biometric
verification, and when does it not?** The project:
- verifies identity from **real ECG** recordings of 90 people (PhysioNet ECG-ID);
- generates **synthetic EEG** whose identity information can be dialled from zero to
  real-world levels;
- fuses the two at feature, score and decision level;
- tests everything with never-enrolled impostors, signal degradation and cross-modal attacks;
- ships a small app that locks a secret with AES-256-GCM and releases it only after verification.

> **Scope, stated plainly.** ECG is real; **EEG is synthetic**; ECG-EEG pairs are simulated
> (*chimeric*). Fusion results show how the methods behave under controlled conditions, not how real
> paired ECG + EEG would perform. The vault does **biometric-gated key release**, not biometric key
> derivation. An uploaded file cannot prove liveness. This is not a security product.

![Fusion results](docs/figures/fusion_comparison.png)

## Key results

All numbers: attempt = 5 heartbeats (≈ 4 s) and/or one 4-s EEG epoch; mean over 10 repeated subject
splits with 95% intervals; thresholds and model choices from development subjects only.
Full tables: [docs/results.md](docs/results.md).

| | Result |
|---|---|
| **Track A — real ECG, 90 people** | System selected on development data in each split: **EER 8.0% [6.6, 9.4]** against never-enrolled impostors, 8.1% across days. At the development FAR ≤ 1% threshold: FAR 1.3%, FRR 36%. The configuration it selects most often, *waveform + LDA*, is used everywhere else: 8.1% [6.2, 10.0]. The v1 design (50 handcrafted features + closed-set Random Forest) reaches 11.9% [9.8, 14.0]. |
| Signal robustness | EER stays at 7.5-8.1% from clean down to 5 dB SNR noise; gain changes and mains hum have no effect (gain-invariant features, notch filter). |
| Error concentration | 85% of users have ≤ 1% EER; 3% have > 20% (a few hard users drive the error). |
| **Track B — synthetic EEG** | EEG-only EER 50% (chance) without identity → 37% / 24% / 14% with weak / moderate / strong identity. The negative control confirms the generator leaks no shortcut. |
| **Track C — fusion (chimeric)** | Score-level fusion **does not help** when EEG carries no identity (8.0% vs 8.1%, p = 0.25), does not significantly help with weak EEG, and **helps** with moderate (6.6%, −1.4 pp, p = 0.004) and strong EEG (4.6%, −3.4 pp, p = 0.002). |
| When fusion hurts | With heavily degraded EEG, plain score fusion becomes worse than ECG alone (8.9% vs 8.1%). **Quality-weighted fusion prevents this** (7.9%). |
| An artefact caught by ablation | Feature-level fusion "improves" ECG even with identity-free EEG (7.4% vs 8.1%), but scrambling the EEG part changes nothing: the gain comes from the representation, not from EEG. |
| Cross-modal attacks | A stolen ECG plus the attacker's own EEG is still accepted 72% (moderate EEG) or 40% (strong EEG) of the time by score fusion; the AND rule cuts this to 24% / 13% at 32% FRR. **No rule resists replay of both signals.** |
| Security checks | AES-GCM vault: all 10 tamper cases fail closed. Enrollment-replay detector: 89/89 caught, 0/991 false alarms. Splicing attacker beats into victim attempts still passes 39% with 3 of 5 beats replaced (a known weakness). |

## Contents

[Problem and objectives](#problem-and-objectives) ·
[Architecture](#architecture) ·
[Pipelines](#pipelines) ·
[Data](#data) ·
[Methodology](#methodology) ·
[Results](#results) ·
[Security](#security) ·
[Install and run](#install-and-run) ·
[Application](#application) ·
[Limitations](#limitations) ·
[Future research](#future-research) ·
[Repository layout](#repository-layout) ·
[References](#references)

## Problem and objectives

Single biometrics fail in characteristic ways (noisy captures, look-alike users, drift, compromise of
one trait). Fusing traits *can* help, but published ECG + EEG fusion studies use small, private datasets
in which the amount of identity information is unknown, so it is hard to say *when* fusion should help.

**Objectives**
1. A leakage-free **open-set** ECG verification baseline on all 90 ECG-ID persons.
2. A **calibrated, configurable synthetic EEG generator** with controllable identity strength.
3. A fair comparison of ECG-only, EEG-only and feature-, score- and decision-level fusion, with
   **negative controls, ablations and paired statistics**.
4. **Robustness** and **cross-modal attack** evaluation, and an honest threat model for gated key release.
5. A tested, reproducible codebase and a working local demo.

**What is not claimed:** novelty of ECG biometrics or of ECG + EEG fusion (both are published; see
[methodology](docs/methodology.md#1-research-question-and-positioning)), real multimodal performance,
liveness, or production security.

## Architecture

![Architecture](docs/figures/architecture.png)

## Pipelines

**ECG** ([code](src/ecgauth/signal/ecg.py)): 50 Hz notch, 0.5-40 Hz band-pass. Pan-Tompkins-style
R-peak detection with an adaptive threshold, T-wave rejection, search-back and per-beat polarity vote,
validated at **99.2% sensitivity / 99.1% PPV** against 3,059 ECG-ID annotations. Flat-line and artefact
masks, beat quality control, 0.25 s + 0.45 s beat windows. Feature families (waveform, fiducial,
spectral, legacy v1) are compared; the dev-selected representation is the z-normalised beat at 100 Hz.

![ECG pipeline](docs/figures/ecg_pipeline.png)

**Synthetic EEG** ([method](docs/synthetic_eeg.md), [code](src/ecgauth/synthetic_eeg/generator.py)):
- 10-channel time series: aperiodic 1/f background plus Gaussian theta / alpha / beta / gamma peaks
  (specparam-style);
- channel correlation from inter-electrode distance (volume conduction);
- waxing and waning rhythms; per-session electrode gains;
- blinks, muscle bursts, electrode pops, mains interference and drift.

It is calibrated on summary statistics of 30 real resting-state recordings (PhysioNet eegmmidb).
**Identity strength λ** scales only the between-person spread: scenario A (λ = 0, no identity),
B (0.25), C (0.5) and D (1.0 = the real between-person spread). Validated against the real spectra
(log10 RMSE 0.095), plus a negative control: re-identification is at chance in scenario A.

![Synthetic EEG](docs/figures/synthetic_eeg_waveforms.png)
![Generator validation](docs/figures/synthetic_eeg_validation.png)

**Verification and fusion** ([code](src/ecgauth/models/verifiers.py), [fusion](src/ecgauth/fusion/fusion.py)):
- **Verifiers:** open-set, enrolling without retraining (LDA + cosine, z-score distance, kNN, template
  correlation), with backgrounds learned on development persons only. The closed-set Random Forest
  stays as the v1 baseline.
- **Calibration:** logistic regression maps scores to log-likelihood ratios.
- **Fusion rules:** score sum, learned weights, quality weights, AND / OR, and feature-level
  concatenation.
- **Missing modality:** falls back to the modality that is present.

## Data

| Data | Use | Source / licence |
|---|---|---|
| **ECG-ID**: 310 lead-I recordings, 90 persons, 20 s at 500 Hz; 20 persons on several days | Track A, real ECG | PhysioNet (ODC-By 1.0). Downloaded and SHA-256-verified by `ecgauth download ecgid` |
| **EEG Motor Movement/Imagery**: resting baselines, 30 subjects | calibration of the generator only (summary statistics) | PhysioNet (ODC-By 1.0) |
| **Synthetic EEG** | Track B, and Track C paired with ECG persons (chimeric) | generated, reproducible from config + seed |

The 5-person subset used by the original project (`data/ECG_EEG_DATASET.zip`) was verified to be
byte-identical to ECG-ID Persons 01-05; it remains for offline tests. See the [data card](docs/data_card.md).

## Methodology

* **Subject roles, redrawn in 10 repeated splits:**
  - `dev_fit` learns projections;
  - `dev_cal` + `dev_unknown` calibrate scores and select thresholds and models;
  - `enrolled` users enroll with their earliest recording and are probed with the others;
  - `unknown` persons never enroll and attack.
* **No test-set tuning:** every threshold, weight, feature set and verifier is chosen on development persons.
* **Metrics:** FAR / FRR at the fixed development thresholds, EER, AUC, per-user EER, 95% intervals,
  and paired Wilcoxon tests across splits.
* **Three tracks, never mixed:** A real ECG · B synthetic EEG · C real ECG + synthetic EEG (chimeric).

Details and every design decision, including two protocol corrections made during the work:
[docs/methodology.md](docs/methodology.md).

## Results

**Baselines (Track A).** LDA projections learned on *other* people beat template correlation, z-score
distance and kNN on every feature set. The best closed-set Random Forest (8.4%, waveform + spectral)
does not beat the best open-set verifier (7.5%, LDA on the same features), although RF does beat LDA on
fiducial features alone. RF is excluded from selection because it must be retrained whenever someone
enrolls and its scores depend on who else is enrolled.

![ECG verifiers](docs/figures/ecg_verifier_comparison.png)
![Attempt length, gallery size, per-user error](docs/figures/ecg_attempt_gallery_users.png)

**EEG (Track B)** and **fusion behaviour (Track C)**:

![EEG verification](docs/figures/eeg_verification.png)
![Fusion weights](docs/figures/fusion_weights.png)
![DET curves](docs/figures/det_and_scores.png)

**Robustness.**

![Robustness](docs/figures/robustness.png)

## Security

Threat model, attacks and privacy considerations: [docs/threat_model.md](docs/threat_model.md).

![Cross-modal attacks](docs/figures/cross_modal_attacks.png)

* **Vault:** per-secret random AES-256 key, wrapped under a scrypt- or key-file-derived KEK; associated
  data bound to the user; tamper detection. Secrets are entered by the user, never stored in code.
* **Gated release, not key derivation:** whoever holds the vault file and its KEK can decrypt without
  any biometric.
* **Replay:** only re-submission of the enrollment recording is detected. Liveness needs live sensors.

## Install and run

```bash
git clone https://github.com/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning.git
```

```bash
cd ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning
```

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
```

Tests (offline, about 15 s):

```bash
pytest
```

Data (about 90 MB), experiments (about 35 min on 4 cores), report and figures:

```bash
ecgauth download all
```

```bash
ecgauth experiments --config experiments/configs/full.yaml
```

```bash
ecgauth security && ecgauth validate-eeg && ecgauth figures && ecgauth report
```

Generate a synthetic EEG dataset of your own:

```bash
ecgauth generate-eeg --scenario C --subjects 20 --sessions 3 --out data/generated/eeg
```

Every command, seed and expected runtime: [docs/reproducibility.md](docs/reproducibility.md).

## Application

```bash
ecgauth app
```

The app opens at http://127.0.0.1:7860 (local only). It has four tabs: **Enroll** (ID, ECG and/or EEG,
optional secret), **Verify** (ECG / EEG / fusion), **Enrolled users** and **About & limitations**.
Try it with the held-out files in [`demo_samples/`](demo_samples/): enroll with `Person_04_enroll_*`,
verify with `Person_04_verify_*`, then present `Person_33_verify_*` (never enrolled) as Person_04, or
re-submit the enrollment files.

Each decision shows the per-attempt evidence, signal quality and the replay check. Templates persist
without raw signals, and the models are trained on persons disjoint from the demo users.

![Demo](docs/screenshots/demo.gif)

## Limitations

* **EEG is synthetic and pairing is chimeric.** Nothing here validates real ECG + EEG fusion.
  Generator assumptions (e.g. session variability) are documented in [docs/synthetic_eeg.md](docs/synthetic_eeg.md).
* **Small, narrow population:** 90 people from one lab and one device; cross-day results rest on 20
  people; intervals are wide and repetitions share people.
* **One 20-s enrollment** with a global threshold: errors concentrate in a few users.
* **Attempt-level averaging tolerates spliced beats**, and full replay is accepted. No liveness.
* **No biometric key derivation** and no template protection.
* Research prototype: no rate limiting, audit log, or hardened deployment.

## Future research

1. Real **paired** ECG + EEG recordings from the same people (e.g. OpenBCI + single-lead ECG),
   multi-day, to test whether the simulated conclusions hold.
2. Cross-day evaluation at scale (e.g. PTB-XL, CYBHi) and deep embeddings (1-D CNN / Siamese)
   compared under this same open-set protocol.
3. Per-beat consistency checks against splicing; per-user score normalisation.
4. Template protection and fuzzy-extractor key binding, with measured key entropy.
5. Live acquisition with challenge-response and presentation-attack detection (ISO/IEC 30107-3).

## Repository layout

```
src/ecgauth/
  data/            PhysioNet downloader (checksums), ECG-ID scan / validation
  signal/          ECG + EEG preprocessing, R-peaks, quality, perturbations
  features/        ECG (waveform, fiducial, spectral, legacy) and EEG features
  synthetic_eeg/   generator, calibration (reference_stats.json), validation, montage
  models/          open-set verifiers (+ RF baseline)
  fusion/          calibration, score / decision fusion, missing-modality fallback
  evaluation/      metrics with confidence intervals and paired tests
  experiments/     protocol, pipelines, runner E1-E7
  security/        AES-GCM vault, replay detector, security evaluation
  application/     inputs, template store, service, Gradio UI, artifacts
  reporting/       figures, diagram, results.md generator
  cli.py           `ecgauth` command
tests/             88 pytest tests (offline)
experiments/       configs/ (full, quick) and results/ (JSON written by the runner)
docs/              methodology, synthetic EEG, threat model, data / model cards, results, figures
artifacts/         background models for the app (trained on non-demo persons)
demo_samples/      held-out ECG (ECG-ID) and synthetic EEG files for the demo
notebooks/         result overview and generator explorer
legacy/v1/         the original notebook, results and figures (unchanged)
```

## References

1. T. S. Lugovaya, *Biometric human identification based on electrocardiogram*, MSc thesis, ETU "LETI", 2005. ECG-ID Database, PhysioNet, doi:10.13026/C2J01F.
2. G. Schalk et al., "BCI2000: A General-Purpose Brain-Computer Interface (BCI) System," *IEEE TBME* 51(6), 2004. EEG Motor Movement/Imagery Database, PhysioNet.
3. A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation* 101(23), 2000.
4. T. Donoghue et al., "Parameterizing neural power spectra into periodic and aperiodic components," *Nature Neuroscience* 23, 2020.
5. J. Pan and W. J. Tompkins, "A Real-Time QRS Detection Algorithm," *IEEE TBME* 32(3), 1985.
6. N. Poh and S. Bengio, "Can Chimeric Persons Be Used in Multimodal Biometric Authentication Experiments?," MLMI 2005, LNCS 3869, 2006.
7. P. Melzi et al., "ECG Biometric Recognition: Review, System Proposal, and Benchmark Evaluation," *IEEE Access*, 2023 ([arXiv:2204.03992](https://www.arxiv.org/abs/2204.03992)).
8. S. Barra et al., ECG + EEG fusion for biometric recognition, ICIAP 2015 workshops, Springer LNCS, doi:10.1007/978-3-319-23222-5_5 ([link](https://rd.springer.com/chapter/10.1007/978-3-319-23222-5_5)).
9. S. Eberz et al., "Broken Hearted: How To Attack ECG Biometrics," NDSS 2017.
10. N. Brümmer and J. du Preez, "Application-independent evaluation of speaker detection," *Computer Speech & Language* 20, 2006.
11. Y. Dodis, L. Reyzin, A. Smith, "Fuzzy Extractors," EUROCRYPT 2004; A. Juels, M. Wattenberg, "A Fuzzy Commitment Scheme," ACM CCS 1999.
12. M. Dworkin, NIST SP 800-38D (GCM), 2007; ISO/IEC 19795 (performance testing), 30107 (presentation attack detection), 24745 (biometric information protection).

## Authors and history

Final-year project (*Project Work – 2*, 24AM7PWPW2), B.E. Artificial Intelligence and Machine Learning,
**B.M.S. College of Engineering**, Bengaluru. **C M Chiranthan Gowda** (lead), Anand Naik H, Amogh G,
Om Arya B S. Guide: Prof. Spoorthi G S.

Version 2 is a research and engineering upgrade of the original project. The original notebook and its
results are preserved in [`legacy/v1/`](legacy/v1/); every change is listed in [CHANGELOG.md](CHANGELOG.md).

## License

Code: MIT ([LICENSE](LICENSE)). ECG-ID and eegmmidb data: Open Data Commons Attribution 1.0 (attribute as above).
