# ECG + EEG Multimodal Biometric Authentication Using Machine Learning

**When does combining heart (ECG) and brain (EEG) signals improve biometric verification, and when does it not?**
A machine-learning research prototype with real ECG data, a calibrated synthetic EEG generator, real paired ECG + EEG
checks, open-set verifiers (shrinkage LDA, kNN, Random Forest baseline), calibrated multimodal fusion, security testing
and a local demo application.

[![tests](https://github.com/Chiranthan7/ECG-EEG-Multimodal-Biometric-Authentication-Using-Machine-Learning/actions/workflows/tests.yml/badge.svg)](https://github.com/Chiranthan7/ECG-EEG-Multimodal-Biometric-Authentication-Using-Machine-Learning/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-lightgrey)

| At a glance | Summary |
|---|---|
| **What it does** | Verifies a claimed identity from ECG, EEG or both, and releases an encrypted secret only after a successful decision |
| **Real ECG** | 90 people (PhysioNet ECG-ID): **EER 8.0% [6.6, 9.4]** against impostors who never enrolled |
| **EEG** | Mostly **synthetic**: a generator calibrated on real resting EEG, with controllable identity strength. Real EEG is used for calibration, validation and two small paired datasets |
| **Main finding** | In simulation, fusion lowers error only when EEG carries enough identity (6.9% → 4.4% at strong identity), and the gain is not statistically confirmed. On **real paired ECG + EEG data, fusion did not beat ECG alone** |
| **Engineering** | Python package + CLI, 116 tests, CI on Python 3.12 / 3.13, pinned environment, local Gradio app, AES-256-GCM vault |
| **Honest limits** | No multi-day real paired data, synthetic EEG differs from real EEG, no liveness detection, heartbeat splicing accepted under the default profile |

![Verification with ECG and EEG in the local application](docs/screenshots/verify_fusion_standard.png)

## Contents

1. [Introduction](#1-introduction) · 2. [Problem statement](#2-problem-statement) · 3. [Research objectives](#3-research-objectives) ·
4. [Key contributions](#4-key-contributions) · 5. [Features](#5-project-features) · 6. [Technology stack](#6-technology-stack) ·
7. [Architecture](#7-overall-system-architecture) · 8. [ECG pipeline](#8-ecg-processing-pipeline) ·
9. [Synthetic EEG](#9-synthetic-eeg-generation-methodology) · 10. [EEG authentication](#10-eeg-authentication) ·
11. [Fusion](#11-multimodal-ecg--eeg-fusion) · 12. [Authentication modes](#12-authentication-modes) · 13. [Datasets](#13-dataset-information) ·
14. [Methodology](#14-experimental-methodology) · 15. [Results](#15-experimental-results) · 16. [Security](#16-security-evaluation) ·
17. [Screenshots](#17-application-screenshots) · 18. [Installation](#18-installation-and-setup) · 19. [Running the app](#19-running-the-application) ·
20. [Experiments](#20-running-experiments) · 21. [Tests](#21-running-tests) · 22. [Project structure](#22-project-structure) ·
23. [Limitations](#23-limitations) · 24. [Future research](#24-future-research) · 25. [References](#25-references)

## 1. Introduction

ECG (the heart's electrical activity) and EEG (the brain's) both vary between people, are hard to observe
from a distance and are measured by wearable sensors, which makes them candidates for biometric
verification. This project builds and evaluates a complete verification system for both signals:
signal processing, open-set verifiers, calibrated fusion, a statistical evaluation protocol, security
experiments and a small application. It started as a 5-person notebook (preserved in [`legacy/v1/`](legacy/v1/))
and was rebuilt as a reproducible research codebase.

## 2. Problem statement

Combining two biometrics *can* reduce errors, but published ECG + EEG studies use small, private datasets in
which the amount of identity information in each signal is unknown, so it is hard to say **when** fusion
should help. Public datasets with ECG and EEG recorded from the same people on several days do not exist (see
[docs/paired_data.md](docs/paired_data.md)). This project therefore asks the question under controlled
conditions: real ECG, synthetic EEG with a tunable amount of identity, and the few real paired recordings that
are available as an independent check.

## 3. Research objectives

1. A leakage-free **open-set** ECG verification baseline on all 90 ECG-ID persons, with never-enrolled impostors.
2. A **calibrated, controllable synthetic EEG generator**, validated against held-out real EEG and protected by shortcut controls.
3. A fair comparison of ECG-only, EEG-only and feature-, score- and decision-level fusion, with negative controls, multiple seeds and statistics that respect overlapping splits.
4. An independent check on **real paired** ECG + EEG recordings.
5. **Robustness, attack and template-security** evaluation, and an honest threat model.
6. A tested, reproducible codebase and a local demo.

## 4. Key contributions

What was actually built and measured (not claimed as novel in the literature: ECG biometrics and ECG + EEG
fusion are both published):

* **An evaluation protocol that avoids common shortcuts:** disjoint development and evaluation persons,
  never-enrolled impostors, development-only thresholds, person-balanced error rates, person-level bootstrap and
  a corrected repeated-split t-test.
* **A synthetic EEG generator with explicit identity strength λ**, calibrated on 60 real recordings and checked
  against 30 held-out real subjects, including where it is *not* realistic.
* **A controlled answer to "when does fusion help?"**: no gain without EEG identity; gains appear as EEG identity
  grows; a broken EEG stream makes fusion worse than ECG alone.
* **Real paired checks** on two public datasets, reporting the negative result.
* **Measured security behaviour**: duplicate-file check and its evasion, heartbeat splicing and six defences, template
  substitution, re-enrollment takeover (found and fixed), two operator-selected security profiles.

## 5. Project features

| Area | Implemented |
|---|---|
| Data | Checksum-verified downloads of 4 PhysioNet databases; ECG-ID loader with validation report |
| ECG | Filtering, Pan-Tompkins-style R-peak detection (99.2% sensitivity, 99.1% PPV on 3,059 annotations), beat QC, 4 feature families |
| EEG | 10-channel synthetic generator (scenarios A-D), preprocessing, artefact flags, 135 features |
| Verification | Open-set LDA + cosine, z-score, kNN, correlation; closed-set Random Forest baseline; mean / min / second-min attempt scoring |
| Fusion | Logistic LLR calibration; sum, learned, quality, adaptive, AND, OR, sum + floor; feature-level; missing-modality fallback |
| Evaluation | 10 repeated splits × 5 seeds; EER, FAR / FRR, AUC, person-balanced EER, bootstrap, corrected t-test; robustness and attacks |
| Security | AES-256-GCM vault (gated key release), sealed templates, duplicate-submission check, security profiles, lockout |
| Application | Local Gradio UI: enroll / verify with ECG, EEG or both; persistent sealed templates; explanations and quality warnings |
| Engineering | `ecgauth` CLI, 116 pytest tests, GitHub Actions (locked + latest dependencies, end-to-end smoke run), full lock file |

## 6. Technology stack

| Purpose | Tools (versions from `requirements-lock.txt`) |
|---|---|
| Language | Python 3.12 / 3.13 |
| Numerical and signal processing | NumPy 2.5, SciPy 1.18, PyWavelets 1.10, pandas 3.0 |
| Machine learning | scikit-learn 1.10 (shrinkage LDA, logistic regression, Random Forest) |
| Biomedical data | wfdb 6.3 (WFDB and EDF records) |
| Cryptography | PyCryptodome 4.8 (AES-256-GCM, scrypt, HKDF) |
| Application | Gradio 6.34 (local only, analytics disabled) |
| Reporting | Matplotlib 3.11, Jupyter notebooks, Mermaid diagrams |
| Quality | pytest 9.1, ruff 0.17, GitHub Actions |

## 7. Overall system architecture

```mermaid
flowchart LR
    DATA["PhysioNet data<br/>ECG-ID, eegmmidb, EEGMAT, MIT-BIH PSG"] --> SIG["Signal processing<br/>ECG beats / EEG epochs"]
    GEN["Synthetic EEG generator<br/>(calibrated on real EEG)"] --> SIG
    SIG --> FEAT["Features"] --> VER["Open-set verifiers"] --> FUS["LLR calibration + fusion"]
    FUS --> EXP["Experiments and statistics"] --> RES[("results/*.json")] --> REP["Reports and figures"]
    VER --> APP["Local app + sealed templates + vault"]
    FUS --> APP
```

Detailed diagrams of all seven parts (overall system, ECG pipeline, generator, EEG pipeline, fusion,
enrollment / verification workflow, security): **[docs/architecture.md](docs/architecture.md)**.

## 8. ECG processing pipeline

Implemented in [`signal/ecg.py`](src/ecgauth/signal/ecg.py) and [`features/ecg.py`](src/ecgauth/features/ecg.py):

1. 50 Hz notch, 0.5 Hz high-pass and 40 Hz low-pass (zero phase).
2. R-peaks from a 5-15 Hz energy envelope with an adaptive local threshold, T-wave rejection, search-back for
   missed beats and a per-beat polarity vote. Validated against ECG-ID annotations: 99.2% sensitivity, 99.1% PPV.
3. Flat-line and artefact masks; beat windows 0.25 s before / 0.45 s after R.
4. Beat quality control: correlation ≥ 0.80 with the record's median beat, RR interval 0.3-2.0 s.
5. Features per beat: z-normalised waveform (70 samples at 100 Hz; selected on development data), fiducial (13),
   spectral (12) and the 50 v1 features (baseline). An **attempt** is 5 consecutive accepted beats (≈ 4 s).

![ECG processing on a real ECG-ID record](docs/figures/ecg_pipeline.png)

## 9. Synthetic EEG generation methodology

Implemented in [`synthetic_eeg/`](src/ecgauth/synthetic_eeg/); full description in
[docs/synthetic_eeg.md](docs/synthetic_eeg.md).

* **Signal model:** per channel, an aperiodic 1/f^χ background plus Gaussian theta, alpha, beta and gamma peaks
  (specparam-style); channels correlated by inter-electrode distance (exp(−d/ℓ), Cholesky); slow amplitude envelopes;
  sensor noise, mains, drift; blinks, muscle bursts and electrode pops. 10 channels (Fp1-O2), 160 Hz.
* **Hierarchy:** population → subject → session → recording. A subject parameter is μ + **λ**·σ_between·z;
  session and recording jitter use the real within-subject variability.
* **Calibration:** summary statistics of **60 real resting recordings of 30 people** (eegmmidb S001-S030, eyes
  open and closed), plus an estimator-matched correction. No raw EEG or per-subject value is stored.
* **Identity strength λ:** scenario A = 0 (no stable identity), B = 0.25, C = 0.5, D = 1.0 (the real
  between-person spread of single recordings).
* **Validation:** identity controls (label permutation, random identity, metadata-only, session-index leakage) all
  behave as expected; against 30 **held-out** real subjects, band powers and channel correlations mostly match, but
  synthetic EEG is Gaussian, overstates alpha reactivity, and a classifier separates it from real EEG (AUC
  0.98-0.995). **It is a controlled simulation, not human EEG.**

![Synthetic EEG](docs/figures/synthetic_eeg_waveforms.png)

## 10. EEG authentication

[`signal/eeg.py`](src/ecgauth/signal/eeg.py) and [`features/eeg.py`](src/ecgauth/features/eeg.py): notch and
1-45 Hz band-pass, 4-s epochs with a robust artefact flag, and 135 features per epoch (band powers, spectral
peaks and 1/f parameters, asymmetry, Hjorth parameters, connectivity). The verifier is a shrinkage-LDA projection
learned on development subjects; the template is the mean of the enrollment epochs; a probe epoch is scored by
cosine similarity and calibrated to a log-likelihood ratio. The same code runs on synthetic EEG and on real EEG
(EEGMAT).

## 11. Multimodal ECG + EEG fusion

[`fusion/fusion.py`](src/ecgauth/fusion/fusion.py): each modality's score is calibrated to a log-likelihood
ratio by logistic regression on development persons (an uninformative modality is calibrated to zero). Compared
rules: **sum** (default), learned weights, quality-weighted, adaptive quality-dependent weights, **AND / OR**,
**sum + per-modality floor**, and feature-level concatenation with one LDA verifier. A missing modality falls back
to the available one with its own threshold.

## 12. Authentication modes

| Mode | Input | Decision |
|---|---|---|
| `ecg` | ECG recording (WFDB in a ZIP, 500 Hz) | 5-beat attempts; accept if more than half pass |
| `eeg` | EEG recording (`.npz` from the generator, 160 Hz) | 4-s epochs; accept if more than half pass |
| `fusion` | both | calibrated sum per attempt pair; falls back to one modality if the other is missing |

Two **security profiles**, chosen by the operator at start-up (`--profile`), never by the claimant:

| | `standard` (default) | `hardened` |
|---|---|---|
| ECG scoring | mean of beats (all published numbers) | min of beats, own calibration |
| Evidence shown | LLR values | accept / reject and attempt counts only |
| Extra checks | quality warnings | quality gate, lockout after 5 rejections, no re-enrollment from the app |

| ECG only | EEG only |
|---|---|
| ![ECG-only verification](docs/screenshots/verify_ecg_only.png) | ![EEG-only verification](docs/screenshots/verify_eeg_only.png) |

## 13. Dataset information

| Dataset | People / recordings | Use | Licence |
|---|---|---|---|
| **ECG-ID** 1.0.0 (Lugovaya 2005) | 90 / 310 lead-I recordings, 20 s, 500 Hz; 20 people on several days | Track A; ECG of Track C | ODC-By 1.0 |
| **EEG Motor Movement/Imagery** 1.0.0, S001-S030 | 30 / 60 one-minute resting recordings (10 of 64 channels, 160 Hz) | generator calibration (summary statistics only) | ODC-By 1.0 |
| eegmmidb S031-S060 | 30 / 60, never used for calibration | held-out realism validation | ODC-By 1.0 |
| **EEG During Mental Arithmetic Tasks** 1.0.0 | 36 (31 usable) / rest + task, 10 of 19 EEG channels + ECG, 500 Hz | Track D2 (real paired) | ODC-By 1.0 |
| **MIT-BIH Polysomnographic** 1.0.0 | 11 of 16 (C3-O1 records) / one night each | Track D1 (real paired) | ODC-By 1.0 |
| Synthetic EEG | configurable | Track B; EEG of Track C | generated |

Downloads come from PhysioNet's open-data mirror and are checked against the published SHA-256 sums; raw data are
not committed. The repository contains only the original 5-person ECG-ID subset (for offline tests) and demo files.
Details: [data card](docs/data_card.md), [data/README.md](data/README.md).

## 14. Experimental methodology

* **Four evidence tracks, never mixed:** **A** real ECG · **B** synthetic EEG · **C** real ECG + synthetic EEG
  (simulated pairing, one independent synthetic EEG session per ECG recording) · **D** real paired ECG + EEG.
* **Subject roles redrawn in every split:** `dev_fit` (projections), `dev_cal` + `dev_unknown` (calibration,
  thresholds, model selection), `enrolled` (earliest recording enrolls, the rest are probes), `unknown`
  (never enroll; impostors). 10 splits per seed, 5 seeds for stability.
* **No tuning on test data:** thresholds, calibration, fusion weights and model choices use development persons only.
* **Statistics:** FAR / FRR at development thresholds, EER, person-balanced EER with person-level bootstrap, and the
  Nadeau-Bengio corrected resampled t-test for paired comparisons over splits that share people.
* Full protocol and the 11 problems found and corrected during verification: [docs/methodology.md](docs/methodology.md).

## 15. Experimental results

Attempt = 5 heartbeats and/or one 4-s EEG epoch; 95% intervals. Every number below is generated in
[docs/results.md](docs/results.md) or [docs/results_stage2.md](docs/results_stage2.md) from
`experiments/results/*.json`.

### A. Real ECG (ECG-ID, 90 people)

| | Result |
|---|---|
| Dev-selected system, 10 splits | **EER 8.0% [6.6, 9.4]** vs never-enrolled impostors; person-balanced **6.5% [5.2, 7.9]**; cross-day 8.1% [5.2, 11.1] |
| Operating points | EER threshold: FRR 10.6%, FAR 6.4%. FAR ≤ 1% threshold: FAR 1.3%, **FRR 36%** |
| 5 seeds × 10 splits (waveform + LDA) | 6.9% [6.0, 7.8]; per-seed means 6.2-8.1% |
| v1 design (handcrafted features + closed-set Random Forest) | 11.9% [9.8, 14.0] |
| Noise robustness | EER 7.5-8.1% from clean down to 5 dB SNR (FRR 15% at 5 dB); gain and mains: no effect |
| Enrollment variants | second recording, multi-templates, quality filtering: ≤ 0.4 pp, not significant; subject-specific thresholds did not transfer. **Kept: one recording, global threshold** |

### B. Synthetic EEG (generated; 90 subjects, 5 seeds × 10 splits)

| Identity scenario | A (none) | B (weak) | C (moderate) | D (strong) |
|---|---|---|---|---|
| EEG-only EER, cross-session | **50.2%** (chance) | 37.8% | 25.5% | 14.8% |

The uncalibrated session-variability assumption matters as much as λ (λ = 0.5: 26% → 35% when it doubles).

### C. Simulated multimodal (real ECG + synthetic EEG; 5 seeds × 10 splits)

| EEG identity | ECG only | Score-sum fusion | Difference (corrected 95% CI) | Splits where fusion wins |
|---|---|---|---|---|
| A · none | 6.9% | 6.9% | +0.00 pp [-0.15, +0.15] | – |
| B · weak | 6.9% | 6.8% | -0.13 pp [-1.20, +0.93] | – |
| C · moderate | 6.9% | **6.0%** | -0.86 pp [-4.00, +2.28], p = 0.58 | 41 / 50 |
| D · strong | 6.9% | **4.4%** | -2.47 pp [-6.63, +1.69], p = 0.24 | 46 / 50 |

* Fusion helps only when EEG carries identity; the gain is consistent in direction but **not statistically
  confirmed** after correcting for overlapping splits.
* If the EEG stream is broken, fusion is **worse** than ECG alone (+3.0 pp in C, +9.5 pp in D); with very noisy EEG
  the sum is worse than ECG (9.1% vs 8.1%) and quality weighting limits the damage (8.4%).
* Learned, quality and adaptive weights never beat the plain calibrated sum.

![Identity strength vs fusion](docs/figures/s2_identity_strength.png)

### D. Real paired ECG + EEG

| Dataset | ECG only | EEG only | Fusion (sum) |
|---|---|---|---|
| **EEGMAT**, awake, 31 people, same pipeline as Track C | **10.0%** (cross-condition 13.8%) | 18.9% (23.8%) | 11.7% (15.8%): **+1.7 pp vs ECG**, CI [-8.6, +12.0] |
| **MIT-BIH PSG**, sleep, 11 people, 1 EEG channel | 13.0% | 37.3% | 33.6% (pre-specified rule) |

> **Multimodal fusion did not outperform ECG alone on the tested real paired datasets.** Both are single-session
> and small. Natural ECG-EEG pairing vs random re-pairing made no detectable difference (-0.8 pp, p = 0.80).

![Real paired data](docs/figures/s2_real_paired.png)

## 16. Security evaluation

| Test | Result |
|---|---|
| Vault tampering (10 cases) | all fail closed |
| Template substitution (attacker can write the data directory) | before: accepted and secret released; **now: sealed templates fail closed** |
| Re-enrollment takeover (found in review) | before: re-enrolling as a victim released the victim's secret; **fixed** |
| Duplicate-submission check | catches re-uploads (100%); **evaded** by resampling a file by 1% (0% flagged, 100% accepted). Not replay protection |
| Heartbeat splicing, 3 of 5 attacker beats (5 seeds × 10 splits) | `standard` profile **35%** accepted; `hardened` **8%**, but EER +1.7 pp, zero-effort FAR +1.7 pp at the EER threshold and **+17 pp genuine rejection** at FAR ≤ 1% |
| Signal-level splice through the app | `standard` 10/25, `hardened` 1/25 accepted |
| Stolen ECG + attacker's own EEG (synthetic, scenario C / D) | sum rule 79% / 50%; sum + floor 49% / 22% |
| Replay of a complete genuine recording | accepted at the genuine rate by every rule: **no liveness** |

The vault performs **biometric-gated key release**: whoever holds the vault file and its key decrypts without any
biometric. Threat model, key management and all remaining vulnerabilities: [docs/threat_model.md](docs/threat_model.md);
profile decision: [docs/security_profiles.md](docs/security_profiles.md).

## 17. Application screenshots

Real screenshots of the local app with the bundled demo files (ECG from ECG-ID persons who are not in the training
data, synthetic EEG). The noisy recording was made by adding noise to a demo file.

| Enrollment | ECG + EEG accepted (`standard`) |
|---|---|
| ![Enrollment](docs/screenshots/enroll.png) | ![Fusion accepted, standard profile](docs/screenshots/verify_fusion_standard.png) |
| **Never-enrolled outsider rejected** | **Same verification, `hardened` profile (no scores shown)** |
| ![Outsider rejected](docs/screenshots/verify_rejected_outsider.png) | ![Fusion accepted, hardened profile](docs/screenshots/verify_fusion_hardened.png) |
| **Signal-quality warning (noisy ECG)** | **Re-submitted enrollment file rejected** |
| ![Quality warning](docs/screenshots/verify_quality_warning.png) | ![Duplicate rejected](docs/screenshots/verify_duplicate_rejected.png) |

## 18. Installation and setup

Python 3.12 or 3.13. The exact environment used for all results:

```bash
git clone https://github.com/Chiranthan7/ECG-EEG-Multimodal-Biometric-Authentication-Using-Machine-Learning.git
```

```bash
cd ECG-EEG-Multimodal-Biometric-Authentication-Using-Machine-Learning
```

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install --no-deps -r requirements-lock.txt && pip install --no-deps -e . && pip check
```

Or the newest compatible versions: `pip install -e ".[app,dev]"`.

## 19. Running the application

```bash
ecgauth app
```

Open http://127.0.0.1:7860 (local only; no public link; Gradio analytics disabled). Enroll with
`demo_samples/Person_04_enroll_*`, verify with `Person_04_verify_*`, present `Person_33_verify_*` (never
enrolled) as Person_04, or re-submit a file. For the hardened profile:

```bash
ecgauth app --profile hardened
```

Set `ECGAUTH_VAULT_PASSPHRASE` to derive the vault key from a passphrase instead of a key file stored next to the vault.

## 20. Running experiments

Data (760 MB in total; ECG-ID alone is 16 MB):

```bash
ecgauth download all
```

Main suite (Tracks A-C, robustness, attacks; about 1 h on 4 cores):

```bash
ecgauth experiments --config experiments/configs/full.yaml
```

Stage-2 studies (enrollment, security profiles, multi-seed, controls), real paired data, generator validation:

```bash
ecgauth stage2 all && ecgauth paired-real && ecgauth validate-eeg && ecgauth validate-eeg-heldout
```

Security evaluation, figures and generated reports:

```bash
ecgauth security && ecgauth figures && ecgauth report
```

Commands, runtimes and determinism vs stability: [docs/reproducibility.md](docs/reproducibility.md).

## 21. Running tests

```bash
pytest
```

116 tests (115 offline, 1 slow generator validation), about 30 s. CI runs lint and tests in the locked environment
on Python 3.12 and 3.13, the newest dependencies, and an end-to-end smoke run of the documented commands.

## 22. Project structure

```
src/ecgauth/
  data/            PhysioNet downloader (checksums), ECG-ID, EEGMAT, MIT-BIH PSG loaders
  signal/          ECG + EEG preprocessing, R-peaks, quality, perturbations
  features/        ECG (waveform, fiducial, spectral, legacy) and EEG features
  synthetic_eeg/   generator, calibration, validation, held-out realism tests
  models/          open-set verifiers (+ RF baseline), attempt scoring rules
  fusion/          calibration, score / decision fusion, missing-modality fallback
  evaluation/      metrics, person bootstrap, corrected resampled t-test
  experiments/     protocol, pipelines, runner E1-E7, Stage-2 studies, real paired data
  security/        AES-GCM vault + sealer, duplicate check, attacks S1-S10
  application/     inputs, sealed template store, service, Gradio UI, artifacts
  reporting/       figures, diagram, results.md and results_stage2.md generators
  cli.py           `ecgauth` command
tests/             116 pytest tests
experiments/       configs/ and results/ (JSON written by the commands above)
docs/              documentation index, methodology, architecture, results, security, data / model cards
artifacts/         background models for the app (trained on persons disjoint from the demo users)
demo_samples/      demo ECG (ECG-ID) and synthetic EEG files
notebooks/         result overview and generator explorer
data/              5-person ECG-ID subset for offline tests (raw downloads are git-ignored)
legacy/v1/         the original notebook, results and figures (unchanged)
```

Documentation index: **[docs/README.md](docs/README.md)**.

## 23. Limitations

* **Multimodal conclusions come from simulation.** Synthetic EEG is distinguishable from real EEG, its identity
  exists only in the parameters we vary, and its session variability is an assumption.
* **On real paired data (single session, 31 + 11 people) fusion did not beat ECG alone**, and no multi-day real
  paired ECG + EEG data were available.
* **Small, narrow populations:** ECG-ID is 90 people from one lab and device; cross-day results rest on 20 people.
* **Operating point:** at FAR ≤ 1%, about a third of genuine attempts are rejected.
* **Security:** no liveness or replay protection; splicing accepted under the default profile; sealed records have no
  rollback protection; gated key release, not key derivation; no audit log.

Full list with status: [docs/limitations.md](docs/limitations.md).

## 24. Future research

1. Record **multi-day paired ECG + EEG** (≥ 50 people, ≥ 3 days, ethics approval) to test whether the simulated
   conclusions hold.
2. Apply the paired pipeline to larger single-night datasets (e.g. the PhysioNet 2018 challenge PSGs) and to ISRUC-Sleep
   (two nights per person) once access is clarified.
3. Make the generator less Gaussian (e.g. neural-mass models) and calibrate session variability from multi-session EEG.
4. Live acquisition with challenge-response and presentation-attack detection (ISO/IEC 30107-3).
5. Template protection and fuzzy-extractor key binding with measured key entropy; rollback protection.

## 25. References

1. T. S. Lugovaya, *Biometric human identification based on electrocardiogram*, MSc thesis, ETU "LETI", 2005. ECG-ID Database, PhysioNet, doi:10.13026/C2J01F.
2. G. Schalk et al., "BCI2000: A General-Purpose Brain-Computer Interface (BCI) System," *IEEE TBME* 51(6), 2004. EEG Motor Movement/Imagery Database, PhysioNet, doi:10.13026/C28G6P.
3. I. Zyma et al., "Electroencephalograms during Mental Arithmetic Task Performance," *Data* 4(1):14, 2019. EEG During Mental Arithmetic Tasks, PhysioNet, doi:10.13026/C2JQ1P.
4. Y. Ichimaru and G. B. Moody, "Development of the polysomnographic database on CD-ROM," *Psychiatry and Clinical Neurosciences* 53(2), 1999. MIT-BIH Polysomnographic Database, PhysioNet.
5. A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation* 101(23), 2000.
6. T. Donoghue et al., "Parameterizing neural power spectra into periodic and aperiodic components," *Nature Neuroscience* 23, 2020.
7. J. Pan and W. J. Tompkins, "A Real-Time QRS Detection Algorithm," *IEEE TBME* 32(3), 1985.
8. N. Poh and S. Bengio, "Can Chimeric Persons Be Used in Multimodal Biometric Authentication Experiments?," MLMI 2005, LNCS 3869, 2006.
9. C. Nadeau and Y. Bengio, "Inference for the Generalization Error," *Machine Learning* 52, 2003.
10. P. Melzi et al., "ECG Biometric Recognition: Review, System Proposal, and Benchmark Evaluation," *IEEE Access*, 2023 ([arXiv:2204.03992](https://www.arxiv.org/abs/2204.03992)).
11. S. Barra et al., ECG + EEG fusion for biometric recognition, ICIAP 2015 workshops, Springer LNCS, doi:10.1007/978-3-319-23222-5_5.
12. S. Eberz et al., "Broken Hearted: How To Attack ECG Biometrics," NDSS 2017.
13. N. Brümmer and J. du Preez, "Application-independent evaluation of speaker detection," *Computer Speech & Language* 20, 2006.
14. Y. Dodis, L. Reyzin, A. Smith, "Fuzzy Extractors," EUROCRYPT 2004; A. Juels, M. Wattenberg, "A Fuzzy Commitment Scheme," ACM CCS 1999.
15. M. Dworkin, NIST SP 800-38D (GCM), 2007; RFC 5869 (HKDF); ISO/IEC 19795, 30107, 24745.

---

**Authors.** Final-year project (*Project Work – 2*, 24AM7PWPW2), B.E. Artificial Intelligence and Machine Learning,
B.M.S. College of Engineering, Bengaluru: **C M Chiranthan Gowda** (lead), Anand Naik H, Amogh G, Om Arya B S.
Guide: Prof. Spoorthi G S. Version history: [CHANGELOG.md](CHANGELOG.md).

**License.** Code: MIT ([LICENSE](LICENSE)). PhysioNet data: Open Data Commons Attribution 1.0 (cite as above).
