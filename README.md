# Multimodal ECG + EEG Biometric Verification

**Real ECG, calibrated synthetic EEG, real paired validation data, open-set evaluation, fusion, robustness and security analysis.**

[![tests](https://github.com/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning/actions/workflows/tests.yml/badge.svg)](https://github.com/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-lightgrey)

A research prototype that asks: **when does combining ECG and EEG actually improve biometric
verification, and when does it not?** It verifies people from **real ECG** (90 people, PhysioNet
ECG-ID), generates **synthetic EEG** whose identity information can be dialled from none to real-world
spread, fuses the two at feature, score and decision level, checks the conclusions on **real paired
ECG + EEG** recordings, and attacks the whole system. A small local app locks a secret with AES-256-GCM
and releases it only after verification.

> **Scope, stated plainly.** ECG is real. **Most EEG is synthetic**, and the main multimodal results
> pair real ECG persons with synthetic EEG subjects (*chimeric*): they describe a simulation. The only
> real paired ECG + EEG data available are single-session and small (31 + 11 people), and there **fusion
> did not beat ECG alone**. The vault does **biometric-gated key release**, not biometric key
> derivation. An uploaded file cannot prove liveness. This is not a security product.

![Identity strength vs fusion](docs/figures/s2_identity_strength.png)

## Key results

Attempt = 5 heartbeats (≈ 4 s) and/or one 4-s EEG epoch. Every threshold, calibration, weight and model
choice comes from development persons; evaluation persons include **never-enrolled impostors**. Intervals
are 95%. Full generated tables: [results.md](docs/results.md) (main suite) and
[results_stage2.md](docs/results_stage2.md) (Stage 2).

### Real ECG (Track A, ECG-ID, 90 people)

| | Result |
|---|---|
| Dev-selected system, 10 splits | **EER 8.0% [6.6, 9.4]** vs never-enrolled impostors; person-balanced (every person counts once) **6.5% [5.2, 7.9]**; cross-day 8.1% [5.2, 11.1] (20 people) |
| Operating points (thresholds from development data) | EER threshold: FRR 10.6%, FAR 6.4%. FAR ≤ 1% threshold: FAR 1.3%, **FRR 36%** |
| Stability over 5 seeds × 10 splits (fixed waveform + LDA) | 6.9% [6.0, 7.8]; per-seed means 6.2-8.1% (seed 0, used above, is the least favourable) |
| v1 design (handcrafted features + closed-set Random Forest) | 11.9% [9.8, 14.0] |
| Noise robustness | EER 7.5-8.1% from clean down to 5 dB SNR (FRR rises to 15% at 5 dB); gain and mains hum: no effect |
| Enrollment | a second (same-day) enrollment recording, multi-templates or quality filtering: ≤ 0.4 pp, not significant. Subject-specific (Z-norm) thresholds lower EER by 1.3 pp but their thresholds do not transfer (FRR at FAR 1%: 69% vs 36%), and the gain vanishes with an independent cohort. **Kept: one recording, global threshold.** |

### Synthetic EEG (Track B, generated)

| | Result |
|---|---|
| EEG-only EER by identity strength (5 seeds × 10 splits) | **A 50.2%** (no identity = chance) · B 37.8% · C 25.5% · D 14.8%; per-seed spread ≤ 2.2 pp |
| Shortcut controls | label-permutation null, random identity per recording and generator metadata are all at chance; no session-index leakage (p = 0.62). The signal-quality index carries some identity (35.5% EER in D): it depends on EEG amplitude |
| Main assumption | session-to-session variability is not measurable in the calibration data; doubling it raises EER from 26% to 35% (λ = 0.5) |
| Realism vs 30 **held-out** real subjects | band powers mostly within 0.3 SD (delta -0.6 SD eyes closed), channel-correlation pattern r = 0.92-0.97; but synthetic EEG is Gaussian (kurtosis ≈ 0 vs 1.3-2.0 real), alpha reactivity is overstated, and a classifier tells real from synthetic with **AUC 0.98-0.995**. It is *not* realistic EEG |

### Simulated multimodal (Track C: real ECG + synthetic EEG, chimeric; 5 seeds × 10 splits)

| | ECG only | Score-sum fusion | Difference (corrected 95% CI) | Splits where fusion is better |
|---|---|---|---|---|
| A · no EEG identity | 6.9% | 6.9% | +0.00 pp [-0.15, +0.15] | – |
| B · weak | 6.9% | 6.8% | -0.13 pp [-1.20, +0.93] | – |
| C · moderate | 6.9% | **6.0%** | -0.86 pp [-4.00, +2.28], p = 0.58 | 41 / 50 (all 5 seeds) |
| D · strong | 6.9% | **4.4%** | -2.47 pp [-6.63, +1.69], p = 0.24 | 46 / 50 (all 5 seeds) |

* **Fusion helps only when EEG carries identity** (EEG-only EER ≲ 30%), the gain is larger for cross-day
  probes (C -1.5 pp, D -3.7 pp), and it is **consistent in direction but not statistically confirmed**
  under a correction for overlapping splits (Stage 1's p = 0.004 / 0.002 were anti-conservative).
* **Fusion trusts EEG.** If the EEG stream is broken (permuted at test time) fusion becomes worse than ECG
  alone (+3.0 pp in C, +9.5 pp in D). With heavily noisy EEG, the plain sum is worse than ECG (9.1% vs 8.1%);
  quality weighting limits the damage (8.4%).
* **Simplest is best:** learned, quality and adaptive weights never beat the calibrated sum.
* **Compromised modality:** a stolen ECG plus the attacker's EEG passes the sum rule 79% (C) / 50% (D);
  a per-modality floor cuts this to 49% / 22% at +9-10 pp genuine rejection; AND to 24% / 14% at much higher
  rejection. Replay of both signals passes every rule.

### Real paired ECG + EEG (Track D)

| | ECG only | EEG only | Fusion (sum) |
|---|---|---|---|
| **D2** EEGMAT, awake, 31 people, same pipeline as Track C | **10.0%** (cross-condition 13.8%) | 18.9% (23.8%) | 11.7% (15.8%): **+1.7 pp vs ECG**, CI [-8.6, +12.0] |
| **D1** MIT-BIH PSG, sleep, 11 people, 1 EEG channel | 13.0% | 37.3% | 33.6% (pre-specified sum); post-hoc rules mixed |

Natural ECG-EEG pairing vs random re-pairing made no detectable difference (D2: -0.8 pp, p = 0.80),
consistent with the independence assumed in Track C. **No public dataset with paired ECG + EEG on several
days was found** ([survey](docs/paired_data.md)).

### Security

| | Result |
|---|---|
| Duplicate-submission check | catches re-uploads of the enrollment file or an accepted probe (100%); **evaded** by resampling the file by 1% (0% flagged, 100% accepted) or adding 20 dB noise. Not replay or liveness protection |
| Heartbeat splicing (3 of 5 beats from the attacker; 5 seeds × 10 splits) | default `standard` profile (mean of beats) accepts **35%**; operator-selectable `hardened` profile (min of beats, own calibration) **8%**, but EER +1.7 pp, zero-effort FAR +1.7 pp at the EER threshold and **+17 pp genuine rejection at FAR ≤ 1%** ([security profiles](docs/security_profiles.md)). Through the app (signal-level splice): 10/25 vs 1/25 accepted |
| Re-enrollment takeover (found in review) | before: re-enrolling as a victim released the victim's secret; **fixed** (secret destroyed on replacement; hardened profile refuses replacement) |
| Template substitution (attacker writes the data directory) | v2.0 plaintext store: attacker accepted, secret released. **v2.1: templates sealed with AES-256-GCM, fails closed** |
| Vault tampering | 10 / 10 cases fail closed |

## Contents

[Objectives](#research-objectives) · [Architecture](#architecture) · [Data](#data-and-provenance) ·
[Synthetic EEG](#synthetic-eeg-methodology) · [Pipelines and fusion](#authentication-pipelines-and-fusion) ·
[Protocol](#experimental-protocol-and-statistics) · [Figures](#figures) · [Security](#security-findings) ·
[Limitations](#limitations) · [Install](#install-and-reproduce) · [App](#application) ·
[Layout](#repository-layout) · [References](#references)

## Research objectives

1. A leakage-free **open-set** ECG verification baseline on all 90 ECG-ID persons.
2. A **calibrated, configurable synthetic EEG generator** with controllable identity strength, validated
   against held-out real EEG and protected by shortcut controls.
3. A fair comparison of ECG-only, EEG-only and feature-, score- and decision-level fusion, with negative
   controls, multiple seeds and statistics that respect overlapping splits.
4. An independent check on **real paired** ECG + EEG.
5. **Robustness**, **attack** and **template-security** evaluation, and an honest threat model.
6. A tested, reproducible codebase and a local demo.

**Not claimed:** novelty of ECG biometrics or of ECG + EEG fusion (both are published; see
[methodology](docs/methodology.md#1-research-question-and-positioning)), real multimodal performance,
liveness, or production security.

## Architecture

![Architecture](docs/figures/architecture.png)

## Data and provenance

| Data | Use | Source, licence |
|---|---|---|
| **ECG-ID** 1.0.0: 310 lead-I recordings, 90 persons, 20 s at 500 Hz; 20 persons on several days | Track A; ECG of Track C | PhysioNet, ODC-By 1.0 |
| **eegmmidb** 1.0.0, S001-S030: 60 resting recordings (eyes open R01 / closed R02), 10 of 64 channels, 160 Hz | generator calibration (summary statistics only) | PhysioNet, ODC-By 1.0 |
| **eegmmidb** S031-S060 (never used for calibration) | held-out realism validation | PhysioNet, ODC-By 1.0 |
| **EEGMAT** 1.0.0: 36 people (31 usable), 19-ch EEG + ECG, rest + arithmetic task | Track D2 | PhysioNet, ODC-By 1.0 |
| **MIT-BIH Polysomnographic** 1.0.0: 11 C3-O1 records | Track D1 | PhysioNet, ODC-By 1.0 |
| **Synthetic EEG** | Track B; EEG of Track C | generated; reproducible from config + seed |

All downloads come from PhysioNet's official open-data mirror with SHA-256 verification
(`ecgauth download …`); raw data are not committed. See the [data card](docs/data_card.md).

## Synthetic EEG methodology

10-channel time series ([method](docs/synthetic_eeg.md), [code](src/ecgauth/synthetic_eeg/generator.py)):
aperiodic 1/f background plus theta / alpha / beta / gamma peaks (specparam-style), distance-based channel
correlation, waxing and waning rhythms, session and recording jitter, electrode gains, blinks, muscle
bursts, electrode pops, mains and drift. Calibrated on summary statistics of 60 real resting recordings.
**Identity strength λ** scales only the between-person spread: A (λ = 0), B (0.25), C (0.5), D (1.0 = the
real between-person spread of single recordings). Limitations, realism tests and alternatives considered:
[synthetic_eeg.md §8-11](docs/synthetic_eeg.md#8-independent-validation-against-held-out-real-eeg-stage-2).

![Realism](docs/figures/s2_eeg_realism.png)

## Authentication pipelines and fusion

* **ECG** ([code](src/ecgauth/signal/ecg.py)): notch + 0.5-40 Hz band-pass; Pan-Tompkins-style R-peaks
  (adaptive threshold, T-wave rejection, search-back, polarity vote; 99.2% sensitivity / 99.1% PPV on
  3,059 annotations); flat-line and artefact masks; beat quality control; z-normalised beat waveform.
* **EEG** ([code](src/ecgauth/features/eeg.py)): notch + 1-45 Hz, 4-s epochs with a robust artefact flag,
  135 features (band powers, peaks, asymmetry, Hjorth, connectivity).
* **Verifiers** ([code](src/ecgauth/models/verifiers.py)): open-set, enroll without retraining (LDA +
  cosine, z-score, kNN, correlation); background learned on development persons. Closed-set RF = v1 baseline.
* **Fusion** ([code](src/ecgauth/fusion/fusion.py)): logistic calibration to log-likelihood ratios; score
  sum (default), learned weights, quality weights, adaptive quality-dependent weights; decision AND / OR /
  sum + per-modality floor; feature-level concatenation; missing-modality fallback.

## Experimental protocol and statistics

* **Subject roles redrawn in each split:** `dev_fit` (projections), `dev_cal` + `dev_unknown`
  (calibration, thresholds, model selection), `enrolled` (earliest recording enrolls, the rest are probes),
  `unknown` (never enroll, attack). 10 splits per seed; 5 seeds for the stability study.
* **Tracks never mixed:** A real ECG · B synthetic EEG · C real ECG + synthetic EEG (one independent
  synthetic EEG session per ECG recording) · D real paired ECG + EEG.
* **Statistics:** FAR / FRR at development thresholds, EER, person-balanced EER with person-level
  bootstrap, and the **Nadeau-Bengio corrected resampled t-test** for paired comparisons over splits that
  share people.
* **Stage-2 verification** found and fixed 11 problems in Stage 1, including EEG epoch reuse in Track C,
  split seeds that ignored the master seed, anti-conservative p-values and plaintext templates:
  [methodology.md §8](docs/methodology.md#8-stage-2-verification-errors-found-and-how-they-were-corrected).
  Narrative: [stage2_report.md](docs/stage2_report.md).

## Figures

| | |
|---|---|
| ![multi-seed](docs/figures/s2_multiseed_fusion.png) | ![controls](docs/figures/s2_identity_controls.png) |
| ![real paired](docs/figures/s2_real_paired.png) | ![enrollment](docs/figures/s2_enrollment.png) |
| ![ECG verifiers](docs/figures/ecg_verifier_comparison.png) | ![robustness](docs/figures/robustness.png) |

More: [docs/figures/](docs/figures/).

## Security findings

Threat model, attack matrix, key management and privacy: [docs/threat_model.md](docs/threat_model.md).

![Splicing defences](docs/figures/s2_splicing_defences.png)

* **Gated release, not key derivation.** Whoever holds the vault file and its KEK decrypts without any
  biometric; key-file mode keeps the key next to the vault, so use passphrase mode
  (`ECGAUTH_VAULT_PASSPHRASE`).
* **Templates are sealed** (AES-256-GCM, HKDF subkey of the KEK, user-bound): substitution, editing and
  plaintext downgrade fail closed.
* **No liveness:** a different genuine recording of the victim is accepted at the genuine rate; full
  replay of both modalities passes every fusion rule.
* **Two security profiles**, fixed by the operator: `standard` (default; mean-of-beats, evidence shown, the
  basis of every number above) and `hardened` (min-of-beats with its own calibration, no score disclosure,
  quality gate, lockout after 5 rejections, no re-enrollment from the app). Hardened blocks most splicing but
  costs genuine users and raises zero-effort FAR at the EER threshold, so it is not the default
  ([decision](docs/security_profiles.md)). Neither profile stops replay of a complete recording.
* **Wrong vault passphrase** is detected immediately (key-check value), not later as "tampered templates".

## Limitations

* **Multimodal conclusions come from simulation.** Synthetic EEG is distinguishable from real EEG, its
  identity exists only in the parameters we vary, and its session variability is an assumption. On real
  paired data (one session) fusion did not help.
* **Small, narrow populations:** ECG-ID is 90 people from one lab and device; cross-day results rest on 20
  people; repeated splits share people, so intervals describe this population.
* **Operating point:** at FAR ≤ 1%, about a third of genuine attempts are rejected; errors concentrate in a
  few users.
* **Security:** no liveness or replay protection; splicing accepted under the default profile (35% at 3 of 5 beats);
  sealed records have no rollback protection; gated key release only; no audit log.

## Install and reproduce

```bash
git clone https://github.com/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning.git
```

```bash
cd ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning
```

```bash
pip install --no-deps -r requirements-lock.txt && pip install --no-deps -e .
```

Tests (offline, about 30 s):

```bash
pytest
```

Data (760 MB in total; ECG-ID alone is 16 MB) and the main experiments (about 1 h on 4 cores):

```bash
ecgauth download all
```

```bash
ecgauth experiments --config experiments/configs/full.yaml
```

Stage-2 studies, real paired data, generator validation, security, figures and reports:

```bash
ecgauth stage2 all && ecgauth paired-real && ecgauth validate-eeg && ecgauth validate-eeg-heldout
```

```bash
ecgauth security && ecgauth figures && ecgauth report
```

Every command with its runtime, and determinism vs stability: [docs/reproducibility.md](docs/reproducibility.md).
CI runs the locked environment on Python 3.12 and 3.13, the newest dependencies, and an end-to-end smoke run.

## Application

```bash
ecgauth app
```

For the hardened security profile:

```bash
ecgauth app --profile hardened
```

The app opens at http://127.0.0.1:7860, runs locally (no share link, analytics off) and has four tabs:
**Enroll** (ID, ECG and/or EEG, optional secret), **Verify** (ECG / EEG / fusion), **Enrolled users** and
**About & limitations**. Try it with the held-out files in [`demo_samples/`](demo_samples/): enroll with
`Person_04_enroll_*`, verify with `Person_04_verify_*`, present `Person_33_verify_*` (never enrolled) as
Person_04, or re-submit a file. Each decision states its reason, the per-modality evidence, signal-quality
warnings and the duplicate check.

![Demo](docs/screenshots/demo.gif)

## Repository layout

```
src/ecgauth/
  data/            PhysioNet downloader (checksums), ECG-ID, EEGMAT and MIT-BIH PSG loaders
  signal/          ECG + EEG preprocessing, R-peaks, quality, perturbations
  features/        ECG (waveform, fiducial, spectral, legacy) and EEG features
  synthetic_eeg/   generator, calibration, validation, held-out realism tests
  models/          open-set verifiers (+ RF baseline)
  fusion/          calibration, score / decision fusion, missing-modality fallback
  evaluation/      metrics, person bootstrap, corrected resampled t-test
  experiments/     protocol, pipelines, runner E1-E7, enrollment and multi-seed studies, Track D
  security/        AES-GCM vault + sealer, duplicate check, attacks S1-S10
  application/     inputs, sealed template store, service, Gradio UI, artifacts
  reporting/       figures, diagram, results.md and results_stage2.md generators
  cli.py           `ecgauth` command
tests/             116 pytest tests (115 offline + 1 slow)
experiments/       configs/ and results/ (JSON written by the commands above)
docs/              methodology, synthetic EEG, paired data, threat model, data / model cards, results, figures
artifacts/         background models for the app (trained on non-demo persons)
demo_samples/      held-out ECG (ECG-ID) and synthetic EEG files for the demo
notebooks/         result overview and generator explorer
legacy/v1/         the original notebook, results and figures (unchanged)
```

## References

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
15. M. Dworkin, NIST SP 800-38D (GCM), 2007; RFC 5869 (HKDF); ISO/IEC 19795 (performance testing), 30107 (presentation attack detection), 24745 (biometric information protection).

## Authors and history

Final-year project (*Project Work – 2*, 24AM7PWPW2), B.E. Artificial Intelligence and Machine Learning,
**B.M.S. College of Engineering**, Bengaluru. **C M Chiranthan Gowda** (lead), Anand Naik H, Amogh G,
Om Arya B S. Guide: Prof. Spoorthi G S.

Versions 2.0 and 2.1 are research and engineering upgrades of the original project. The original
notebook and its results are preserved in [`legacy/v1/`](legacy/v1/); every change is listed in
[CHANGELOG.md](CHANGELOG.md).

## License

Code: MIT ([LICENSE](LICENSE)). PhysioNet data (ECG-ID, eegmmidb, EEGMAT, MIT-BIH PSG): Open Data Commons
Attribution 1.0 (attribute as above).
