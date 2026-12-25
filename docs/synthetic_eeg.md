# Synthetic EEG generation: methodology and validation

> The generator produces **simulated** multichannel EEG calibrated to summary statistics
> of real resting-state recordings. It is a tool for controlled experiments: we can dial
> how much identity information the EEG carries and test fusion under known conditions.
> It is **not** equivalent to human EEG, and results obtained with it are not evidence that
> real EEG would behave the same way.

Code: `src/ecgauth/synthetic_eeg/` (`generator.py`, `calibration.py`, `validation.py`,
`spectral.py`, `montage.py`). Tests: `tests/test_synthetic_eeg.py`.

## 1. Why a generator, and why not random feature vectors

The v1 project attached rows of independently drawn numbers ("EEG features") to ECG
subject IDs. Those rows had no temporal structure, no spectral meaning, uncorrelated
"electrodes" (mean |r| ≈ 0.12) and an unknown, uncontrolled amount of identity information,
so no conclusion about fusion could be drawn from them.

The v2 generator instead produces **time series** whose spectra, channel correlations,
artefacts and identity information are explicit, documented and testable. Feature
extraction then runs on the signals exactly as it would on real EEG.

## 2. Signal model

For a recording with C channels, N samples and sampling rate fs:

**Spectral targets** (specparam/FOOOF-style parameterisation, Donoghue et al. 2020):

```
log10 P_ap,c(f) = offset_c - chi * log10 f                       (aperiodic 1/f background)
P_c(f) = P_ap,c(f) * [1 + sum_b (10^(g_b,c/10) - 1) * exp(-(f - f_b)^2 / (2 w_b^2))]
```

with oscillatory bands b ∈ {theta (≈6 Hz), alpha (individual alpha frequency, IAF), beta
(≈20 Hz), gamma (40 Hz, small and identity-free)}; `g_b,c` is the peak height in dB above
the background at channel c (a topography: alpha is strongest occipitally).

**Correlated channels (volume conduction).** Fourier coefficients are drawn as
`X_c(f) = sqrt(P_c(f) * fs * N / 2) * (L w(f))_c` with `w` i.i.d. complex Gaussian and `L`
the Cholesky factor of `R_ij = exp(-d_ij / l)`, where `d_ij` is the electrode distance on a
2-D head projection. Each channel then has exactly its target PSD (in expectation) and
channel coherence R; `l` is fitted to the real reference.

**Temporal variation.** The background and each band are synthesised separately; alpha and
beta are multiplied by slow log-normal envelopes (waxing and waning rhythms, normalised to
unit mean power so the spectrum is preserved).

**Recording disturbances** (all population-level, identical in distribution for every subject):

| Component | Model | Default |
|---|---|---|
| Electrode gain | per-session, per-channel lognormal (impedance) | SD 1 dB |
| Sensor noise | white Gaussian | 2 µV |
| Mains interference | 50 Hz sinusoid, random amplitude and phase | U(0, 3) µV |
| Slow drift | detrended random walk | SD 8 µV |
| Eye blinks | Poisson events; asymmetric Gaussian (rise 30-60 ms, fall 80-140 ms), 60-150 µV, frontal, decaying with distance from the eyes | 4/min (eyes closed) |
| Muscle (EMG) | Poisson bursts of 20-70 Hz noise, 0.3-1.5 s, Hann envelope, frontal/occipital weighted | 2/min, 5-20 µV |
| Electrode pops | step with 0.3 s exponential decay on one channel | 0.3/min, ±20-80 µV |

The ground truth of every artefact is stored with the recording (for validation only; it is
never given to the models).

**Defaults:** 10 channels (Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2), 160 Hz, 40 s, eyes
closed. Sampling rate, duration, channel subset, noise, artefact rates and every parameter
above are configurable (`GeneratorConfig`, CLI `ecgauth generate-eeg`).

## 3. Hierarchy and identity strength

`population -> subject -> session -> recording`

* **Subject parameters** (IAF, aperiodic exponent and offset, per-channel offsets, per-band
  peak heights and topography, theta/beta frequencies) are drawn as
  `mu + lambda * sigma_between * z`, z ~ N(0, 1).
* **Session jitter** (day-to-day variation) and smaller **recording jitter** are added around
  the subject values with SDs taken from the real data's within-recording variability
  (two 30-s halves). Session SD multiplier: 1.0; recording: 0.35. *Assumption:* the
  reference database has one session per subject, so true day-to-day variability could not
  be measured; half-recording variability (which also includes estimation noise) is used.
* **lambda is the identity strength.** It scales only the between-subject spread; session
  and recording variability are independent of it.

| Scenario | lambda | Meaning |
|---|---|---|
| A | 0 | No stable subject information. Every subject has the population parameters. Negative control. |
| B | 0.25 | Weak: subject differences small relative to session variation. |
| C | 0.5 | Moderate: detectable but heavily overlapped. |
| D | 1.0 | Strong: between-subject spread equals that measured on real EEG. Upper bound of this simulation. |

## 4. Calibration on real EEG

Reference: PhysioNet **EEG Motor Movement/Imagery Database** (`eegmmidb` 1.0.0; Schalk et al.
2004, BCI2000; Goldberger et al. 2000; ODC-By 1.0). **30 participants (S001-S030), 60 recordings**:
the 1-minute resting baselines R01 (eyes open) and R02 (eyes closed) of each participant, recorded
with 64 channels at 160 Hz (EDF; 65 signals including the annotation channel), of which the 10
montage channels Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2 are used. Preprocessing before measurement:
60 Hz notch (US mains), 1 Hz high-pass (2nd-order Butterworth, zero phase); spectra by median Welch
(2-s Hann windows); correlations after a 1-40 Hz band-pass. Downloaded from PhysioNet's official AWS open-data mirror and
checked against the published SHA-256 sums. Only summary statistics are stored
(`src/ecgauth/synthetic_eeg/reference_stats.json`, 48 KB); no raw EEG is redistributed.

Measured (eyes closed, 30 subjects): IAF 10.08 ± 1.12 Hz between subjects (within-recording
SD 0.76 Hz); aperiodic exponent 1.24 ± 0.29 (within 0.08); alpha peak 6.9 dB (Fp1) to
11.7 dB (O2) above the background; channel-correlation length 1.66 head radii.

**Estimator-matched correction.** The Welch estimator (2-s Hann windows) broadens narrow
peaks, and the 1/f fit of real EEG is lifted by beta peaks inside the fit range. So a
generator that used the measured numbers directly would *measure* about 2 dB less alpha and a
0.18 log10 higher offset than the real data. `estimate_generator_correction` generates
population recordings, measures them exactly like the real data, and adjusts the
targets (3 iterations, residual < 0.15 dB). Re-run with `ecgauth calibrate-eeg`.

## 5. Shortcut prevention

The EEG must not identify subjects through anything except its signal content.
* File names are random UUIDs; labels live in a separate table.
* Recording order is shuffled.
* Durations and sampling rates are identical for all subjects.
* Disturbances and artefacts come from the same distributions for every subject.
* Each recording has its own RNG stream derived from (seed, subject, session, recording),
  so subjects cannot be told apart through shared random state.

The negative control (Scenario A) checks this empirically: see below.

## 6. Validation (`experiments/results/eeg_validation.json`, 30 subjects x 3 sessions, seed 0)

| Scenario | lambda | Median feature ICC | Cross-session re-identification | Clean epochs |
|---|---|---|---|---|
| A | 0 | -0.007 | **0.000** (chance 0.033) | 0.95 |
| B | 0.25 | 0.215 | 0.167 | 0.94 |
| C | 0.5 | 0.481 | 0.350 | 0.93 |
| D | 1.0 | 0.768 | 0.650 | 0.83 |

* **Negative control passes across sessions:** with lambda = 0, features carry no subject information
  across sessions (ICC ≈ 0) and nearest-centroid re-identification is not above chance. *Within* one
  session, however, recordings share session-level parameters (jitter, electrode gains), so they
  resemble each other even at lambda = 0 (Stage 2, section 9): protocols must never pair enrollment and
  probe EEG from the same synthetic session.
* **Identity is monotone in lambda** for every feature group (spectral, peaks, asymmetry,
  Hjorth). Connectivity carries little identity by design: the correlation length is a
  population constant.
* **Spectra match the reference:** median log-PSD RMSE 0.095 (factor about 1.24) over 1-40 Hz.
  IAF mean 9.9-10.0 Hz vs 10.08 Hz real; exponent 1.25-1.27 vs 1.24; alpha topography within
  about 1 dB per channel (figure `docs/figures/synthetic_eeg_validation.png`).
* **Artefact rates follow the configuration** (blinks 4.15/min vs 4 configured). SNR (1-45 Hz vs >55 Hz
  floor) about 12.9 dB.

## 7. Known limitations (Stage 1 list; see section 10 for the Stage-2 update)

* Single aperiodic exponent: real EEG falls more steeply above about 30 Hz than one 1/f slope.
* Channel correlation is one distance-decay curve (MAE 0.12 vs real); real coherence is
  frequency- and region-specific.
* No event-related activity, no non-stationary state changes (drowsiness, eyes opening), no
  cross-frequency coupling, no individual artefact habits.
* Session variability is an assumption (half-recording SD), not a measurement.
* Identity is defined by the parameters we chose to vary. Real EEG identity may live in
  features this model does not contain.
* Calibrated on 30 young-to-middle-aged adults of one database and one amplifier.

## 8. Independent validation against held-out real EEG (Stage 2)

`ecgauth validate-eeg-heldout` → `experiments/results/eeg_realism.json`, figure
[s2_eeg_realism.png](figures/s2_eeg_realism.png). The generator (calibrated on S001-S030) is compared
with **S031-S060 of the same database, never used for calibration**: 30 real subjects vs 30 synthetic
subjects at lambda = 1 (the setting meant to reproduce the real between-subject spread), one 60-s
recording per state, processed by identical code. Main results (full table in
[results_stage2.md](results_stage2.md#synthetic-eeg-vs-held-out-real-eeg)):

| Property | Agreement |
|---|---|
| PSD shape (1-40 Hz) | eyes open: median log10 RMSE 0.11; eyes closed: 0.25 (synthetic falls off faster above ~15 Hz); synthetic between-subject spread 1.4-1.6x the real one |
| Band powers (relative) | eyes closed: theta, alpha, beta, gamma within 0.3 SD, delta lower (-0.6 SD); eyes open: within 0.25 SD except gamma (+0.42 SD) |
| Inter-channel correlation | pattern r = 0.94 (broadband) / 0.92 (alpha), MAE 0.07-0.16 |
| Temporal structure | alpha bursts, envelope variability and Hjorth parameters close in eyes-closed data; **synthetic EEG is Gaussian** (kurtosis ≈ 0.0-0.4 vs 1.3-2.0 real; skewness ≈ 0 vs 0.06-0.36 real); in eyes-open data faster autocorrelation decay, less envelope variability and higher Hjorth mobility (all KS p < 0.001) |
| Artefacts | frontal blink-like deflections: 6 vs 18 per minute (eyes closed), equal mean but different distribution (eyes open); less high-frequency (EMG-like) power |
| Recording condition | posterior alpha eyes-closed / eyes-open ratio 4.6 synthetic vs 2.2 real: reactivity overstated |
| Distinguishability | a classifier separates real from synthetic 4-s epochs with **AUC 0.98-0.995** (0.80-0.85 with spectral features only) |
| Subject consistency | real: 93% within-recording and 53% eyes-open vs eyes-closed re-identification; synthetic: 83-90% within recording at every lambda (session-level similarity, not identity) and only 13-30% across states |

**Interpretation.** The generator reproduces the *summary statistics it was built to reproduce*
(spectral shape, band powers, spatial correlation) on new people, but it is **not realistic EEG** at the
level of waveforms: it is Gaussian, its artefacts are simpler, its eyes-closed/open contrast is too strong,
and a simple classifier can tell it apart. Real EEG identity is also more stable across recording
conditions than the generator's: the generator places identity only in the parameters it varies.

## 9. Identity controls and sensitivity (Stage 2)

`ecgauth stage2 multiseed` → `experiments/results/stage2.json`, figures
[s2_identity_controls.png](figures/s2_identity_controls.png),
[s2_identity_strength.png](figures/s2_identity_strength.png),
[s2_session_variability.png](figures/s2_session_variability.png).

* **Multiple seeds** (5 master seeds x 10 splits, 90 subjects): Track B EER 50.2% (A), 37.8% (B),
  25.5% (C), 14.8% (D); per-seed means vary by at most 2.2 percentage points.
* **Label-permutation test** (per split, 200 permutations of subject labels on the score matrix): identity is
  detected in 10% of splits at lambda = 0 (nominal rate 5%; 1 of 10 splits) and in 100% of splits for B, C, D.
* **Random identity assignment** (every recording generated from a random subject, lambda unchanged):
  chance in every scenario (49.7-50.3%).
* **Generator metadata only** (artefact counts and amplitudes, recording ID): chance (50.5%), never significant.
* **Signal-quality index only**: *not* at chance for lambda > 0 (35.5% in D). The SQI depends on EEG
  amplitude, which is a subject parameter; quality-weighted fusion therefore uses some identity. This is a
  legitimate property, not a leak, but it must be kept in mind.
* **Session-index leakage**: cross-subject similarity does not depend on sharing a session index
  (Mann-Whitney p = 0.62).
* **Same-session fingerprint**: two recordings of the *same* synthetic session identify each other even at
  lambda = 0 (Track C sensitivity variant: same-day EEG EER 8.4% at lambda = 0). Track C therefore uses an
  independent EEG session per ECG recording.
* **Identity strength** (seed 0): EEG-only EER falls smoothly 51% → 47% → 38% → 31% → 26% → 22% → 19% → 15%
  for lambda = 0, 0.1, 0.25, 0.375, 0.5, 0.625, 0.75, 1.
* **Session variability** (an assumption: default = real within-recording SD): at lambda = 0.5, EEG-only EER
  is 22% / 26% / 35% / 45% for 0.5x / 1x / 2x / 4x. **This uncalibrated parameter moves the results as much
  as lambda does**; eegmmidb has one session per subject, so it cannot be calibrated here.

## 10. Limitations (updated in Stage 2)

1. **Not human EEG.** Gaussian signals, simplified artefacts, overstated alpha reactivity; a classifier
   separates them from real EEG almost perfectly. Results on synthetic EEG are statements about the
   simulation.
2. **Identity is what we put in.** Subject identity exists only in the varied parameters (spectral offsets,
   peaks, IAF, exponent, topography). Real EEG identity is more stable across conditions (53% vs 13-30%
   eyes-open/closed re-identification) and may live in features this model lacks.
3. **Session variability is unknown.** It is the single most influential assumption for Tracks B and C;
   real cross-day EEG variability must come from a multi-session dataset.
4. **Which lambda is "realistic" is unknown.** lambda = 1 reproduces the *between-subject spread of
   single recordings*; it does not reproduce real *cross-session* identifiability, which this database cannot measure.
5. **Session-level similarity** exists at any lambda; protocols must not share synthetic sessions between
   enrollment and probes (fixed in Stage 2).
6. Calibrated on 30 young-to-middle-aged adults from one database and amplifier; 10 channels; resting state only.

## 11. Alternative generation techniques considered

| Technique | Why not used (yet) |
|---|---|
| Phase-randomised / IAAFT surrogates of real recordings | would copy real subjects' spectra, i.e. their identity, into synthetic "subjects" (identity leakage), and only cover the recorded people |
| Multivariate autoregressive (MVAR) models fitted per subject | same leakage issue; also needs per-subject fits and a model of between-session drift |
| Neural-mass models (e.g. Jansen-Rit) | more physiological alpha generation and non-Gaussian waveforms, but many weakly identifiable parameters; a candidate to fix limitation 1 |
| GANs / diffusion models | need large multi-session training data, may memorise training subjects, and make identity strength hard to control; unsuitable for a controlled identity experiment |

The parametric generator was kept because it gives **explicit, controllable identity** and cannot leak
real subjects' identity. The realism gaps above are its price.
