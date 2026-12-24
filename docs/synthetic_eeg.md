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

Reference: PhysioNet **EEG Motor Movement/Imagery Database** (Schalk et al. 2004; ODC-By
1.0), resting baselines R01 (eyes open) and R02 (eyes closed) of subjects S001-S030, the
10 montage channels, 160 Hz. Downloaded from PhysioNet's official AWS open-data mirror and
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

* **Negative control passes:** with lambda = 0, features carry no subject information
  (ICC ≈ 0) and nearest-centroid re-identification is not above chance. So no shortcut
  exists through metadata or RNG artefacts.
* **Identity is monotone in lambda** for every feature group (spectral, peaks, asymmetry,
  Hjorth). Connectivity carries little identity by design: the correlation length is a
  population constant.
* **Spectra match the reference:** median log-PSD RMSE 0.095 (factor about 1.24) over 1-40 Hz.
  IAF mean 9.9-10.0 Hz vs 10.08 Hz real; exponent 1.25-1.27 vs 1.24; alpha topography within
  about 1 dB per channel (figure `docs/figures/synthetic_eeg_validation.png`).
* **Artefact rates follow the configuration** (blinks 4.15/min vs 4 configured). SNR (1-45 Hz vs >55 Hz
  floor) about 12.9 dB.

## 7. Known limitations

* Single aperiodic exponent: real EEG falls more steeply above about 30 Hz than one 1/f slope.
* Channel correlation is one distance-decay curve (MAE 0.12 vs real); real coherence is
  frequency- and region-specific.
* No event-related activity, no non-stationary state changes (drowsiness, eyes opening), no
  cross-frequency coupling, no individual artefact habits.
* Session variability is an assumption (half-recording SD), not a measurement.
* Identity is defined by the parameters we chose to vary. Real EEG identity may live in
  features this model does not contain.
* Calibrated on 30 young-to-middle-aged adults of one database and one amplifier.
