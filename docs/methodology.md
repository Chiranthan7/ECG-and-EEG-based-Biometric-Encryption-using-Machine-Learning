# Methodology

## 1. Research question and positioning

> **How effectively can ECG and EEG be combined for biometric verification, and under what
> conditions does multimodal fusion help, not help, or hurt, compared with each modality alone?**

**Why multimodal physiological biometrics is a reasonable research problem.** Single
biometrics fail in characteristic ways: noisy captures, users whose patterns resemble others
("wolves/lambs"), session drift, and compromise of one trait. Fusing independent traits can
reduce error rates and force an attacker to defeat several sensors. ECG and EEG are
interesting partners because both are internal signals with different failure modes. ECG is
easy to capture (one lead) but varies with heart rate and electrode placement; EEG needs a
headset but carries different, partly independent information.

**What already exists (verified sources).**
* ECG biometrics is mature. The ECG-ID database dates from 2005 (Lugovaya); deep models
  report about 99% identification on it, and open-source ECG verification toolkits exist
  (e.g. ECGXtractor, Melzi et al. 2023, [arXiv:2204.03992](https://www.arxiv.org/abs/2204.03992)).
* ECG + EEG fusion has been published (e.g. Barra et al. 2015, fused EER 2.94%,
  [Springer](https://rd.springer.com/chapter/10.1007/978-3-319-23222-5_5); low-cost
  ECG+EEG fusion, [IEEE Xplore 8616731](https://ieeexplore.ieee.org/abstract/document/8616731)).
* Commercial ECG authentication exists: Nymi Band (ECG + fingerprint, pharma manufacturing)
  and B-Secur HeartKey (licensed ECG algorithms).
* ECG authentication can be spoofed: Eberz et al. (NDSS 2017) replayed ECG waveforms to the Nymi
  Band with 81% success ([NDSS](https://www.ndss-symposium.org/ndss2017/ndss-2017-programme/broken-hearted-how-attack-ecg-biometrics/)).

**What this project contributes** (a research prototype, not a novel algorithm or a product):
1. A leakage-free **open-set** verification protocol on all 90 ECG-ID persons, with
   never-enrolled impostors, development-only tuning and repeated splits.
2. A **calibrated, configurable synthetic EEG generator** whose identity strength can be
   dialled from zero (negative control) to the between-subject spread of real EEG. This turns
   "does fusion help?" into a controlled experiment.
3. A systematic comparison of feature-, score- and decision-level fusion, **with negative
   controls and ablations** that detect when a "fusion gain" does not come from the second modality.
4. Robustness and **cross-modal attack** evaluation (stolen ECG / stolen EEG), plus an honest
   threat model for biometric-gated key release.

**Realistic gap addressed:** published ECG+EEG fusion results come from small private
datasets with real but uncontrolled identity information, so it is hard to say *when*
fusion should help. A controlled simulation cannot validate real performance. It can test
whether a fusion method behaves correctly under known conditions: no gain without
information, graceful degradation, resistance to single-modality compromise.

## 2. Three tracks (never mixed in reporting)

| Track | Data | What it can show |
|---|---|---|
| **A** | Real ECG (ECG-ID) | Real ECG verification performance (within the dataset's limits) |
| **B** | Synthetic EEG | Behaviour of EEG verification under controlled identity strength |
| **C** | Real ECG + synthetic EEG, chimeric pairing | Behaviour of fusion methods under controlled conditions. **Not** real multimodal performance |

## 3. Protocol

**Subject roles**, redrawn in each of 10 repetitions (persons with ≥ 2 recordings:
25% `dev_fit`, 25% `dev_cal` (of which 25% are `dev_unknown`), 50% evaluation (of which
25% never enroll); the single-recording person is always never-enrolled):

* `dev_fit`: learns feature normalisation and LDA projections.
* `dev_cal` + `dev_unknown`: calibrate scores (logistic regression to LLR), choose
  thresholds (EER and FAR ≤ 1%), fit fusion weights and **select models**. It includes
  never-enrolled persons so that selection sees the open-set condition.
* `enrolled`: evaluation users; enroll with their earliest recording, are probed with every
  other recording (genuine) and by each other (enrolled impostors).
* `unknown`: evaluation persons who never enroll and claim to be enrolled users
  (never-enrolled impostors). This is the realistic attack on a closed-set model.

**Attempts.** ECG: 5 consecutive accepted beats (about 4 s). EEG: one 4-s epoch. Track C pairs attempt j
of an ECG recording with epoch j of the paired EEG session. A probe recording yields several
attempts; metrics are attempt-level. The application decides a whole upload by a majority of
calibrated attempts.

**Same-day vs cross-day.** A probe from the enrollment date is `same_day`, otherwise
`cross_day` (20 persons have multiple days).

**No test-set tuning.** Every threshold, calibration, weight, feature set and verifier choice
is fitted on development subjects; evaluation subjects are only scored. The EEG generator's
calibration uses a different database (eegmmidb), never the evaluation data.

**Metrics.** FAR and FRR at the fixed development thresholds, EER and ROC-AUC (threshold-free),
d′, per-user EER, Wilson intervals for pooled proportions and t-intervals over
repetitions. Paired comparisons over repetitions use the mean difference with a t-interval
and the Wilcoxon signed-rank test (10 repetitions: the smallest attainable two-sided p is 0.002).

## 4. Model selection rule (and one correction)

ECG configurations (6 feature sets x 5 verifiers) are ranked by **development EER** per
repetition. A design requirement was fixed before looking at evaluation results: a
deployable verifier must enroll users without retraining, and its scores must not depend on
who else is enrolled. The closed-set Random Forest (the v1 design) violates this and is kept
only as a baseline. *Correction during development:* an early protocol calibrated on
enrolled impostors only, which favoured closed-set models. Development calibration now
includes never-enrolled persons. I also first hypothesised that RF's development advantage came
from the smaller development gallery; the gallery-size analysis did not support that
(pooled EER rises with gallery size for every verifier), so the exclusion rests on the
requirement alone.

## 5. Signal processing and features

See the code docstrings (`signal/ecg.py`, `features/ecg.py`, `signal/eeg.py`,
`features/eeg.py`). Key decisions:
* The raw ECG channel is filtered by us (notch, 0.5-40 Hz). ECG-ID's pre-filtered channel is not used.
* R-peak detection was validated on all 3,059 scorable annotations (99.2% sensitivity, 99.1% PPV).
* The waveform features are z-normalised (gain-invariant by construction; verified by a test).
* Duplicate and highly correlated v1 features (e.g. mean frequency = spectral centroid; 30 pairs
  with |r| > 0.98) are kept only in the `legacy` baseline.

## 6. Fusion

* **Feature-level:** attempt-level ECG and EEG vectors concatenated, LDA + cosine.
  **Ablation:** the EEG half of evaluation probes is permuted across attempts. If the
  result does not change, the model is not using EEG.
* **Score-level:** calibrated LLR sum (optimal for independent, calibrated modalities); learned
  weights (logistic regression on development LLRs); quality-weighted (weights times probe
  signal-quality index). An uninformative modality is calibrated to LLR = 0 instead of being
  allowed to invert evidence.
* **Decision-level:** AND / OR with per-modality development thresholds.
* **Missing modality:** fall back to the available modality with its own threshold.

## 7. Statistics and uncertainty: what the numbers can and cannot say

* About 34 enrolled users and 12 never-enrolled persons per repetition: intervals are wide.
* Repetitions share persons (different role assignments), so repetition-level intervals
  understate the uncertainty of generalising to *new people*. A different population
  could perform differently.
* Cross-day estimates rest on 20 persons.
* Track C differences are properties of the simulation, not of real EEG.
