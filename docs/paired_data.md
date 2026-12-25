# Real paired ECG + EEG: survey and validation tracks (Track D)

The core multimodal experiments (Track C) pair real ECG-ID persons with *synthetic* EEG subjects.
This page records the search for public datasets in which ECG and EEG were recorded
**simultaneously from the same people**, what was found, and what was done with it. Synthetic EEG
remains the main EEG source of the project; Track D is an additional, independent check.

## Survey (December 2026)

| Dataset | Paired ECG + EEG? | People | Sessions per person | Sampling | Access / licence | Used? |
|---|---|---|---|---|---|---|
| **EEG During Mental Arithmetic Tasks** (PhysioNet `eegmat` 1.0.0; Zyma et al. 2019) | **Yes** – 19-ch EEG + 1 ECG channel in every EDF (the ECG channel is not mentioned in the paper) | 36 healthy students | 1 session: 180 s rest + 60 s task | 500 Hz | open, ODC-By 1.0 | **Track D2** |
| **MIT-BIH Polysomnographic Database** (PhysioNet `slpdb` 1.0.0) | **Yes** – ECG + 1 EEG derivation (C4-A1, O2-A1 or C3-O1) | 16 men with sleep apnoea (18 records) | 1 night | 250 Hz | open, ODC-By 1.0 | **Track D1** (11 C3-O1 records) |
| CAP Sleep Database (PhysioNet `capslpdb`) | Yes (PSG) | 108 recordings, mostly patients | 1 night | 100–512 Hz | open, ODC-By 1.0; 82 GB | no – size, pathology mix, one night |
| Haaglanden MC sleep staging (PhysioNet `hmc-sleep-staging`) | Yes – 4 EEG + ECG | 151 recordings | 1 night | 256 Hz | open | no – one night; future candidate |
| PhysioNet/CinC Challenge 2018 | Yes (PSG) | 1,985 (994 training) | 1 night | 200 Hz | PhysioNet; ~135 GB | no – size; best future scale candidate |
| ISRUC-Sleep, subgroup II | Yes (PSG) | 8 | **2 sessions** | 200 Hz | download from the authors' site; some sources mention an ethics-approval request; RAR archives | no – access conditions unclear; the only multi-session paired candidate found |
| DREAMER (Katsigiannis & Ramzan 2018) | Yes – Emotiv 14-ch EEG + Shimmer ECG | 23 | 1 | 128 / 256 Hz | Zenodo, *restricted* (request) | no – needs a data request |
| AMIGOS | Yes – EEG + ECG + GSR | 40 | short- and long-video sessions | 128 Hz | request / EULA | no – needs a data request |
| MAHNOB-HCI | Yes – 32-ch EEG + ECG | 27 | 1 | 256 Hz | registration / EULA | no – needs registration |
| DEAP, SEED, Sleep-EDF, ECG-ID, WESAD | No (EEG without ECG, or ECG without EEG) | – | – | – | – | not paired |

The availability and licence of each dataset were checked on PhysioNet's open-data mirror (files
downloaded with SHA-256 verification) or the dataset pages; restricted datasets were **not**
requested or downloaded. **No open dataset was found that has paired ECG + EEG from the same people
on different days.** Every open paired dataset is a single session or a single night. Cross-day
multimodal identity therefore cannot be validated with real paired data here; this remains the main
limitation of the multimodal claims (see "Future validation plan").

## D2 – EEGMAT (awake, 31 subjects): same pipeline as Track C on real paired data

* Each subject: rest recording (eyes closed, 180 s) and mental-arithmetic recording (60 s), ECG and
  EEG simultaneous. Three aligned 60-s "recordings": rest 0–60 s (**enrollment**), last 60 s of rest
  (**same-condition probe**, ~1–2 min later) and the task (**cross-condition probe**).
* Exactly the Track C code: ECG waveform features + LDA, EEG 135 features (10 channels, resampled to
  160 Hz) + LDA, development-calibrated fusion, 10 repeated open-set splits.
* Exclusions (fixed quality rules, applied before any result): Subject31 (rest recording only 80 s);
  Subjects 02, 13, 20, 35 (ECG lead essentially flat in one condition: no beat passes quality control).
* Control: **chimeric re-pairing** (each person's ECG with another person's EEG), the Track C
  construction applied to real data.

## D1 – MIT-BIH PSG (sleep, 11 subjects): single-channel EEG during sleep

* Only the 11 records with the C3-O1 derivation (mixing derivations would let a verifier recognise
  the montage instead of the person). Sleep stage 2 epochs (30 s); enrollment = first 10 qualifying
  epochs of the night, probes = last 20 (typically hours later). Sensitivity: event-free stage 2, wake.
* No development set is possible with 11 people, so verifiers are untrained (ECG correlation, EEG
  z-score distance with enrollment-only statistics), fusion uses enrollment-period cohort statistics,
  and only threshold-free metrics (EER, AUC) are reported. Never-enrolled impostors via
  leave-one-subject-out.
* Pre-specified primary analysis: stage 2 + equal-weight sum. Fisher's method and leave-one-subject-out
  logistic weights were added **after** the primary result was seen (post hoc); all are reported.

## Results

The full tables are generated in [results_stage2.md](results_stage2.md#real-paired-ecg--eeg-track-d);
the figure is [figures/s2_real_paired.png](figures/s2_real_paired.png). In short:

* **Real ECG** works in both datasets (D2: EER 10.0 % overall, 3.9 % same condition, 13.8 % cross-condition;
  D1: about 13 %).
* **Real EEG carries identity** within a session (D2: 18.9 % overall, 11.3 % same condition, 23.8 %
  cross-condition), and less in single-channel sleep EEG (D1: 31–37 %).
* **Fusion did not beat ECG alone on real paired data.** D2: score sum 11.7 % vs ECG 10.0 %
  (difference +1.7 pp, corrected 95 % CI −8.6 to +12.0 pp; no fusion rule was better on average).
  D1: the pre-specified equal-weight sum was clearly worse than ECG (33.6 % vs 13.0 %); post-hoc rules
  ranged from better (event-free stage 2) to worse (stage 2, wake) without a consistent pattern.
* **Natural vs chimeric pairing made no detectable difference** (D2: −0.8 pp, p = 0.80; D1: within
  ±1.7 pp). This is consistent with the Track C assumption that ECG and EEG identity are independent,
  but 31 and 11 people cannot establish it.

**How to read this next to Track C.** Track C shows that fusion helps *if* EEG carries enough stable
identity *and* fusion is calibrated on enough development people. D2 has real EEG with identity, but
only ~8 development persons per split for calibration and a single session, and fusion did not help.
The honest conclusion is that the multimodal benefit seen in simulation has **not** been demonstrated on
real paired data; the real-data evidence is small and points, if anything, the other way.

## Future validation plan

1. **Multi-day paired recordings** are the missing piece: record ECG (lead I) and EEG (≥ 8 channels,
   eyes-closed rest) from ≥ 50 people on ≥ 3 days, with ethics approval and consent for biometric use.
2. Until then: (a) apply Track D2's pipeline to ISRUC-Sleep subgroup II (8 people, 2 nights) once access
   is clarified; (b) scale D1 to the PhysioNet 2018 challenge (994 training PSGs) for single-night
   identity with a real development set.
3. Pre-register the primary analysis (dataset split, fusion rule, metric) before looking at the data.
