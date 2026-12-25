# Data card

| | Track A: real ECG | EEG reference (calibration only) | Tracks B/C: synthetic EEG |
|---|---|---|---|
| Source | PhysioNet **ECG-ID Database** v1.0.0 (Lugovaya 2005), doi:10.13026/C2J01F | PhysioNet **EEG Motor Movement/Imagery Database** v1.0.0 (Schalk et al. 2004) | `ecgauth.synthetic_eeg` generator |
| Licence | Open Data Commons Attribution 1.0 | Open Data Commons Attribution 1.0 | MIT (this repository) |
| Access | `ecgauth download ecgid`: official AWS open-data mirror (`physionet-open`), every file checked against PhysioNet's `SHA256SUMS.txt` | `ecgauth download eeg-reference` (subjects S001-S030, runs R01/R02) | `ecgauth generate-eeg`, fully determined by config + seed |
| Stored in repo | No (downloaded to `data/raw/`, git-ignored). The 5-person subset `data/ECG_EEG_DATASET.zip` (Persons 01-05, rec_1/rec_2, byte-identical to ECG-ID) stays for offline tests; demo users' records are in `demo_samples/` | No raw EEG; only summary statistics (`reference_stats.json`) | Demo recordings in `demo_samples/` |
| Content | 310 lead-I recordings, 20 s, 500 Hz, 12-bit, 90 volunteers (44 men, 46 women, 13-75 y), 1-22 records per person, 124 recording days, 20 persons recorded on more than one day | 64-channel EEG, 160 Hz, 1-min resting baselines; 10 channels used | 10-channel EEG at 160 Hz, configurable subjects, sessions, duration, identity strength, noise and artefacts |
| Labels | person ID (folder), recording date from the header | subject ID | subject/session in a separate label table; file names are random UUIDs |

## Processing and exclusions (Track A)

* All 310 records pass validation (readable, 500 Hz, ≥ 10 s, finite samples): **0 records excluded.**
* One person has a single recording. That person can never enroll and is used only as a
  never-enrolled impostor.
* Beats are rejected if they overlap a flat-line span (lead off; 15 records contain one) or an implausible-amplitude
  artefact, correlate < 0.80 with the record's median beat, or have an RR interval outside
  0.3-2.0 s. That leaves 7,543 accepted beats; every record keeps ≥ 5.
* ECG-ID annotations (`N` R-peaks, first ~10 beats per record; `t` T-waves) are used only to
  **validate** the R-peak detector (sensitivity 99.2%, PPV 99.1% on 3,059 scorable
  annotations; 41 annotations inside flat-line spans are not scorable), never as input.

## Pairing (Track C)

ECG persons are paired with synthetic EEG subjects by a random permutation per repetition. Since
Stage 2, **every ECG recording gets its own 20-s synthetic EEG recording, generated as an independent
session** of the paired subject (attempt window j ↔ EEG epoch j). Stage 1 reused EEG epochs across
recordings and ignored the ECG day; see [methodology.md](methodology.md#8-stage-2-verification-errors-found-and-how-they-were-corrected).
**This is a chimeric (simulated) multimodal dataset.** No result from it
validates real paired ECG + EEG biometrics (Poh & Bengio 2006 discuss when chimeric
evaluation is and is not representative).

## Additional datasets (Stage 2)

| | Held-out EEG (realism check) | Track D1: real paired, sleep | Track D2: real paired, awake |
|---|---|---|---|
| Source | PhysioNet eegmmidb 1.0.0, subjects **S031-S060**, R01/R02 (never used for calibration) | PhysioNet **MIT-BIH Polysomnographic Database** 1.0.0 (`slpdb`) | PhysioNet **EEG During Mental Arithmetic Tasks** 1.0.0 (`eegmat`; Zyma et al. 2019) |
| Licence | ODC-By 1.0 | ODC-By 1.0 | ODC-By 1.0 |
| People | 30 | 11 of 16 (records with the C3-O1 derivation), men 32-56 y with sleep apnoea | 31 of 36 healthy students (exclusions: 1 short rest recording, 4 flat ECG leads) |
| Signals | 10 of 64 EEG channels, 160 Hz | ECG + 1 EEG (C3-O1), 250 Hz, one night, 30-s sleep stages | 10 of 19 EEG channels + 1 ECG channel, 500 Hz, one session (rest + task) |
| Stored in repo | no (summary results only) | no | no |
| Access | `ecgauth download eeg-heldout` | `ecgauth download slpdb` | `ecgauth download eegmat` |

None of these has ECG + EEG on more than one day; see [paired_data.md](paired_data.md) for the full survey.

## Known biases and limits

* ECG-ID volunteers are students, colleagues and friends of one researcher in
  Saint-Petersburg, recorded with one device. That's a narrow demographic and acquisition setup.
* Most persons (70 of 90) were recorded on a single day; same-day results are optimistic.
  Cross-day results rest on 20 persons.
* 20-s recordings limit enrollment to about 20 beats.
* The EEG reference has one session per subject, so day-to-day EEG variability is assumed.
* The real paired datasets are single-session/single-night, small (31 and 11 people) and differ in
  population (students; sleep-apnoea patients) and state (awake; asleep) from ECG-ID.

## Privacy

ECG is biometric **and** health data (GDPR Art. 9 special-category data when used for
unique identification). Only public research data are used. The application stores
templates and duplicate-check fingerprints (encrypted at rest since v2.1), never raw uploads;
both are still biometric data.
See [threat_model.md](threat_model.md).
