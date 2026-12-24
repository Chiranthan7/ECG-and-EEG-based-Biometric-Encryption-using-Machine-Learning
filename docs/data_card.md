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

ECG persons are paired with synthetic EEG subjects by a random permutation per repetition.
ECG enrollment ↔ EEG session 0, ECG probe recordings ↔ EEG sessions 1-2, attempt window j ↔
EEG epoch j. **This is a chimeric (simulated) multimodal dataset.** No result from it
validates real paired ECG + EEG biometrics (Poh & Bengio 2006 discuss when chimeric
evaluation is and is not representative).

## Known biases and limits

* ECG-ID volunteers are students, colleagues and friends of one researcher in
  Saint-Petersburg, recorded with one device. That's a narrow demographic and acquisition setup.
* Most persons (70 of 90) were recorded on a single day; same-day results are optimistic.
  Cross-day results rest on 20 persons.
* 20-s recordings limit enrollment to about 20 beats.
* The EEG reference has one session per subject, so day-to-day EEG variability is assumed.

## Privacy

ECG is biometric **and** health data (GDPR Art. 9 special-category data when used for
unique identification). Only public research data are used. The application stores
templates and replay fingerprints, never raw uploads; both are still biometric data.
See [threat_model.md](threat_model.md).
