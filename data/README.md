# Data directory

| Path | In git? | What |
|---|---|---|
| `ECG_EEG_DATASET.zip` | yes | The original 5-person dataset of the v1 project: ECG-ID Persons 01-05 (`rec_1`, `rec_2`, verified byte-identical to PhysioNet ECG-ID) plus the v1 synthetic EEG feature tables and a `subjects.csv` join table. Kept for **offline tests** and for the history in `legacy/v1/`. v2 experiments do not use its EEG tables. |
| `raw/ecgiddb/` | no | PhysioNet ECG-ID 1.0.0 (310 records, 90 persons, 16 MB). `ecgauth download ecgid` |
| `raw/eegmmidb/` | no | PhysioNet EEG Motor Movement/Imagery 1.0.0, runs R01/R02: subjects S001-S030 calibrate the synthetic EEG generator (`ecgauth download eeg-reference`); S031-S060 are held out for the realism validation (`ecgauth download eeg-heldout`). 148 MB |
| `raw/eegmat/` | no | PhysioNet EEG During Mental Arithmetic Tasks 1.0.0 (36 people, EEG + ECG; Track D2). 176 MB. `ecgauth download eegmat` |
| `raw/slpdb/` | no | PhysioNet MIT-BIH Polysomnographic Database 1.0.0, the 11 records with a C3-O1 EEG derivation (Track D1). 420 MB. `ecgauth download slpdb` |
| `generated/` | no | Synthetic EEG datasets you generate with `ecgauth generate-eeg` |

`ecgauth download all` fetches everything (about 760 MB). Downloads come from PhysioNet's official AWS open-data
mirror (`physionet-open` bucket), falling back to physionet.org, and every file is checked against the database's
published `SHA256SUMS.txt`.

Licences: all PhysioNet databases used here are under the Open Data Commons Attribution License v1.0. Cite them as
listed in the main README. Provenance, exclusions, biases and privacy notes are in
[docs/data_card.md](../docs/data_card.md); the paired-data survey is in [docs/paired_data.md](../docs/paired_data.md).
