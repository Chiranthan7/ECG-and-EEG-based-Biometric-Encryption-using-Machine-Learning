# Data directory

| Path | In git? | What |
|---|---|---|
| `ECG_EEG_DATASET.zip` | yes | The original 5-person dataset of the v1 project: ECG-ID Persons 01-05 (`rec_1`, `rec_2`, verified byte-identical to PhysioNet ECG-ID) plus the v1 synthetic EEG feature tables and a `subjects.csv` join table. Kept for **offline tests** and for the history in `legacy/v1/`. v2 experiments do not use its EEG tables. |
| `raw/ecgiddb/` | no | Full PhysioNet ECG-ID (310 records, 90 persons). `ecgauth download ecgid` |
| `raw/eegmmidb/` | no | Resting baselines R01/R02 of subjects S001-S030 of the PhysioNet EEG Motor Movement/Imagery database, used only to calibrate the synthetic EEG generator. `ecgauth download eeg-reference` |
| `generated/` | no | Synthetic EEG datasets you generate with `ecgauth generate-eeg` |

Downloads come from PhysioNet's official AWS open-data mirror (`physionet-open` bucket), falling
back to physionet.org, and every file is checked against the database's published `SHA256SUMS.txt`.

Licences: both PhysioNet databases are under the Open Data Commons Attribution License v1.0. Cite
them as listed in the main README. Provenance, exclusions, biases and privacy notes are in
[docs/data_card.md](../docs/data_card.md).
