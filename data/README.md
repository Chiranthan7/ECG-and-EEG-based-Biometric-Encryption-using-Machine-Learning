# Dataset

`ECG_EEG_DATASET.zip` holds a small multimodal dataset of **5 persons**. Each person has two ECG recordings and one file of EEG features. The notebook extracts it automatically to `data/ECG_EEG_DATASET/`.

## Where the data comes from

| Part | Nature | Details |
|---|---|---|
| **ECG** | Real recordings (believed to be from PhysioNet **ECG-ID**) | The WFDB headers match the ECG-ID database: 500 Hz, 12-bit, 20 s per record, channels `ECG I` and `ECG I filtered`, comments with age, sex and recording date (07.12.2004 and 15.03.2005). The `.atr` files contain ECG-ID's partial annotations (10 R-peaks `N` + 10 T-waves `t` per record). The person numbering here (Person_01–05) may not equal the ECG-ID person numbers. |
| **EEG** | **Synthetic** | `EEG_person_X_realistic.csv`: 40 rows × 38 generated features per person plus a `person_label` column. They were generated per person to look like EEG band-power features; they were not computed from recorded EEG and are not time-aligned with the ECG. Evidence: within a person the 38 features are almost uncorrelated (mean \|r\| ≈ 0.12–0.13, what independent random draws give with 40 rows), whereas real band powers from neighbouring electrodes are strongly correlated. |

If you reuse the ECG recordings, credit the ECG-ID database (Lugovaya 2005, PhysioNet, Open Data Commons Attribution License v1.0); see the references in the main README.

## Folder structure

```
ECG_EEG_DATASET/
├── Person_01/
│   ├── rec_1.dat  rec_1.hea  rec_1.atr     # ECG recording 1  -> enrollment
│   ├── rec_2.dat  rec_2.hea  rec_2.atr     # ECG recording 2  -> verification (held out)
│   └── EEG_person_1_realistic.csv          # rows 1–20 enrollment, rows 21–40 verification
├── Person_02/ ...
├── Person_03/ ...
├── Person_04/ ...
└── Person_05/ ...
```

## Statistics (as used by the notebook)

| Property | Value |
| --- | --- |
| Persons | 5 (3 female, 2 male, age 21–25) |
| ECG records per person | 2 (same day) |
| ECG sampling rate / length | 500 Hz / 20 s |
| Annotated R-peaks per record | 10 (first half of the record only) |
| Detected R-peaks per record | 19–28 (all annotated ones found) |
| Usable beats | 111 enrollment (`rec_1`), 119 verification (`rec_2`) |
| Beat window | 0.25 s before + 0.45 s after the R-peak (350 samples) |
| EEG rows per person | 40 synthetic rows × 38 features |
| Features per beat | 50 ECG + 38 EEG = 88 fused |

## File formats

- **`.dat`**: ECG samples, WFDB format 16 (two channels; the notebook uses channel 0 and filters it itself).
- **`.hea`**: WFDB header (sampling rate, gain, channel names, subject comments).
- **`.atr`**: WFDB annotations: `N` = R-peak, `t` = T-wave. Only used to *validate* the R-peak detector; beats are taken from the detector.
- **`EEG_person_X_*.csv`**: 38 feature columns (`F3_delta` … `occipital_symmetry`) + `person_label` (dropped before modelling).

## Notes

- **Privacy:** ECG is health data; this dataset is for academic demonstration only.
- **Scale:** 5 people and same-day recordings are a proof-of-concept boundary; see *Limitations* in the main README.
- **Reproducibility:** `random_state=42` everywhere; re-running the notebook reproduces `docs/results.json` (small differences are possible across library versions).
