# Legacy v1 (preserved unchanged)

The original single-notebook project as it stood before the v2 upgrade, kept for history and comparison.

* `ecg_eeg_biometric_pipeline.ipynb`: 5-person pipeline (Random Forest, closed-set evaluation, AES-GCM lock/unlock)
* `results.json`, `merged_ecg_eeg_features.csv`, `figures/`, `screenshots/`, `demo_samples/`: its outputs
* `make_diagrams.py`: its diagrams

Why v2 replaced it: 5 people; EEG as independent random feature rows (no time series, no controlled
identity information); closed-set classifier used for verification; evaluation on two same-day recordings;
no tests. Its 50 handcrafted features live on in v2 as the `legacy` feature set, and its design
(legacy features + Random Forest) is the v1 baseline in Track A (11.9% EER vs never-enrolled impostors
on all 90 ECG-ID persons). See [CHANGELOG.md](../../CHANGELOG.md).
