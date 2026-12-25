# Documentation

Start with the [project README](../README.md). This index maps each topic to the document that covers it.

## Research

| Topic | Document |
|---|---|
| Research question, evidence tracks, protocol, statistics, the 11 corrected problems | [methodology.md](methodology.md) |
| System and component diagrams (Mermaid, from the source code) | [architecture.md](architecture.md) |
| ECG processing (filters, R-peaks, beat QC, features) | [methodology.md §5](methodology.md#5-signal-processing-and-features), [architecture.md §2](architecture.md#2-ecg-preprocessing-pipeline) |
| Synthetic EEG generation, calibration, validation, held-out realism, identity controls, limitations | [synthetic_eeg.md](synthetic_eeg.md) |
| Authentication algorithms and fusion rules | [methodology.md §6](methodology.md#6-fusion), [model_card.md](model_card.md), [architecture.md §4-5](architecture.md#4-eeg-authentication-pipeline) |
| Real paired ECG + EEG: dataset survey and Track D results | [paired_data.md](paired_data.md) |
| Statistical evaluation (person bootstrap, corrected repeated-split t-test, multi-seed) | [methodology.md §8](methodology.md#statistics-used-from-stage-2-on) |

## Results (generated from `experiments/results/*.json`; do not edit by hand)

| Document | Content |
|---|---|
| [results.md](results.md) | Main suite E1-E7 (Tracks A-C, robustness, attacks) and security S1-S4 |
| [results_stage2.md](results_stage2.md) | Enrollment study, security-profile study, multi-seed and identity-strength studies, controls, Track D, held-out realism, security S5-S10 |
| [stage2_report.md](stage2_report.md) | Narrative of the Stage-2 verification and audit, decisions taken, issue register |
| [figures/](figures/) | All figures, rendered by `ecgauth figures` |

## Data, models and security

| Topic | Document |
|---|---|
| Dataset provenance, licences, exclusions, biases, privacy | [data_card.md](data_card.md), [../data/README.md](../data/README.md) |
| Intended use, models, failure modes | [model_card.md](model_card.md) |
| Security profiles (mean- vs min-of-beats scoring) | [security_profiles.md](security_profiles.md) |
| Threat model, attacks, key management, remaining vulnerabilities, privacy | [threat_model.md](threat_model.md) |

## Using the code

| Topic | Document |
|---|---|
| Installation, commands, runtimes, determinism vs stability | [reproducibility.md](reproducibility.md) |
| Limitations and future research | [limitations.md](limitations.md) |
| Application screenshots | [screenshots/](screenshots/) |
| Version history | [../CHANGELOG.md](../CHANGELOG.md) |
| Original v1 project (preserved) | [../legacy/v1/](../legacy/v1/) |
