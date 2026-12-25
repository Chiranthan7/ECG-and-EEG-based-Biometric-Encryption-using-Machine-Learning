# Limitations and future research

One place for what this project does **not** show. Each item links to the evidence. Status of the engineering
issues: the issue register in [stage2_report.md §9](stage2_report.md#issue-register-remaining-problems).

## Scientific limitations

| Limitation | Evidence |
|---|---|
| **No multi-day real paired ECG + EEG.** None of the open datasets surveyed has paired recordings from more than one session or night, so cross-day multimodal identity is untested on real data. | [paired_data.md](paired_data.md) |
| **Fusion did not beat ECG alone on the tested real paired data** (EEGMAT: 11.7% vs 10.0% EER; MIT-BIH PSG: 33.6% vs 13.0%). Both datasets are small and single-session. | [paired_data.md](paired_data.md), [results_stage2.md](results_stage2.md#real-paired-ecg--eeg-track-d) |
| **The multimodal gains come from simulation** (real ECG + synthetic EEG). They are consistent in direction (41/50 and 46/50 splits) but not statistically confirmed under the corrected repeated-split test. | [results_stage2.md](results_stage2.md#simulated-multimodal-track-c-real-ecg--synthetic-eeg-chimeric-multi-seed) |
| **Synthetic EEG differs from real EEG.** It is Gaussian, has simplified artefacts and overstated alpha reactivity, and is separable from real EEG (classifier AUC 0.98-0.995). Identity exists only in the parameters the generator varies. | [synthetic_eeg.md §8-10](synthetic_eeg.md#8-independent-validation-against-held-out-real-eeg-stage-2) |
| **Session-to-session EEG variability is an assumption**, and it moves results as much as the identity strength does. | [synthetic_eeg.md §9](synthetic_eeg.md#9-identity-controls-and-sensitivity-stage-2) |
| **Small, narrow ECG population:** 90 people from one lab and device; cross-day results rest on 20 people; repeated splits share people, so intervals describe this population. | [data_card.md](data_card.md), [methodology.md §7-8](methodology.md#7-statistics-and-uncertainty-what-the-numbers-can-and-cannot-say) |
| **Operating point:** at FAR ≤ 1%, about a third of genuine attempts are rejected; errors concentrate in a few users. | [results.md](results.md) |

## Security limitations

| Limitation | Evidence |
|---|---|
| **No liveness or replay protection.** A complete genuine recording of the victim is accepted at the genuine rate by every profile and fusion rule. The duplicate check is evaded by resampling a file by 1%. | [threat_model.md §3](threat_model.md#3-the-duplicate-submission-check-is-not-replay-protection) |
| **Heartbeat splicing is accepted under the default profile** (35% at 3 of 5 attacker beats); the hardened profile reduces this to 8% at a measured cost to genuine users. | [security_profiles.md](security_profiles.md) |
| **Gated key release, not key derivation:** whoever holds the vault file and its key decrypts without a biometric; key-file mode stores the key next to the vault. | [threat_model.md §2](threat_model.md#2-what-the-key-release-does-and-does-not-protect) |
| Sealed records have **no rollback protection**; templates are not cancelable; the standard profile shows scores and allows unauthenticated re-enrollment (denial of service); pickled artifacts must be trusted. | [threat_model.md §6](threat_model.md#6-remaining-vulnerabilities-not-fixed) |

## Future research

1. **Multi-day paired ECG + EEG recordings** (≥ 50 people, ≥ 3 days, ≥ 8 EEG channels, ethics approval and consent),
   with a pre-registered primary analysis.
2. Apply the Track D pipeline to larger single-night datasets (PhysioNet 2018 challenge PSGs) and to ISRUC-Sleep
   subgroup II (two nights per person) once access is clarified.
3. Make the generator less Gaussian (e.g. neural-mass models) and calibrate session variability from multi-session EEG.
4. Live acquisition with challenge-response and presentation-attack detection evaluated per ISO/IEC 30107-3.
5. Template protection (cancelable templates, fuzzy extractors with measured key entropy) and rollback protection.
6. Deep embeddings (1-D CNN / Siamese) compared under the same open-set protocol.
