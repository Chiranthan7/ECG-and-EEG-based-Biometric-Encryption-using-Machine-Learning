# Model card: ecgauth verifiers and fusion

**Intended use:** research and teaching on biometric verification methodology. **Not** for
authentication of real people, access control, or any decision with consequences for a person.

## Models

| Component | Method | Trained on |
|---|---|---|
| ECG verifier | z-normalised beat waveform (70 samples at 100 Hz) -> shrinkage LDA projection -> cosine similarity to the user template | `dev_fit` ECG-ID persons (disjoint from all users) |
| EEG verifier | 135 spectral / peak / asymmetry / Hjorth / connectivity features per 4-s epoch -> shrinkage LDA -> cosine | synthetic EEG subjects paired with `dev_fit` persons (one independent session per ECG recording) |
| Calibration | logistic regression, raw score -> LLR | `dev_cal` + `dev_unknown` persons |
| Fusion | calibrated LLR sum (default); learned weights; quality weights; adaptive (quality-dependent learned weights); AND / OR; sum + per-modality floor | `dev_cal` + `dev_unknown` |
| Baseline | closed-set Random Forest (v1 design) | enrolled users' enrollment data |

The app's artifacts (`artifacts/`) are fitted on 45 background and 38 calibration persons.
None of them is a demo user.

## Evaluation

See [results.md](results.md) and [results_stage2.md](results_stage2.md) for every number with its
interval, and the README for headlines. Synthetic-EEG and fusion numbers (Tracks B and C) describe a
simulation, not real EEG. On real paired data (Track D) fusion did **not** improve on ECG alone.
Choices made from Stage-2 evidence: single-recording enrollment and a global threshold are kept
(multi-recording enrollment gave no meaningful gain; subject-specific Z-norm thresholds did not transfer
from development to evaluation); the default fusion rule stays the plain calibrated sum (adaptive weights
were never better).

## Known failure modes

* Accuracy drops under heavy noise and with few probe beats (see robustness results).
* Errors concentrate in a few users; the global threshold suits most users and fails a few.
* Cross-day performance is estimated on 20 persons only.
* A single 20-s enrollment recording; no template update (a second same-day recording did not help, see results_stage2.md).
* Heartbeat splicing: the default mean-of-beats score tolerates attacker beats (3 of 5 accepted ~35-39%); the operator-selected hardened profile (min of beats) reduces this to ~8% at a measured cost to genuine users ([security_profiles.md](security_profiles.md)).
* Fusion trusts the EEG channel: a broken/misaligned EEG stream makes fusion worse than ECG alone (Stage 2 permuted-EEG control).
* Never-enrolled persons who resemble a user can pass at the EER operating point; the
  FAR ≤ 1% operating point trades this for many more false rejections.

## Ethical considerations

ECG reveals health information (e.g. arrhythmias). Templates are biometric data under GDPR
Art. 9 when used for identification. Biometric verification that only confirms a claimed
identity is excluded from the EU AI Act's high-risk "remote biometric identification"
category (Annex III 1(a)). Data-protection law still applies. This research prototype
makes no compliance claim.
