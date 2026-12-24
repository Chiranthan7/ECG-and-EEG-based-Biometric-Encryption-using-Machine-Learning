# Model card: ecgauth verifiers and fusion

**Intended use:** research and teaching on biometric verification methodology. **Not** for
authentication of real people, access control, or any decision with consequences for a person.

## Models

| Component | Method | Trained on |
|---|---|---|
| ECG verifier | z-normalised beat waveform (70 samples at 100 Hz) -> shrinkage LDA projection -> cosine similarity to the user template | `dev_fit` ECG-ID persons (disjoint from all users) |
| EEG verifier | 135 spectral / peak / asymmetry / Hjorth / connectivity features per 4-s epoch -> shrinkage LDA -> cosine | synthetic EEG subjects paired with `dev_fit` persons |
| Calibration | logistic regression, raw score -> LLR | `dev_cal` + `dev_unknown` persons |
| Fusion | calibrated LLR sum (default); learned weights; quality weights; AND / OR | `dev_cal` + `dev_unknown` |
| Baseline | closed-set Random Forest (v1 design) | enrolled users' enrollment data |

The app's artifacts (`artifacts/`) are fitted on 45 background and 38 calibration persons.
None of them is a demo user.

## Evaluation

See [results.md](results.md) for every number with its interval. Headline (Track A, real
ECG, attempt = 5 beats): see the README. Synthetic-EEG and fusion numbers (Tracks B and C)
describe a simulation, not real EEG.

## Known failure modes

* Accuracy drops under heavy noise and with few probe beats (see robustness results).
* Errors concentrate in a few users; the global threshold suits most users and fails a few.
* Cross-day performance is estimated on 20 persons only.
* A single 20-s enrollment recording; no template update.
* Never-enrolled persons who resemble a user can pass at the EER operating point; the
  FAR ≤ 1% operating point trades this for many more false rejections.

## Ethical considerations

ECG reveals health information (e.g. arrhythmias). Templates are biometric data under GDPR
Art. 9 when used for identification. Biometric verification that only confirms a claimed
identity is excluded from the EU AI Act's high-risk "remote biometric identification"
category (Annex III 1(a)). Data-protection law still applies. This research prototype
makes no compliance claim.
