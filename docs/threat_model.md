# Threat model and security evaluation

> **Scope.** A research prototype evaluated with offline recordings. It demonstrates
> *biometric-gated key release*. It is not a security product, provides no liveness
> guarantee, and makes no compliance claim. Numbers: [results.md](results.md) (E7, S1-S4).

## 1. Assets and trust boundaries

| Asset | Where | Protection |
|---|---|---|
| Locked secrets | `app_data/vault.json` | AES-256-GCM under a random per-secret DEK |
| DEKs | wrapped in the vault | AES-256-GCM under the KEK, associated data bound to the user ID |
| KEK | `app_data/vault.key` (0600) or derived from `ECGAUTH_VAULT_PASSPHRASE` with scrypt (N=2^15, r=8, p=1) | file permissions / passphrase |
| Biometric templates and replay fingerprints | `app_data/templates/*.json` (0600) | file permissions only (**not** encrypted, not cancelable) |
| Background models | `artifacts/*.joblib` | trusted, repository-provided (unpickling untrusted files can execute code) |

**Trusted:** the host process and its file system. **Untrusted:** every uploaded file and claimed identity.

## 2. What the key release does and does not protect

* **Does:** an online attacker who interacts only through the application must pass
  verification to get the secret. Tampered vault records fail closed (S2: all 10 attack cases
  rejected; the unmodified control decrypts). A record copied to another user fails authentication.
* **Does not:** an attacker who reads `vault.json` *and* the key file (or knows the
  passphrase) decrypts every secret **without any biometric**. The biometric is an access-control
  check, not key material. Deriving keys from noisy biometrics needs fuzzy extractors /
  fuzzy commitment (Dodis et al. 2004; Juels & Wattenberg 1999), which this project does not
  implement. An earlier feasibility check (v1, 5-person subset) found only about 30-40 stable,
  correlated feature bits per person, far too few for a meaningful key.

## 3. Attacks evaluated (offline, at the development thresholds)

| Attack | Result | Interpretation |
|---|---|---|
| Zero-effort impostor, never enrolled (ECG only) | FAR 6.4% at the EER threshold, 1.3% at the FAR<=1% threshold (FRR then 36%) | the dominant real-world risk; the operating point is a security choice |
| Stolen ECG + attacker's EEG (Track C, scenario C / D) | accepted 72% / 40% with score-sum fusion, 24% / 13% with AND (vs 91% for ECG only) | fusion only partly protects against compromise of one modality; AND protects more and costs 32% FRR |
| Stolen EEG + attacker's ECG (C / D) | 17% / 30% (sum), 5% / 6% (AND) | the stronger the stolen modality, the more it helps the attacker |
| Both modalities stolen / replayed | 92-94% accepted (sum rule) | equals genuine acceptance: **no fusion rule protects against full replay** |
| OR decision rule | accepts 75-94% of single-modality thefts | never use OR for security |
| Enrollment-recording replay (S1) | ECG 89/89, synthetic EEG 30/30 detected; 0/991 and 0/600 fresh genuine probes falsely flagged | only re-submission of the *enrollment* data is detectable |
| Gain change of the victim's ECG (S3) | acceptance unchanged (92.3%) | gain-invariant features: neither an attack nor a failure |
| White noise 20 dB on the victim's ECG (S3) | 91.7% | robust |
| Time-reversed victim ECG (S3) | 7.1% | morphology order matters |
| Splicing 1/2/3/4 attacker beats into 5-beat victim attempts (S3) | 86% / 69% / 39% / 16% accepted | **weakness:** averaging beats tolerates contamination; per-beat consistency checks would be needed |
| Malformed / oversized / wrong-rate / path-traversal uploads | rejected with clear errors (tests) | input validation |

## 4. Out of scope (cannot be evaluated with offline files)

* **Liveness / presentation attacks.** An uploaded recording cannot prove that a living
  person is connected to a sensor now. A replay of *another* recording of the victim (e.g.
  captured by a compromised wearable) is accepted like a genuine probe. ECG presentation
  attacks are practical: Eberz et al. (NDSS 2017) fooled the Nymi Band in 81% of attempts
  with waveforms played from a sound card. Defences need live acquisition, challenge-response
  (e.g. correlating ECG with a requested action) and presentation-attack detection evaluated per
  ISO/IEC 30107-3.
* Hill-climbing on the score output, template inversion, cross-matching between services.
* Compromise of the host, side channels, memory disclosure.

## 5. Privacy

* ECG and EEG are **health data** as well as biometrics. ECG can reveal arrhythmias and EEG
  neurological conditions. Under GDPR, biometric data processed to uniquely identify a person is
  special-category data (Art. 9): processing needs an Art. 9(2) condition, typically explicit
  consent, plus data minimisation, purpose limitation and a DPIA for any real deployment.
* The EU AI Act excludes biometric *verification* whose sole purpose is confirming a claimed
  identity (e.g. unlocking a device) from the high-risk remote-biometric-identification category
  (Annex III 1(a), recital 54). GDPR still applies.
* This prototype stores templates and replay fingerprints, not raw uploads. Both are
  biometric data, are not cancelable, and must be protected like the recordings (ISO/IEC 24745
  describes protected, renewable templates). Uploads are processed in memory and temporary files
  are deleted.
* The Gradio app binds to 127.0.0.1 and creates no public link unless `--share` is passed.
* All evaluation data are public research datasets (ODC-By). No personal data were collected.

## 6. What a real system would need

Live sensor with presentation-attack detection; template protection (cancelable /
fuzzy-extractor based); secure-enclave key storage; rate limiting and lockout; multi-session
enrollment; per-user threshold calibration; audit logging; an independent security review.
