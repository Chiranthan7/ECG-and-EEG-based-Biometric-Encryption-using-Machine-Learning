# Threat model and security evaluation

> **Scope.** A research prototype evaluated with offline recordings. It demonstrates
> *biometric-gated key release*. It is not a security product, provides **no liveness or replay
> protection**, and makes no compliance claim. Generated numbers: [results.md](results.md) (E7, S1-S4)
> and [results_stage2.md](results_stage2.md#security-stage-2) (S5-S8, multi-seed attack matrix).

## 1. Assets and trust boundaries

| Asset | Where | Protection (v2.1) |
|---|---|---|
| Locked secrets | `app_data/vault.json` | AES-256-GCM under a random per-secret DEK |
| DEKs | wrapped in the vault | AES-256-GCM under the KEK; associated data binds purpose and user ID |
| KEK | `app_data/vault.key` (0600) **or** derived from `ECGAUTH_VAULT_PASSPHRASE` with scrypt (N=2^15, r=8, p=1, random 16-byte salt) | file permissions / passphrase |
| Templates, duplicate-check fingerprints, history of accepted submissions | `app_data/templates/*.json` (0600) | **AES-256-GCM** under an HKDF-SHA256 subkey of the KEK, user ID as associated data (v2.0 stored them in plaintext without integrity) |
| Background models | `artifacts/*.joblib` | trusted, repository-provided (unpickling an untrusted file can execute code) |

**Trusted:** the host process and its file system *at the time the KEK is in memory*.
**Untrusted:** every uploaded file and every claimed identity; in passphrase mode also the data
directory at rest.

## 2. What the key release does and does not protect

* **Does:** an online attacker who interacts only through the application must pass verification for
  the claimed user to get that user's secret. Tampered vault records fail closed (S2: 10/10 attack
  cases rejected, the unmodified control decrypts). A record or template copied to another user fails
  authentication (S8, tests).
* **Does not:** an attacker who reads `vault.json` *and* the key file (or knows the passphrase) decrypts
  every secret **without any biometric**. In key-file mode the key file sits next to the vault, so this
  mode protects only against disclosure of the vault file on its own; **passphrase mode** is the
  meaningful configuration. The biometric is an access-control decision, not key material.
* **Not biometric key generation.** Deriving keys from noisy ECG/EEG needs fuzzy extractors / fuzzy
  commitment (Juels & Wattenberg 1999; Dodis et al. 2004), which this project does not implement. An early
  feasibility check (v1, 5-person subset) found only about 30-40 stable, correlated feature bits per
  person, far too few for a meaningful key.
* **Key management gaps** (documented, not fixed): no key rotation, no HSM/TPM/secure-enclave storage, no
  rate limiting or lockout of verification attempts, no audit log.

## 3. The duplicate-submission check is not replay protection

What it does (S1, S5): a probe is rejected if it is byte-identical or near-identical (normalised beat
waveforms / EEG feature vectors with correlation ≥ 0.9995 / 0.99999 for at least half of the samples)
to the **enrollment recording** or to one of the last 20 **previously accepted** submissions of that user.

What that means:
* **Caught:** re-uploading the enrollment file or an accepted probe file; trivial re-encodings
  (0.5 µV noise), gain changes, cropping (S5: 100% flagged).
* **Not caught:** the *same* recording resampled by 1% (S5: 0% flagged, 100% accepted) or with 20 dB
  noise added (0% flagged, 97% accepted); partly caught: 30 dB noise (81% flagged) and baseline wander
  (78%). Any *other* recording of the victim, e.g. one captured by a compromised wearable, is a genuine
  recording: 0% flagged and 98% accepted in S5, 91-94% accepted per attempt in Track C.
* Stage 1 reported this as "enrollment-replay detection 89/89". That number is correct for what it
  measured (a near-lossless copy of the enrollment file) but the name overstated it.
* Real replay/liveness protection needs live acquisition with challenge-response or
  presentation-attack detection evaluated per ISO/IEC 30107-3. ECG presentation attacks are practical:
  Eberz et al. (NDSS 2017) fooled the Nymi Band in 81% of attempts with waveforms played from a sound card.

## 4. Attacks evaluated (offline, at development thresholds)

| Attack | Result (headline) | Interpretation |
|---|---|---|
| Zero-effort impostor, never enrolled (ECG only, Track A) | FAR at the dev EER threshold and at the FAR ≤ 1% threshold in [results.md](results.md) | the dominant real-world risk; the operating point is a security choice |
| Incorrect identity claim by an enrolled user | enrolled-impostor FAR, same tables | about the same as never-enrolled |
| Stolen ECG + attacker's own EEG (Track C, 5 seeds) | sum rule accepts 79% (scenario C) / 50% (D); **sum + per-modality floor 49% / 22%**; AND 24% / 14% (ECG alone: 91%) | fusion only partly protects against compromise of one modality |
| Stolen EEG + attacker's ECG | sum 12% / 20%; floor 7% / 8%; AND 4% / 5% | the stronger the stolen modality, the more it helps |
| Both modalities replayed (another genuine recording) | 92-94% (sum) – equals genuine acceptance | **no fusion rule protects against full replay** |
| OR decision rule | accepts 76-93% of single-modality thefts | never use OR for security |
| Exact / modified re-submission of the enrollment file (S5) | see section 3 | duplicate check only |
| Heartbeat splicing (S7, 5 splits; scoring study, 50 splits) | standard profile accepts 85% / 70% / 39% / 17% of attempts with 1/2/3/4 of 5 attacker beats; hardened profile (min of beats) 13% / 10% / 8% / 9% | see section 5 and [security_profiles.md](security_profiles.md) |
| Signal-level splicing through the app (S9) | 50% attacker chunks: standard 10/25 accepted, hardened 1/25 | hardened profile adds a quality gate |
| Re-enrollment takeover (S10, found in the PR review) | before the fix: attacker re-enrolls as the victim and **the victim's secret is released**; after: the secret is destroyed on replacement; the hardened profile refuses replacement from the app | fixed |
| Wrong vault passphrase with no stored secret | before: surfaced later as "tampered templates"; now a key-check value fails immediately with a clear error | fixed |
| Score oracle / online guessing | standard profile shows LLR evidence (enables hill-climbing) and has no attempt limit; hardened hides scores and locks a user for 5 min after 5 rejections | hardened only |
| Signal manipulation of a victim recording (S3) | gain unchanged; 20 dB noise still accepted; time reversal rejected | gain-invariant features; noise-robust; morphology order matters |
| Noise injection by an impostor (E4) | FAR under noise in the E4 table | noise does not raise impostor acceptance materially |
| Template substitution by an attacker who can write `app_data/` (S8) | v2.0 plaintext store: attacker accepted as the victim, **secret released**; v2.1 sealed store: fails closed (`TemplateTamperError`) | fixed |
| Vault ciphertext tampering (S2) | 10/10 fail closed | AES-GCM authentication |
| Malformed / oversized / wrong-rate / path-traversal uploads | rejected with clear errors (tests) | input validation |

## 5. Heartbeat splicing: why it works and what helps

**Why.** An attempt's score is the cosine between the *mean* of its 5 beat embeddings and the victim's
template. Attacker beats point in unrelated directions of the LDA space (cosine ≈ 0 with the victim
template), so a mixture keeps a large share of the victim's direction: the mean score falls only
gradually with the number of attacker beats (S7 "mechanism" row), and 3 of 5 attacker beats still pass
about 40% of the time.

**Defences measured** (thresholds from development genuine attempts only):

| Defence | Splices accepted (1 / 2 / 3 / 4 of 5) | Genuine rejected | Zero-effort FAR |
|---|---|---|---|
| baseline: mean of beat embeddings | 85 / 70 / 39 / 17 % | 7.7 % | 6.6 % |
| **min of per-beat scores** (every beat must match) | **13 / 10 / 8 / 9 %** | 8.9 % | 8.4 % |
| median of per-beat scores | 90 / 85 / 7 / 6 % | 8.7 % | 6.3 % |
| mean + beat-embedding consistency check | 25 / 22 / 17 / 11 % | 10.0 % | 6.5 % |
| mean + waveform-correlation check | 61 / 51 / 28 / 11 % | 9.2 % | 6.2 % |
| mean + RR-interval check | 77 / 63 / 36 / 15 % | 9.0 % | 6.5 % |
| mean + all three checks | 21 / 18 / 14 / 9 % | 12.4 % | 6.1 % |
| window-based: all 3 consecutive attempts must pass | 3 of 5 in every window: 6 % (majority rule: 34 %) | 11.2 % (majority: 7.8 %) | – |

* **min-of-beats** reduces every splice to about the zero-effort level; its price is +1.2 pp genuine
  rejection, +1.8 pp zero-effort FAR at the development threshold and +1.3 pp EER (8.5% vs 7.2%).
  It is the best single defence measured.
* **median-of-beats** blocks majority splices only, by construction.
* **Waveform and RR checks** help little: attacker beats look like heartbeats, and the heart rate can be matched.
* **Cross-modal agreement** (sum + floor, AND) helps only if the attacker lacks the victim's EEG.

The exact values (with CIs over 5 splits) are in
[results_stage2.md](results_stage2.md#security-stage-2) and [figures/s2_splicing_defences.png](figures/s2_splicing_defences.png).
Splicing was simulated at beat level without boundary artefacts (attacker-favourable). A follow-up study
with 5 seeds x 10 splits and each rule calibrated on its own development data
([security_profiles.md](security_profiles.md)) showed that min-of-beats also costs genuine users (+1.7 pp EER,
+16.8 pp genuine rejection at the FAR <= 1% threshold) and raises zero-effort FAR at the EER threshold
(+1.7 pp). It is therefore offered as the operator-selected **hardened** profile, and **standard**
(mean-of-beats, all published numbers) remains the default. Any attacker able to splice already holds the
victim's recording and can replay all of it, which neither profile stops.

## 6. Remaining vulnerabilities (not fixed)

* **Replay / no liveness**: a complete genuine recording of the victim passes every profile and fusion rule.
* **Splicing under the default profile** (39% at 3 of 5 attacker beats); the hardened profile reduces it to 8%
  but does not remove it.
* **Rollback of sealed files**: an attacker with write access cannot forge or swap templates, but can restore
  an *older* sealed template or vault record of the same user (e.g. resetting the lockout counter or the
  duplicate history). Sealing gives integrity and binding, not freshness.
* **Key-file mode** keeps the KEK next to the vault; anyone who can read the data directory decrypts everything.
* **Re-enrollment** in the standard profile is unauthenticated (it no longer leaks the secret, but anyone can
  replace a user's template = denial of service); the hardened lockout can also be triggered by an attacker.
* **Templates are not cancelable** and file names reveal enrolled user IDs.
* **Artifacts are pickled**: replacing `artifacts/*.joblib` with a malicious file executes code.

## 7. Out of scope (cannot be evaluated with offline files)

* **Liveness / presentation attacks** (see section 3).
* Hill-climbing on the score output, template inversion, cross-matching between services.
* Compromise of the host while the KEK is in memory, side channels, memory disclosure.

## 8. Privacy

* ECG and EEG are **health data** as well as biometrics (arrhythmias, neurological conditions). Under
  GDPR, biometric data processed to uniquely identify a person is special-category data (Art. 9):
  processing needs an Art. 9(2) condition, typically explicit consent, plus data minimisation, purpose
  limitation and a DPIA for any real deployment.
* The EU AI Act excludes biometric *verification* whose sole purpose is confirming a claimed identity
  from the high-risk remote-biometric-identification category (Annex III 1(a), recital 54). GDPR still applies.
* The app stores no raw uploads. Templates and fingerprints are biometric data; since v2.1 they are
  encrypted at rest, but they are still **not cancelable** (ISO/IEC 24745 describes protected, renewable
  templates). File names reveal enrolled user IDs.
* The Gradio app binds to 127.0.0.1 and creates no public link unless `--share` is passed.
* All evaluation data are public research datasets (ODC-By). No personal data were collected.

## 9. What a real system would need

Live sensor with presentation-attack detection and challenge-response; cancelable / fuzzy-extractor
template protection; secure-enclave key storage; rate limiting and lockout (prototype only in the hardened
profile); authenticated re-enrollment; freshness / rollback protection for stored records; audit logging; multi-session enrollment data; an independent security review.
