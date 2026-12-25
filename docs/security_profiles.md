# Security profiles: mean-of-beats vs min-of-beats scoring

**Question.** The deployed ECG score averages the 5 beats of an attempt (mean-of-beats). An attacker who
can mix victim and attacker heartbeats (*splicing*) is then accepted surprisingly often. Should the
alternative, **min-of-beats** (every beat must match), become the default?

**Answer.** Not as the only behaviour. It blocks splicing but costs genuine users and is not uniformly
more secure. The app therefore offers two documented profiles; `standard` stays the default and is the
basis of every other number in the project. Study: `ecgauth stage2 scoring` →
`experiments/results/scoring.json`; generated tables: [results_stage2.md](results_stage2.md#attempt-scoring-mean-of-beats-vs-min-of-beats-security-profiles);
figure: [figures/s2_scoring_profiles.png](figures/s2_scoring_profiles.png).

## Design

* 5 master seeds × 10 splits, real ECG (waveform + LDA). **Each rule is calibrated on its own development
  scores**, with thresholds at the development EER and FAR ≤ 1%. A rule cannot look secure by borrowing
  the other rule's thresholds, and its extra genuine rejections are reported, not hidden.
* Identical probes and identical spliced attempts for every rule: k = 1-4 of 5 beats replaced by beats of
  a random other evaluation person (beat level, no boundary artefacts, which favours the attacker).
* Multimodal: score-sum fusion with synthetic EEG (Track C scenarios C and D). The spliced ECG is combined
  either with the attacker's own EEG or with the victim's stolen EEG.
* End to end through the application (S9): the victim's ECG file interleaved with the attacker's in
  1.6-s chunks; 5 demo victims × 5 attackers.

## Results (means over 50 splits; differences with the corrected resampled t-test)

| ECG only | mean (standard) | min (hardened) | difference |
|---|---|---|---|
| EER vs never-enrolled | 6.9% | 8.6% | +1.7 pp, higher in 49/50 splits (p = 0.12) |
| Person-balanced EER | 4.8% | 7.2% | +2.4 pp, higher in 50/50 splits (p = 0.05) |
| At the EER threshold: genuine rejected (FRR) | 9.2% | 10.5% | +1.3 pp |
| At the EER threshold: never-enrolled accepted (FAR) | 5.9% | 7.6% | **+1.7 pp (worse)** |
| At the FAR ≤ 1% threshold: FRR | 21.3% | **38.1%** | **+16.8 pp**, higher in 50/50 splits (p = 0.04) |
| Splice 1 / 3 of 5 beats accepted (EER threshold) | 85.5% / 35.0% | **11.6% / 8.3%** | -74 / -27 pp |
| Splice 3 of 5 accepted (FAR ≤ 1% threshold) | 13.5% | 1.3% | -12 pp |
| Users whose FRR exceeds 20% | 8.9% | 14.1% | genuine rejection rose for 19% of person-splits, fell for 5% |

| Multimodal (score sum) | mean | min |
|---|---|---|
| Scenario C: EER / FRR at FAR ≤ 1% | 6.0% / 17.3% | 6.9% / 26.2% |
| Scenario C: 3-of-5 splice + attacker's EEG / + stolen EEG | 26.5% / 46.2% | 7.0% / 16.2% |
| Scenario D: EER / FRR at FAR ≤ 1% | 4.4% / 10.3% | 4.6% / 15.0% |
| Scenario D: 3-of-5 splice + attacker's EEG / + stolen EEG | 16.5% / 56.1% | 5.1% / 25.0% |

| End to end in the app (S9, 25 attacker-victim pairs) | standard | hardened |
|---|---|---|
| Genuine demo users accepted | 5/5 | 5/5 |
| Signal-level splice, 50% attacker chunks, accepted | 10/25 | 1/25 |
| Signal-level splice, 60% attacker chunks, accepted | 1/25 | 0/25 |

`second_min` (at most one beat may disagree) was also tested. It blocks splices of two or more beats with a
smaller cost (EER 7.5%, FRR at FAR ≤ 1% 31.9%) but not single-beat splices (86%). It is available for research,
not as a profile.

## Decision

* **Min-of-beats reduces splice acceptance 2- to 38-fold** (depending on the operating point, the number of
  spliced beats and whether EEG is fused), in ECG-only and fused systems, and end to end in the app.
* **Its cost depends on the operating point.** At the EER threshold it is small for genuine users (+1.3 pp
  FRR) but *raises* zero-effort impostor acceptance (+1.7 pp). At the strict FAR ≤ 1% threshold it rejects
  17 pp more genuine attempts, and one in five person-splits gets worse.
* **The attacker it stops already holds the victim's recording.** Such an attacker can replay the whole
  recording instead, and no scoring rule stops that (91-94% accepted). Min-of-beats therefore helps only
  against an attacker with *partial* victim data, for example a few beats or a corrupted capture.

Because it is not uniformly better and the remaining replay threat is unchanged, min-of-beats does not
replace the default. The app offers two profiles, **fixed by the operator at start-up** (`ecgauth app
--profile …`). The claimant cannot choose, since an attacker would always pick the weaker profile.

| | `standard` (default) | `hardened` |
|---|---|---|
| ECG attempt scoring | mean of beats | min of beats, own calibration |
| Evidence shown to the claimant | LLR values (transparent, but a score oracle) | accept/reject and attempt counts only |
| Upload quality gate | warnings only | refuse ECG uploads with < 70% of beats passing QC or < 3 attempts (refuses 3.5% of genuine ECG-ID recordings, 11 of 310, from 8 people) |
| Repeated failures | no limit | 5 consecutive rejections lock the user for 5 minutes (an attacker can use this to lock a user out) |
| Replacing an enrollment from the app | allowed (the old secret is destroyed) | refused (operator action) |
| Use when | research comparison, demos, lowest error | an attacker may obtain partial recordings of a user, or may probe the system repeatedly |

The `mean` rule remains available everywhere for research comparison (`make_verifier(..., attempt_scoring=…)`,
`run_ecg(..., scoring=…)`).

![Hardened profile in the app: decision without numeric evidence](screenshots/verify_fusion_hardened.png)

## What the hardened profile does not do

No liveness or replay protection. It does not stop an attacker holding a complete victim recording, and it
does not stop a hardware presentation attack. Its quality gate rejects some genuine users, and its lockout
can be abused for denial of service.
