# ECG + EEG Based Biometric Authentication with Lock / Unlock Using Machine Learning

> Multimodal biometric authentication prototype: ECG heartbeats and EEG features of a few people are processed into per-beat feature vectors, a Random Forest verifies a claimed identity, and only a successful verification releases the AES-256-GCM key that unlocks the person's secret. Final-year project, BMSCE.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![Gradio](https://img.shields.io/badge/Gradio-4.0+-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Research%20prototype-lightgrey.svg)

<a href="https://colab.research.google.com/github/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning/blob/main/ecg_eeg_biometric_pipeline.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

---

> ### Read this first: what the data is and what the numbers mean
>
> * **The dataset is a merged (chimeric) multimodal dataset.** ECG recordings and per-person EEG data were combined into one record per person and joined by a common **`person_id`**, which appears on both sides (ECG via `subjects.csv`, EEG via the `person_label` column). The two signals were not recorded together from the same session.
> * **The EEG part of the dataset is synthetic.** Each person has 40 rows of 38 generated EEG features (band powers, alpha peak, symmetry indices). They are not computed from recorded brain signals and are not time-aligned with the ECG. Results that include EEG mainly show that the generator gave each person different average values; they are **not** evidence that real EEG works this well.
> * **The ECG recordings appear to be real.** Their format and headers (500 Hz, 20 s, `ECG I` / `ECG I filtered`, age, sex, recording date) match the public PhysioNet **ECG-ID** database. See [`data/README.md`](data/README.md).
> * **Scale:** 5 people, 2 same-day ECG recordings each. Every result here is a proof of concept, not a population-level claim.
> * **Lock / unlock is biometric-gated key release.** The AES key is random and held by the system; it is released only when verification passes. The key is **not** derived from the biometric signal (see [Limitations](#limitations)).
> * This version corrects errors in an earlier version that made it report 100% accuracy. See [Corrections](#corrections-to-the-earlier-version).

---

## Table of Contents

- [Project idea](#project-idea)
- [System architecture](#system-architecture)
- [Methodology](#methodology)
- [Results](#results)
- [Demo](#demo)
- [Corrections to the earlier version](#corrections-to-the-earlier-version)
- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Ethics and privacy](#ethics-and-privacy)
- [Authors](#authors)
- [Acknowledgments](#acknowledgments)
- [References](#references)
- [Citation](#citation)
- [License](#license)

---

## Project idea

Passwords and tokens can be stolen; fingerprints and faces can be copied from the outside of the body. ECG (heart) and EEG (brain) signals come from inside the body and are produced only by a living person, which makes them interesting candidates for biometrics that are harder to spoof.

This project builds the full chain for a small group of people:

1. **Data:** a merged ECG + EEG dataset of a few people, where each person's ECG recordings and EEG data are linked by a common person ID.
2. **Processing:** clean the ECG, find every heartbeat, extract features from each beat, and fuse them with EEG features.
3. **Authentication:** a person claims an identity and presents a new recording; the system accepts or rejects the claim.
4. **Lock / unlock:** each person's secret is locked with AES-256-GCM; a successful authentication unlocks it, a failed one leaves it locked.

## System architecture

![System Architecture](docs/system_architecture.png)

### Authentication flow

![Activity Diagram](docs/authentication_activity_flow.png)

![Use case diagram](docs/use_case.png)

---

## Methodology

Everything below is implemented in [`ecg_eeg_biometric_pipeline.ipynb`](ecg_eeg_biometric_pipeline.ipynb).

**0. Merging by person ID.** `subjects.csv` maps every `person_id` to its ECG folder/records and its EEG file; every EEG row also carries the ID in `person_label`. The notebook joins the two modalities on `person_id`, asserts that the ECG person and the EEG label agree for every merged row, and exports the merged per-beat table (`data/merged_ecg_eeg_features.csv`, one row per heartbeat with `person_id`, session, record, beat index, EEG row and all 88 features). The ID is the join key and the **target label**; it is never given to the model as an input, because a column that already contains the answer would make the result meaningless.

**1. Enrollment vs. verification data.** For every person, ECG recording `rec_1` plus EEG rows 1–20 form the **enrollment** session (used for training and for choosing the threshold). ECG recording `rec_2` plus EEG rows 21–40 form the **verification** session, which the model never sees during training. No beat and no EEG row appears on both sides.

**2. ECG preprocessing.** Lead I is band-pass filtered (1–40 Hz, zero-phase Butterworth) to remove baseline wander and noise. R-peaks are detected directly on the signal (polarity-aware peak detection, minimum 300 ms apart). The detector finds **all 100 of the 100** R-peaks annotated in the `.atr` files (±50 ms), and also finds the beats in the unannotated second half of each recording. Each beat is a 0.70 s window (0.25 s before, 0.45 s after the R-peak), covering the P-QRS-T complex. Incomplete beats at the edges are dropped. Result: 230 beats (111 enrollment, 119 verification).

![R-peak detection](docs/ecg_rpeak_detection.png)

**3. ECG features: 50 per beat.**

| Family | # | Features |
|---|---|---|
| Time domain | 15 | mean, std, variance, median, max, min, peak-to-peak, RMS, energy, zero-crossing rate, derivative mean & energy, R amplitude, pre/post-R slope |
| Frequency domain (Welch) | 10 | total power, dominant frequency, band powers 0–5 / 5–15 / 15–40 Hz, spectral centroid, mean & median frequency, spectral entropy, spectral flatness |
| Wavelet (Daubechies db4, level 4) | 20 | mean, variance, energy and entropy of each of the 5 sub-bands |
| Non-linear | 3 | approximate entropy, sample entropy, Higuchi fractal dimension |
| Rhythm | 2 | RR interval to the previous and to the next beat |

**4. EEG features and fusion.** The 38 synthetic EEG features (`person_label` kept as the label, not as a feature) of the same `person_id` are paired with beats (beat *i* ↔ EEG row *i* mod 20 within a session; there is no real time alignment). Feature-level fusion by concatenation gives an **88-dimensional** vector (50 ECG + 38 EEG). Every experiment is reported for **ECG only**, **EEG only** and **Fused** so the contribution of the synthetic EEG is visible.

**5. Model.** Median imputation (sample entropy is occasionally undefined) followed by a Random Forest (300 trees, `random_state=42`). The Random Forest was fixed in advance as the main model; other classifiers are shown only for comparison.

**6. Verification decision.** An authentication attempt uses a window of 5 consecutive beats (≈ 4 s). Its score for a claimed identity is the mean predicted probability of that identity over the beats; the claim is accepted if score ≥ τ. The threshold τ is chosen **from enrollment data only** (5-fold out-of-fold scores on `rec_1`), then frozen.

**7. Evaluation.**
* *Identification:* per-beat accuracy on the held-out recording.
* *Verification, S1 (enrolled impostors):* person A presents their own signal but claims to be enrolled person B.
* *Verification, S2 (unknown impostors):* leave-one-person-out. The model is trained on 4 people and the 5th, never enrolled, tries to pass as each of them. This is the realistic attack a closed-set classifier is weakest against.
* Metrics: FAR (false accept rate), FRR (false reject rate) at τ, and EER (equal error rate, threshold-free).

**8. Lock / unlock.** At enrollment, each person's secret is encrypted with AES-256-GCM under a fresh random 256-bit key held by a vault object. At verification, the vault releases the key and decrypts only if the claim is accepted. GCM authenticates the ciphertext, so tampering makes decryption fail (demonstrated in the notebook).

---

## Results

All numbers come from [`docs/results.json`](docs/results.json), written by the notebook. Training is on `rec_1`; testing is on the held-out `rec_2`.

### Identification (which of the 5 people produced each beat?)

| Modality | Features | Test beats | Accuracy | Errors |
|---|---|---|---|---|
| **ECG only (real signals)** | 50 | 119 | **99.2%** | 1 |
| EEG only (synthetic) | 38 | 119 | 98.3% | 2 |
| Fused ECG + EEG | 88 | 119 | 100% | 0 |

![Confusion matrices](docs/identification_confusion_matrices.png)

### Verification (authentication), Random Forest, 5 beats per attempt

| Modality | τ | S1 FAR | S1 FRR | S1 EER | S2 FAR | S2 FRR | S2 EER |
|---|---|---|---|---|---|---|---|
| **ECG only** | 0.48 | **0%** | 20% | 0% | 17.5% | 5% | 13.8% |
| EEG only (synthetic) | 0.34 | 0% | 0% | 0% | 12.5% | 0% | 1.2% |
| Fused ECG + EEG | 0.48 | 0% | 15% | 0% | 10% | 0% | 6.9% |

S1 = 20 genuine / 80 enrolled-impostor attempts. S2 = 80 genuine / 80 unknown-impostor attempts (pooled over 5 leave-one-out folds).

![Verification results](docs/verification_results.png)

**What this shows.**

* ECG beats from a **new recording** are identified almost perfectly, and **no enrolled impostor was ever accepted** (S1 FAR 0%).
* The honest weak point is the **un-enrolled impostor** (S2): with only 4–5 people, an outsider can resemble an enrolled person closely enough to be accepted in 10–17.5% of attempts. This is the main reason a larger population is needed before any real-world claim.
* The threshold is learned on the enrollment recording, where genuine scores are higher than on a new recording, so some genuine attempts are rejected (S1 FRR 15–20%). For a lock, failing closed is the safer error.
* Adding the synthetic EEG lowers the errors, as expected from its construction. It shows the fusion pipeline works end to end, not that real EEG would help by this much.

### Additional analysis (in the notebook)

* **Classifier comparison** (section 7.1): Extra Trees, SVM (RBF) and Logistic Regression under the same protocol. SVM had the lowest unknown-impostor EER (ECG 5.0%, Fused 0%), but it was compared on the same 5 people and recordings, so this ranking is indicative only.
* **ECG feature-family ablation** (section 7.2): time-domain and frequency-domain features carry most of the identity information (≈ 90% beat accuracy each on their own). RR-interval features alone are weak (53%), as expected, because heart rate changes between recordings.
* **Beats per attempt** (section 7.3): trade-off between login time (1 to 10 beats ≈ 0.8 to 8 s) and error rate.

---

## Demo

A Gradio app asks for a claimed person ID and a **probe ZIP**. The notebook writes probe ZIPs to [`demo_samples/`](demo_samples/), and they contain **only held-out verification data** (`rec_2` + EEG rows 21–40), so the demo never authenticates with training data.

| Genuine: Person 2's probe, claims ID 2 | Impostor: Person 3's probe, claims ID 2 |
|---|---|
| ![Success](screenshots/demo_unlock_genuine.png) | ![Failure](screenshots/demo_locked_impostor.png) |

![Gradio interface](screenshots/demo_interface.png)

On the five held-out sessions, all 20 impostor combinations stay locked, and four of the five genuine sessions unlock. Person 1's genuine session scores 0.47 against τ ≈ 0.48 and stays locked: a false reject, shown in the notebook rather than hidden.

---

## Corrections to the earlier version

The first version of this repository reported **100% test accuracy**. Re-checking the code against the data found the following problems, all fixed here:

| Problem in the earlier version | Effect | Fix |
|---|---|---|
| Every annotation in the `.atr` files was treated as an R-peak, but each file marks 10 R-peaks (`N`) **and** 10 T-waves (`t`). | Half of the "beats" were windows centred on T-waves; only roughly the first half (8–11 s) of each 20 s recording was used. | R-peaks are detected from the signal and checked against the `N` annotations (100/100 found). |
| "RR intervals" were computed between consecutive annotations, i.e. alternating R→T and T→R gaps. Poincaré SD1/SD2/ratio were computed once per person and copied onto every beat. | A constant per-person value is effectively the label: those 3 columns **alone** gave 100% accuracy. | Removed. Rhythm features are now real per-beat RR intervals. |
| Random 70/30 split of beats pooled from both recordings. | Neighbouring beats of the same recording were in train and test. | Train on `rec_1`, test on `rec_2`. |
| The demo authenticated with the same files the model was trained on. | Success was guaranteed. | Demo probes contain held-out data only. |
| The AES key was described as "regenerated from the biometric template, never stored", but the code looked up a key computed once from stored training templates. | The description did not match the code. | Described honestly as biometric-gated key release, with a random key. |
| AES-CBC without authentication. | Ciphertext tampering undetected. | AES-256-GCM. |
| EEG described as "raw EEG"; ECG source not credited; diagrams showed steps that did not exist (e.g. "Signals valid?", "conf > 60%"). | Misleading documentation. | Documentation and diagrams regenerated from the actual code (`docs/make_diagrams.py`). |

---

## Repository structure

```
├── ecg_eeg_biometric_pipeline.ipynb   # full pipeline: data → features → evaluation → lock/unlock → Gradio
├── requirements.txt
├── data/
│   ├── ECG_EEG_DATASET.zip            # 5 persons: subjects.csv + ECG rec_1/rec_2 (WFDB) + synthetic EEG CSV
│   ├── merged_ecg_eeg_features.csv    # merged per-beat table (person_id + 88 features), written by the notebook
│   └── README.md                      # dataset description and provenance
├── demo_samples/
│   └── Person_0X_probe.zip            # held-out probes for the demo (rec_2 + EEG rows 21–40)
├── docs/
│   ├── results.json                   # every number quoted in this README
│   ├── identification_confusion_matrices.png
│   ├── verification_results.png
│   ├── ecg_rpeak_detection.png
│   ├── system_architecture.png, authentication_activity_flow.png, use_case.png
│   └── make_diagrams.py               # regenerates the three diagrams
├── screenshots/                       # Gradio demo screenshots
├── LICENSE
└── README.md
```

---

## Tech stack

Python · `wfdb` (ECG I/O) · `scipy` (filtering, peak detection, Welch PSD) · `pywavelets` · `scikit-learn` · `pycryptodome` (AES-256-GCM) · `gradio` · `matplotlib`

---

## How to run

**Google Colab:** click the *Open in Colab* badge and run all cells. The first cell installs the dependencies and clones the repository (for the dataset); the last cell opens the Gradio demo with a public link.

**Locally:**

```bash
git clone https://github.com/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning.git
```

```bash
cd ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning
```

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook ecg_eeg_biometric_pipeline.ipynb
```

Run all cells. The notebook extracts `data/ECG_EEG_DATASET.zip`, runs the full evaluation (a few minutes on a CPU), rewrites the figures in `docs/` and the probes in `demo_samples/`, and starts the demo at `http://127.0.0.1:7860`. To run everything without starting the demo (e.g. in CI), set the environment variable `LAUNCH_DEMO=0`.

**Using the demo:** enter a claimed ID (1–5), upload e.g. `demo_samples/Person_02_probe.zip`, press **Authenticate**. Claiming a different ID with the same file shows an impostor attempt being refused.

To regenerate the diagrams: `python docs/make_diagrams.py`.

---

## Limitations

* **Synthetic EEG.** The EEG features are generated, not measured, and carry no real alignment with the ECG. The fused results cannot be read as evidence about real multimodal biometrics.
* **Merged (chimeric) persons.** ECG and EEG are linked only by the assigned `person_id`, not by being recorded from the same body at the same time. Chimeric datasets are an accepted way to prototype multimodal fusion, but they assume the modalities are independent and can misestimate fused performance (Poh and Bengio, reference 15).
* **Very small population.** 5 people. Unknown-impostor error rates in particular will change with more people; real evaluation needs tens to hundreds of subjects (e.g. the full ECG-ID database has 90 people and 310 recordings).
* **Same-day sessions.** `rec_1` and `rec_2` were recorded on the same day. ECG changes with posture, heart rate, stress, medication and over months; cross-day evaluation is a stronger test.
* **Few attempts.** S1 has 20 genuine attempts per configuration, so a single error moves FRR by 5 percentage points. Treat the numbers as rough.
* **Threshold from a single enrollment recording.** τ is tuned on scores from the same recording it was trained on, which are optimistic.
* **Key release, not key generation.** The AES key is random and stored by the vault. Anyone who reads the vault's storage gets the keys without any biometric. A true biometric cryptosystem binds or derives the key from the signal with a *fuzzy commitment* or *fuzzy extractor*. We checked feasibility on this data: only about 30–40 stable feature bits per person exist, many correlated, which would give a key far too weak to be meaningful. So this prototype does not claim it.
* **No liveness or replay protection.** A recorded ECG file can be replayed. Live sensors, challenge-response and signal-quality checks would be needed.
* **Closed-set classifier.** The model always distributes probability over enrolled people; open-set methods (per-user templates, one-class models, score normalisation) are better suited to rejecting outsiders.

## Future work

* Replace the synthetic EEG with **real EEG** recorded together with the ECG (e.g. an OpenBCI headset + AD8232 ECG front-end) for each participant.
* Evaluate on the **full ECG-ID database** (90 people) and on cross-day sessions; report FAR / FRR / EER with confidence intervals.
* Enroll from **several sessions** per person and use open-set scoring to lower the unknown-impostor FAR.
* Learn features directly from raw beats with 1-D CNN / LSTM models, compared under the same held-out protocol.
* Study **fuzzy extractors / fuzzy commitment** with stronger, decorrelated binary features so that the key itself can be derived from the signal.
* Add liveness checks and test replay, template-inversion and hill-climbing attacks.
* Continuous authentication with a wearable sensor.

---

## Ethics and privacy

ECG and EEG are health data:

* **Consent.** Any new data collection needs ethics-committee-approved informed consent explaining storage, processing and deletion.
* **Data minimisation.** Keep only what authentication needs; do not retain raw signals longer than necessary.
* **Template protection.** Biometrics cannot be changed like a password; a production system should use cancelable or protected templates.
* **No medical inference.** ECG/EEG also reveal health information (arrhythmia, neurological markers). Authentication features must not be used for medical inference, and applicable regulations (e.g. GDPR, HIPAA, India's DPDP Act) apply.

---

## Authors

This work was carried out as part of the *Project Work – 2* course (Course Code: 24AM7PWPW2) for the 7th semester of the B.E. in Artificial Intelligence and Machine Learning programme at **B.M.S. College of Engineering**, Bengaluru, an Autonomous Institute affiliated with Visvesvaraya Technological University (VTU), Belagavi.

| Name | USN | Role |
| --- | --- | --- |
| **C M Chiranthan Gowda** | 1BM22AI035 | Team Lead |
| Anand Naik H | 1BM22AI013 | Team Member |
| Amogh G | 1BM22AI011 | Team Member |
| Om Arya B S | 1BM22AI086 | Team Member |

**Project guide:** Prof. Spoorthi G S, Assistant Professor, Department of Machine Learning, BMSCE.

---

## Acknowledgments

The authors thank Prof. Spoorthi G S for her guidance throughout the project, Dr. M. Dakshayini (Professor and Head, Department of Machine Learning, BMSCE) for her valuable suggestions, and Dr. Bheemsha Arya (Principal, BMSCE) for providing the facilities and academic environment that made this work possible. The ECG recordings correspond to the PhysioNet ECG-ID database by T. S. Lugovaya; the authors acknowledge PhysioNet and the WFDB tooling that underpins the ECG processing.

---

## References

1. L. Breiman, "Random Forests," Machine Learning, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.
2. J. Daemen and V. Rijmen, The Design of Rijndael: AES — The Advanced Encryption Standard. Berlin, Heidelberg: Springer-Verlag, 2002.
3. A. L. Goldberger, L. A. N. Amaral, L. Glass, J. M. Hausdorff, P. Ch. Ivanov, R. G. Mark, J. E. Mietus, G. B. Moody, C.-K. Peng, and H. E. Stanley, "PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals," Circulation, vol. 101, no. 23, pp. e215–e220, 2000, doi: 10.1161/01.CIR.101.23.e215.
4. T. S. Lugovaya, "Biometric human identification based on electrocardiogram," Master's thesis, Faculty of Computing Technologies and Informatics, Electrotechnical University "LETI", Saint-Petersburg, Russian Federation, 2005. (ECG-ID Database, PhysioNet, doi: 10.13026/C2J01F.)
5. G. B. Moody, R. G. Mark, and A. L. Goldberger, "PhysioNet: A Web-Based Resource for the Study of Physiologic Signals," IEEE Engineering in Medicine and Biology Magazine, vol. 20, no. 3, pp. 70–75, May/June 2001, doi: 10.1109/51.932728.
6. M. Dworkin, "Recommendation for Block Cipher Modes of Operation: Galois/Counter Mode (GCM) and GMAC," NIST Special Publication 800-38D, 2007, doi: 10.6028/NIST.SP.800-38D.
7. Y. Dodis, L. Reyzin, and A. Smith, "Fuzzy Extractors: How to Generate Strong Keys from Biometrics and Other Noisy Data," in Advances in Cryptology – EUROCRYPT 2004, LNCS 3027, pp. 523–540, 2004, doi: 10.1007/978-3-540-24676-3_31.
8. A. Juels and M. Wattenberg, "A Fuzzy Commitment Scheme," in Proc. 6th ACM Conference on Computer and Communications Security (CCS), pp. 28–36, 1999, doi: 10.1145/319709.319714.
9. N. Karimian, Z. Guo, M. Tehranipoor, and D. Forte, "Highly Reliable Key Generation From Electrocardiogram (ECG)," IEEE Transactions on Biomedical Engineering, vol. 64, no. 6, pp. 1400–1411, Jun. 2017, doi: 10.1109/TBME.2016.2607020.
10. H. M. Lynn, S. B. Pan, and P. Kim, "A Deep Bidirectional GRU Network Model for Biometric Electrocardiogram Classification Based on Recurrent Neural Networks," IEEE Access, vol. 7, pp. 145395–145405, 2019, doi: 10.1109/ACCESS.2019.2939947.
11. N. Ibtehaz, M. E. H. Chowdhury, A. Khandakar, S. Kiranyaz, M. S. Rahman, A. Tahir, Y. Qiblawey, and T. Rahman, "EDITH: ECG Biometrics Aided by Deep Learning for Reliable Individual Authentication," IEEE Transactions on Emerging Topics in Computational Intelligence, vol. 6, no. 4, pp. 928–940, Aug. 2022, doi: 10.1109/TETCI.2021.3131374.
12. A. J. Bidgoly, H. J. Bidgoly, and Z. Arezoumand, "A Survey on Methods and Challenges in EEG Based Authentication," Computers & Security, vol. 93, p. 101788, Jun. 2020, doi: 10.1016/j.cose.2020.101788.
13. H. B. Hwang, J. Lee, H. Kwon, B. Chung, J. Lee, and I. Y. Kim, "Preliminary Study of Novel Bio-Crypto Key Generation Using Clustering-Based Binarization of ECG Features," Sensors, vol. 24, no. 5, p. 1556, Feb. 2024, doi: 10.3390/s24051556.
14. A. Rahman, M. E. H. Chowdhury, A. Khandakar, S. Kiranyaz, K. H. Shahriar Zaman, M. B. I. Reaz, M. T. Islam, M. Ezeddin, and M. A. Kadir, "Multimodal EEG and Keystroke Dynamics Based Biometric System Using Machine Learning Algorithms," IEEE Access, vol. 9, pp. 94625–94643, 2021, doi: 10.1109/ACCESS.2021.3092840.
15. N. Poh and S. Bengio, "Can Chimeric Persons Be Used in Multimodal Biometric Authentication Experiments?," in Machine Learning for Multimodal Interaction (MLMI 2005), LNCS 3869, pp. 87–100, Springer, 2006, doi: 10.1007/11677482_8.

---

## Citation

If you use this work or build upon it, please cite:

```bibtex
@misc{chiranthan2025ecgeeg,
  title        = {ECG and EEG Based Biometric Authentication with Lock/Unlock Using Machine Learning},
  author       = {C M Chiranthan Gowda and Anand Naik H and Amogh G and Om Arya B S},
  year         = {2025},
  institution  = {B.M.S. College of Engineering, Bengaluru},
  howpublished = {\url{https://github.com/Chiranthan7/ECG-and-EEG-based-Biometric-Encryption-using-Machine-Learning}},
  note         = {Project Work, B.E. in Artificial Intelligence and Machine Learning, Semester 6 \& 7}
}
```

---

## License

The code is released under the [MIT License](LICENSE). The ECG recordings correspond to the PhysioNet ECG-ID database, which is distributed under the Open Data Commons Attribution License v1.0; attribute it as in reference 4 when reusing them. The synthetic EEG features are for academic demonstration only.
