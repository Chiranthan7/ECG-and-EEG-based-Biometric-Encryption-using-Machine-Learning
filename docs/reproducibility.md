# Reproducibility guide

Everything in `docs/results.md`, `docs/results_stage2.md`, `docs/figures/` and the README is produced by
the commands below from public data and fixed seeds. CI (`.github/workflows/tests.yml`) runs the
locked environment on Python 3.12 and 3.13, the newest compatible dependencies, and an end-to-end smoke
run of the documented commands on freshly downloaded ECG-ID data.

## 1. Environment

Tested on Linux x86-64 with Python 3.13 (results) and 3.12 (CI).

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

**Exact environment** (all 93 transitive packages pinned; this is what produced the results):

```bash
pip install --no-deps -r requirements-lock.txt
```

```bash
pip install --no-deps -e .
```

```bash
pip check
```

Or the newest versions allowed by `pyproject.toml` (results may then differ in the last digits):

```bash
pip install -e ".[app,dev]"
```

## 2. Tests (offline, about 30 s)

They use only the bundled 5-person ECG subset, the generator and the committed demo artifacts.

```bash
pytest -m "not slow"
```

```bash
pytest -m slow
```

## 3. Data

Downloaded from PhysioNet's official AWS open-data mirror and checked against PhysioNet's SHA-256 sums.

| Command | Data | Size | Used for |
|---|---|---|---|
| `ecgauth download ecgid` | ECG-ID 1.0.0 | 16 MB | Tracks A, C |
| `ecgauth download eeg-reference` | eegmmidb S001-S030, R01/R02 | 74 MB | generator calibration |
| `ecgauth download eeg-heldout` | eegmmidb S031-S060, R01/R02 | 74 MB | held-out realism validation |
| `ecgauth download eegmat` | EEG During Mental Arithmetic Tasks 1.0.0 | 176 MB | Track D2 |
| `ecgauth download slpdb` | MIT-BIH Polysomnographic Database, 11 C3-O1 records | 420 MB | Track D1 |
| `ecgauth download all` | all of the above | 760 MB | |

## 4. Experiments (runtimes measured on 4 CPU cores)

```bash
ecgauth experiments --config experiments/configs/full.yaml --out experiments/results
```

Main suite E1-E7, seed 0, 10 splits (about 60-70 min; writes `results.json`).

```bash
ecgauth stage2 all --out experiments/results
```

Enrollment study (`enrollment.json`, under 1 min), attempt-scoring / security-profile study (`scoring.json`, about
4 min with 4 workers) and the multi-seed / identity-strength / session-variability
/ control studies (`stage2.json`, about 55 min with 4 workers).

```bash
ecgauth paired-real all --out experiments/results/paired_real.json
```

Track D1 + D2 on real paired data (about 5 min).

```bash
ecgauth validate-eeg --out experiments/results/eeg_validation.json
```

```bash
ecgauth validate-eeg-heldout --out experiments/results/eeg_realism.json
```

Generator validation against the calibration statistics (about 1 min) and against held-out real EEG (about 1 min).

```bash
ecgauth security --out experiments/results/security.json
```

Security evaluation S1-S10 (about 6 min). A 5-minute smoke test of the main code paths:

```bash
ecgauth experiments --config experiments/configs/quick.yaml --out /tmp/quick
```

ECG features are cached in `.cache/` (keyed by file hash and feature-code version); delete it to recompute.

## 5. Figures and report

```bash
ecgauth figures --results experiments/results --out docs/figures
```

```bash
ecgauth diagram
```

```bash
ecgauth report
```

`ecgauth report` writes both `docs/results.md` (E1-E7, S1-S4) and `docs/results_stage2.md` (all Stage-2 studies).

## 6. Application

`artifacts/` and `demo_samples/` are committed, so the app runs right after installation. To rebuild them:

```bash
ecgauth build-artifacts
```

```bash
ecgauth app
```

The app opens at http://127.0.0.1:7860 (local only). Set `ECGAUTH_VAULT_PASSPHRASE` to protect the vault
key with a passphrase instead of a key file (recommended; see the threat model).

## 7. Regenerating the generator calibration (optional)

```bash
ecgauth calibrate-eeg
```

This rewrites `src/ecgauth/synthetic_eeg/reference_stats.json` from `data/raw/eegmmidb` (S001-S030 only).

## Determinism vs stability

* **Determinism.** Splits, the EEG generator, pairings, degradations and attacks use `numpy`
  `SeedSequence` streams derived from the configuration seed; Random Forests use `random_state=42`; LDA,
  logistic regression and z-scoring are deterministic. Running the same command twice gives identical
  numbers (Stage 1 checked 20,425 values; Stage 2 re-ran Track D and the realism validation through the
  CLI and matched all 9,207 and 1,078 values). This shows that the *code* is reproducible - nothing more.
* **Stability.** Whether conclusions survive *different* random choices is a separate question,
  answered by `stage2.json`: 5 master seeds x 10 splits (different person splits, ECG-EEG pairings and
  EEG generator seeds). Split seeds are `master_seed * 1000 + k`, so seed 0 reproduces the main suite.
  Example: the fixed ECG pipeline's EER is 8.1% for seed 0 but 6.2-7.4% for seeds 1-4 (mean 6.9%).
* Results may differ in the last digits across library versions or BLAS implementations.
