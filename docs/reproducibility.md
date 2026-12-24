# Reproducibility guide

Everything in `docs/results.md`, `docs/figures/` and the README is produced by the commands
below from public data and fixed seeds.

## 1. Environment

Tested with Python 3.13 on Linux x86-64; CI also runs Python 3.12.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

Exact versions used for the published results:

```bash
pip install -r requirements-lock.txt
```

```bash
pip install -e . --no-deps
```

Or the latest compatible versions (`pyproject.toml` ranges):

```bash
pip install -e ".[app,dev]"
```

## 2. Tests (offline, about 15 s)

They use only the bundled 5-person ECG subset, the generator and the committed demo artifacts.

```bash
pytest -m "not slow"
```

```bash
pytest -m slow
```

## 3. Data (about 90 MB, 2 minutes)

Downloaded from PhysioNet's official AWS open-data mirror and checked against PhysioNet's SHA-256 sums.

```bash
ecgauth download all
```

## 4. Experiments (about 60 minutes on 4 CPU cores)

```bash
ecgauth experiments --config experiments/configs/full.yaml --out experiments/results
```

```bash
ecgauth validate-eeg --out experiments/results/eeg_validation.json
```

```bash
ecgauth security --out experiments/results/security.json
```

A 5-minute smoke test of the same code paths:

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

## 6. Application

`artifacts/` and `demo_samples/` are committed, so the app runs right after installation. To rebuild them:

```bash
ecgauth build-artifacts
```

```bash
ecgauth app
```

The app opens at http://127.0.0.1:7860 (local only). Set `ECGAUTH_VAULT_PASSPHRASE` to protect the vault key with a passphrase instead of a key file.

## 7. Regenerating the generator calibration (optional)

```bash
ecgauth calibrate-eeg
```

This rewrites `src/ecgauth/synthetic_eeg/reference_stats.json` from `data/raw/eegmmidb`.

## Determinism

* Splits, the EEG generator, pairings, degradations and attacks use `numpy` `SeedSequence`
  streams derived from the configuration seed.
* Random Forest baselines use `random_state=42`.
* LDA, logistic regression and z-scoring are deterministic.
* Results may differ in the last digits across library versions or BLAS implementations.
