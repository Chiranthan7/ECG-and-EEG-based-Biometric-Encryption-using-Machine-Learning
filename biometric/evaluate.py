"""Evaluate the classifier under two protocols and write results/evaluation.json.

    python -m biometric.evaluate [--data <dataset root>] [--out results/evaluation.json]

1. random_beat_split  - the original notebook's protocol: beats of both recordings pooled, 70/30 stratified split.
                        Neighbouring beats of the same recording end up in train and test.
2. cross_record       - train on one ECG recording per person, test on the other (both directions). Poincare (RR)
                        features are computed per recording, so no information from the test recording is used.
                        Also reports session-level decisions: each held-out recording is presented once with the
                        true identity claimed (genuine) and once per other identity (impostor).

Feature sets: fused (ECG + EEG), ecg_only, eeg_only, fused_no_rr (fused without the 3 Poincare features).
"""
import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .config import N_ECG_FEATURES, RANDOM_STATE, RECORDS_PER_PERSON
from .data import extract_dataset_zip, load_dataset
from .model import session_decision, train_classifier

log = logging.getLogger("biometric.evaluate")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZIP = ROOT / "ECG EEG DATASET.zip"
RR_COLS = list(range(N_ECG_FEATURES - 3, N_ECG_FEATURES))   # SD1, SD2, SD1/SD2


def feature_sets(n_eeg):
    all_cols = np.arange(N_ECG_FEATURES + n_eeg)
    return {
        "fused": all_cols,
        "ecg_only": np.arange(N_ECG_FEATURES),
        "eeg_only": np.arange(N_ECG_FEATURES, N_ECG_FEATURES + n_eeg),
        "fused_no_rr": np.setdiff1d(all_cols, RR_COLS),
    }


def stack(sessions, mask_fn=None):
    X, y = [], []
    for pid, s in sessions.items():
        m = np.ones(len(s.ecg), bool) if mask_fn is None else mask_fn(s)
        X.append(s.fused[m]); y.append(np.full(m.sum(), pid))
    return np.vstack(X), np.concatenate(y)


def random_beat_split(sessions):
    X, y = stack(sessions)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y)
    out = {}
    for name, cols in feature_sets(X.shape[1] - N_ECG_FEATURES).items():
        clf = train_classifier(Xtr[:, cols], ytr)
        out[name] = dict(beat_accuracy=round(accuracy_score(yte, clf.predict(Xte[:, cols])), 4),
                         n_train=int(len(ytr)), n_test=int(len(yte)))
    return out


def cross_record(sessions, records=RECORDS_PER_PERSON):
    n_eeg = next(iter(sessions.values())).eeg.shape[1]
    out = {}
    for name, cols in feature_sets(n_eeg).items():
        correct = total = 0
        genuine = dict(accepted=0, total=0); impostor = dict(accepted=0, total=0)
        folds = []
        for train_rec, test_rec in [(records[0], records[1]), (records[1], records[0])]:
            Xtr, ytr = stack(sessions, lambda s: s.record == train_rec)
            clf = train_classifier(Xtr[:, cols], ytr)
            fold_correct = fold_total = 0
            for pid, s in sessions.items():
                Xs = s.fused[s.record == test_rec][:, cols]
                pred = clf.predict(Xs)
                fold_correct += int((pred == pid).sum()); fold_total += len(pred)
                for claim in sessions:
                    d = session_decision(clf, Xs, claim)
                    bucket = genuine if claim == pid else impostor
                    bucket["total"] += 1; bucket["accepted"] += int(d["accepted"])
            folds.append(dict(train=train_rec, test=test_rec, beat_accuracy=round(fold_correct / fold_total, 4)))
            correct += fold_correct; total += fold_total
        out[name] = dict(beat_accuracy=round(correct / total, 4), n_test_beats=total, folds=folds,
                         genuine_sessions_accepted=f"{genuine['accepted']}/{genuine['total']}",
                         impostor_sessions_accepted=f"{impostor['accepted']}/{impostor['total']}")
    return out


def resolve_dataset(path):
    if path:
        return path
    target = ROOT / "data" / "extracted"
    if not target.exists():
        log.info("Extracting %s to %s", DEFAULT_ZIP.name, target)
        return extract_dataset_zip(DEFAULT_ZIP, target)
    from .data import find_dataset_root
    return find_dataset_root(target)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="dataset root containing Person_XX folders (default: extract the bundled zip)")
    ap.add_argument("--out", default=str(ROOT / "results" / "evaluation.json"))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    data = resolve_dataset(a.data)
    log.info("Dataset: %s", data)
    results = {
        "dataset": {"persons": None, "beats_per_person": None},
        "random_beat_split": random_beat_split(load_dataset(data, rr_scope="person")),
        "cross_record": cross_record(load_dataset(data, rr_scope="record")),
    }
    ds = load_dataset(data, rr_scope="person")
    results["dataset"] = {"persons": len(ds), "beats_per_person": {str(k): int(len(v.ecg)) for k, v in ds.items()}}

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n{'feature set':<14}{'random split':>14}{'cross-record':>14}{'genuine acc.':>14}{'impostor acc.':>15}")
    for name in results["random_beat_split"]:
        r, c = results["random_beat_split"][name], results["cross_record"][name]
        print(f"{name:<14}{r['beat_accuracy']:>14.3f}{c['beat_accuracy']:>14.3f}"
              f"{c['genuine_sessions_accepted']:>14}{c['impostor_sessions_accepted']:>15}")
    print(f"\nWritten to {a.out}")


if __name__ == "__main__":
    main()
