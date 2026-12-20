"""Training, session-level authentication and the enrolled key vault."""
import logging
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .config import MAJORITY_THRESHOLD, N_ESTIMATORS, PROB_THRESHOLD, RANDOM_STATE
from .crypto import build_person_templates, decrypt_message, encrypt_message, template_to_key

log = logging.getLogger(__name__)


def train_classifier(X, y, n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE):
    return RandomForestClassifier(n_estimators=n_estimators, random_state=random_state).fit(X, y)


def session_decision(clf, X_session, claimed_id, prob_threshold=PROB_THRESHOLD, majority_threshold=MAJORITY_THRESHOLD):
    """Majority vote over the beats of a session, gated by vote share and mean confidence (the notebook's rule)."""
    if len(X_session) == 0:
        raise ValueError("Session contains no beats")
    preds = clf.predict(X_session)
    probs = clf.predict_proba(X_session)
    ids, counts = np.unique(preds, return_counts=True)
    majority_id = int(ids[np.argmax(counts)])
    majority_fraction = float(counts.max() / len(preds))
    mean_conf = float(np.mean(np.max(probs, axis=1)))
    accepted = majority_id == int(claimed_id) and majority_fraction >= majority_threshold and mean_conf >= prob_threshold
    return dict(accepted=bool(accepted), claimed_id=int(claimed_id), predicted_id=majority_id,
                majority_fraction=majority_fraction, mean_confidence=mean_conf)


@dataclass
class Vault:
    """Per-person keys derived from enrolled templates and the encrypted demo secret of each person."""
    keys: dict
    secrets: dict = field(default_factory=dict)   # pid -> (iv, ciphertext)

    @classmethod
    def enroll(cls, X, y, message="This is a secret message protected by ECG+EEG for person {pid}."):
        keys = {pid: template_to_key(t) for pid, t in build_person_templates(X, y).items()}
        return cls(keys=keys, secrets={pid: encrypt_message(k, message.format(pid=pid)) for pid, k in keys.items()})


def authenticate_and_decrypt(clf, vault, X_session, claimed_id, **thresholds):
    """Decision dict as in the notebook; the secret is decrypted only after a successful decision."""
    result = session_decision(clf, X_session, claimed_id, **thresholds)
    result.update(decryption_success=False, decrypted_message=None)
    if not result["accepted"]:
        result["reason"] = "Biometric classification did not strongly support claimed ID."
        return result
    pid = result["claimed_id"]
    if pid not in vault.keys or pid not in vault.secrets:
        result["reason"] = "No key/ciphertext stored for this ID."
        return result
    try:
        iv, ct = vault.secrets[pid]
        result.update(decryption_success=True, decrypted_message=decrypt_message(iv, ct, vault.keys[pid]))
    except ValueError as e:      # wrong key -> padding error
        result["reason"] = f"Decryption failed: {e}"
    return result
