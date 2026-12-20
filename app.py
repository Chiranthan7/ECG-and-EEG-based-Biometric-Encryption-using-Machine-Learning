"""Gradio demo: upload a ZIP with one person's ECG (WFDB) records and EEG CSV, claim an identity, get the decision
and, on success, the decrypted secret.

    python app.py [--data <dataset root>] [--port 7860]

At start-up the classifier is trained and every person is enrolled from the dataset (as in the original notebook).
Uploading a person's own dataset folder therefore authenticates with recordings the model was trained on; see the
README for the held-out (cross-recording) evaluation.
"""
import argparse
import logging
import tempfile
import zipfile

import numpy as np

from biometric.data import find_session_folder, load_dataset, load_session
from biometric.evaluate import resolve_dataset
from biometric.model import Vault, authenticate_and_decrypt, train_classifier

log = logging.getLogger("biometric.app")


class BiometricSystem:
    def __init__(self, dataset_dir):
        sessions = load_dataset(dataset_dir)
        X = np.vstack([s.fused for s in sessions.values()])
        y = np.concatenate([np.full(len(s.ecg), pid) for pid, s in sessions.items()])
        self.clf = train_classifier(X, y)
        self.vault = Vault.enroll(X, y)
        log.info("Enrolled persons %s from %d beats", sorted(self.vault.keys), len(y))

    def authenticate_zip(self, claimed_id, zip_path):
        with tempfile.TemporaryDirectory(prefix="ecg_eeg_session_") as tmp:
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(tmp, members=[m for m in z.namelist() if not m.startswith("__MACOSX/")])
            session = load_session(find_session_folder(tmp))
        return authenticate_and_decrypt(self.clf, self.vault, session.fused, claimed_id)


def format_result(r):
    lines = ["=== AUTHENTICATION RESULT ===",
             f"Claimed ID         : {r['claimed_id']}",
             f"Predicted ID       : {r['predicted_id']}",
             f"Accepted           : {r['accepted']}",
             f"Majority fraction  : {r['majority_fraction']:.3f}",
             f"Mean confidence    : {r['mean_confidence']:.3f}", ""]
    if not r["accepted"]:
        lines += ["❌ Authentication FAILED.", "Reason: " + r.get("reason", "")]
    elif r["decryption_success"]:
        lines += ["✅ Authentication SUCCESS. Decrypted secret message:", "", r["decrypted_message"]]
    else:
        lines += ["✅ Authentication SUCCESS, but decryption failed or no key stored.", "Reason: " + r.get("reason", "")]
    return "\n".join(lines)


def build_ui(system):
    import gradio as gr

    def run(claimed_id, zip_file):
        try:
            claimed = int(claimed_id)
        except (TypeError, ValueError):
            return "❌ Invalid claimed ID. Please enter an integer (e.g., 1–5)."
        if zip_file is None:
            return "❌ Please upload a ZIP folder containing ECG WFDB + EEG CSV."
        path = zip_file if isinstance(zip_file, str) else zip_file.name
        try:
            return format_result(system.authenticate_zip(claimed, path))
        except (ValueError, FileNotFoundError, zipfile.BadZipFile) as e:
            log.exception("Authentication failed")
            return f"❌ Error during authentication: {e}"

    with gr.Blocks(title="ECG + EEG Biometric Authentication") as demo:
        gr.Markdown("# 🔐 ECG + EEG Biometric Authentication Demo")
        gr.Markdown("1. Enter your *claimed person ID* (e.g., 1–5).\n"
                    "2. Upload a **ZIP** with that person's ECG WFDB files (rec_1.*, rec_2.*) and EEG CSV.\n"
                    "3. Click **Authenticate**.")
        with gr.Row():
            claimed = gr.Number(label="Claimed Person ID", value=1, precision=0)
            upload = gr.File(label="Upload ZIP of ECG+EEG folder", file_types=[".zip"])
        out = gr.Textbox(label="Result", lines=15)
        gr.Button("Authenticate").click(run, inputs=[claimed, upload], outputs=out)
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="dataset root containing Person_XX folders (default: extract the bundled zip)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_ui(BiometricSystem(resolve_dataset(a.data))).launch(server_port=a.port)


if __name__ == "__main__":
    main()
