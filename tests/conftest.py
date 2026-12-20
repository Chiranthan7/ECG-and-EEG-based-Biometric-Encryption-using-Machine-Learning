import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ZIP = ROOT / "ECG EEG DATASET.zip"


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory):
    if not ZIP.exists():
        pytest.skip("bundled dataset zip not found")
    from biometric.data import extract_dataset_zip
    return extract_dataset_zip(ZIP, tmp_path_factory.mktemp("data"))
