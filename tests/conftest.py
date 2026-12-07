import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PCG_OUT", tempfile.mkdtemp(prefix="pcg_tests_"))
os.environ["QUICK"] = "1"

import pytest


@pytest.fixture(scope="session")
def dataset():
    from pharmachain_guard.data import prepare

    return prepare(str(ROOT / "tests" / "data" / "synthetic_scms.csv"))


@pytest.fixture(scope="session")
def base(dataset):
    from pharmachain_guard.context import prepare_base

    return prepare_base(verbose=False)
