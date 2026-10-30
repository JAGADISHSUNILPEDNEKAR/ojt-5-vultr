import sys
from pathlib import Path

import matplotlib
import pytest

# Headless rendering for figure tests; the notebook keeps its own inline backend.
matplotlib.use("Agg")

# Research tests import the top-level `ml` package from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def _no_training_subset_reference(monkeypatch, tmp_path_factory):
    """No test sees the repository's training-subset reference (CODE-4 (a)); a test that needs one writes its own."""
    from ml.eval import subset

    monkeypatch.setattr(subset, "TRAINING_SUBSET_PATH", tmp_path_factory.getbasetemp() / "no_training_subset.json")
