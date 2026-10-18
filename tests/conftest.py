import sys
from pathlib import Path

import matplotlib

# Headless rendering for figure tests; the notebook keeps its own inline backend.
matplotlib.use("Agg")

# Research tests import the top-level `ml` package from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
