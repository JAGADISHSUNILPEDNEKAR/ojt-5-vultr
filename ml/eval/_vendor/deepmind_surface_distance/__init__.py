"""DeepMind `surface-distance` at commit f850c16 (Apache-2.0), vendored for S8a.

Only `metrics.compute_surface_distances` and `metrics.compute_robust_hausdorff`
are used, by `ml.eval.lesionwise` for lesion-wise HD95. Whole-region HD95 (S12)
never uses this package. Licence: LICENSE; provenance and changes: PROVENANCE.md.
This file is the project's own; the upstream `__init__.py` (a Python 2 import)
is not vendored.
"""

from ml.eval._vendor.deepmind_surface_distance import metrics  # noqa: F401
