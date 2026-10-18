# Vendored: DeepMind `surface-distance` (Apache-2.0)

| | |
|---|---|
| Upstream | https://github.com/google-deepmind/surface-distance (formerly `deepmind/surface-distance`) |
| Commit | `f850c1640cd26c8cf6fa6095e7464db695406fd5` (2018-08-06, "Amend title.") |
| Licence | Apache License 2.0, copyright 2018 Google Inc. `LICENSE` here is the upstream file, unchanged. Upstream has no NOTICE file at this commit. |
| Fetched | 2026-10-17, from raw.githubusercontent.com at the commit above |
| Why this commit | The BraTS 2023 lesion-wise metric (`github.com/rachitsaluja/BraTS-2023-Metrics` @ `a8c4f77`) ships a copy of `surface_distance` whose `metrics.py` and `lookup_tables.py` have exactly the SHA-256 values below, i.e. this upstream commit. That repository has no licence file, so nothing was copied from it; these files come from DeepMind directly. |
| Used for | Lesion-wise HD95 only (decision S8a, approved 2026-10-17). Whole-region HD95 (S12) uses `ml/eval/metrics.py` and never this package. |

## Files

| File here | Upstream file | Upstream SHA-256 | Status |
|---|---|---|---|
| `LICENSE` | `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | unchanged |
| `lookup_tables.py` | `surface_distance/lookup_tables.py` | `5afe4ed100bef6e912c560a9cc1d295e6bd1c19c37a17f2a10d2b3d5bf95348d` | unchanged |
| `metrics.py` | `surface_distance/metrics.py` | `ee2bbc5fb36965432d865e55521fc90097e304d57ffa7f8659f7eb8f2c9a0e66` | modified (below) |
| `__init__.py` | — | — | the project's own (upstream `__init__.py` uses a Python 2 implicit relative import) |

## Changes to `metrics.py` (compatibility only)

1. A modification notice after the licence header (Apache-2.0 §4(b)), between `BEGIN` / `END MODIFICATION NOTICE` markers.
2. `ndimage.filters.correlate(` → `ndimage.correlate(` (2 places). The `scipy.ndimage.filters` namespace is deprecated; it is the same function.
3. `ndimage.morphology.distance_transform_edt(` → `ndimage.distance_transform_edt(` (2 places). Same reason.
4. `np.Inf` → `np.inf` (4 places). The alias was removed in NumPy 2.0; same value.

Nothing else differs: removing the notice and reversing changes 2–4 gives back the upstream file byte for byte, which `tests/test_lesionwise.py::test_vendored_surface_distance_matches_upstream_bytes` checks against the SHA-256 above. Unused upstream functions (average surface distance, surface Dice, overlap) are kept verbatim rather than deleted, so that check stays exact.
