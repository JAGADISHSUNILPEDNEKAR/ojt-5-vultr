"""Training code for the confirmatory arms (M0–M3), ported from the legacy notebook.

Built bottom-up (docs/research/pipeline_build_plan.md). Nothing here reads case
data yet: the dataset, patch sampler and training loop come later, and every
entry point that reads images will call `ml.eval.runs.check_case_access` first.
"""
