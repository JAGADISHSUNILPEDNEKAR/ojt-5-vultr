"""The single evaluation package for the paper (RRD EV-01).

Every reported Dice, HD95, volume error, statistic and failure-detection score
comes from these modules. The notebook in `notebook/` imports them and holds
no metric code of its own.
"""

# Bumped whenever a metric convention changes, and written into every per-case
# row so a table can never silently mix two conventions.
METRIC_IMPL_VERSION = "ml.eval/0.1.0"
