"""Per-case result schema, input provenance, loaders and integrity checks.

Every analysed number is a row in the long per-case schema below (one row per
case × model × seed × condition × region) that names the file it came from and
that file's SHA-256. Nothing is dropped or imputed here: problems come back as
an issues table for the caller to show.

Expected layout under ``PAPER_RESULTS_ROOT`` for results produced by future
runs (none exist yet)::

    per_case/<anything>.csv    rows in PER_CASE_COLUMNS (+ optional columns)
    detectors/<anything>.csv   rows in DETECTOR_COLUMNS

Each table has its manifest beside it, ``<anything>.csv.manifest.json``, whose
``output_sha256`` is the SHA-256 of the table's bytes (written by
`table_integrity.write_table_with_manifest`, as `ml.eval.evaluate` does). A
table whose manifest is missing, malformed or does not match is never read:
`discover_results` raises `table_integrity.ResultIntegrityError`.

Lesion-wise metrics (S8, S8a) are optional per-case columns, LESION_COLUMNS:
all of them or none. Their HD95 follows the official BraTS 2023 area-weighted
convention (`lesion_hd95_convention`), a different metric from whole-region
`hd95_mm` (S12, `hd95_convention`); the two are never combined.

The legacy Kaggle export (epoch-28 checkpoint) sits at the root of
``PAPER_RESULTS_ROOT`` in its own wide format and is read by
`load_legacy_region_csv`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ml.eval import lesionwise, metrics, table_integrity
from ml.eval.detection import LEGACY_ONE_SIDED_TAG
from ml.eval.protocol import (
    EVIDENCE_LABELS,
    MODEL_ARMS_BY_ID,
    VALID_CONDITION_IDS,
)

KEY_COLUMNS = ["case_id", "cohort", "model_id", "seed", "condition_id", "region"]
PER_CASE_COLUMNS = KEY_COLUMNS + [
    "dice",
    "dice_tag",
    "hd95_mm",
    "hd95_tag",
    "hd95_convention",
    "metric_impl",
    "evidence_class",
    "checkpoint_sha256",
    "source_file",
    "source_sha256",
]
OPTIONAL_COLUMNS = ["vol_pred_ml", "vol_ref_ml", "vol_err_ml", "abs_vol_err_ml", "sensitivity", "precision"]
LESION_COLUMNS = lesionwise.LESION_COLUMNS  # optional, but all or none
INFERENCE_COLUMNS = ["inference_failed", "inference_attempts"]  # optional, but both or neither (failed_case_policy)
DETECTOR_COLUMNS = ["case_id", "cohort", "model_id", "seed", "condition_id", "detector", "score", "source_file", "source_sha256"]

KNOWN_DICE_TAGS = frozenset(
    {metrics.TAG_OK, metrics.TAG_BOTH_EMPTY, metrics.TAG_REF_EMPTY, metrics.TAG_PRED_EMPTY, LEGACY_ONE_SIDED_TAG, metrics.TAG_INFERENCE_FAILED}
)
ONE_SIDED_TAGS = frozenset({metrics.TAG_REF_EMPTY, metrics.TAG_PRED_EMPTY, LEGACY_ONE_SIDED_TAG})

HD95_LEGACY_NAN = "legacy_nan_exclusion"
HD95_LEGACY_374 = "legacy_distances_with_374_empty_rule"
HD95_ML_EVAL = "ml.eval_brats_374"  # whole-region HD95, S12
HD95_LESION_BRATS2023 = lesionwise.LESION_HD95_CONVENTION  # lesion-wise HD95, S8a
_LESION_COUNTS = ["lesion_n_ref", "lesion_n_detected", "lesion_n_missed", "lesion_n_fp", "lesion_n_small_excluded"]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class InputRegistry:
    """Every file the analysis reads, with its hash, so outputs can cite it."""

    roots: dict[str, Path] = field(default_factory=dict)
    records: dict[str, dict] = field(default_factory=dict)

    def display(self, path: Path) -> str:
        path = Path(path).resolve()
        for name, root in self.roots.items():
            try:
                return f"${name}/{path.relative_to(Path(root).resolve())}"
            except ValueError:
                continue
        return str(path)

    def add(self, path: Path, role: str) -> dict:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"required input missing: {path} ({role})")
        key = self.display(path)
        if key not in self.records:
            self.records[key] = {
                "file": key,
                "role": role,
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        return self.records[key]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.records.values()), columns=["file", "role", "sha256", "size_bytes"])


def load_case_ids(path: Path) -> list[str]:
    """Case IDs from a one-column split CSV; duplicates are kept so they can be reported."""
    frame = pd.read_csv(path, dtype=str)
    if "case_id" not in frame.columns:
        raise ValueError(f"{path}: no 'case_id' column")
    return frame["case_id"].tolist()


def split_integrity(train_ids: list[str], test_ids: list[str], expected_total: int | None = None) -> pd.DataFrame:
    """Patient-level checks on a train / held-out split. Returns one row per check."""
    train, test = set(train_ids), set(test_ids)
    rows = [
        ("train IDs unique", len(train) == len(train_ids), f"{len(train_ids)} rows, {len(train)} unique"),
        ("held-out IDs unique", len(test) == len(test_ids), f"{len(test_ids)} rows, {len(test)} unique"),
        ("train and held-out disjoint", not (train & test), f"{len(train & test)} shared ID(s)"),
    ]
    if expected_total is not None:
        rows.append(("union covers the development pool", len(train | test) == expected_total, f"{len(train | test)} of {expected_total}"))
    return pd.DataFrame(rows, columns=["check", "passed", "detail"])


def load_legacy_region_csv(
    path: Path,
    *,
    registry: InputRegistry,
    model_id: str,
    seed: int,
    cohort: str,
    evidence_class: str,
    checkpoint_sha256: str,
) -> pd.DataFrame:
    """Read the Kaggle notebook's `validation_metrics_brats_regions.csv` into the long schema.

    Values are kept exactly as the notebook wrote them. The notebook had no
    HD95 tag column: HD95 is NaN exactly where Dice is tagged one-sided-empty,
    and 0 where both are empty, so the HD95 tag is derived from the Dice tag;
    any NaN not explained that way is tagged ``unexplained_nan``.
    """
    record = registry.add(path, "legacy per-case region metrics (Kaggle notebook §21-22)")
    wide = pd.read_csv(path)
    required = ["case_id"] + [f"{m}_{r}{s}" for r in ("wt", "tc", "et") for m, s in (("dice", ""), ("dice", "_tag"), ("hd95", "_mm"))]
    missing = [c for c in required if c not in wide.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    rows = []
    for region in metrics.REGIONS:
        r = region.lower()
        part = pd.DataFrame(
            {
                "case_id": wide["case_id"].astype(str),
                "region": region,
                "dice": wide[f"dice_{r}"].astype(float),
                "dice_tag": wide[f"dice_{r}_tag"].astype(str),
                "hd95_mm": wide[f"hd95_{r}_mm"].astype(float),
            }
        )
        finite = np.isfinite(part["hd95_mm"])
        part["hd95_tag"] = np.where(
            part["dice_tag"] != metrics.TAG_OK,
            part["dice_tag"],
            np.where(finite, metrics.TAG_OK, "unexplained_nan"),
        )
        rows.append(part)
    long = pd.concat(rows, ignore_index=True)
    long["cohort"] = cohort
    long["model_id"] = model_id
    long["seed"] = seed
    long["condition_id"] = "clean"
    long["hd95_convention"] = HD95_LEGACY_NAN
    long["metric_impl"] = "kaggle_notebook_section_14"
    long["evidence_class"] = evidence_class
    long["checkpoint_sha256"] = checkpoint_sha256
    long["source_file"] = record["file"]
    long["source_sha256"] = record["sha256"]
    order = long["region"].map({reg: i for i, reg in enumerate(metrics.REGIONS)})
    return long.assign(_order=order).sort_values(["_order", "case_id"], kind="stable")[PER_CASE_COLUMNS].reset_index(drop=True)


def rescore_hd95_374(long: pd.DataFrame) -> pd.DataFrame:
    """Apply the 374 mm empty-mask rule to legacy HD95 values.

    Only the empty-mask convention changes: one-sided-empty NaN -> 374 mm.
    Distances for non-empty pairs stay the legacy notebook's
    (surface-to-voxel), which differ from `ml.eval.metrics.hd95`. NaNs that
    the tags do not explain stay NaN and are tagged ``unresolved_nan``.
    """
    out = long.copy()
    nan = ~np.isfinite(out["hd95_mm"])
    one_sided = out["dice_tag"].isin(ONE_SIDED_TAGS)
    fix = nan & one_sided
    out.loc[fix, "hd95_mm"] = metrics.HD95_EMPTY_PENALTY_MM
    out.loc[fix, "hd95_tag"] = "one_sided_empty_rescored_374"
    out.loc[nan & ~one_sided, "hd95_tag"] = "unresolved_nan"
    out["hd95_convention"] = HD95_LEGACY_374
    return out


def validate_per_case(df: pd.DataFrame) -> pd.DataFrame:
    """Integrity checks on per-case rows. Nothing is dropped; issues are listed.

    Severity ``error`` means a statistic over these rows would be wrong;
    ``info`` means a count the reader should see (e.g. undefined HD95).
    """
    issues: list[tuple[str, str, int, str]] = []

    def add(check, severity, mask_or_n, detail=""):
        n = int(mask_or_n.sum()) if hasattr(mask_or_n, "sum") else int(mask_or_n)
        issues.append((check, severity if n else "ok", n, detail))

    missing = [c for c in PER_CASE_COLUMNS if c not in df.columns]
    add("required columns present", "error", len(missing), ", ".join(missing))
    if missing:
        return pd.DataFrame(issues, columns=["check", "severity", "n", "detail"])

    add("duplicate (case, cohort, model, seed, condition, region) keys", "error", df.duplicated(KEY_COLUMNS))
    add("empty case_id", "error", df["case_id"].astype(str).str.strip().eq(""))
    add("unknown region", "error", ~df["region"].isin(metrics.REGIONS))
    add("unknown condition_id", "error", ~df["condition_id"].isin(VALID_CONDITION_IDS))
    add("unknown model_id", "error", ~df["model_id"].isin(MODEL_ARMS_BY_ID))
    add("unknown evidence_class", "error", ~df["evidence_class"].isin(EVIDENCE_LABELS))
    dice = df["dice"].astype(float)
    add("Dice non-finite", "error", ~np.isfinite(dice))
    add("Dice outside [0, 1]", "error", np.isfinite(dice) & ((dice < 0) | (dice > 1)))
    add("unknown Dice edge-case tag", "error", ~df["dice_tag"].isin(KNOWN_DICE_TAGS))
    add("both-empty tag with Dice != 1", "error", df["dice_tag"].eq(metrics.TAG_BOTH_EMPTY) & ~dice.eq(1.0))
    add("one-sided-empty tag with Dice != 0", "error", df["dice_tag"].isin(ONE_SIDED_TAGS) & ~dice.eq(0.0))
    hd = df["hd95_mm"].astype(float)
    add("HD95 negative or infinite", "error", np.isinf(hd) | (hd < 0))
    add("HD95 undefined (NaN), explained by an empty-mask tag", "info", hd.isna() & df["dice_tag"].isin(ONE_SIDED_TAGS))
    add("HD95 NaN not explained by any tag", "error", hd.isna() & ~df["dice_tag"].isin(ONE_SIDED_TAGS))
    add("mixed HD95 conventions in one table", "error", int(df["hd95_convention"].nunique() > 1))
    add("mixed metric implementations in one table", "error", int(df["metric_impl"].nunique() > 1))
    if any(c in df.columns for c in LESION_COLUMNS):  # tables without lesion-wise columns are checked as before
        _validate_lesion_columns(df, add)
    if any(c in df.columns for c in INFERENCE_COLUMNS):  # tables without them are checked as before
        _validate_inference_columns(df, add)
    return pd.DataFrame(issues, columns=["check", "severity", "n", "detail"])


def _validate_inference_columns(df: pd.DataFrame, add) -> None:
    """failed_case_policy (REG-12, P1): a failed case-condition is kept, at the worst value of every metric, after every allowed attempt."""
    missing = [c for c in INFERENCE_COLUMNS if c not in df.columns]
    add("inference columns complete (both or neither)", "error", len(missing), ", ".join(missing))
    if missing:
        return
    failed = df["inference_failed"].map({True: True, False: False, "True": True, "False": False})
    attempts = pd.to_numeric(df["inference_attempts"], errors="coerce")
    add("inference_failed not boolean", "error", failed.isna())
    add("inference_attempts not 1 or 2", "error", ~attempts.isin([1, 2]))
    add("failed inference before the retry", "error", failed.eq(True) & ~attempts.eq(2))
    dice = pd.to_numeric(df["dice"], errors="coerce")
    hd = pd.to_numeric(df["hd95_mm"], errors="coerce")
    worst = df["dice_tag"].eq(metrics.TAG_INFERENCE_FAILED) & dice.eq(0.0) & hd.eq(metrics.HD95_EMPTY_PENALTY_MM)
    add("failed inference not scored at the worst values", "error", failed.eq(True) & ~worst)
    add("worst-value tag on a case-condition whose inference succeeded", "error",
        failed.eq(False) & df["dice_tag"].eq(metrics.TAG_INFERENCE_FAILED))
    add("case-conditions scored as failed inference (kept, never dropped)", "info", failed.eq(True))


def _validate_lesion_columns(df: pd.DataFrame, add) -> None:
    missing = [c for c in LESION_COLUMNS if c not in df.columns]
    add("lesion-wise columns complete (all or none)", "error", len(missing), ", ".join(missing))
    if missing:
        return
    add("lesion-wise values missing in some rows", "error", df[LESION_COLUMNS].isna().any(axis=1))
    ld = pd.to_numeric(df["lesion_dice"], errors="coerce")
    lh = pd.to_numeric(df["lesion_hd95_mm"], errors="coerce")
    n = {c: pd.to_numeric(df[c], errors="coerce") for c in _LESION_COUNTS}
    add("lesion Dice non-finite or outside [0, 1]", "error", ~np.isfinite(ld) | (ld < 0) | (ld > 1))
    add("lesion HD95 non-finite or outside [0, 374]", "error", ~np.isfinite(lh) | (lh < 0) | (lh > metrics.HD95_EMPTY_PENALTY_MM))
    bad = pd.Series(False, index=df.index)
    for v in n.values():
        bad |= ~np.isfinite(v) | (v < 0) | (v != np.floor(v))
    add("lesion counts not non-negative integers", "error", bad)
    ref, det, mis, fp = n["lesion_n_ref"], n["lesion_n_detected"], n["lesion_n_missed"], n["lesion_n_fp"]
    add("lesion_n_ref != lesion_n_detected + lesion_n_missed", "error", ref != det + mis)
    tag = df["lesion_tag"]
    nothing = tag.eq(lesionwise.TAG_NOTHING_SCORED)
    worst = tag.eq(lesionwise.TAG_INFERENCE_FAILED)
    add("unknown lesion tag", "error", ~tag.isin({lesionwise.TAG_OK, lesionwise.TAG_NOTHING_SCORED, lesionwise.TAG_INFERENCE_FAILED}))
    add("lesion tag disagrees with counts (nothing scored iff no scored lesion and no FP)", "error", ~worst & (nothing != (ref + fp).eq(0)))
    add("worst-value lesion row not at Dice 0 and HD95 374 with every reference lesion missed", "error",
        worst & ~(ld.eq(0.0) & lh.eq(metrics.HD95_EMPTY_PENALTY_MM) & det.eq(0) & fp.eq(0) & mis.eq(ref)))
    add("lesion-wise worst-value tag without the whole-region one", "error", worst != df["dice_tag"].eq(metrics.TAG_INFERENCE_FAILED))
    add("nothing-scored row with lesion Dice != 1 or HD95 != 0", "error", nothing & ~(ld.eq(1.0) & lh.eq(0.0)))
    add("false-positive-only row with lesion Dice != 0 or HD95 != 374", "error",
        ref.eq(0) & fp.gt(0) & ~(ld.eq(0.0) & lh.eq(metrics.HD95_EMPTY_PENALTY_MM)))
    conv = df["lesion_hd95_convention"]
    add("unknown lesion HD95 convention", "error", ~conv.eq(HD95_LESION_BRATS2023), f"expected {HD95_LESION_BRATS2023}")
    add("mixed lesion HD95 conventions in one table", "error", int(conv.nunique() > 1))
    add("lesion HD95 convention used as the whole-region HD95 convention", "error", df["hd95_convention"].eq(HD95_LESION_BRATS2023))
    add("mixed lesion-wise implementations in one table", "error", int(df["lesion_impl"].nunique() > 1))
    # cross-checks against the case-level (whole-region) edge-case tags of the same masks
    case_tag = df["dice_tag"]
    add("case both-empty, lesion-wise not nothing-scored", "error", case_tag.eq(metrics.TAG_BOTH_EMPTY) & ~nothing)
    add("case reference-empty, lesion-wise not false-positive-only", "error",
        case_tag.eq(metrics.TAG_REF_EMPTY) & ~(ref.eq(0) & n["lesion_n_small_excluded"].eq(0) & fp.ge(1) & ld.eq(0.0)))
    add("case prediction-empty, lesion-wise reports detections or false positives", "error",
        case_tag.eq(metrics.TAG_PRED_EMPTY) & ~(det.eq(0) & fp.eq(0)))


def check_matched_cases(df: pd.DataFrame, by: str = "model_id", within=("cohort", "condition_id", "region")) -> pd.DataFrame:
    """For each cohort/condition/region, do all compared groups cover the same cases?"""
    rows = []
    for key, grp in df.groupby(list(within), sort=True):
        sets = {g: frozenset(s["case_id"]) for g, s in grp.groupby(by)}
        union = frozenset().union(*sets.values())
        common = frozenset.intersection(*sets.values())
        rows.append({**dict(zip(within, key)), "groups": len(sets), "n_union": len(union), "n_common": len(common), "matched": union == common})
    return pd.DataFrame(rows)


def seed_average(df: pd.DataFrame, value: str = "dice", seeds=None) -> pd.DataFrame:
    """One value per case: the mean across seeds, with the seed count and SD (ST-07).

    `seeds`, when given, averages over exactly those seeds and refuses any case group that lacks one of them. That is the
    mechanism a matched-seed rule needs; which seeds a contrast uses is the register's `seed_handling` decision, not this
    function's. Without `seeds`, every seed present is averaged, as before.

    Lesion-wise columns are refused unless their decisions are approved
    (`lesionwise.require_reportable`); lesion-wise HD95 keeps its convention label.
    """
    lesionwise.require_reportable(value)
    keys = [c for c in KEY_COLUMNS if c != "seed"]
    if seeds is not None:
        seeds = list(seeds) if not isinstance(seeds, (str, bytes)) else None
        if seeds is None or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) for s in seeds):
            raise ValueError("seeds must be listed explicitly as integers; nothing is averaged")
        table_seeds = pd.to_numeric(df["seed"], errors="coerce")
        if not (np.isfinite(table_seeds) & (table_seeds == np.floor(table_seeds))).all():
            raise ValueError("the table holds non-integer seeds; nothing is averaged")
        wanted = tuple(sorted({int(s) for s in seeds}))
        if not wanted:
            raise ValueError("seeds, when given, must name at least one seed")
        present = df.groupby(keys, sort=True)["seed"].agg(lambda s: frozenset(int(x) for x in s))
        lacking = present[present.map(lambda have: not set(wanted) <= have)]
        if len(lacking):
            raise ValueError(f"{len(lacking)} case group(s) lack one of the seeds {list(wanted)}; nothing is averaged")
        df = df[df["seed"].astype(int).isin(wanted)]
    grouped = df.groupby(keys, sort=True)[value]
    out = grouped.agg(value="mean", n_seeds="count", seed_sd="std").reset_index().rename(columns={"value": value})
    if value == "lesion_hd95_mm":
        conventions = df["lesion_hd95_convention"].unique()
        if list(conventions) != [HD95_LESION_BRATS2023]:
            raise ValueError(f"lesion HD95 must come from one convention, {HD95_LESION_BRATS2023}; got {list(conventions)}")
        out["lesion_hd95_convention"] = HD95_LESION_BRATS2023
    return out


def discover_results(root: Path, registry: InputRegistry) -> dict:
    """Load any future-run results under `root` (see the module docstring).

    Returns which inputs exist; an absent directory is reported, not an error.
    """
    found: dict = {}
    for kind, columns in (("per_case", PER_CASE_COLUMNS), ("detectors", DETECTOR_COLUMNS)):
        files = sorted((Path(root) / kind).glob("*.csv")) if (Path(root) / kind).is_dir() else []
        found[kind] = None
        found[f"{kind}_files"] = [registry.display(f) for f in files]
        frames = []
        for f in files:
            frame, _, digest = table_integrity.read_verified_table(f)  # the manifest is verified before the table is used
            if registry.add(f, f"{kind} results")["sha256"] != digest:
                raise table_integrity.ResultIntegrityError(f"{registry.display(f)} changed while it was being read")
            registry.add(table_integrity.manifest_path(f), f"{kind} results manifest")
            missing = [c for c in columns if c not in frame.columns]
            if missing:
                raise ValueError(f"{f}: missing schema columns {missing}")
            frames.append(frame)
        if frames:
            found[kind] = pd.concat(frames, ignore_index=True)
    return found
