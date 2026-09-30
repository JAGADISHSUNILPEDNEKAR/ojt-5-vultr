"""Patient-level, segmentation-derived features for the WHO-grade baselines.

This is ``features.py`` of the layout in ``docs/grade_training_plan.md`` §7 —
baseline D's input. It answers one question and no other:

    Do simple, interpretable, patient-level measurements of the expert
    UCSF-PDGM segmentation carry measurable signal for Grade 4 vs Grade 2/3?

so every feature here has to be something a neuroradiologist could name.
Nothing is included because it helped a number go up.

The frozen test split is unreachable from this module
-----------------------------------------------------
``extract_split`` refuses ``"test"``, the CLI has no flag that can ask for it,
and :func:`load_rows` drops test rows before any file is opened. The guard is
in the loader rather than only in the CLI so that importing this module and
calling it wrongly still cannot read a test volume.

Source data, and why it is the raw tree and not the ROI cache
--------------------------------------------------------------
``training/grade/preprocess.py`` writes a 2-D ROI cache whose mask channel is
``segmentation > 0`` — the *union* of the three compartments — and whose
intensities are per-crop min-max normalised. Both are exactly right for a CNN
and both destroy what this module needs: compartment identity, millimetre
volume, and intensities comparable to the same subject's normal brain. So the
features are measured on the resolved raw NIfTI tree. The ROI cache is not read
here, and is not invalidated by anything here.

Geometry, verified rather than assumed
--------------------------------------
Every delivered volume is 240x240x155 at 1 mm isotropic on one common affine,
and the four MR contrasts share the segmentation's grid and a single
skull-strip mask. :func:`study_features` re-checks all of that per study and
records what it found; it does not trust the check made when the data was
acquired.

Compartment semantics come from ``docs/grade_data_acquisition.md`` §5, where
they were measured (label set ``{0,1,2,4}``, no 3) and corroborated against
TCIA's own description of the BraTS 2021 segmentation effort — not inferred
from the numerals.

Within-subject normalisation, so no population statistic is ever needed
-----------------------------------------------------------------------
MR intensity has no absolute units. Every intensity feature here is a ratio
against the **same subject's** normal-appearing brain: the skull-strip mask
minus the whole tumour dilated by 5 mm. That makes each feature a property of
one patient, computable before any split exists, which is what makes the
extraction step incapable of leaking between splits. The scaler that the
linear model needs is a separate, later, train-only step
(``training/grade/baseline.py``); it is not applied here.

Usage
-----
    python training/grade/features.py \\
        --dataset-root "/Volumes/Extreme SSD/UCSF-PDGM/raw" \\
        --out-dir      "/Volumes/Extreme SSD/UCSF-PDGM/experiments/grade_baselines"
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import pathlib
import platform
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.grade.resolve_data import (  # noqa: E402
    MODALITY_SUFFIX,
    verify_manifest_unchanged,
)

#: The split this module must never touch. See docs/grade_task_definition.md §6.
FORBIDDEN_SPLIT = "test"

#: Splits model development is allowed to read.
DEVELOPMENT_SPLITS = ("train", "val")

#: Compartment labels. Semantics verified in docs/grade_data_acquisition.md §5
#: (measured label set {0,1,2,4}; label 3 never occurs) and corroborated
#: against TCIA's description of the BraTS 2021 segmentation of this
#: collection. Not inferred from the numerals.
LABEL_NCR = 1  # necrotic / non-enhancing tumour core
LABEL_ED = 2  # peritumoral oedema / FLAIR abnormality
LABEL_ET = 4  # enhancing tumour
COMPARTMENT_LABELS = {LABEL_NCR: "ncr", LABEL_ED: "ed", LABEL_ET: "et"}

#: Radius, in voxels of a 6-connected dilation, of the margin excluded around
#: the tumour when sampling normal-appearing brain. At 1 mm isotropic this is a
#: 5 mm city-block margin. It exists because the segmentation boundary is not
#: the biological boundary: infiltrative signal and partial-volume voxels sit
#: just outside the mask and would contaminate the reference median.
NAB_MARGIN_VOXELS = 5

#: Below this, the normal-appearing-brain reference is too small to trust.
MIN_NAB_VOXELS = 50_000

#: Percentiles used by the intensity features. Fixed here so that changing one
#: is a visible edit to a named constant.
P10, P90, P95 = 10.0, 90.0, 95.0


class FeatureError(ValueError):
    """A study that cannot be measured as specified."""


class TestSplitAccessError(RuntimeError):
    """Something tried to reach the frozen test split."""


# --------------------------------------------------------------------------
# Feature catalogue
# --------------------------------------------------------------------------
# `role` is the contract with the models:
#   "model"    -> an input column of the logistic and gradient-boosted models
#   "context"  -> measured, written to the table, deliberately NOT an input
#   "identity" -> key / label / split / audit column
#
# A "context" feature is never silently dropped: each carries the reason it is
# excluded, because "we measured it and left it out" is a claim that has to be
# defensible.

FEATURE_CATALOGUE: tuple[dict, ...] = (
    # ---- volume --------------------------------------------------------
    {
        "name": "log_wt_volume_ml",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "volume",
        "definition": "log1p of the whole-tumour volume in millilitres; whole tumour = labels {1,2,4}",
        "source": "segmentation",
        "units": "log1p(mL)",
        "normalisation": "none (absolute physical volume); log1p for skew",
        "train_only_fit": False,
        "interpretation": "Overall tumour burden. Log because glioma volumes span three orders of magnitude, and because it removes the exact linear dependency WT = NCR + ED + ET between the four volume features.",
    },
    {
        "name": "log_ncr_volume_ml",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "volume",
        "definition": "log1p of the label-1 (necrotic / non-enhancing core) volume in millilitres",
        "source": "segmentation",
        "units": "log1p(mL)",
        "normalisation": "none; log1p for skew",
        "train_only_fit": False,
        "interpretation": "Necrosis is one of the two histological features that define glioblastoma under WHO CNS 2021.",
    },
    {
        "name": "log_ed_volume_ml",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "volume",
        "definition": "log1p of the label-2 (peritumoral oedema / FLAIR abnormality) volume in millilitres",
        "source": "segmentation",
        "units": "log1p(mL)",
        "normalisation": "none; log1p for skew",
        "train_only_fit": False,
        "interpretation": "The non-enhancing T2/FLAIR abnormality, which includes both vasogenic oedema and infiltrating tumour.",
    },
    {
        "name": "log_et_volume_ml",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "volume",
        "definition": "log1p of the label-4 (enhancing tumour) volume in millilitres",
        "source": "segmentation",
        "units": "log1p(mL)",
        "normalisation": "none; log1p for skew",
        "train_only_fit": False,
        "interpretation": "Contrast enhancement reflects blood-brain-barrier breakdown and microvascular proliferation — the other WHO CNS 2021 grade-4 defining feature.",
    },
    # ---- ratio ---------------------------------------------------------
    {
        "name": "et_fraction_wt",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "ratio",
        "definition": "label-4 voxels / whole-tumour voxels",
        "source": "segmentation",
        "units": "dimensionless, [0, 1]",
        "normalisation": "self-normalising (ratio within the same mask)",
        "train_only_fit": False,
        "interpretation": "What share of the lesion enhances, independent of how big the lesion is.",
    },
    {
        "name": "ncr_fraction_wt",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "ratio",
        "definition": "label-1 voxels / whole-tumour voxels",
        "source": "segmentation",
        "units": "dimensionless, [0, 1]",
        "normalisation": "self-normalising",
        "train_only_fit": False,
        "interpretation": "What share of the lesion is necrotic core. The oedema fraction is deliberately absent: the three fractions sum to exactly 1, so including all three would be perfectly collinear.",
    },
    {
        "name": "et_fraction_tc",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "ratio",
        "definition": "label-4 voxels / (label-1 + label-4) voxels; 0.0 when the tumour core is empty",
        "source": "segmentation",
        "units": "dimensionless, [0, 1]",
        "normalisation": "self-normalising",
        "train_only_fit": False,
        "interpretation": "Within the solid core, the balance between enhancing and necrotic tissue. Read together with has_enhancing and has_necrosis, which disambiguate the 0.0 fallback from a genuinely non-enhancing core.",
    },
    {
        "name": "wt_fraction_brain",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "ratio",
        "definition": "whole-tumour voxels / skull-stripped brain voxels",
        "source": "segmentation + T1 brain mask",
        "units": "dimensionless, [0, 1]",
        "normalisation": "self-normalising against the same subject's brain",
        "train_only_fit": False,
        "interpretation": "Tumour burden relative to head size, so a large tumour in a large brain is not counted as more advanced than the same tumour in a small one.",
    },
    # ---- compartment presence -----------------------------------------
    {
        "name": "has_enhancing",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "presence",
        "definition": "1.0 if any label-4 voxel is present, else 0.0",
        "source": "segmentation",
        "units": "indicator",
        "normalisation": "none",
        "train_only_fit": False,
        "interpretation": "Presence, not amount, of enhancement. 75 of the 501 delivered studies have no enhancing compartment at all; a purely continuous encoding cannot express that as a distinct state.",
    },
    {
        "name": "has_necrosis",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "presence",
        "definition": "1.0 if any label-1 voxel is present, else 0.0",
        "source": "segmentation",
        "units": "indicator",
        "normalisation": "none",
        "train_only_fit": False,
        "interpretation": "Presence, not amount, of a necrotic core. 100 of the 501 delivered studies have none.",
    },
    # ---- shape ---------------------------------------------------------
    {
        "name": "bbox_dim_lr_mm",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "shape",
        "definition": "whole-tumour bounding-box extent along the left-right axis",
        "source": "segmentation",
        "units": "mm",
        "normalisation": "none (all volumes share one 1 mm isotropic grid)",
        "train_only_fit": False,
        "interpretation": "Maximum lateral spread, the axis a radiologist measures first on an axial slice.",
    },
    {
        "name": "bbox_dim_ap_mm",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "shape",
        "definition": "whole-tumour bounding-box extent along the anterior-posterior axis",
        "source": "segmentation",
        "units": "mm",
        "normalisation": "none",
        "train_only_fit": False,
        "interpretation": "Maximum anterior-posterior spread.",
    },
    {
        "name": "bbox_dim_si_mm",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "shape",
        "definition": "whole-tumour bounding-box extent along the inferior-superior axis",
        "source": "segmentation",
        "units": "mm",
        "normalisation": "none",
        "train_only_fit": False,
        "interpretation": "Craniocaudal spread, i.e. how many axial slices the lesion touches.",
    },
    {
        "name": "wt_sphericity",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "shape",
        "definition": "pi^(1/3) * (6V)^(2/3) / A, with V the whole-tumour volume in mm^3 and A its surface area in mm^2 from 6-connected face counting",
        "source": "segmentation",
        "units": "dimensionless, (0, 1]; 1 = perfect sphere",
        "normalisation": "scale-invariant by construction",
        "train_only_fit": False,
        "interpretation": "How compact the lesion is. A rounded, sharply bounded mass and a diffuse infiltrative one can have the same volume and very different sphericity. Voxelised surface area overestimates true area, so the absolute value is biased low; the comparison between patients is what is used.",
    },
    # ---- spatial -------------------------------------------------------
    {
        "name": "wt_bilateral_fraction",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "spatial",
        "definition": "min(voxels left of the brain centroid, voxels right of it) / whole-tumour voxels",
        "source": "segmentation + T1 brain mask",
        "units": "dimensionless, [0, 0.5]",
        "normalisation": "midline taken as the same subject's brain-mask centroid, not an atlas constant",
        "train_only_fit": False,
        "interpretation": "Midline crossing. 0 is a strictly unilateral lesion; values approaching 0.5 describe the butterfly pattern associated with high-grade infiltration across the corpus callosum.",
    },
    {
        "name": "centroid_lateral_offset_mm",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "spatial",
        "definition": "|tumour centroid x - brain centroid x|",
        "source": "segmentation + T1 brain mask",
        "units": "mm",
        "normalisation": "relative to the same subject's brain centroid; absolute value because left and right are not clinically distinct here",
        "train_only_fit": False,
        "interpretation": "How far off midline the lesion sits.",
    },
    {
        "name": "centroid_ap_offset_mm",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "spatial",
        "definition": "tumour centroid y - brain centroid y (positive = anterior)",
        "source": "segmentation + T1 brain mask",
        "units": "mm",
        "normalisation": "relative to the same subject's brain centroid",
        "train_only_fit": False,
        "interpretation": "Frontal versus occipital position.",
    },
    {
        "name": "centroid_si_offset_mm",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "model",
        "group": "spatial",
        "definition": "tumour centroid z - brain centroid z (positive = superior)",
        "source": "segmentation + T1 brain mask",
        "units": "mm",
        "normalisation": "relative to the same subject's brain centroid",
        "train_only_fit": False,
        "interpretation": "Supratentorial versus infratentorial tendency.",
    },
    # ---- intensity (secondary) -----------------------------------------
    {
        "name": "enhancement_ratio_wt",
        "compartment_dependent": False,
        "needs_mr_intensity": True,
        "role": "model",
        "group": "intensity",
        "definition": "median(T1c / median T1c in normal-appearing brain) over the whole tumour, divided by the same quantity computed on T1",
        "source": "T1c and T1",
        "units": "dimensionless",
        "normalisation": "each contrast divided by its own normal-appearing-brain median for that subject, then the two compared",
        "train_only_fit": False,
        "interpretation": "How much brighter the lesion becomes after gadolinium, in units of that subject's own normal brain. Defined for every patient, including the 75 with no enhancing compartment, because it is measured over the whole tumour rather than over label 4.",
    },
    {
        "name": "enhancement_p95_wt",
        "compartment_dependent": False,
        "needs_mr_intensity": True,
        "role": "model",
        "group": "intensity",
        "definition": "as enhancement_ratio_wt but with the 95th percentile in place of the median",
        "source": "T1c and T1",
        "units": "dimensionless",
        "normalisation": "as above",
        "train_only_fit": False,
        "interpretation": "Focal enhancement. A small nodule of avid enhancement in an otherwise non-enhancing tumour moves the 95th percentile and barely moves the median.",
    },
    {
        "name": "flair_ed_ratio",
        "compartment_dependent": True,
        "needs_mr_intensity": True,
        "role": "model",
        "group": "intensity",
        "definition": "median FLAIR in label 2 / median FLAIR in normal-appearing brain",
        "source": "FLAIR",
        "units": "dimensionless",
        "normalisation": "within-subject normal-appearing-brain median",
        "train_only_fit": False,
        "interpretation": "How conspicuous the FLAIR abnormality is. Label 2 is present in all 501 delivered studies, so this is always defined.",
    },
    {
        "name": "t1c_heterogeneity_wt",
        "compartment_dependent": False,
        "needs_mr_intensity": True,
        "role": "model",
        "group": "intensity",
        "definition": "(p90 - p10) / median of normalised T1c within the whole tumour",
        "source": "T1c",
        "units": "dimensionless",
        "normalisation": "within-subject normal-appearing-brain median, then a self-normalising spread",
        "train_only_fit": False,
        "interpretation": "Internal signal heterogeneity. A tumour containing both necrosis and avid enhancement has a wide spread; a uniform low-grade lesion has a narrow one.",
    },
    # ---- context: measured, written, deliberately not model inputs ------
    {
        "name": "brain_volume_ml",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "context",
        "group": "context",
        "definition": "skull-stripped brain volume (T1 > 0) in millilitres",
        "source": "T1 brain mask",
        "units": "mL",
        "normalisation": "none",
        "train_only_fit": False,
        "interpretation": "Not tumour information. It is retained because it is the obvious confounder to check: grade-4 patients are older on average, older brains are smaller, so a model given brain volume could learn age rather than morphology. Kept out of the feature set and examined in the sanity check instead.",
        "excluded_because": "a patient-level covariate, not a property of the tumour; including it would let the model learn an age proxy",
    },
    {
        "name": "t2_wt_ratio",
        "compartment_dependent": False,
        "needs_mr_intensity": True,
        "role": "context",
        "group": "context",
        "definition": "median T2 in the whole tumour / median T2 in normal-appearing brain",
        "source": "T2",
        "units": "dimensionless",
        "normalisation": "within-subject normal-appearing-brain median",
        "train_only_fit": False,
        "interpretation": "T2 conspicuity of the lesion.",
        "excluded_because": "near-duplicate of flair_ed_ratio — FLAIR is the sequence that defines the label-2 compartment, so T2 adds little beyond it and costs a degree of freedom the 60 training negatives cannot spare",
    },
    {
        "name": "wt_surface_area_mm2",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "context",
        "group": "context",
        "definition": "whole-tumour surface area by 6-connected face counting",
        "source": "segmentation",
        "units": "mm^2",
        "normalisation": "none",
        "train_only_fit": False,
        "interpretation": "Raw input to wt_sphericity, kept so that value can be recomputed from the table.",
        "excluded_because": "exactly determined by wt_sphericity together with log_wt_volume_ml",
    },
    {
        "name": "tc_volume_ml",
        "compartment_dependent": True,
        "needs_mr_intensity": False,
        "role": "context",
        "group": "context",
        "definition": "tumour-core volume (labels 1 + 4) in millilitres",
        "source": "segmentation",
        "units": "mL",
        "normalisation": "none",
        "train_only_fit": False,
        "interpretation": "The BraTS tumour-core compartment, reported because it is the standard summary.",
        "excluded_because": "the exact sum of the label-1 and label-4 volumes, both already present",
    },
    {
        "name": "nab_voxels",
        "compartment_dependent": False,
        "needs_mr_intensity": False,
        "role": "context",
        "group": "qc",
        "definition": "number of normal-appearing-brain voxels used as the intensity reference",
        "source": "T1 brain mask + dilated segmentation",
        "units": "voxels",
        "normalisation": "none",
        "train_only_fit": False,
        "interpretation": "Quality control for the intensity features: a tumour large enough to shrink this reference makes every intensity ratio less stable.",
        "excluded_because": "a measurement-quality diagnostic, not a clinical feature",
    },
)

MODEL_FEATURES: tuple[str, ...] = tuple(
    f["name"] for f in FEATURE_CATALOGUE if f["role"] == "model"
)

#: Named subsets of the model features, used by the ablation in
#: ``training/grade/baseline.py``.
#:
#: ``compartment_free`` is the one that matters for the CNN gate. The ROI cache
#: the CNN would read carries ``segmentation > 0`` as its mask channel — the
#: union of the three compartments, with their identity discarded. So this
#: subset is, deliberately, the information a CNN trained on that cache could
#: recover from the mask, and the gap between it and the full set measures how
#: much of the headline result comes from the annotator having separated
#: necrosis and enhancement for us.
FEATURE_SUBSETS: dict[str, tuple[str, ...]] = {
    "all": MODEL_FEATURES,
    "compartment_free": tuple(
        f["name"]
        for f in FEATURE_CATALOGUE
        if f["role"] == "model" and not f["compartment_dependent"]
    ),
    "compartment_only": tuple(
        f["name"]
        for f in FEATURE_CATALOGUE
        if f["role"] == "model" and f["compartment_dependent"]
    ),
    "shape_only": tuple(
        f["name"]
        for f in FEATURE_CATALOGUE
        if f["role"] == "model"
        and not f["compartment_dependent"]
        and not f["needs_mr_intensity"]
    ),
    "presence_flags_only": ("has_enhancing", "has_necrosis"),
}
CONTEXT_FEATURES: tuple[str, ...] = tuple(
    f["name"] for f in FEATURE_CATALOGUE if f["role"] == "context"
)

#: Key, label, split and audit columns carried alongside every feature row.
IDENTITY_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "study_id",
    "original_who_grade",
    "binary_grade",
    "dataset_split",
    "segmentation_exposure_status",
)

TABLE_COLUMNS: tuple[str, ...] = IDENTITY_COLUMNS + MODEL_FEATURES + CONTEXT_FEATURES


# --------------------------------------------------------------------------
# Geometry helpers — pure, and testable without a NIfTI file
# --------------------------------------------------------------------------


def exposed_faces(mask: np.ndarray) -> tuple[int, int, int]:
    """Count exposed faces of a binary 3-D mask, per axis (6-connectivity).

    The count is split by axis because a face normal to axis 0 has area
    ``zooms[1] * zooms[2]``, which only equals the other two on an isotropic
    grid. This data is 1 mm isotropic, but the helper does not depend on that.
    """
    if mask.ndim != 3:
        raise ValueError(f"expected a 3-D mask, got {mask.ndim}-D")
    counts = []
    for axis in range(3):
        padded = np.pad(mask, [(1, 1) if a == axis else (0, 0) for a in range(3)])
        transitions = np.diff(padded.astype(np.int8), axis=axis)
        counts.append(int(np.count_nonzero(transitions)))
    return tuple(counts)  # type: ignore[return-value]


def surface_area_mm2(mask: np.ndarray, zooms: tuple[float, float, float]) -> float:
    """Voxelised surface area of a binary mask.

    A staircase surface overestimates the area of a smooth object by roughly
    1.5x, which is why the feature built on this is a ratio compared across
    patients rather than an absolute number.
    """
    faces = exposed_faces(mask)
    face_area = (
        zooms[1] * zooms[2],
        zooms[0] * zooms[2],
        zooms[0] * zooms[1],
    )
    return float(sum(n * a for n, a in zip(faces, face_area)))


def sphericity(volume_mm3: float, area_mm2: float) -> float:
    """Isoperimetric sphericity. 1.0 for a sphere, lower for anything else."""
    if volume_mm3 <= 0 or area_mm2 <= 0:
        return 0.0
    return float(np.pi ** (1 / 3) * (6.0 * volume_mm3) ** (2 / 3) / area_mm2)


def bounding_box_extent(mask: np.ndarray) -> tuple[int, int, int]:
    """Inclusive extent of the mask along each axis, in voxels."""
    extents = []
    for axis in range(mask.ndim):
        others = tuple(a for a in range(mask.ndim) if a != axis)
        present = np.flatnonzero(mask.any(axis=others))
        extents.append(int(present[-1] - present[0] + 1) if present.size else 0)
    return tuple(extents)  # type: ignore[return-value]


def centroid(mask: np.ndarray) -> tuple[float, float, float]:
    """Centre of mass of a binary mask, in voxel index coordinates."""
    total = int(mask.sum())
    if total == 0:
        raise FeatureError("centroid of an empty mask is undefined")
    coords = [
        float(
            (np.arange(mask.shape[axis]) * mask.sum(
                axis=tuple(a for a in range(mask.ndim) if a != axis)
            )).sum()
            / total
        )
        for axis in range(mask.ndim)
    ]
    return tuple(coords)  # type: ignore[return-value]


def bilateral_fraction(mask: np.ndarray, midline_index: float, axis: int = 0) -> float:
    """Share of the mask on its *less* occupied side of ``midline_index``.

    0.0 is strictly unilateral; 0.5 is evenly split. Voxels are assigned by
    their centre, so a voxel exactly at the midline counts as ipsilateral to
    the higher index — an arbitrary but fixed tie-break affecting at most one
    voxel-thick plane.
    """
    total = int(mask.sum())
    if total == 0:
        raise FeatureError("bilateral fraction of an empty mask is undefined")
    per_plane = mask.sum(axis=tuple(a for a in range(mask.ndim) if a != axis))
    index = np.arange(mask.shape[axis], dtype=np.float64)
    below = int(per_plane[index < midline_index].sum())
    above = total - below
    return float(min(below, above) / total)


def safe_ratio(numerator: float, denominator: float, *, when_undefined: float = 0.0) -> float:
    """``numerator / denominator``, with an explicit value when it is undefined.

    Undefined cases here are real states of the data (a tumour with no core,
    a constant-intensity reference), not errors, so they get a documented
    constant rather than a NaN that would silently propagate into a model.
    """
    if denominator == 0 or not np.isfinite(denominator):
        return when_undefined
    value = numerator / denominator
    return float(value) if np.isfinite(value) else when_undefined


# --------------------------------------------------------------------------
# Per-study measurement
# --------------------------------------------------------------------------


def _load(path: pathlib.Path):
    import nibabel as nib

    return nib.as_closest_canonical(nib.load(str(path)))


def study_features(paths: dict[str, pathlib.Path]) -> tuple[dict, dict]:
    """Measure one study. Returns ``(features, provenance)``.

    ``paths`` maps ``segmentation``/``t1``/``t1c``/``t2``/``flair`` to files.
    """
    import nibabel as nib

    seg_image = _load(paths["segmentation"])
    affine = np.asarray(seg_image.affine, dtype=np.float64)
    axcodes = nib.aff2axcodes(affine)
    if axcodes != ("R", "A", "S"):
        raise FeatureError(f"expected RAS after canonical reorientation, got {axcodes}")
    zooms = tuple(float(z) for z in seg_image.header.get_zooms()[:3])
    voxel_volume_mm3 = float(np.prod(zooms))
    if voxel_volume_mm3 <= 0:
        raise FeatureError(f"non-positive voxel volume from zooms {zooms}")

    segmentation = np.asanyarray(seg_image.dataobj).astype(np.int16)
    present_labels = sorted(int(v) for v in np.unique(segmentation))
    unexpected = set(present_labels) - {0, LABEL_NCR, LABEL_ED, LABEL_ET}
    if unexpected:
        raise FeatureError(
            f"segmentation holds labels {sorted(unexpected)} outside the verified "
            f"set {{0, {LABEL_NCR}, {LABEL_ED}, {LABEL_ET}}}"
        )

    whole = segmentation > 0
    wt_voxels = int(whole.sum())
    if wt_voxels == 0:
        raise FeatureError("segmentation is empty")

    volumes: dict[str, np.ndarray] = {}
    for contrast in ("t1", "t1c", "t2", "flair"):
        image = _load(paths[contrast])
        if image.shape != seg_image.shape:
            raise FeatureError(
                f"{contrast} shape {image.shape} != segmentation {seg_image.shape}"
            )
        if not np.allclose(image.affine, affine, atol=1e-4):
            raise FeatureError(f"{contrast} affine disagrees with the segmentation")
        volumes[contrast] = np.asanyarray(image.dataobj).astype(np.float32)

    # Brain mask. The four contrasts are delivered skull-stripped on one grid;
    # re-check rather than trusting that, and report the worst disagreement.
    brain = volumes["t1"] > 0
    brain_voxels = int(brain.sum())
    if brain_voxels == 0:
        raise FeatureError("T1 brain mask is empty")
    mask_agreement = {
        contrast: float((((volumes[contrast] > 0) == brain).mean()))
        for contrast in ("t1c", "t2", "flair")
    }
    if not np.all(brain[whole]):
        # The segmentation must lie inside the brain mask; if it does not, the
        # normal-appearing-brain reference below is measuring the wrong thing.
        outside = int((~brain[whole]).sum())
        if outside > 0.01 * wt_voxels:
            raise FeatureError(
                f"{outside} tumour voxels ({outside / wt_voxels:.1%}) fall outside "
                "the T1 brain mask"
            )

    from scipy import ndimage

    dilated = ndimage.binary_dilation(whole, iterations=NAB_MARGIN_VOXELS)
    normal_brain = brain & ~dilated
    nab_voxels = int(normal_brain.sum())
    if nab_voxels < MIN_NAB_VOXELS:
        raise FeatureError(
            f"only {nab_voxels} normal-appearing-brain voxels (< {MIN_NAB_VOXELS}); "
            "the within-subject intensity reference would be unreliable"
        )

    reference: dict[str, float] = {}
    for contrast, volume in volumes.items():
        median = float(np.median(volume[normal_brain]))
        if not np.isfinite(median) or median <= 0:
            raise FeatureError(
                f"{contrast} normal-appearing-brain median is {median}; cannot normalise"
            )
        reference[contrast] = median

    def normalised(contrast: str, mask: np.ndarray) -> np.ndarray:
        return volumes[contrast][mask] / reference[contrast]

    ncr = segmentation == LABEL_NCR
    ed = segmentation == LABEL_ED
    et = segmentation == LABEL_ET
    ncr_voxels, ed_voxels, et_voxels = int(ncr.sum()), int(ed.sum()), int(et.sum())
    tc_voxels = ncr_voxels + et_voxels
    if ncr_voxels + ed_voxels + et_voxels != wt_voxels:  # pragma: no cover - label set checked
        raise FeatureError("compartment voxel counts do not sum to the whole tumour")

    to_ml = voxel_volume_mm3 / 1000.0
    wt_volume_mm3 = wt_voxels * voxel_volume_mm3
    area_mm2 = surface_area_mm2(whole, zooms)

    extent = bounding_box_extent(whole)
    tumour_centroid = centroid(whole)
    brain_centroid = centroid(brain)

    t1c_wt = normalised("t1c", whole)
    t1_wt = normalised("t1", whole)
    t1c_median = float(np.median(t1c_wt))

    features = {
        # volume
        "log_wt_volume_ml": float(np.log1p(wt_voxels * to_ml)),
        "log_ncr_volume_ml": float(np.log1p(ncr_voxels * to_ml)),
        "log_ed_volume_ml": float(np.log1p(ed_voxels * to_ml)),
        "log_et_volume_ml": float(np.log1p(et_voxels * to_ml)),
        # ratio
        "et_fraction_wt": safe_ratio(et_voxels, wt_voxels),
        "ncr_fraction_wt": safe_ratio(ncr_voxels, wt_voxels),
        "et_fraction_tc": safe_ratio(et_voxels, tc_voxels),
        "wt_fraction_brain": safe_ratio(wt_voxels, brain_voxels),
        # presence
        "has_enhancing": 1.0 if et_voxels > 0 else 0.0,
        "has_necrosis": 1.0 if ncr_voxels > 0 else 0.0,
        # shape
        "bbox_dim_lr_mm": float(extent[0] * zooms[0]),
        "bbox_dim_ap_mm": float(extent[1] * zooms[1]),
        "bbox_dim_si_mm": float(extent[2] * zooms[2]),
        "wt_sphericity": sphericity(wt_volume_mm3, area_mm2),
        # spatial
        "wt_bilateral_fraction": bilateral_fraction(whole, brain_centroid[0], axis=0),
        "centroid_lateral_offset_mm": float(
            abs(tumour_centroid[0] - brain_centroid[0]) * zooms[0]
        ),
        "centroid_ap_offset_mm": float(
            (tumour_centroid[1] - brain_centroid[1]) * zooms[1]
        ),
        "centroid_si_offset_mm": float(
            (tumour_centroid[2] - brain_centroid[2]) * zooms[2]
        ),
        # intensity
        "enhancement_ratio_wt": safe_ratio(
            t1c_median, float(np.median(t1_wt)), when_undefined=1.0
        ),
        "enhancement_p95_wt": safe_ratio(
            float(np.percentile(t1c_wt, P95)),
            float(np.percentile(t1_wt, P95)),
            when_undefined=1.0,
        ),
        "flair_ed_ratio": (
            float(np.median(normalised("flair", ed))) if ed_voxels else 1.0
        ),
        "t1c_heterogeneity_wt": safe_ratio(
            float(np.percentile(t1c_wt, P90) - np.percentile(t1c_wt, P10)), t1c_median
        ),
        # context
        "brain_volume_ml": float(brain_voxels * to_ml),
        "t2_wt_ratio": float(np.median(normalised("t2", whole))),
        "wt_surface_area_mm2": float(area_mm2),
        "tc_volume_ml": float(tc_voxels * to_ml),
        "nab_voxels": float(nab_voxels),
    }

    provenance = {
        "voxel_volume_mm3": voxel_volume_mm3,
        "zooms_mm": list(zooms),
        "axcodes": list(axcodes),
        "volume_shape": [int(v) for v in seg_image.shape],
        "segmentation_labels_present": present_labels,
        "voxels": {
            "whole_tumour": wt_voxels,
            "necrotic_core": ncr_voxels,
            "oedema": ed_voxels,
            "enhancing": et_voxels,
            "brain": brain_voxels,
            "normal_appearing_brain": nab_voxels,
        },
        "brain_mask_agreement_with_t1": mask_agreement,
        "normal_appearing_brain_medians": reference,
    }
    missing = [name for name in MODEL_FEATURES + CONTEXT_FEATURES if name not in features]
    if missing:  # pragma: no cover - guards a catalogue/implementation drift
        raise FeatureError(f"catalogue declares features never computed: {missing}")
    non_finite = sorted(k for k, v in features.items() if not np.isfinite(v))
    if non_finite:
        raise FeatureError(f"non-finite feature values: {non_finite}")
    return features, provenance


# --------------------------------------------------------------------------
# Split-aware extraction
# --------------------------------------------------------------------------


def baseline_study_id(study_ids: list[str]) -> str:
    """Pick the one non-follow-up study of a patient.

    The grade label is the diagnosis made on the baseline presentation. The six
    ``_FU<n>d`` studies are repeat scans of a patient already counted, taken
    days to months later and after intervention; measuring them would put two
    correlated rows of the same person in the same split, which is the
    follow-up leakage the phase brief asks to rule out. Every patient in this
    dataset has exactly one non-follow-up study, so the rule is total.
    """
    baselines = [s for s in study_ids if "_FU" not in s]
    if len(baselines) != 1:
        raise FeatureError(
            f"expected exactly one non-follow-up study, got {sorted(baselines)} "
            f"from {sorted(study_ids)}"
        )
    return baselines[0]


def load_rows(manifest: pathlib.Path, splits: tuple[str, ...] = DEVELOPMENT_SPLITS) -> list[dict]:
    """Read the resolved manifest, keeping one baseline study per patient.

    Test rows are discarded here, before any caller can see them, and asking
    for the test split raises.
    """
    if FORBIDDEN_SPLIT in splits:
        raise TestSplitAccessError(
            f"the {FORBIDDEN_SPLIT!r} split is frozen for this phase; "
            "see docs/grade_task_definition.md §6"
        )
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [dict(r) for r in csv.DictReader(handle)]

    by_patient: dict[str, list[dict]] = {}
    for row in rows:
        by_patient.setdefault(row["patient_id"], []).append(row)

    selected: list[dict] = []
    for patient_id in sorted(by_patient):
        studies = by_patient[patient_id]
        chosen_id = baseline_study_id([s["study_id"] for s in studies])
        chosen = next(s for s in studies if s["study_id"] == chosen_id)
        if chosen["dataset_split"] not in splits:
            continue
        chosen = dict(chosen)
        chosen["original_who_grade"] = int(chosen["original_who_grade"])
        chosen["binary_grade"] = int(chosen["binary_grade"])
        chosen["_excluded_followups"] = sorted(
            s["study_id"] for s in studies if s["study_id"] != chosen_id
        )
        selected.append(chosen)
    return selected


def extract_split(
    rows: list[dict],
    dataset_root: pathlib.Path,
    *,
    split: str,
    progress: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Measure every row of one split. Returns ``(feature_rows, failures)``."""
    if split == FORBIDDEN_SPLIT:
        raise TestSplitAccessError(
            f"{FORBIDDEN_SPLIT!r} is frozen for this phase and must not be measured"
        )
    members = [r for r in rows if r["dataset_split"] == split]
    out: list[dict] = []
    failures: list[dict] = []
    for position, row in enumerate(members, start=1):
        paths = {
            "segmentation": dataset_root / row["segmentation_path"],
            **{
                contrast: dataset_root / row[f"{contrast}_path"]
                for contrast in ("t1", "t1c", "t2", "flair")
            },
        }
        absent = sorted(name for name, path in paths.items() if not path.is_file())
        if absent:
            failures.append({"study_id": row["study_id"], "reason": f"missing: {absent}"})
            continue
        try:
            features, provenance = study_features(paths)
        except (FeatureError, OSError, ValueError) as exc:
            failures.append({"study_id": row["study_id"], "reason": str(exc)})
            continue
        record = {name: row[name] for name in IDENTITY_COLUMNS}
        record.update({name: features[name] for name in MODEL_FEATURES + CONTEXT_FEATURES})
        record["_provenance"] = provenance
        record["_excluded_followups"] = row["_excluded_followups"]
        out.append(record)
        if progress and (position % 50 == 0 or position == len(members)):
            print(f"  {split}: {position}/{len(members)}", flush=True)
    return out, failures


def check_no_overlap(tables: dict[str, list[dict]]) -> None:
    """Refuse feature tables that share a patient between splits."""
    seen: dict[str, str] = {}
    for split, rows in tables.items():
        for row in rows:
            patient = row["patient_id"]
            if patient in seen and seen[patient] != split:
                raise FeatureError(
                    f"patient {patient} appears in both {seen[patient]} and {split}"
                )
            if patient in seen:
                raise FeatureError(f"patient {patient} appears twice in {split}")
            seen[patient] = split


def to_arrays(rows: list[dict], feature_names: tuple[str, ...] = MODEL_FEATURES):
    """``(X, y, patient_ids)`` in catalogue order, float64 and int."""
    matrix = np.asarray(
        [[float(row[name]) for name in feature_names] for row in rows], dtype=np.float64
    )
    labels = np.asarray([int(row["binary_grade"]) for row in rows], dtype=np.int64)
    patients = [row["patient_id"] for row in rows]
    if matrix.size and not np.all(np.isfinite(matrix)):  # pragma: no cover
        raise FeatureError("feature matrix holds non-finite values")
    return matrix, labels, patients


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def write_table(rows: list[dict], path: pathlib.Path) -> dict:
    """Write a feature table as parquet, with a CSV mirror beside it."""
    import pyarrow  # noqa: F401  (import error surfaces here, not mid-write)
    import pyarrow.parquet as pq

    columns = {name: [row[name] for row in rows] for name in TABLE_COLUMNS}
    table = pyarrow.table(columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="snappy")

    csv_path = path.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TABLE_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in TABLE_COLUMNS})
    return {"parquet": str(path), "csv": str(csv_path), "rows": len(rows)}


def feature_definitions() -> dict:
    """The machine-readable feature contract written next to the tables."""
    return {
        "schema_version": "1.0.0",
        "task": {
            "positive_class": "WHO CNS 2021 Grade 4",
            "negative_class": "WHO CNS 2021 Grade 2 or 3",
            "label_mapping": {"2": 0, "3": 0, "4": 1},
            "original_label_retained_as": "original_who_grade",
        },
        "unit_of_observation": "patient (one baseline study each; follow-up studies excluded)",
        "compartment_semantics": {
            "source": "docs/grade_data_acquisition.md §5 — measured label set {0,1,2,4} "
            "corroborated against TCIA's description of the BraTS 2021 segmentation "
            "of this collection; not inferred from the numerals",
            "labels": {
                "1": "necrotic / non-enhancing tumour core (NCR/NET)",
                "2": "peritumoral oedema / FLAIR abnormality (ED)",
                "4": "enhancing tumour (ET)",
                "3": "never present in any of the 501 delivered studies",
            },
        },
        "intensity_reference": {
            "region": "skull-stripped brain minus the whole tumour dilated by "
            f"{NAB_MARGIN_VOXELS} voxels (6-connected, 1 mm isotropic grid)",
            "statistic": "median, per contrast, per subject",
            "why": "MR intensity has no absolute units; a within-subject reference "
            "makes every intensity feature computable from one patient alone, so "
            "extraction cannot leak information between splits",
            "minimum_voxels": MIN_NAB_VOXELS,
        },
        "population_statistics_used_during_extraction": "none",
        "train_only_fitting": (
            "No feature requires a population statistic, so extraction is "
            "split-independent. The only train-fitted object in this phase is the "
            "standardiser used by the linear model, fitted in "
            "training/grade/baseline.py on the training split alone."
        ),
        "model_features": list(MODEL_FEATURES),
        "context_features": list(CONTEXT_FEATURES),
        "identity_columns": list(IDENTITY_COLUMNS),
        "features": list(FEATURE_CATALOGUE),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    parser.add_argument(
        "--manifest", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.csv"
    )
    parser.add_argument(
        "--lock", type=pathlib.Path, default=REPO_ROOT / "docs/grade_manifest.lock.json"
    )
    parser.add_argument(
        "--resolved",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/grade_manifest_resolved.csv",
        help="the resolved manifest carrying the five per-study paths",
    )
    parser.add_argument("--limit", type=int, default=None, help="smoke-test escape hatch")
    parser.add_argument(
        "--mirror-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "docs",
        help=(
            "where to copy the small machine-readable report. The feature tables "
            "themselves are data and stay in the experiment directory; the "
            "definition file is an auditable artefact and belongs in the repo, "
            "beside grade_cache_manifest.json. Pass an empty string to skip."
        ),
    )
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    manifest_hash = verify_manifest_unchanged(args.manifest, args.lock)
    rows = load_rows(args.resolved)
    if args.limit:
        rows = rows[: args.limit]

    print(f"manifest hash : {manifest_hash}")
    print(f"patients      : {len(rows)} (test excluded before any file was opened)")

    tables: dict[str, list[dict]] = {}
    all_failures: dict[str, list[dict]] = {}
    for split in DEVELOPMENT_SPLITS:
        table, failures = extract_split(rows, root, split=split, progress=True)
        tables[split] = table
        all_failures[split] = failures
    check_no_overlap(tables)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for split, table in tables.items():
        written[split] = write_table(table, out_dir / f"feature_table_{split}.parquet")

    definitions = feature_definitions()
    definitions["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    definitions["manifest_hash"] = manifest_hash
    definitions["dataset_root"] = str(root)
    definitions["software_versions"] = _versions()
    definitions["splits_extracted"] = list(DEVELOPMENT_SPLITS)
    definitions["test_split_touched"] = False
    definitions["counts"] = {
        split: {
            "patients": len(table),
            "positive_grade_4": sum(1 for r in table if r["binary_grade"] == 1),
            "negative_grade_2_3": sum(1 for r in table if r["binary_grade"] == 0),
            "by_original_grade": {
                str(g): sum(1 for r in table if r["original_who_grade"] == g)
                for g in (2, 3, 4)
            },
            "exposed": sum(
                1 for r in table if r["segmentation_exposure_status"] == "exposed"
            ),
            "failures": len(all_failures[split]),
        }
        for split, table in tables.items()
    }
    definitions["excluded_followup_studies"] = sorted(
        study
        for table in tables.values()
        for row in table
        for study in row["_excluded_followups"]
    )
    definitions["failures"] = all_failures
    definitions["tables"] = written
    payload = json.dumps(definitions, indent=2) + "\n"
    (out_dir / "feature_definition.json").write_text(payload)
    if args.mirror_dir and str(args.mirror_dir):
        args.mirror_dir.mkdir(parents=True, exist_ok=True)
        (args.mirror_dir / "grade_feature_definition.json").write_text(payload)

    for split, counts in definitions["counts"].items():
        print(
            f"  {split:<5} n={counts['patients']:>3} "
            f"grade4={counts['positive_grade_4']:>3} "
            f"grade2/3={counts['negative_grade_2_3']:>3} "
            f"failures={counts['failures']}"
        )
    print(f"model features: {len(MODEL_FEATURES)} (+{len(CONTEXT_FEATURES)} context)")
    print(f"wrote {out_dir / 'feature_definition.json'}")
    if args.mirror_dir and str(args.mirror_dir):
        print(f"wrote {args.mirror_dir / 'grade_feature_definition.json'}")
    total_failures = sum(len(v) for v in all_failures.values())
    return 0 if total_failures == 0 else 1


def _versions() -> dict:
    import importlib.metadata as metadata

    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for module in ("numpy", "scipy", "nibabel", "pyarrow", "scikit-learn"):
        try:
            versions[module] = metadata.version(module)
        except Exception:  # pragma: no cover
            versions[module] = "unknown"
    return versions


if __name__ == "__main__":
    sys.exit(main())
