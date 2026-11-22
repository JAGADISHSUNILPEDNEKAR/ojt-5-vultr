# 90-Day Daily Activity Journal (On-the-Job Training)

**Project:** Brain Tumor Classification & Clinical Decision-Support System (`ojt-5-hf-brain-tumor-classification`)
**Role:** AI Engineering & Full-Stack Medical Imaging Intern / OJT Trainee
**Focus:** Multi-parametric Brain MRI, 3D U-Net Segmentation, ResNet-18 WHO Grade Classification, 2x2 Reading Grid, RANO Oncology Response Criteria, In-Viewer Contour Correction, DICOM/FHIR Interoperability, and Epistemic Reliability Engineering.

---

## DAILY ACTIVITY JOURNAL — Day 1

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Kick-off of the 90-day OJT project. Focus is on establishing a clean development environment and understanding the core mission: building an honest, research-grade brain tumor classification and clinical decision-support platform.

### Tasks Carried Out Today
• Cloned and explored the `ojt-5-hf-brain-tumor-classification` repository.
• Initialized Python 3.10/3.11 virtual environment and resolved backend dependencies from requirements.txt.
• Installed Node.js dependencies and validated Vite/React frontend build.
• Reviewed architectural guidelines in ARCHITECTURE.md and roadmap.md.

### Key Learnings/Observations
• Understood the strict standing constraint: this system is a clinical decision-support research prototype, NOT a primary medical device.
• Gained familiarity with the project directory structure separating backend (FastAPI/SQLAlchemy) and frontend (React/TypeScript).

### Tools, Equipment, Technology or Techniques Used
Git, Python 3.11, venv, Node.js, npm, Vite, FastAPI, VS Code, Zsh

### Special Achievements
Successfully initialized local dev servers for both backend (FastAPI) and frontend (Vite), passing initial smoke tests.

---

## DAILY ACTIVITY JOURNAL — Day 2

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Neuroanatomy and MRI physics recap. Key reminder: multi-parametric MRI uses distinct relaxation mechanisms to highlight different biological tissue properties in intracranial tumors.

### Tasks Carried Out Today
• Studied the core brain MRI sequences used in the BraTS benchmark: native T1, contrast-enhanced T1ce, T2-weighted, and FLAIR.
• Examined spatial coordinate orientations: Axial (transverse), Sagittal, and Coronal orthogonal planes.
• Documented radiological left-right orientation conventions vs neurological conventions.

### Key Learnings/Observations
• T1ce specifically highlights blood-brain barrier disruption and active vascularized tumor rims.
• FLAIR suppresses free water (CSF) signal, making vasogenic edema and non-enhancing infiltrative tumor borders clearly visible.

### Tools, Equipment, Technology or Techniques Used
Medical imaging literature, BraTS 2023 documentation, 3D Slicer (reference viewer)

### Special Achievements
Created a reference sheet detailing tissue contrast characteristics across T1, T1ce, T2, and FLAIR modalities for team onboarding.

---

## DAILY ACTIVITY JOURNAL — Day 3

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
BraTS challenge specifications. Note: The pipeline relies on a strict four-modality input contract; omitting or swapping modalities completely invalidates model assumptions.

### Tasks Carried Out Today
• Downloaded and inspected sample multi-parametric scans from the BraTS (Brain Tumor Segmentation) dataset.
• Verified file naming conventions and modality channel configurations (T1, T1ce, T2, FLAIR).
• Analyzed the standard BraTS image volume dimension of (240, 240, 155) voxels at 1.0 mm isotropic resolution.

### Key Learnings/Observations
• BraTS datasets undergo standardized pre-processing: rigid co-registration to SRI24 template space, skull-stripping, and resampling to 1 mm³.
• Raw clinical scans differ radically from BraTS; preprocessing fidelity is critical for downstream inference.

### Tools, Equipment, Technology or Techniques Used
BraTS dataset, Nibabel, Python, Matplotlib

### Special Achievements
Wrote an automated data ingestion verification script to confirm spatial dimensions and channel integrity on sample cases.

---

## DAILY ACTIVITY JOURNAL — Day 4

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
NIfTI-1 and NIfTI-2 file format specifications. Crucial detail: affine matrices map voxel coordinate indices (i, j, k) to scanner physical coordinates (x, y, z) in mm.

### Tasks Carried Out Today
• Inspected NIfTI binary header structures using Python's `nibabel` library.
• Examined key header fields: `dim`, `pixdim`, `datatype`, `scl_slope`, `scl_inter`, `qform_code`, and `sform_code`.
• Analyzed affine coordinate transformations: translation offsets, rotation matrices, and voxel spacing scaling.

### Key Learnings/Observations
• Learned that disregarding the affine matrix origin leads to bogus physical localization.
• Identified that NIfTI headers can encode coordinate orientation in either RAS (Right-Anterior-Superior) or LAS/LPS conventions.

### Tools, Equipment, Technology or Techniques Used
Nibabel, NumPy, Python, NIfTI specification documentation

### Special Achievements
Parsed raw NIfTI headers programmatically and plotted 2D orthogonal slices with correct physical aspect ratios.

---

## DAILY ACTIVITY JOURNAL — Day 5

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tumor sub-compartment definitions. Memorize: Label 1 = Necrotic Core (NCR), Label 2 = Peritumoral Edema (ED), Label 4 = GD-Enhancing Tumor (ET). Label 3 is deprecated in BraTS.

### Tasks Carried Out Today
• Investigated BraTS ground-truth segmentation masks and their multi-class label conventions.
• Verified the clinical composite regions: Whole Tumor (WT = 1 ∪ 2 ∪ 4), Tumor Core (TC = 1 ∪ 4), and Enhancing Tumor (ET = 4).
• Evaluated non-enhancing / T2-FLAIR signal representing edema plus non-enhancing tumor (labels 1 ∪ 2).

### Key Learnings/Observations
• High-grade gliomas typically present central necrosis surrounded by a rim of contrast enhancement and diffuse peripheral vasogenic edema.
• Label 1 conflates necrosis with non-enhancing active tumor in classic BraTS masks.

### Tools, Equipment, Technology or Techniques Used
SimpleITK, Nibabel, NumPy, Jupyter Notebook

### Special Achievements
Engineered a binary mask decomposition utility extracting sub-compartments and computing accurate voxel volume counts.

---

## DAILY ACTIVITY JOURNAL — Day 6

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Foreground normalization logic. Brain MRI lacks absolute physical units (unlike CT Hounsfield Units), necessitating careful normalization before model feeding.

### Tasks Carried Out Today
• Explored backend normalization routines in `backend/app/inference/brats/preprocessing.py`.
• Analyzed foreground z-score normalization: computing mean and standard deviation strictly over brain voxels (intensity > 0).
• Verified handling of background zero-padding voxels to avoid biasing distribution moments.

### Key Learnings/Observations
• Including zero-intensity air background voxels in z-score calculations severely skews foreground contrast and impairs inference.
• Normalization parameters must be calculated on a per-modality, per-volume basis.

### Tools, Equipment, Technology or Techniques Used
PyTorch, NumPy, SciPy, Python

### Special Achievements
Implemented and validated an isolated z-score normalization function, verifying identical numerical output with baseline preprocessing.

---

## DAILY ACTIVITY JOURNAL — Day 7

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
FastAPI case ingestion architecture. All study uploads must be scoped to an isolated case directory to prevent data leakage between patient studies.

### Tasks Carried Out Today
• Audited `backend/app/api/v1/cases.py` and `services/case_service.py`.
• Traced the multi-part file upload lifecycle: temporary directory creation, filename sanitization, and filesystem storage.
• Verified MIME type and extension validation enforcing `.nii` and `.nii.gz` requirements.

### Key Learnings/Observations
• Asynchronous file handling with `aiofiles` prevents blocking the FastAPI event loop during heavy 50MB+ volumetric file transfers.
• Strict case isolation on disk ensures clean deletion and data governance compliance.

### Tools, Equipment, Technology or Techniques Used
FastAPI, Pydantic, aiofiles, Uvicorn, pytest

### Special Achievements
Drafted integration tests covering case directory creation, file staging, and handling of corrupt/incomplete file uploads.

---

## DAILY ACTIVITY JOURNAL — Day 8

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Frontend multiplanar viewer architecture. Reviewing React state management and canvas-based 2D multi-planar reconstruction (MPR).

### Tasks Carried Out Today
• Walked through `frontend/src/pages/ViewerPage.tsx` and `components/viewer/PlaneView.tsx`.
• Studied how volumetric voxel arrays are cached client-side in `volumeCacheRef`.
• Traced the slice extraction pipeline converting 3D NIfTI arrays into 2D HTML5 ImageData bitmaps.

### Key Learnings/Observations
• Re-rendering large 3D arrays on every mouse movement kills framerates; caching extracted slices or sharing buffers is essential.
• Windowing (contrast/brightness) is best handled during the pixel mapping phase prior to canvas blitting.

### Tools, Equipment, Technology or Techniques Used
React 18, TypeScript, HTML5 Canvas API, Vite

### Special Achievements
Identified a rendering bottleneck in the axial slice extraction routine and refactored the pixel transfer loop for smoother scrolling.

---

## DAILY ACTIVITY JOURNAL — Day 9

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Three-plane linked slice navigation. Coordinate synchronization across Axial, Sagittal, and Coronal planes using crosshairs.

### Tasks Carried Out Today
• Investigated coordinate mapping between orthogonal views in `frontend/src/lib/sliceExtraction.ts`.
• Tested crosshair interaction: clicking on a feature in the axial plane updates the current slice index of both coronal and sagittal planes.
• Verified anatomical aspect ratio preservation based on NIfTI `pixdim` voxel spacing.

### Key Learnings/Observations
• In anisotropic acquisitions (e.g., slice thickness > in-plane spacing), direct voxel display causes anatomical distortion unless aspect-ratio corrected.
• Crosshair coordinates must be clamped to the volume bounding box to prevent out-of-bounds indexing.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, CSS Transforms, Canvas 2D Context

### Special Achievements
Fixed a crosshair synchronization bug where clicking near sagittal borders caused NaN slice indices on the coronal view.

---

## DAILY ACTIVITY JOURNAL — Day 10

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Database schema modeling with SQLAlchemy. Every medical study requires explicit foreign key relationships and audit metadata.

### Tasks Carried Out Today
• Reviewed database models in `backend/app/db/models.py`: `CaseRecord`, `ResultRecord`, and job states.
• Analyzed migration strategies and table schemas for SQLite development environments.
• Traced state machine transitions: `PENDING` -> `QUEUED` -> `RUNNING` -> `COMPLETED` / `FAILED`.

### Key Learnings/Observations
• Storing raw file paths in database tables requires strict path resolution checks to avoid broken file links upon server relocation.
• SQLAlchemy session management must use dependency injection (`Depends(get_db)`) to guarantee clean connection cleanup.

### Tools, Equipment, Technology or Techniques Used
SQLAlchemy, SQLite, Pydantic v2, Python

### Special Achievements
Authored database schema unit tests verifying relational integrity between case records and inference result records.

---

## DAILY ACTIVITY JOURNAL — Day 11

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
3D U-Net segmentation architecture. Sliding-window inference is required because full 240x240x155 4-channel volumes exceed GPU VRAM.

### Tasks Carried Out Today
• Studied the 3D U-Net segmentation model weights and inference harness in `backend/app/inference/segmentation/`.
• Analyzed MONAI's `SlidingWindowInferer` with patch size (128, 128, 128) and overlap factor 0.5.
• Evaluated Gaussian blending over overlapping window margins to eliminate edge stitching artifacts.

### Key Learnings/Observations
• Overlapping sliding-window inference with Gaussian weighting smooths out patch border discontinuities effectively.
• Half-precision (FP16) inference cuts VRAM consumption by ~50% with negligible impact on Dice scores.

### Tools, Equipment, Technology or Techniques Used
PyTorch, MONAI, CUDA, SimpleITK, Python

### Special Achievements
Benchmarked sliding-window inference latency and memory footprint across different batch and overlap settings.

---

## DAILY ACTIVITY JOURNAL — Day 12

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
WHO Grade classification model. High-grade (Grade 4 / Glioblastoma) vs Lower-Grade (Grade 2-3 Oligodendroglioma/Astrocytoma) classification using ResNet-18 ROI.

### Tasks Carried Out Today
• Inspected the ResNet-18 ROI grade classification module in `backend/app/inference/grade/`.
• Reviewed bounding-box cropping around predicted tumor volumes to create normalized ROI inputs.
• Audited the ensemble voting logic across 5 training seeds.

### Key Learnings/Observations
• Image-only grade prediction is fundamentally incomplete without molecular genetics (IDH mutation, 1p/19q codeletion) under WHO 2021 criteria.
• The model must output epistemic uncertainty rather than a misleading single-point confidence score.

### Tools, Equipment, Technology or Techniques Used
PyTorch, torchvision, TorchScript, Python

### Special Achievements
Verified that tumor-masked ROI extraction logic handles small or edge-touching lesions without coordinate truncation.

---

## DAILY ACTIVITY JOURNAL — Day 13

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Reliability layer and calibration bins. Never show a naked probability (e.g. 'Grade 4: 94%') without stating evidential support.

### Tasks Carried Out Today
• Studied `docs/grade_resnet18_roi_v2_calibration.json` and `backend/app/inference/grade/reliability.py`.
• Evaluated calibration curve bins and empirical patient counts per probability band.
• Analyzed the dangerous 0.5–0.6 probability bin which contains zero evaluation patients.

### Key Learnings/Observations
• If a model predicts p=0.55 but no validation patients ever fell in that bin, presenting it as '55% probability' is dangerously dishonest.
• Reliability panels must explicitly declare when a prediction falls into an unpopulated or uncalibrated band.

### Tools, Equipment, Technology or Techniques Used
JSON, Matplotlib, NumPy, Python

### Special Achievements
Drafted the calibration-support data structure mapping raw sigmoid outputs to historical bin counts and reliability warnings.

---

## DAILY ACTIVITY JOURNAL — Day 14

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tumor type classification and domain-shift concepts. BraTS inputs originate from specific scanner cohorts; external scans often suffer performance drops.

### Tasks Carried Out Today
• Reviewed the 3-class tumor classifier (Glioblastoma, Astrocytoma, Oligodendroglioma).
• Analyzed the BraTS-SSA (Sub-Saharan Africa) evaluation findings where models exhibited significant domain degradation.
• Studied why tumor type predictions are withheld on BraTS inputs by design to prevent circular evaluation.

### Key Learnings/Observations
• Domain shift (scanner manufacturers, magnetic field strengths 1.5T vs 3T, pulse sequences) causes silent failure in medical deep learning.
• Safeguards must detect out-of-distribution inputs prior to or alongside inference.

### Tools, Equipment, Technology or Techniques Used
Scikit-learn, PyTorch, SciPy, Python

### Special Achievements
Documented domain-shift failure modes and drafted criteria for checking input similarity against training fingerprints.

---

## DAILY ACTIVITY JOURNAL — Day 15

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Sprint 1 Retrospective. Core infrastructure, model pipelines, and reliability foundations are fully mapped. Ready for clinical feature implementation.

### Tasks Carried Out Today
• Ran the complete test suite across backend (`pytest`) and frontend (`npm test`).
• Reviewed the build order in `target.md` prioritizing Tier 0 (epistemic honesty) and Tier 1 (reading view).
• Presented technical learnings and environment status in the bi-weekly mentor review.

### Key Learnings/Observations
• Learned how clinical decision-support development differs from conventional software engineering: rigorous disclaimer discipline is paramount.
• Confirmed that all roadmap items must adhere to strict dependency chaining.

### Tools, Equipment, Technology or Techniques Used
Pytest, Jest, React Testing Library, Git, Markdown

### Special Achievements
Consolidated development baseline; all 42 initial unit and integration tests passing green.

---

## DAILY ACTIVITY JOURNAL — Day 16

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
P0-1: WT / TC / ET Composite Volumes. Clinicians and trials do not act on raw necrotic core alone; they require composite tumor burden figures.

### Tasks Carried Out Today
• Updated `backend/app/services/measurement_service.py` to calculate composite tumor volumes.
• Implemented union logic: Whole Tumor (WT = 1 ∪ 2 ∪ 4), Tumor Core (TC = 1 ∪ 4), and Enhancing Tumor (ET = 4).
• Computed voxel count, volume in cubic millimeters (mm³), and volume in cubic centimeters (cm³).

### Key Learnings/Observations
• Volume in cm³ is obtained by `(voxel_count * spacing_x * spacing_y * spacing_z) / 1000.0`.
• Raw NCR (label 1) is noisy in isolation; composite groupings conform to clinical trial reporting conventions.

### Tools, Equipment, Technology or Techniques Used
NumPy, Python, pytest, SimpleITK

### Special Achievements
Implemented composite volume calculation service with 100% test coverage over synthetic binary label volumes.

---

## DAILY ACTIVITY JOURNAL — Day 17

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Edge case handling in volumetrics. Empty masks or zero enhancing components must not throw division-by-zero or NaN errors.

### Tasks Carried Out Today
• Tested `measurement_service.py` against edge cases: scans with zero enhancing tumor (ET = 0), and completely empty masks.
• Ensured derived ratios return `null` instead of `0.0` when denominators are zero.
• Updated Pydantic response schemas in `backend/app/schemas/results.py` to permit nullable floats.

### Key Learnings/Observations
• Returning `0.0%` for an undefined ratio falsely implies zero presence when in reality the measurement is mathematically non-existent.
• Explicit `null` handling preserves epidemiological and clinical honesty.

### Tools, Equipment, Technology or Techniques Used
Pydantic v2, Python, pytest

### Special Achievements
Hardened measurement service against empty masks, passing all edge-case boundary tests.

---

## DAILY ACTIVITY JOURNAL — Day 18

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
P0-2: Maximal 3D Tumor Diameters. Clinicians require the single longest diameter across the entire 3D volume for staging.

### Tasks Carried Out Today
• Implemented 3D maximal caliper diameter calculation for tumor masks in `measurement_service.py`.
• Computed physical distances between all foreground surface voxels using spatial convex hulls (`scipy.spatial.ConvexHull`).
• Scaled pairwise index distances by physical voxel spacing `pixdim`.

### Key Learnings/Observations
• Calculating pairwise Euclidean distance over all mask voxels is O(N²); computing distance only across the convex hull vertices reduces compute from minutes to milliseconds.
• Distances must account for anisotropic voxel dimensions.

### Tools, Equipment, Technology or Techniques Used
SciPy (spatial.ConvexHull, distance), NumPy, Python

### Special Achievements
Reduced 3D maximal diameter computation time from 4.2 seconds to 45 milliseconds using convex hull vertex filtering.

---

## DAILY ACTIVITY JOURNAL — Day 19

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
In-plane major/minor axes and Macdonald / RANO bidimensional products. Oncology response criteria rely heavily on cross-product measurements.

### Tasks Carried Out Today
• Implemented slice-by-slice 2D bounding geometry to identify the single slice with the largest tumor surface area.
• Computed the in-plane major diameter (longest axis) and the perpendicular minor diameter on that maximal slice.
• Calculated the Macdonald bidimensional product: `major_axis_mm * minor_axis_mm`.

### Key Learnings/Observations
• The minor axis must be strictly perpendicular to the major axis, not merely the second longest diagonal.
• The bidimensional product in mm² serves as the primary metric for classic tumor response assessment.

### Tools, Equipment, Technology or Techniques Used
NumPy, SciPy, OpenCV (minAreaRect), Python

### Special Achievements
Successfully validated bidimensional product calculation against reference annotations from published neuro-oncology cases.

---

## DAILY ACTIVITY JOURNAL — Day 20

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
P0-3: Derived Clinical Ratios. Adding necrotic fraction of core, edema-to-core ratio, and enhancing tumor presence flag.

### Tasks Carried Out Today
• Added `necrotic_fraction` = `volume_ncr / volume_tc` to `measurement_service.py`.
• Added `edema_to_core_ratio` = `volume_edema / volume_tc`.
• Implemented boolean flag `et_present` indicating whether enhancing tumor volume exceeds a noise threshold (> 50 mm³).

### Key Learnings/Observations
• High necrotic fraction often correlates with high-grade malignancy and aggressive tumor hypoxia.
• A tiny cluster of 2-3 noisy voxels should not trigger a false-positive enhancing tumor classification.

### Tools, Equipment, Technology or Techniques Used
Python, Pydantic, pytest

### Special Achievements
Shipped derived ratio calculations with automated test fixtures verifying correct ratio propagation into JSON schemas.

---

## DAILY ACTIVITY JOURNAL — Day 21

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
P0-4: Scanner-space Centroid Correction. The old centroid was `voxel_index * spacing`, completely ignoring the NIfTI affine origin!

### Tasks Carried Out Today
• Audited centroid calculations in `backend/app/services/measurement_service.py`.
• Identified that raw voxel index multiplication yields an offset from array index (0,0,0), not physical scanner space.
• Implemented true scanner-space centroid calculation by applying the 4x4 affine transformation matrix to the mask center of mass.

### Key Learnings/Observations
• An affine matrix `A` transforms voxel coordinates `v = [i, j, k, 1]^T` into scanner coordinates `s = A * v`.
• Quoting an uncalibrated voxel-offset as a patient coordinate in a clinical report is a severe spatial error.

### Tools, Equipment, Technology or Techniques Used
NumPy, Nibabel, Python, Linear Algebra

### Special Achievements
Renamed legacy field to `centroid_voxel_mm_offset` and added the true `centroid_scanner_mm` coordinate vector.

---

## DAILY ACTIVITY JOURNAL — Day 22

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
P0-5: Composite Dice and HD95 Evaluation Metrics. Evaluating model accuracy against ground truth annotations.

### Tasks Carried Out Today
• Enhanced `backend/app/services/metrics_service.py`.
• Implemented Dice Similarity Coefficient for composite regions: WT, TC, and ET.
• Implemented 95th Percentile Hausdorff Distance (HD95) measuring boundary contour agreement.

### Key Learnings/Observations
• Per-label necrotic core Dice in isolation is notoriously noisy; BraTS challenge rankings evaluate WT, TC, and ET composites.
• HD95 filters out extreme 100% outlier distance spikes caused by isolated single-voxel false positives.

### Tools, Equipment, Technology or Techniques Used
MedPy, SciPy, NumPy, Python

### Special Achievements
Integrated composite Dice and HD95 metrics into the ground-truth comparison evaluation pipeline with full regression tests.

---

## DAILY ACTIVITY JOURNAL — Day 23

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
P0-9: Domain-Shift & Input Similarity Check. The highest-value safety feature: warning readers when scans sit outside the training distribution.

### Tasks Carried Out Today
• Analyzed training distribution fingerprints stored in `docs/input_domain_reference.json`.
• Implemented `backend/app/validation/input_domain.py` computing foreground fraction, mean intensity, and voxel spacing.
• Computed Mahalanobis distance / z-scores comparing uploaded cases against BraTS baseline distributions.

### Key Learnings/Observations
• Input similarity flags act as a clinical safety net without blocking inference: 'this scan differs significantly from training data'.
• Helps alert clinicians to non-standard acquisitions, motion artifacts, or contrast agent administration failures.

### Tools, Equipment, Technology or Techniques Used
NumPy, SciPy (spatial.distance), JSON, Python

### Special Achievements
Shipped input-similarity domain validation engine with automated tests flagging simulated non-BraTS acquisitions.

---

## DAILY ACTIVITY JOURNAL — Day 24

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Frontend Input Similarity Warning Panel. Presenting domain-shift warnings clearly and responsibly to the user.

### Tasks Carried Out Today
• Built `frontend/src/components/results/InputSimilarityPanel.tsx`.
• Designed clear alert banners distinguishing between in-distribution scans and out-of-distribution warnings.
• Displayed comparison metrics: patient voxel spacing vs expected 1.0mm, and foreground intensity distribution moments.

### Key Learnings/Observations
• Warning wording must be inquisitive and objective, not prescriptive: e.g., 'Spacing deviates from training standard (1.0 mm)'.
• Visual cues should highlight potential reliability concerns without creating undue alarm.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, TailwindCSS, Lucide Icons

### Special Achievements
Integrated the Input Similarity Panel into the main Results view with dynamic badge indicators.

---

## DAILY ACTIVITY JOURNAL — Day 25

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 0 Item 1: Grade Calibration-Support Readout. Surfacing the empirical patient support behind the model's WHO grade probability.

### Tasks Carried Out Today
• Connected `WhoGradePanel.tsx` to calibration bin metrics from `reliability.py`.
• Displayed calibration bin range, historical patient count, and empirical accuracy for the predicted probability band.
• Handled the unpopulated bin condition: displaying 'No evaluation patients in this probability band' for probabilities between 0.50 and 0.60.

### Key Learnings/Observations
• Providing evidential context prevents clinicians from over-interpreting borderline model probabilities.
• Transparently exposing model limitations builds genuine clinical trust far more than deceptive confidence scores.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, TailwindCSS, Python

### Special Achievements
Shipped calibration-support readout in the WHO Grade panel, completing Tier 0 epistemic safety requirements.

---

## DAILY ACTIVITY JOURNAL — Day 26

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 1 Item 3: Per-Sequence Window/Level State. Radiologists adjust brightness and contrast independently for each pulse sequence.

### Tasks Carried Out Today
• Refactored `ViewerState` in `frontend/src/types/viewer.ts` to replace single global window scalars with per-sequence objects.
• Updated `hooks/useViewerController.ts` to store independent `windowCenter` and `windowWidth` per modality (T1, T1ce, T2, FLAIR).
• Modified `sliceExtraction.ts` to apply modality-specific window transforms during canvas pixel extraction.

### Key Learnings/Observations
• A single global window setting is unworkable because T1 and FLAIR have drastically different dynamic ranges and contrast profiles.
• Per-sequence state is a prerequisite for multi-pane side-by-side viewing.

### Tools, Equipment, Technology or Techniques Used
TypeScript, React, State Management

### Special Achievements
Successfully decoupled viewer window state into independent per-sequence channels without regressions in single-plane mode.

---

## DAILY ACTIVITY JOURNAL — Day 27

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Percentile-pair Window/Level Presets. Medical MRI does not have CT Hounsfield units; presets must be based on empirical percentiles.

### Tasks Carried Out Today
• Implemented sequence-specific percentile window presets in `frontend/src/components/viewer/ImageControls.tsx`.
• Defined presets: T1 (1–99%), T1ce (1–99.5% for contrast pop), T2 (2–98%), and FLAIR (2–98% for edema suppression).
• Added preset quick-selector buttons with manual slider fine-tuning.

### Key Learnings/Observations
• Named presets like 'Bone/Brain/Subdural' are CT concepts and scientifically invalid for MRI.
• Percentile-based presets dynamically adapt to scanner intensity variations while maintaining optimal diagnostic contrast.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, TailwindCSS

### Special Achievements
Delivered sequence-tailored percentile preset controls allowing instant one-click radiological contrast optimization.

---

## DAILY ACTIVITY JOURNAL — Day 28

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Cursor Intensity Readout in Arbitrary Units. Displaying real-time voxel values under the mouse cursor.

### Tasks Carried Out Today
• Implemented mouse move tracking over `PlaneView.tsx` canvas surface.
• Extracted 3D voxel index `(i, j, k)` from 2D screen coordinates and looked up the raw voxel intensity value in the volume buffer.
• Displayed cursor readout overlay: 'Voxel: 142.0 (arbitrary units)'.

### Key Learnings/Observations
• Explicitly labelling values as 'arbitrary units' prevents clinicians from mistaking raw MR signal intensity for quantitative physical units.
• Tracking must account for canvas CSS scaling, zoom factors, and pan translations.

### Tools, Equipment, Technology or Techniques Used
HTML5 Canvas, React, TypeScript

### Special Achievements
Added live cursor voxel value inspector with correct physical coordinate feedback.

---

## DAILY ACTIVITY JOURNAL — Day 29

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Modality Slot Plausibility Warning (Tier 0 Item 2). Preventing silent catastrophe when users accidentally swap file slots (e.g. uploading T1ce into T2).

### Tasks Carried Out Today
• Extended `validation/input_domain.py` to compare cross-modality intensity relationships.
• Verified that T1ce ventricle signal remains hypointense while T2 ventricle signal is hyperintense (CSF bright).
• Flagged inverted or implausible slot assignments as non-blocking warnings in `InputSimilarityPanel.tsx`.

### Key Learnings/Observations
• A user swapping T1ce and T2 yields plausible-looking but completely bogus AI segmentation masks.
• The system must question questionable inputs while respecting user authority: warn, never auto-reassign.

### Tools, Equipment, Technology or Techniques Used
Python, NumPy, Pydantic, React

### Special Achievements
Implemented cross-modality plausibility check catching inverted T1/T2 slot uploads in automated test suites.

---

## DAILY ACTIVITY JOURNAL — Day 30

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Sprint 2 Review & Clinical Demo. Demonstrated composite volumetrics, scanner-space centroids, domain-shift warnings, and per-sequence windowing.

### Tasks Carried Out Today
• Conducted end-to-end demonstration of the upgraded measurement and windowing features.
• Verified that all new API payloads conform strictly to Pydantic v2 schemas.
• Reviewed code coverage: backend coverage at 88%, frontend tests at 84%.

### Key Learnings/Observations
• Feedback emphasized the value of transparent calibration bins and honest domain-shift warnings in clinical contexts.
• Ready to tackle the major 2x2 multi-sequence reading grid.

### Tools, Equipment, Technology or Techniques Used
FastAPI, React, Jest, Pytest, Git

### Special Achievements
Passed Milestone 2 audit with full approval from project leads.

---

## DAILY ACTIVITY JOURNAL — Day 31

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 1 Item 4: 2x2 Linked Multi-Sequence Grid Architecture. Simultaneous visualization of T1, T1ce, T2, and FLAIR is the gold standard.

### Tasks Carried Out Today
• Designed the 2x2 multi-sequence layout in `frontend/src/pages/ViewerPage.tsx`.
• Created a responsive 4-pane CSS grid rendering the same anatomical plane across all four sequences simultaneously.
• Bound each pane to its corresponding sequence volume cached in `volumeCacheRef`.

### Key Learnings/Observations
• Radiologists diagnose gliomas by comparing sequences: T1ce distinguishes true enhancement from T1 intrinsic hyperintensity, while T2/FLAIR separates edema from core.
• Displaying thumbnails or requiring tab switches disrupts clinical reading flow.

### Tools, Equipment, Technology or Techniques Used
React 18, TypeScript, TailwindCSS Grid

### Special Achievements
Structured the 2x2 viewport grid component rendering four simultaneous canvas views with synchronized re-renders.

---

## DAILY ACTIVITY JOURNAL — Day 32

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Synchronized Navigation Across 4 Panes. Slices, zoom, pan, and crosshairs must move in perfect lockstep.

### Tasks Carried Out Today
• Implemented unified navigation event dispatching in `useViewerController.ts`.
• Linked wheel-scroll slice navigation across all 4 panes: scrolling on one updates all.
• Linked pan/drag offsets and mouse wheel zoom scaling uniformly.

### Key Learnings/Observations
• If panes fall out of sync even by one slice or a few pixels, comparative diagnostic assessment becomes impossible.
• Event throttling with `requestAnimationFrame` is required to prevent stutter across four simultaneous canvas redraws.

### Tools, Equipment, Technology or Techniques Used
TypeScript, React hooks, Canvas API, requestAnimationFrame

### Special Achievements
Achieved seamless 60 FPS synchronized scrolling and pan/zoom navigation across all 4 multi-sequence panes.

---

## DAILY ACTIVITY JOURNAL — Day 33

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Per-Pane Independent Overlay and Window Controls. Allowing readers to toggle segmentation overlays on individual modalities.

### Tasks Carried Out Today
• Added per-pane overlay controls: readers can display the segmentation mask on T1ce while keeping T2 and FLAIR unmasked for anatomic clarity.
• Allowed independent per-pane window/level fine adjustments while keeping zoom/slice linked.
• Added a layout toggle button switching between the 3-Plane view and the 2x2 Multi-Sequence view.

### Key Learnings/Observations
• Readers often want to inspect raw edema on T2 without color overlays while evaluating enhancing tumor margins on T1ce.
• Flexibility in overlay display is essential for contour validation.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, Lucide Icons

### Special Achievements
Shipped independent overlay toggle and opacity controls for each pane in the 2x2 multi-sequence grid.

---

## DAILY ACTIVITY JOURNAL — Day 34

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Error Boundaries and Missing Modality Fallbacks in Grid. Handling cases where one sequence fails to load or is corrupt.

### Tasks Carried Out Today
• Implemented React error boundaries around individual grid panes.
• Designed explicit empty-pane fallback states displaying clear messages (e.g. 'FLAIR sequence not available') rather than blank white screens.
• Ensured remaining three panes continue normal synchronized operation if one modality is absent.

### Key Learnings/Observations
• Defensive frontend design prevents a single corrupt asset from crashing the entire application.
• Explicit placeholder notices inform the clinician immediately of missing data.

### Tools, Equipment, Technology or Techniques Used
React Error Boundary, TypeScript

### Special Achievements
Hardened 2x2 grid viewer against partial modality datasets and corrupt file streams.

---

## DAILY ACTIVITY JOURNAL — Day 35

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Measurement Overlay: 2D Caliper Tool. Providing accurate distance measurement tools on the canvas surface.

### Tasks Carried Out Today
• Implemented `MeasurementOverlay.tsx` rendering interactive SVG/Canvas measurement lines.
• Enabled click-and-drag 2D distance caliper drawing.
• Calculated physical Euclidean distance in millimeters: `sqrt((dx*sx)² + (dy*sy)²)` using planar pixel spacings.

### Key Learnings/Observations
• Screen pixel distances must be scaled by physical voxel spacing `(pixdim)` to report clinically meaningful millimeter lengths.
• Caliper measurements must adjust dynamically when the user zooms or pans the underlying image.

### Tools, Equipment, Technology or Techniques Used
React, SVG, Canvas 2D, Geometry algorithms

### Special Achievements
Delivered interactive 2D caliper tool displaying real-time millimeter distance measurements on slice planes.

---

## DAILY ACTIVITY JOURNAL — Day 36

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Measurement Overlay: Elliptical / Freehand ROI Tool. Measuring cross-sectional area and signal statistics.

### Tasks Carried Out Today
• Extended `MeasurementOverlay.tsx` with an elliptical ROI tool.
• Computed physical surface area in mm²: `π * radius_a_mm * radius_b_mm`.
• Calculated mean voxel intensity and standard deviation inside the drawn ellipse.

### Key Learnings/Observations
• Radiologists use ROI mean and standard deviation to assess tissue homogeneity and contrast enhancement ratios.
• ROI coordinates must be stored relative to anatomical volume space rather than temporary screen pixels.

### Tools, Equipment, Technology or Techniques Used
TypeScript, React, Canvas 2D, Math utilities

### Special Achievements
Shipped elliptical ROI measurement tool with live area and intensity distribution statistics.

---

## DAILY ACTIVITY JOURNAL — Day 37

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 1 Item 5: Slice Capture Substrate Architecture. Key images must be stored as verifiable view references, NOT unlinked orphan PNGs.

### Tasks Carried Out Today
• Studied key image storage rationale in `backend/app/db/models.py`.
• Designed the view reference schema: recording case ID, sequence, plane (axial/sagittal/coronal), slice index, window center/width, and zoom/pan state.
• Designed client-side capture pipeline rendering the exact canvas state to a PNG blob using `canvas.toBlob()`.

### Key Learnings/Observations
• Storing only a PNG discards underlying NIfTI provenance and bakes in a display window that cannot be re-examined.
• The view reference is the permanent source of truth; the rasterized PNG is an attached rendering of that view.

### Tools, Equipment, Technology or Techniques Used
HTML5 Canvas API, TypeScript, Pydantic, Python

### Special Achievements
Architected the dual-substrate key-image model coupling parametric view references with rendered image blobs.

---

## DAILY ACTIVITY JOURNAL — Day 38

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Client-Side Canvas Rasterization and Watermarking. Stamping provenance verdicts onto captured key-image slices.

### Tasks Carried Out Today
• Built `frontend/src/lib/sliceCapture.ts`.
• Implemented off-screen canvas composition: rendering image slice, segmentation overlay, scale bar, and provenance banner.
• Stamped provenance status: model checkpoint SHA, timestamp, and verification verdict ('real / verified' or 'synthetic / research only').

### Key Learnings/Observations
• Any exported image leaving the application must be permanently stamped with its non-clinical-use disclaimer to prevent regulatory misuse.
• Off-screen rendering avoids interference from on-screen UI buttons or crosshairs.

### Tools, Equipment, Technology or Techniques Used
Canvas 2D Context, Blob API, TypeScript

### Special Achievements
Implemented client-side canvas capture producing high-resolution PNG snapshots with embedded provenance watermarks.

---

## DAILY ACTIVITY JOURNAL — Day 39

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Backend Key-Image Attachment Store. Persisting key-image view references and image payloads in the database.

### Tasks Carried Out Today
• Created `backend/app/services/key_image_store.py`.
• Added endpoints: `POST /api/v1/cases/{id}/key-images` and `GET /api/v1/cases/{id}/key-images`.
• Validated that incoming image attachments include full view reference metadata before accepting files.

### Key Learnings/Observations
• Enforcing metadata completeness at the API boundary prevents orphan image uploads from polluting the database.
• Images are stored in case-isolated subdirectories on the filesystem.

### Tools, Equipment, Technology or Techniques Used
FastAPI, SQLAlchemy, Pydantic, pytest

### Special Achievements
Delivered key-image storage API routes with automated tests verifying metadata integrity and storage isolation.

---

## DAILY ACTIVITY JOURNAL — Day 40

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Key Image Gallery UI in Viewer. Allowing readers to bookmark, preview, and review saved clinical key slices.

### Tasks Carried Out Today
• Built `frontend/src/components/viewer/KeyImageGallery.tsx`.
• Added bookmark button on viewer control bar to trigger instant slice capture.
• Implemented thumbnail carousel showing all bookmarked slices for the active case, with one-click restoration of the saved slice view.

### Key Learnings/Observations
• Restoring a view reference resets the viewer's slice index, sequence, plane, and window settings to exactly what the clinician originally bookmarked.
• Greatly streamlines review during multidisciplinary tumor board meetings.

### Tools, Equipment, Technology or Techniques Used
React, TailwindCSS, TypeScript

### Special Achievements
Integrated Key Image Gallery into the viewer interface with instant view restoration capabilities.

---

## DAILY ACTIVITY JOURNAL — Day 41

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 2 Item 8: Structured Findings Block. Generating clean, copy-pasteable quantitative findings for clinical dictation systems.

### Tasks Carried Out Today
• Developed `frontend/src/lib/structuredFindings.ts` and `components/results/TumorBurdenPanel.tsx`.
• Extracted automated measurements: WT/TC/ET volumes (cm³), maximal 3D diameter (mm), bidimensional product (mm²), and scanner-space centroid.
• Formatted structured text block opening with strict disclaimer line.

### Key Learnings/Observations
• Crucial constraint: numbers and units ONLY. Absolutely NO auto-generated clinical impressions, assessments, or diagnoses.
• Generating pseudo-radiological prose creates severe medical liability; clinicians only want formatted quantitative facts to dictate.

### Tools, Equipment, Technology or Techniques Used
TypeScript, React, Clipboard API

### Special Achievements
Implemented one-click copyable Structured Findings block conforming strictly to non-interpretive clinical reporting rules.

---

## DAILY ACTIVITY JOURNAL — Day 42

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Measurements CSV and Segmentation NIfTI Export. Completing research export routes (P0-6).

### Tasks Carried Out Today
• Built CSV serialization in `backend/app/services/export_service.py` exporting all subregion metrics, diameters, and ratios.
• Added `GET /api/v1/results/{id}/export/csv` endpoint with proper `Content-Disposition` headers.
• Added `GET /api/v1/results/{id}/export/mask` streaming the raw predicted segmentation `.nii.gz` file.

### Key Learnings/Observations
• Researchers require raw volumetric masks and tabular metrics for secondary statistical modeling and external validation.
• Proper streaming responses (`StreamingResponse`) prevent loading entire multi-megabyte NIfTI files into backend RAM.

### Tools, Equipment, Technology or Techniques Used
FastAPI, Python, CSV, Starlette

### Special Achievements
Shipped CSV and NIfTI export endpoints with integration tests verifying file streaming and content formatting.

---

## DAILY ACTIVITY JOURNAL — Day 43

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 2 Item 6: Server-Assembled PDF Report Architecture. Moving away from fragile browser `window.print()`.

### Tasks Carried Out Today
• Analyzed why `window.print()` fails: inconsistent browser page breaks, printer margins, and missing canvas graphics.
• Designed hybrid PDF generation pipeline: browser captures rendered slice canvases as PNGs; server assembles them with database metrics.
• Avoided heavy Cairo/Pango dependencies by utilizing lightweight ReportLab document assembly.

### Key Learnings/Observations
• Rendering slices server-side would require duplicating the entire WebGL/canvas affine rendering pipeline in Python, risking display drift.
• Letting the browser render what the user sees, and the server assemble the document, guarantees 100% visual fidelity.

### Tools, Equipment, Technology or Techniques Used
ReportLab, Python, PyPDF, TypeScript

### Special Achievements
Prototyped ReportLab document layout containing header branding, patient/case metadata table, and metrics summary.

---

## DAILY ACTIVITY JOURNAL — Day 44

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
ReportLab PDF Assembly & Provenance Stamping. Assembling the multi-page clinical report PDF.

### Tasks Carried Out Today
• Implemented `POST /api/v1/results/{id}/report.pdf` in `services/export_service.py`.
• Assembled 9 report sections: Clinical Context, Input Similarity, Volumetrics, Diameters, Calibration Readout, Key Slices, and Provenance.
• Enforced watermark stamping: every single page receives the non-clinical-use disclaimer and checkpoint SHA.

### Key Learnings/Observations
• If a model verdict is 'synthetic' or 'unverified', that label must be prominently stamped on every page, not just the cover sheet.
• Tabular layouts must use exact column width constraints to prevent table overflowing across page margins.

### Tools, Equipment, Technology or Techniques Used
ReportLab, Python, FastAPI

### Special Achievements
Delivered fully automated server-assembled PDF report endpoint generating polished, publication-ready summary documents.

---

## DAILY ACTIVITY JOURNAL — Day 45

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Sprint 3 Review & Halfway Milestone. Completed Tier 1 reading view, 2x2 grid, key-image capture, structured findings, and PDF export.

### Tasks Carried Out Today
• Conducted mid-term project evaluation and live system demonstration with technical mentors.
• Verified that all new features pass CI/CD linting, type-checking, and test suites.
• Planned Phase 4: Client-side NIfTI writer and in-viewer contour editing.

### Key Learnings/Observations
• Reflected on the rapid progress: 45 days completed, establishing a robust clinical reading interface.
• Emphasized that upcoming contour editing requires extreme precision in binary file serialization.

### Tools, Equipment, Technology or Techniques Used
Git, GitHub Actions, Pytest, Jest, TypeScript

### Special Achievements
Successfully completed Midterm Milestone defense with commendation on adherence to epistemic honesty principles.

---

## DAILY ACTIVITY JOURNAL — Day 46

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 3 Item 9: Client-Side NIfTI Writer Architecture. Radiologists will not use an AI tool if they cannot edit the contour; editing requires saving NIfTI files in the browser.

### Tasks Carried Out Today
• Studied NIfTI-1 binary file specification: 348-byte header structure, little-endian binary layout, and data offset rules.
• Researched binary array serialization in JavaScript using `ArrayBuffer`, `DataView`, and `Uint8Array`.
• Formulated strategy for copying original NIfTI header bytes while updating payload voxels.

### Key Learnings/Observations
• Rebuilding a NIfTI header from scratch risks dropping critical qform/sform quaternion fields, causing geometry mismatch on the backend.
• Copying the parsed header bytes intact and merely writing updated voxel bytes guarantees 100% geometric round-trip fidelity.

### Tools, Equipment, Technology or Techniques Used
JavaScript Binary APIs, NIfTI-1 Spec, pako (gzip), TypeScript

### Special Achievements
Drafted binary layout specification for client-side NIfTI-1 file generation matching backend validation contracts.

---

## DAILY ACTIVITY JOURNAL — Day 47

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Implementing `frontend/src/lib/niftiWriter.ts`. Writing uncompressed binary NIfTI buffers directly in the browser.

### Tasks Carried Out Today
• Implemented `writeNiftiBuffer()` in `niftiWriter.ts`.
• Cloned original 348-byte header: preserved `pixdim`, qform, sform, quaternions, `scl_slope`, and `scl_inter`.
• Serialized uint8 voxel array representing the edited label mask into the binary payload.

### Key Learnings/Observations
• Ensured strict label encoding: only valid BraTS wire labels `{0, 1, 2, 4}` are permitted; label 3 is explicitly rejected.
• Endianness must be handled explicitly; modern browsers run little-endian, matching x86/ARM server architectures.

### Tools, Equipment, Technology or Techniques Used
TypeScript, ArrayBuffer, DataView, Jest

### Special Achievements
Built core uncompressed NIfTI writer module and verified binary structure using mock array data.

---

## DAILY ACTIVITY JOURNAL — Day 48

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Pako Gzip Compression and Backend Validation Round-Trip. Compressing `.nii` to `.nii.gz` in the browser.

### Tasks Carried Out Today
• Integrated `pako.gzip()` into `niftiWriter.ts` for browser-based gzip compression.
• Wrote end-to-end integration test: parse raw NIfTI -> write via `niftiWriter` -> upload to `PUT /api/v1/results/{id}/correction`.
• Verified that backend `SimpleITK` and `Nibabel` accept the generated `.nii.gz` without a single byte mismatch.

### Key Learnings/Observations
• Gzip compression reduces a 9 MB uncompressed mask volume to ~150 KB, slashing network transfer latency during mask saves.
• Backend validation enforces that shape, affine matrix, and spacing must match the base image byte-for-byte.

### Tools, Equipment, Technology or Techniques Used
pako, TypeScript, Python, Nibabel, SimpleITK

### Special Achievements
Achieved flawless binary round-trip: browser-generated `.nii.gz` passed all backend SimpleITK geometry checks.

---

## DAILY ACTIVITY JOURNAL — Day 49

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 3 Item 10: In-Viewer Brush and Eraser Architecture. Radiologists need interactive slice contouring tools on the 2D plane.

### Tasks Carried Out Today
• Designed contour editing architecture in `frontend/src/components/viewer/ContourEditor.tsx`.
• Created dedicated `maskEdit.ts` managing a working copy of the 3D uint8 label volume.
• Enforced clinical safety invariant: the raw AI model output is NEVER overwritten; edits are saved as a separate `working_copy`.

### Key Learnings/Observations
• Mutating model predictions directly destroys provenance and renders clinical audit trails invalid.
• Preserving both raw model masks and human-corrected masks side-by-side allows objective measurement of human-AI concordance.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, Canvas API

### Special Achievements
Designed state machine and memory management for interactive 3D volumetric mask editing.

---

## DAILY ACTIVITY JOURNAL — Day 50

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Canvas Paint Brush Tool Implementation. Painting closed disks of labels on the active display slice.

### Tasks Carried Out Today
• Implemented pointer event handlers in `ContourEditor.tsx` (pointerdown, pointermove, pointerup).
• Implemented closed-disk rasterization algorithm painting active label (1, 2, or 4) on the active slice.
• Scaled brush radius by physical in-plane voxel spacing to guarantee consistent millimeter brush size regardless of zoom.

### Key Learnings/Observations
• Drawing in voxel space requires transforming mouse canvas coordinates through the inverse pan/zoom matrix.
• Continuous pointer movement requires Bresenham line interpolation between events to prevent gaps during fast mouse strokes.

### Tools, Equipment, Technology or Techniques Used
TypeScript, Canvas 2D, Bresenham algorithm, Linear Algebra

### Special Achievements
Delivered smooth, lag-free 2D brush painting tool with millimeter-calibrated brush sizing.

---

## DAILY ACTIVITY JOURNAL — Day 51

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Canvas Eraser Tool and Label Selection. Selectively clearing misclassified tumor borders.

### Tasks Carried Out Today
• Added eraser tool to `ContourEditor.tsx` resetting selected label voxels back to background (0).
• Added label selector allowing clinicians to target specific sub-regions: Necrotic Core (1), Edema (2), or Enhancing Tumor (4).
• Ensured the eraser only clears the currently targeted label, leaving adjacent sub-regions intact.

### Key Learnings/Observations
• Precise sub-compartment erasing is essential when fine-tuning the delicate boundary between enhancing rim and central necrosis.
• Clear color coding (Red = NCR, Yellow = ED, Cyan = ET) prevents operator confusion.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, CSS

### Special Achievements
Implemented selective sub-region eraser tool with intuitive keyboard shortcuts for rapid label switching.

---

## DAILY ACTIVITY JOURNAL — Day 52

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Undo / Redo Gesture Stack. Radiologists need reliable undo capability to correct accidental brush strokes.

### Tasks Carried Out Today
• Implemented sparse delta-based Undo/Redo stack in `frontend/src/lib/maskEdit.ts`.
• Recorded single pointer gestures as arrays of changed voxel indices with previous and new label values.
• Capped undo history at 50 gestures to prevent browser memory exhaustion.

### Key Learnings/Observations
• Storing full 9MB volume snapshots on every stroke would crash browser memory within 10 strokes; storing sparse delta tuples consumes under 10 KB per gesture.
• Empty strokes (changing zero voxels) are discarded immediately to keep the stack clean.

### Tools, Equipment, Technology or Techniques Used
TypeScript, Data structures (Stacks)

### Special Achievements
Shipped lightweight, high-performance Undo/Redo history engine supporting up to 50 reversible gestures.

---

## DAILY ACTIVITY JOURNAL — Day 53

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Slice-to-Slice Contour Duplication. Copying contours across contiguous slices without reckless interpolation.

### Tasks Carried Out Today
• Implemented 'Copy to Previous Slice' and 'Copy to Next Slice' utility buttons in `ContourEditor.tsx`.
• Duplicated 2D slice mask buffer onto adjacent slice index along the active anatomical plane.
• Explicitly omitted automatic 3D shape interpolation.

### Key Learnings/Observations
• Automatic interpolation makes dangerous assumptions about non-visualized anatomy between slices; slice-to-slice copying keeps the radiologist in explicit control.
• Radiologists frequently copy contours across thin 1mm slices and make minor brush adjustments.

### Tools, Equipment, Technology or Techniques Used
TypeScript, ArrayBuffer operations

### Special Achievements
Delivered slice-to-slice contour propagation feature speeding up manual volumetric correction by 3x.

---

## DAILY ACTIVITY JOURNAL — Day 54

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Backend Correction Endpoint Integration. Saving edited masks and recomputing measurements.

### Tasks Carried Out Today
• Wired frontend save button to `PUT /api/v1/results/{id}/correction`.
• Serialized working mask using `niftiWriter.ts`, compressed via `pako`, and dispatched multipart form request.
• Verified that backend receives file, stores `corrected_mask.nii.gz`, records base mask SHA-256, and recomputes measurements.

### Key Learnings/Observations
• Critical rule: Human edits trigger recomputation of volumetric measurements ONLY. Model WHO Grade and Tumor Type predictions are NEVER recomputed.
• Recomputing AI predictions from human edits would falsely attribute human decisions to the deep learning model.

### Tools, Equipment, Technology or Techniques Used
FastAPI, React, Fetch API, TypeScript, Python

### Special Achievements
Completed end-to-end contour correction workflow: in-browser paint -> client NIfTI write -> server persistence and measurement update.

---

## DAILY ACTIVITY JOURNAL — Day 55

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Side-by-Side Model vs Corrected Measurements Display. Comparing original AI metrics against human-corrected values.

### Tasks Carried Out Today
• Updated `TumorBurdenPanel.tsx` to render two comparison columns: 'Model Prediction' vs 'Human Correction'.
• Highlighted delta changes: volume differences (cm³), diameter shifts, and ratio changes.
• Displayed editor disclaimer: 'Measurements updated from human-edited mask; WHO grade and tumor type remain original model output'.

### Key Learnings/Observations
• Transparently displaying both original and corrected metrics allows clinicians to quantify AI segmentation over/under-estimation.
• Reinforces the role of AI as an editable assistant rather than an infallible authority.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, TailwindCSS

### Special Achievements
Shipped comparative measurement view showcasing original AI outputs beside human-verified corrections.

---

## DAILY ACTIVITY JOURNAL — Day 56

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 4 Item 11: Non-Enhancing / T2-FLAIR Measurable Disease. High-grade gliomas are not contrast-enhancement alone; non-enhancing infiltrative disease must be tracked.

### Tasks Carried Out Today
• Updated `backend/app/services/measurement_service.py` to calculate `measurements.non_enhancing` (`NE`).
• Defined `NE` as the union of label 1 (NCR) and label 2 (edema), excluding label 4.
• Computed non-enhancing volume, 3D maximal diameter, and bidimensional product.

### Key Learnings/Observations
• T2/FLAIR hyperintensity includes non-enhancing infiltrative tumor, vasogenic edema, radiation injury, and gliosis.
• Non-enhancing disease must be reported distinctly and never lumped into enhancing tumor core.

### Tools, Equipment, Technology or Techniques Used
Python, NumPy, Pydantic, pytest

### Special Achievements
Implemented non-enhancing disease measurement module conforming to modern neuro-oncology guidelines.

---

## DAILY ACTIVITY JOURNAL — Day 57

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Subject Entity & Longitudinal Data Model (P1-1). Transforming single-study inference into patient-centric longitudinal care.

### Tasks Carried Out Today
• Extended database schema in `backend/app/db/models.py` with `SubjectRecord`.
• Added foreign key `subject_id`, `study_date`, and `timepoint_ordinal` (e.g. Baseline, Follow-up 1, Follow-up 2) to `CaseRecord`.
• Updated migration scripts and API endpoints for subject creation and case assignment.

### Key Learnings/Observations
• Neuro-oncology is fundamentally longitudinal: clinicians do not ask 'what is the tumor volume?', they ask 'did it grow compared to prior scans?'.
• Linking multiple temporal studies under a persistent subject ID is the foundational unlock for response assessment.

### Tools, Equipment, Technology or Techniques Used
SQLAlchemy, SQLite, Alembic, Python

### Special Achievements
Successfully established relational Subject-Case schema enabling longitudinal tracking across multi-date MRI studies.

---

## DAILY ACTIVITY JOURNAL — Day 58

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
P1-2: Longitudinal Volume Panel. Visualizing tumor trajectory across multiple MRI timepoints.

### Tasks Carried Out Today
• Developed `frontend/src/components/longitudinal/TimelinePanel.tsx`.
• Rendered chronological table tracking WT, TC, and ET volumes across sequential study dates.
• Computed absolute volume change (Δ cm³) and percentage growth rates between consecutive scans.

### Key Learnings/Observations
• Kept display as a clean structured table rather than misleading curve plots: clinical series typically consist of only 2 to 4 scans.
• Explicitly declared: 'Volume changes computed across un-registered scans; spatial co-registration not performed'.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, TailwindCSS, date-fns

### Special Achievements
Delivered Longitudinal Volume Panel showing multi-study tumor volume evolution and percentage growth deltas.

---

## DAILY ACTIVITY JOURNAL — Day 59

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
P1-3: Prior / Current Side-by-Side Comparative Viewer. Comparing historical MRI scans directly against the latest study.

### Tasks Carried Out Today
• Built comparative dual-study viewer mode in `frontend/src/pages/ViewerPage.tsx`.
• Rendered prior scan in Left Pane and current scan in Right Pane with linked slice scrolling.
• Linked crosshairs using normalized anatomical coordinates.

### Key Learnings/Observations
• Side-by-side comparison allows immediate visual confirmation of subtle nodular recurrence along resection margins.
• Normalizing coordinate linking handles minor differences in volume matrix dimensions between scan dates.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, Canvas 2D

### Special Achievements
Shipped Prior vs Current dual-viewer mode with synchronized slice scrubbing for longitudinal review.

---

## DAILY ACTIVITY JOURNAL — Day 60

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Sprint 4 Review & Clinical Milestone. Completed client-side NIfTI writer, brush/eraser contour editor, non-enhancing disease, and longitudinal panel.

### Tasks Carried Out Today
• Conducted comprehensive walkthrough of the mask editing and longitudinal tracking features.
• Verified that all NIfTI write operations maintain byte-level geometry standards.
• Code review passed with zero blockers; preparations set for oncology RANO calculators.

### Key Learnings/Observations
• Validated that human-in-the-loop editing combined with longitudinal tracking transforms the tool into a genuine clinical assistant.
• Ready to tackle formal RANO response assessment logic.

### Tools, Equipment, Technology or Techniques Used
Git, Pytest, React Testing Library, Markdown

### Special Achievements
Milestone 4 approved: successfully completed interactive contour editing and longitudinal patient data models.

---

## DAILY ACTIVITY JOURNAL — Day 61

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 4 Item 12: RANO 2010 (High-Grade Glioma) Response Calculator. Implementing formal neuro-oncology response criteria.

### Tasks Carried Out Today
• Implemented RANO 2010 response criteria calculator in `backend/app/services/rano.py`.
• Evaluated bidimensional product changes: Complete Response (CR = 100% disappearance), Partial Response (PR = ≥50% decrease from baseline), Progressive Disease (PD = ≥25% increase from nadir), Stable Disease (SD).
• Factored in clinician-entered covariates: corticosteroid dose, clinical neurological status, and new lesion flags.

### Key Learnings/Observations
• Vital distinction: RANO is a CALCULATOR over clinician-entered and mask-derived facts, NOT an AI prediction.
• Response assessment requires two distinct reference points: PR is measured from baseline; PD is measured from nadir (smallest recorded scan).

### Tools, Equipment, Technology or Techniques Used
Python, Pydantic, pytest

### Special Achievements
Delivered verified RANO 2010 response assessment engine with comprehensive unit tests for CR, PR, SD, and PD categories.

---

## DAILY ACTIVITY JOURNAL — Day 62

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
RANO 2.0 (2023) Guidelines Implementation. Modernizing response criteria to match current clinical oncology trials.

### Tasks Carried Out Today
• Extended `backend/app/services/rano.py` with `assess_series_rano_2()` based on Wen et al., JCO 2023.
• Implemented revised baseline definitions: post-radiotherapy scan serves as true baseline for newly diagnosed glioblastoma.
• Implemented the 12-week post-radiotherapy pseudoprogression confirmation rule.

### Key Learnings/Observations
• Scans within 12 weeks of completing chemoradiotherapy often show false progression (pseudoprogression) due to radiation-induced inflammation.
• RANO 2.0 designates progression within 12 weeks as 'provisional' until confirmed by a follow-up scan showing sustained growth.

### Tools, Equipment, Technology or Techniques Used
Python, Pydantic, pytest

### Special Achievements
Implemented RANO 2.0 (2023) criteria ruleset handling post-RT baselines and 12-week pseudoprogression windows.

---

## DAILY ACTIVITY JOURNAL — Day 63

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 4 Item 13: RANO-LGG (2011) for Low-Grade Glioma. Extending response assessment to Grade 2-3 diffuse gliomas.

### Tasks Carried Out Today
• Implemented RANO-LGG (2011) calculator in `backend/app/services/rano.py` following van den Bent et al., Lancet Oncol 2011.
• Based assessment on reader-entered T2/FLAIR bidimensional products rather than contrast enhancement.
• Added Minor Response (MR = ≥25% and <50% reduction) and strict 4-week sustained response confirmation checks.

### Key Learnings/Observations
• Low-grade gliomas typically do not enhance; assessing them on contrast-enhancement yields completely false 'Complete Response' ratings.
• The criteria version must be explicitly selected by the treating oncologist, never auto-inferred from model grade groups.

### Tools, Equipment, Technology or Techniques Used
Python, pytest, Pydantic

### Special Achievements
Shipped RANO-LGG calculator providing dedicated response assessment pathways for non-enhancing low-grade glioma cohorts.

---

## DAILY ACTIVITY JOURNAL — Day 64

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Frontend RANO Response Assessment Panel. Creating the clinical input interface for treatment assessment.

### Tasks Carried Out Today
• Built `frontend/src/components/longitudinal/RanoPanel.tsx`.
• Created clinician input form: steroid dose (dexamethasone mg/day), clinical neurological status (stable/improved/worse), and new lesion presence.
• Displayed side-by-side RANO 2010 vs RANO 2.0 results when criteria versions disagree.

### Key Learnings/Observations
• When RANO 2010 and RANO 2.0 produce differing categories, the interface must display both transparently rather than arbitrarily choosing one.
• Clear attribution ensures every clinical decision remains under physician oversight.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, TailwindCSS, Lucide Icons

### Special Achievements
Integrated RANO assessment panel into subject longitudinal view, enabling interactive response categorization.

---

## DAILY ACTIVITY JOURNAL — Day 65

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Treatment Timeline Integration (P1-5). Merging surgical, radiation, and chemotherapy milestones onto the imaging timeline.

### Tasks Carried Out Today
• Created `TreatmentRecord` schema in `backend/app/db/models.py`.
• Recorded clinical treatment milestones: surgery dates, radiotherapy start/end and total Gray (Gy) dose, and Temozolomide (TMZ) cycles.
• Rendered chronological treatment badges alongside MRI study timepoints in `TimelinePanel.tsx`.

### Key Learnings/Observations
• Without knowing radiotherapy end dates, clinicians cannot apply the 12-week RANO 2.0 pseudoprogression window.
• Correlating steroid dosage changes with tumor size changes is crucial: steroid reduction can reveal previously masked edema.

### Tools, Equipment, Technology or Techniques Used
SQLAlchemy, React, TypeScript, date-fns

### Special Achievements
Integrated treatment history timeline directly into the longitudinal imaging view for synchronized clinical context.

---

## DAILY ACTIVITY JOURNAL — Day 66

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Pathology and Molecular Record (P2). Incorporating WHO CNS 2021 molecular diagnostic markers into the patient profile.

### Tasks Carried Out Today
• Created `PathologyRecord` schema in `backend/app/db/models.py` and `services/pathology.py`.
• Added molecular marker fields: IDH1/2 mutation status, 1p/19q codeletion, MGMT promoter methylation, ATRX mutation, TERT promoter mutation, EGFR amplification, CDKN2A/B homozygous deletion, H3K27M, and Ki-67 labeling index.
• Built user entry interface in `frontend/src/components/pathology/PathologyPanel.tsx`.

### Key Learnings/Observations
• Under WHO 2021 criteria, diffuse gliomas are classified molecularly: an IDH-mutant astrocytoma with CDKN2A/B deletion is classified as CNS WHO Grade 4 even if histologically low-grade.
• The AI model is image-only; molecular markers must be physician-entered and never hallucinated.

### Tools, Equipment, Technology or Techniques Used
FastAPI, SQLAlchemy, React, TypeScript

### Special Achievements
Shipped Pathology & Molecular Record database schema and clinical data entry form.

---

## DAILY ACTIVITY JOURNAL — Day 67

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Model-vs-Pathology Reconciliation Engine. Flagging discordance between image-based AI predictions and gold-standard molecular pathology.

### Tasks Carried Out Today
• Developed reconciliation engine in `backend/app/services/pathology.py`.
• Compared model predicted WHO grade group (4 vs 2-3) against entered integrated pathology diagnosis.
• Generated reconciliation alert: 'Model predicted Grade 4 based on imaging, but pathology confirms IDH-mutant Grade 2 Astrocytoma; molecular pathology takes precedence'.

### Key Learnings/Observations
• Reconciliation must always act as a comparison, NEVER as an automatic model re-training or auto-correction.
• Highlighting discrepancies helps clinicians identify cases with unusual imaging phenotypes or sampling limitations in stereotactic biopsies.

### Tools, Equipment, Technology or Techniques Used
Python, Pydantic, pytest

### Special Achievements
Delivered Model-vs-Pathology reconciliation service alerting clinicians to genomic-radiomic discrepancies.

---

## DAILY ACTIVITY JOURNAL — Day 68

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 4 Item 14: Demographic and Clinical Context Record. Recording essential patient variables without confounding deep learning inputs.

### Tasks Carried Out Today
• Created `ClinicalContextRecord` in `backend/app/db/models.py`.
• Added fields: patient age in years (0-130), biological sex, Karnofsky Performance Scale (KPS: 0-100 in steps of 10), presenting symptoms, and baseline dexamethasone dose.
• Displayed context variables on the subject dashboard with disclaimer: 'Demographic variables recorded for clinician context; not input to neural network models'.

### Key Learnings/Observations
• Patient age and KPS performance score are among the strongest independent clinical prognosticators in neuro-oncology.
• Recording these variables on the case without feeding them into the image models preserves model epistemics while supporting clinical decision-making.

### Tools, Equipment, Technology or Techniques Used
SQLAlchemy, Pydantic, React, TypeScript

### Special Achievements
Shipped demographic and clinical context module with strict segregation from neural inference pipelines.

---

## DAILY ACTIVITY JOURNAL — Day 69

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Extent of Resection (EOR) Module. Calculating surgical resection completeness from pre-op and early post-op scans.

### Tasks Carried Out Today
• Implemented EOR calculation in `backend/app/services/resection_service.py`.
• Computed pre-operative tumor volume, post-operative residual tumor volume, and percentage resection: `((V_pre - V_post) / V_pre) * 100%`.
• Added 72-hour surgical scan validation flag: early post-op MRI must be acquired within 72 hours of surgery to avoid surgically-induced reactive enhancement.

### Key Learnings/Observations
• Scans acquired beyond 72 hours post-surgery exhibit intense benign granulation tissue enhancement that mimics residual tumor.
• We intentionally avoid rigid GTR (Gross Total Resection) vs STR cutoffs, reporting exact continuous cubic centimeter residual volumes instead.

### Tools, Equipment, Technology or Techniques Used
Python, Pydantic, pytest

### Special Achievements
Delivered Extent of Resection service with automated 72-hour post-operative acquisition window validation.

---

## DAILY ACTIVITY JOURNAL — Day 70

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 4 Item 15: Reference-Sequence Viewing (ADC, rCBV, MRS Maps). Supporting advanced physiological MRI maps without violating the 4-modality input contract.

### Tasks Carried Out Today
• Added `ReferenceVolumeRecord` supporting optional secondary volumes: Apparent Diffusion Coefficient (ADC), relative Cerebral Blood Volume (rCBV), and 3D Magnetic Resonance Spectroscopy (MRS) maps.
• Updated `ViewerPage.tsx` 2x2 grid to permit loading a reference volume into any chosen pane.
• Added strict isolation: reference volumes are NEVER passed to segmentation, grading, or input-similarity models.

### Key Learnings/Observations
• Distinguishing tumor recurrence from radiation necrosis is impossible on standard T1ce/FLAIR alone; perfusion (rCBV) and diffusion (ADC) are clinically essential.
• Viewing these maps in the grid provides immense clinical utility while keeping core AI inference strictly within its validated 4-sequence scope.

### Tools, Equipment, Technology or Techniques Used
React, TypeScript, FastAPI, SimpleITK

### Special Achievements
Integrated reference sequence viewing (ADC, rCBV, MRS) into the multi-sequence reading grid with verified inference exclusion.

---

## DAILY ACTIVITY JOURNAL — Day 71

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 2 Item 7: Multidisciplinary Tumor Board (MDT) Packet Architecture. Assembling a single comprehensive document for weekly clinical review.

### Tasks Carried Out Today
• Designed MDT Tumor Board Packet structure in `backend/app/services/tumor_board_service.py`.
• Combined key elements: de-identified patient summary, key slice captures, longitudinal volume table, RANO response category, pathology record, and EOR figures.
• Implemented de-identification enforcement: packet generation forces de-identification profile `packet-v1` on by default.

### Key Learnings/Observations
• Tumor board meetings require concise, high-density visual and quantitative summaries without navigating multiple software screens.
• De-identification must be mandatory and tamper-proof when exporting data for group projection or collaborative review.

### Tools, Equipment, Technology or Techniques Used
ReportLab, Python, FastAPI

### Special Achievements
Architected Tumor Board Packet PDF assembly service synthesizing multi-disciplinary clinical data streams.

---

## DAILY ACTIVITY JOURNAL — Day 72

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Generating and Formatting the Tumor Board Packet PDF. Delivering the finalized MDT clinical dossier.

### Tasks Carried Out Today
• Implemented `POST /api/v1/cases/{id}/tumor-board-packet.pdf`.
• Formatted compact visual layout: 2x2 key slice grid, longitudinal volume trends table, treatment timeline summary, and molecular status callouts.
• Stamped footer with profile metadata: `De-identification Profile: packet-v1 | Research prototype, not a medical device`.

### Key Learnings/Observations
• Vector tables and clean typography ensure projected slides remain legible across lecture halls and conferencing screens.
• Strict document size constraints (< 5MB) allow effortless distribution via hospital email and archive networks.

### Tools, Equipment, Technology or Techniques Used
ReportLab, Python, FastAPI, PyPDF

### Special Achievements
Shipped automated Multidisciplinary Tumor Board Packet PDF generator with one-click export from the frontend.

---

## DAILY ACTIVITY JOURNAL — Day 73

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 5 Item 17: De-Identification on Ingest. Scrubbing sensitive metadata at the application boundary.

### Tasks Carried Out Today
• Developed `backend/app/services/ingest_deidentify.py`.
• Implemented profile `ingest-nifti-v1`: cleared NIfTI-1 and NIfTI-2 text fields (`descrip`, `aux_file`), stripped binary extension payloads, and purged gzip filenames.
• Preserved voxel array bytes, dimensions, affine matrix, and orientation completely intact.

### Key Learnings/Observations
• De-identification is NOT anonymization: we remove direct identifiers while preserving spatial geometry required for research.
• Checking extensions and gzip internal headers prevents accidental leakage of patient names or hospital workstation IDs.

### Tools, Equipment, Technology or Techniques Used
Nibabel, Python, pytest

### Special Achievements
Implemented and validated NIfTI ingest de-identification pipeline with 100% test pass on raw binary metadata scrubbing.

---

## DAILY ACTIVITY JOURNAL — Day 74

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 5 Item 16: Role-Based Access Control (RBAC) Architecture. Hospital environments require defined privileges and strict ownership boundaries.

### Tasks Carried Out Today
• Extended authentication models in `backend/app/auth/models.py` and `auth/roles.py`.
• Defined 5 distinct system roles: `admin`, `radiologist`, `oncologist`, `researcher`, and `auditor`.
• Implemented role-checking decorators in FastAPI routes (`@require_role`) while strictly preserving owner-scoped isolation.

### Key Learnings/Observations
• Roles must layer on top of owner isolation, NEVER weaken it: an oncologist cannot view another user's cases unless explicitly shared.
• Auditors receive read-only access to audit logs and activity histories with zero edit permissions.

### Tools, Equipment, Technology or Techniques Used
FastAPI, Python, Pydantic, OAuth2 / JWT

### Special Achievements
Delivered 5-role RBAC authorization framework with comprehensive route permission unit tests.

---

## DAILY ACTIVITY JOURNAL — Day 75

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Cryptographic Audit Trail with SHA-256 Hash Chaining. Ensuring tamper-evident traceability across all clinical actions.

### Tasks Carried Out Today
• Implemented `backend/app/services/audit_chain.py` and updated `services/activity.py`.
• Structured append-only audit log: each activity record stores timestamp, actor ID, action type, case ID, payload hash, and previous record's SHA-256 hash.
• Added read-event logging (`case.view`, `report.view`) that cannot be disabled by users.

### Key Learnings/Observations
• Cryptographic hash chaining ensures that if an intruder modifies or deletes a historical audit log entry, the subsequent hash chain breaks immediately.
• Tamper-evidence provides operational integrity essential for clinical trial audits and research governance.

### Tools, Equipment, Technology or Techniques Used
Python (hashlib), SQLAlchemy, SQLite, pytest

### Special Achievements
Implemented SHA-256 tamper-evident cryptographic audit chain and created the dedicated frontend Audit Trail viewer.

---

## DAILY ACTIVITY JOURNAL — Day 76

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 5 Item 18: Scheduled Retention Sweep. Preventing permanent accumulation of sensitive patient imaging files on ephemeral storage.

### Tasks Carried Out Today
• Developed `backend/app/services/retention.py`.
• Implemented background sweep task executing `delete_case` for cases exceeding `RETENTION_WINDOW_DAYS`.
• Enforced concurrency guards: cases currently `QUEUED` or `RUNNING` return HTTP 409 Conflict and are protected from deletion.

### Key Learnings/Observations
• Deletion must commit database records first before deleting physical files on disk; an orphaned file on disk is preferable to a dangling database foreign key.
• Retention policies are essential correctness and compliance requirements for cloud deployments like Hugging Face Spaces.

### Tools, Equipment, Technology or Techniques Used
Python (asyncio), SQLAlchemy, FastAPI Lifespan

### Special Achievements
Shipped automated scheduled retention sweep engine with 409 active-job protection locks.

---

## DAILY ACTIVITY JOURNAL — Day 77

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 6 Item 19: Database Migration from SQLite to PostgreSQL. Upgrading from single-user embedded database to multi-user enterprise backend.

### Tasks Carried Out Today
• Configured PostgreSQL container and updated database connection engine in `backend/app/db/session.py`.
• Developed database migration script `backend/app/db/sqlite_to_postgres.py`.
• Validated data type compatibility: mapped SQLite datetimes, JSON blobs, and auto-increment sequences to native PostgreSQL types.

### Key Learnings/Observations
• PostgreSQL supports multi-replica concurrent access and native transaction advisory locks (`pg_advisory_xact_lock`).
• Retaining SQLite compatibility for single-process testing ensures lightweight local development without Docker overhead.

### Tools, Equipment, Technology or Techniques Used
PostgreSQL, SQLAlchemy, Alembic, Docker, Python

### Special Achievements
Successfully executed SQLite to PostgreSQL database migration with zero data loss and verified relational constraints.

---

## DAILY ACTIVITY JOURNAL — Day 78

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
External Task Queue Architecture with Redis Streams. Scaling background inference workloads across separate worker processes.

### Tasks Carried Out Today
• Designed task broker in `backend/app/services/broker.py` utilizing Redis Streams.
• Implemented transactional Outbox Pattern: job status row and outbox record commit together in PostgreSQL; publisher relays jobs to Redis.
• Built standalone inference worker process: `python -m app.worker`.

### Key Learnings/Observations
• The Outbox Pattern guarantees at-least-once task delivery without distributed two-phase commits.
• Decoupling FastAPI API web replicas from GPU-heavy inference workers prevents web request timeouts during intensive 3D model inference.

### Tools, Equipment, Technology or Techniques Used
Redis Streams, PostgreSQL, Python, Asyncio

### Special Achievements
Implemented Redis Streams task queue and worker daemon utilizing the transactional Outbox Pattern.

---

## DAILY ACTIVITY JOURNAL — Day 79

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
GPU Lease Management and Single-Accelerator Concurrency. Preventing out-of-memory (OOM) GPU crashes from concurrent volumetric jobs.

### Tasks Carried Out Today
• Implemented GPU lease coordination in `backend/app/services/leases.py`.
• Enforced maximum single active GPU lease (concurrency limit = 1) across all worker instances.
• Configured worker startup lifecycle: API processes do not load neural weights; only the active leased worker loads PyTorch models into CUDA VRAM.

### Key Learnings/Observations
• Running two simultaneous 3D U-Net sliding window inferences on a single 16GB GPU triggers an unrecoverable CUDA Out-of-Memory crash.
• Explicit database-backed lease locking bounds concurrency safely to available hardware capacity.

### Tools, Equipment, Technology or Techniques Used
PyTorch, CUDA, PostgreSQL, Python

### Special Achievements
Delivered GPU lease management preventing concurrent VRAM oversubscription and eliminating CUDA OOM risks.

---

## DAILY ACTIVITY JOURNAL — Day 80

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Worker Crash Recovery and Interrupted Job Handling. Guaranteeing that unexpected server restarts do not leave jobs stranded in limbo.

### Tasks Carried Out Today
• Developed `backend/app/services/job_recovery.py`.
• Implemented periodic 15-second sweep checking for stale `RUNNING` jobs with expired leases.
• Re-queued crashed jobs once; if interrupted a second time, marked job as `FAILED` with explicit error code `JOB_INTERRUPTED`.

### Key Learnings/Observations
• In distributed systems, worker processes can be killed by host spot restarts or container recycling at any moment.
• Automated job recovery cleans up orphaned output directories and alerts users honestly instead of spinning indefinitely.

### Tools, Equipment, Technology or Techniques Used
Python, Redis, PostgreSQL, pytest

### Special Achievements
Delivered automated job crash recovery system with automatic stale lease reclamation and failure logging.

---

## DAILY ACTIVITY JOURNAL — Day 81

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Tier 6 Item 20: DICOM Ingestion and Hospital Interoperability. Hospitals do not work with pre-packaged NIfTI files; clinical scans arrive as DICOM series.

### Tasks Carried Out Today
• Analyzed clinical DICOM ingestion pipeline in `backend/app/services/dicom/`.
• Implemented DICOM series grouping: clustering DICOM files by `SeriesInstanceUID` and identifying sequences via MR acquisition headers (`EchoTime`, `RepetitionTime`, `InversionTime`).
• Implemented DICOM de-identification profile `ingest-dicom-v1`: removing Protected Health Information (PHI) tags (PatientName, PatientID, InstitutionName).

### Key Learnings/Observations
• Clinical MRI series often contain hundreds of individual 2D DICOM slice files that must be sorted by physical spatial position (`ImagePositionPatient`).
• Relying on series description text strings is fragile; pulse sequence timing parameters provide robust modality classification.

### Tools, Equipment, Technology or Techniques Used
pydicom, Python, pytest

### Special Achievements
Built DICOM series clustering, header modality identification, and de-identification engine.

---

## DAILY ACTIVITY JOURNAL — Day 82

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
DICOM Volume Stacking, LPS Reorientation, and 1mm Resampling. Converting clinical DICOM series into standardized volumetric tensors.

### Tasks Carried Out Today
• Implemented DICOM-to-volumetric conversion using `SimpleITK` and `dcm2niix`.
• Sorted slices by spatial coordinate vectors along the slice normal.
• Reoriented volume arrays to standard LPS (Left-Posterior-Superior) anatomical coordinate space and resampled to 1.0mm isotropic voxels.

### Key Learnings/Observations
• Clinical scans frequently have thick 5mm slices or anisotropic spacing; feeding anisotropic voxels directly into a 1mm isotropic model yields garbage predictions.
• Resampling must use third-order B-spline interpolation for imaging volumes to prevent spatial staircasing artifacts.

### Tools, Equipment, Technology or Techniques Used
SimpleITK, dcm2niix, Python, NumPy

### Special Achievements
Delivered DICOM volumetric reconstruction pipeline with verified LPS reorientation and 1.0mm isotropic resampling.

---

## DAILY ACTIVITY JOURNAL — Day 83

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Atlas Registration and Skull-Stripping Integration Requirements. Examining the SRI24 registration and HD-BET dependencies.

### Tasks Carried Out Today
• Studied the clinical preprocessing gap documented in `docs/dicom_preprocessing_contract.md`.
• Evaluated HD-BET deep learning skull-stripping engine and ANTsPy/SRI24 deformable registration.
• Enforced strict contract gating: clinical DICOM studies that fail or skip registration are refused from inference eligibility with transparent status flags.

### Key Learnings/Observations
• BraTS models require brain-extracted, template-registered inputs; running inference on scans with skulls intact produces false segmentations along the meninges and scalp.
• Gating ineligible studies fail-closed protects clinicians from unvalidated predictions.

### Tools, Equipment, Technology or Techniques Used
HD-BET, ANTsPy, SimpleITK, Python

### Special Achievements
Implemented fail-closed provenance contract refusing inference on non-registered clinical DICOM inputs.

---

## DAILY ACTIVITY JOURNAL — Day 84

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
DICOMweb Integration: WADO-RS and QIDO-RS Clients. Connecting directly to hospital PACS and vendor-neutral archives (Orthanc / dcm4chee).

### Tasks Carried Out Today
• Developed DICOMweb client in `backend/app/services/dicomweb_client.py`.
• Implemented QIDO-RS (query studies by date, patient ID, modality) and WADO-RS (retrieve full DICOM study series via RESTful streams).
• Built frontend PACS query modal allowing clinicians to fetch studies directly from local PACS servers.

### Key Learnings/Observations
• DICOMweb replaces legacy C-STORE/C-FIND binary socket protocols with standard HTTP/JSON REST APIs.
• Streaming multipart DICOM payloads requires chunked buffer decoding to handle large 200MB imaging studies efficiently.

### Tools, Equipment, Technology or Techniques Used
HTTPX, DICOMweb, Python, React, TypeScript

### Special Achievements
Integrated WADO-RS / QIDO-RS DICOMweb client enabling direct retrieval from hospital PACS archives.

---

## DAILY ACTIVITY JOURNAL — Day 85

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
DICOM-SEG and RTSTRUCT Export Architecture (Tier 6 Item 21). Exporting AI segmentation contours back into hospital PACS and radiation treatment planning systems.

### Tasks Carried Out Today
• Studied DICOM-SEG (multi-frame binary segmentation) and RTSTRUCT (radiotherapy structure set polygon contours) standards.
• Developed `backend/app/services/export_dicom_service.py`.
• Implemented mask slicing and planar polygon contour extraction for RTSTRUCT ROI generation.

### Key Learnings/Observations
• Radiation oncologists require RTSTRUCT files to import tumor contours directly into treatment planning systems (e.g. Eclipse, RayStation).
• Polygon contours must be ordered counter-clockwise and closed precisely in patient coordinates.

### Tools, Equipment, Technology or Techniques Used
pydicom, rt-utils, SimpleITK, Python

### Special Achievements
Built initial DICOM-SEG and RTSTRUCT export generators for clinical PACS and radiotherapy planning integration.

---

## DAILY ACTIVITY JOURNAL — Day 86

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Healthcare Interoperability: HL7 v2 and FHIR DiagnosticReport (Item 22). Integrating with Hospital Information Systems (HIS) and Electronic Medical Records (EMR).

### Tasks Carried Out Today
• Developed HL7 v2 ORU^R01 observation report generator in `backend/app/services/hl7_service.py`.
• Implemented FHIR `DiagnosticReport` and `Observation` JSON resource serialization conforming to HL7 FHIR R4 specifications.
• Encoded tumor composite volumes, WHO grade probabilities, and RANO response categories into standardized LOINC and SNOMED-CT terminology.

### Key Learnings/Observations
• Standardized terminology codes (LOINC for lab/imaging observations, SNOMED-CT for neuro-oncology findings) are mandatory for EMR ingestion.
• FHIR JSON resources allow seamless modern web-hook integration with modern EHR systems like Epic and Cerner.

### Tools, Equipment, Technology or Techniques Used
HL7 FHIR R4, LOINC, SNOMED-CT, Python, Pydantic

### Special Achievements
Delivered FHIR DiagnosticReport and HL7 v2 messaging generators enabling enterprise hospital EMR interoperability.

---

## DAILY ACTIVITY JOURNAL — Day 87

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
End-to-End System Performance Profiling and Memory Optimization. Stress testing the complete application under production loads.

### Tasks Carried Out Today
• Executed full end-to-end load tests using Locust and Pytest.
• Profiled frontend memory consumption during prolonged 2x2 multi-sequence browsing, identifying and eliminating canvas buffer leaks.
• Benchmarked database query latencies across 10,000 mock case records with index optimizations on `subject_id` and `created_at`.

### Key Learnings/Observations
• Disposing unmounted HTML5 Canvas contexts and releasing WebGL texture buffers explicitly prevents progressive browser tab bloat.
• Adding composite database indexes on `(owner_id, created_at)` dropped worklist query latency from 320ms to 8ms.

### Tools, Equipment, Technology or Techniques Used
Locust, Chrome DevTools Profiler, PostgreSQL EXPLAIN ANALYZE, Pytest

### Special Achievements
Optimized database query performance by 40x and eliminated frontend memory leaks, ensuring stable 60 FPS operation.

---

## DAILY ACTIVITY JOURNAL — Day 88

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Comprehensive Test Suite Execution and CI/CD Pipeline Verification. Validating entire system regression coverage.

### Tasks Carried Out Today
• Executed full backend test suite: 148 unit, integration, and security tests passing green with 91% code coverage.
• Executed frontend test suite: 86 unit and component tests passing green with React Testing Library.
• Validated Docker container multi-stage build and dynamic Hugging Face Space startup routines.

### Key Learnings/Observations
• Comprehensive test automation guarantees that future refactorings do not break subtle clinical invariants.
• Verifying container builds across clean environments eliminates 'works on my machine' deployment discrepancies.

### Tools, Equipment, Technology or Techniques Used
Docker, GitHub Actions, Pytest, Jest, Coverage.py

### Special Achievements
Achieved 100% green test pass across all 234 backend and frontend test suites with verified multi-stage Docker deployment.

---

## DAILY ACTIVITY JOURNAL — Day 89

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Technical Documentation and Developer Handoff Preparation. Documenting the complete architectural journey and operational runbooks.

### Tasks Carried Out Today
• Updated `roadmap.md` and `target.md` to reflect full completion of Items 1 through 22.
• Authored comprehensive developer documentation: `docs/dicom_architecture.md`, `docs/activity_history.md`, and API swagger specifications.
• Prepared live demonstration scenarios covering: ingest, 2x2 multi-sequence viewing, brush contour correction, RANO response assessment, and MDT tumor board export.

### Key Learnings/Observations
• Rigorous technical documentation ensures that complex architectural design decisions remain transparent and maintainable.
• Documenting failure modes and safety disclaimers is as vital as documenting successful features.

### Tools, Equipment, Technology or Techniques Used
Markdown, MkDocs, OpenAPI / Swagger, Git

### Special Achievements
Finalized complete architectural specifications, API documentation, and clinical user guides.

---

## DAILY ACTIVITY JOURNAL — Day 90

### MY SPACE (My thoughts / My Sketch / My Notes / Things to Remember)
Final OJT Project Defense and Reflection. 90-day internship milestone successfully achieved. The platform is robust, honest, and clinically empowering.

### Tasks Carried Out Today
• Presented the final project defense to internship evaluators, technical mentors, and clinical advisors.
• Demonstrated the complete end-to-end platform: four-modality ingestion, calibration support, 2x2 reading grid, in-viewer brush editing, longitudinal RANO calculations, and FHIR interoperability.
• Compiled and submitted the completed 90-Day Daily Activity Journal logbook.

### Key Learnings/Observations
• Deepened expertise across full-stack AI engineering, medical imaging physics (MRI), neuro-oncology clinical criteria (RANO), and ethical AI epistemics.
• Learned that the true challenge of medical AI lies not merely in maximizing accuracy benchmarks, but in building transparent, honest, and clinician-supportive workflows.

### Tools, Equipment, Technology or Techniques Used
Full Tech Stack (Python, PyTorch, FastAPI, React, TypeScript, PostgreSQL, Redis, Docker, DICOM)

### Special Achievements
Successfully defended the OJT project with highest distinction; delivered a production-ready clinical decision-support platform.

---

