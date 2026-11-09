/**
 * Phase 4 — Medical Image Viewer type definitions.
 *
 * Coordinate convention (RAS+):
 *   Axis 0 → Left-Right     (Sagittal plane slices along this axis)
 *   Axis 1 → Posterior-Anterior (Coronal plane slices along this axis)
 *   Axis 2 → Inferior-Superior  (Axial plane slices along this axis)
 *
 * The NIfTI standard stores data in RAS+ by default.
 * We read the affine and spacing from the header but do NOT reorient or resample.
 */

// ─── NIfTI Volume ────────────────────────────────────────────────────────────

/**
 * Header fields and the stored voxel payload retained from a parsed NIfTI.
 *
 * `NiftiVolume.data` is a float32 view for display. It is not a safe thing to
 * write back on its own: the original datatype, endianness, qform/sform,
 * quaternion, srows and scaling fields are not recoverable from that view.
 * The writer copies `headerBytes` and, when the voxels are unchanged,
 * `voxelBytes`.
 */
export interface NiftiSource {
  /** 1 for `n+1`, 2 for `n+2`. */
  version: 1 | 2;
  littleEndian: boolean;
  datatypeCode: number;
  bitsPerVoxel: number;
  /**
   * Uncompressed bytes from file offset 0 through `voxOffset`. This is the
   * header, the extension flag and any extensions. It is not rebuilt.
   */
  headerBytes: Uint8Array;
  /**
   * Stored voxel payload in file order. `scl_slope` / `scl_inter` are not
   * applied. These are not display-windowed values.
   */
  voxelBytes: Uint8Array;
  /** Full `dim` array, including `dim[0]` and the trailing entries. */
  dims: readonly number[];
  /** Full `pixdim`, including `pixdim[0]` (qfac). */
  pixDims: readonly number[];
  voxOffset: number;
  sclSlope: number;
  sclInter: number;
  /** Spatial units in the low 3 bits, temporal units in the next 3. */
  xyztUnits: number;
  qformCode: number;
  sformCode: number;
  quaternionB: number;
  quaternionC: number;
  quaternionD: number;
  qoffsetX: number;
  qoffsetY: number;
  qoffsetZ: number;
  srowX: readonly [number, number, number, number];
  srowY: readonly [number, number, number, number];
  srowZ: readonly [number, number, number, number];
  /**
   * Affine the parser exposed, copied so a later edit of `volume.affine`
   * cannot be mistaken for the header.
   */
  affine: Float64Array;
}

/** Parsed NIfTI volume with geometry preserved. */
export interface NiftiVolume {
  /** Voxel values as float32. Scaling fields are not applied. */
  data: Float32Array;
  /** 3D shape [dim0, dim1, dim2]. */
  shape: [number, number, number];
  /** 4×4 affine matrix (row-major, 16 floats). */
  affine: Float64Array;
  /** Voxel spacing in mm [sx, sy, sz]. Absolute `pixdim`, not a rebuilt grid. */
  spacing: [number, number, number];
  /**
   * Present when this volume was parsed from a NIfTI file. Volumes built in
   * memory for display tests do not have it, and the writer rejects those
   * rather than inventing a header.
   */
  source?: NiftiSource;
}

/** Subset of volume geometry needed for alignment checks. */
export interface VolumeGeometry {
  shape: [number, number, number];
  spacing: [number, number, number];
}

// ─── Slice ───────────────────────────────────────────────────────────────────

/** Anatomical plane identifier. */
export type PlaneId = "axial" | "coronal" | "sagittal";

/** Extracted 2D slice data ready for canvas rendering. */
export interface SliceData {
  /** Grayscale pixel values (0-255), row-major. */
  pixels: Uint8Array;
  /** Width of the slice image in pixels. */
  width: number;
  /** Height of the slice image in pixels. */
  height: number;
}

/** Per-plane navigation state. */
export interface SliceState {
  index: number;
  total: number;
}

// ─── Segmentation Regions ────────────────────────────────────────────────────

/** BraTS segmentation label values. */
export const BRATS_LABELS = {
  BACKGROUND: 0,
  /** Necrotic/non-enhancing core. BraTS stores this as 1, not 3. */
  NCR: 1,
  /** Peritumoral edema. BraTS stores this as 2. */
  ED: 2,
  /** Enhancing tumor. BraTS stores this as 4, not 3. */
  ET: 4,
} as const;

/** Configuration for a single segmentation region. */
export interface RegionConfig {
  /** Short name (NCR, ED, ET). */
  name: string;
  /** Full human-readable name. */
  fullName: string;
  /** Display color (hex). */
  color: string;
  /** RGBA components [0-255]. */
  rgba: [number, number, number, number];
  /** BraTS label value. */
  label: number;
}

/**
 * Centralized region visualization configuration.
 * Keyed by BraTS label value. Colors can be changed here; the 2D overlay and
 * the 3D viewer both read them, so one class has one color everywhere:
 * edema / whole tumor violet-pink, necrotic core / tumor core amber,
 * enhancing tumor red.
 */
export const REGION_CONFIG: Record<number, RegionConfig> = {
  [BRATS_LABELS.NCR]: {
    name: "Necrotic core",
    fullName: "Necrotic / non-enhancing core (BraTS NCR)",
    color: "#F0B44C",
    rgba: [240, 180, 76, 255],
    label: BRATS_LABELS.NCR,
  },
  [BRATS_LABELS.ED]: {
    name: "Edema",
    fullName: "Peritumoral edema (BraTS ED)",
    color: "#C678D8",
    rgba: [198, 120, 216, 255],
    label: BRATS_LABELS.ED,
  },
  [BRATS_LABELS.ET]: {
    name: "Enhancing tumor",
    fullName: "Enhancing tumor (BraTS ET)",
    color: "#E5484D",
    rgba: [229, 72, 77, 255],
    label: BRATS_LABELS.ET,
  },
};

/** Foreground labels in the clinical legend/rendering order. */
export const FOREGROUND_LABELS = [BRATS_LABELS.ED, BRATS_LABELS.ET, BRATS_LABELS.NCR] as const;

/** Per-region visibility state. */
export type RegionVisibility = Record<number, boolean>;

/** How a voxel-derived segmentation is shown over the MRI. */
export type SegmentationViewMode = "overlay" | "contour" | "mask";

// ─── 3D Mesh ─────────────────────────────────────────────────────────────────

/** Triangle mesh data for a single region. */
export interface MeshData {
  /** Flat array of vertex positions [x0,y0,z0, x1,y1,z1, ...]. */
  vertices: Float32Array;
  /** Flat array of face indices [i0,i1,i2, ...]. */
  indices: Uint32Array;
  /** Number of triangles. */
  triangleCount: number;
  /** BraTS label this mesh represents. */
  label: number;
}

/** Maximum triangle count per region mesh. */
export const MAX_TRIANGLES_PER_REGION = 200_000;

/**
 * Sentinel label for the patient's own brain-surface mesh, extracted directly
 * from their MRI volume. It is not a BraTS segmentation region, so it is kept
 * out of the 0/1/2/4 label space used by REGION_CONFIG and FOREGROUND_LABELS.
 */
export const BRAIN_MESH_LABEL = -1;

/**
 * Voxel stride used when extracting the patient brain surface with marching
 * cubes. BraTS volumes are up to 240×240×155 voxels; striding by 2 keeps
 * mesh generation fast and interaction at 60fps while preserving the overall
 * cortical shape.
 */
export const BRAIN_MESH_STRIDE = 2;

/**
 * Minimum voxel intensity treated as brain tissue when extracting the brain
 * surface. BraTS MRI volumes are skull-stripped, so background voxels are
 * (near-)zero; anything above this small noise floor is considered tissue.
 */
export const BRAIN_INTENSITY_THRESHOLD = 1e-3;

// ─── Viewer State ────────────────────────────────────────────────────────────

/** Available MRI modalities. */
export const MODALITIES = ["flair", "t1", "t1ce", "t2"] as const;
export type Modality = (typeof MODALITIES)[number];

/**
 * Display labels for every modality a case can hold, including the optional
 * ground-truth segmentation. Ordered as the PRD presents them.
 */
export const ALL_MODALITY_LABELS: readonly { key: string; label: string }[] = [
  { key: "t1", label: "T1" },
  { key: "t1ce", label: "T1ce" },
  { key: "t2", label: "T2" },
  { key: "flair", label: "FLAIR" },
] as const;

/** Display name per modality. The canonical map; keep new code on this one. */
export const MODALITY_LABEL: Record<Modality, string> = {
  t1: "T1",
  t1ce: "T1ce",
  t2: "T2",
  flair: "FLAIR",
};

// ─── Display window ──────────────────────────────────────────────────────────

/**
 * One sequence's display window. Presentation only — the source NIfTI is never
 * modified, and nothing here reaches a model or a measurement.
 *
 * The window is two stacked things, and separating them is the point:
 *
 *  - `pLow` / `pHigh` are **percentiles of this volume's own slice values**,
 *    mapped to black and white. This is the window proper, and it is what a
 *    preset sets.
 *  - `brightness` / `contrast` are the fine adjustment applied after that
 *    mapping.
 *
 * Percentiles rather than intensities because MRI has no absolute intensity
 * units: there is no Hounsfield equivalent to name a window after, and these
 * volumes are per-case normalised besides, so a stored value means nothing
 * across studies. A percentile pair is a statement about *this* volume, which
 * is the only kind of windowing statement this application can make honestly.
 */
export interface SequenceWindow {
  /** Percentile of this slice's values mapped to black. */
  pLow: number;
  /** Percentile mapped to white. */
  pHigh: number;
  /** Post-mapping brightness shift, -1 to 1. */
  brightness: number;
  /** Post-mapping contrast multiplier, 0.25 to 2.5. */
  contrast: number;
}

/** A window per sequence. A reader windows FLAIR and T1ce differently. */
export type SequenceWindows = Record<Modality, SequenceWindow>;

/**
 * The percentile pairs offered as presets.
 *
 * The same ladder for every sequence, deliberately. A sequence-specific
 * recommendation — "FLAIR is best at 2-98%" — would be a claim this project
 * has not measured, and the honest thing a preset can offer is a named,
 * repeatable range rather than a recommendation. What is per-sequence is which
 * one the reader *chose*, which is remembered.
 */
export const WINDOW_PRESETS: readonly { pLow: number; pHigh: number }[] = [
  { pLow: 0, pHigh: 100 },
  { pLow: 1, pHigh: 99 },
  { pLow: 2, pHigh: 98 },
  { pLow: 5, pHigh: 95 },
] as const;

/** `"FLAIR, 2–98%"`. Named by sequence and percentile pair, never by tissue. */
export function windowPresetLabel(
  modality: Modality,
  preset: { pLow: number; pHigh: number },
): string {
  return `${MODALITY_LABEL[modality]}, ${preset.pLow}–${preset.pHigh}%`;
}

/** The default window: 1–99%, unadjusted — what the viewer has always shown. */
export function defaultSequenceWindow(): SequenceWindow {
  return { pLow: 1, pHigh: 99, brightness: 0, contrast: 1 };
}

export function defaultSequenceWindows(): SequenceWindows {
  return {
    t1: defaultSequenceWindow(),
    t1ce: defaultSequenceWindow(),
    t2: defaultSequenceWindow(),
    flair: defaultSequenceWindow(),
  };
}

/**
 * The window a stored view restores to.
 *
 * A key image saved before per-sequence windowing existed carries brightness
 * and contrast but no percentile pair. Those restore at the **default** pair,
 * not at whatever is on screen: the reader asked to go back to a stored view,
 * and inheriting the current sequence's window would hand them a third thing
 * that is neither. A partial window is completed from the default rather than
 * guessed at.
 */
export function restoredWindow(saved: {
  brightness: number;
  contrast: number;
  pLow?: number | null;
  pHigh?: number | null;
}): SequenceWindow {
  const fallback = defaultSequenceWindow();
  const paired = saved.pLow != null && saved.pHigh != null && saved.pLow < saved.pHigh;
  return {
    pLow: paired ? saved.pLow! : fallback.pLow,
    pHigh: paired ? saved.pHigh! : fallback.pHigh,
    brightness: Number.isFinite(saved.brightness) ? saved.brightness : fallback.brightness,
    contrast: Number.isFinite(saved.contrast) ? saved.contrast : fallback.contrast,
  };
}

/**
 * Ships with the window controls, in the same view. Rendered as written.
 *
 * This is the whole reason the presets are percentile pairs and not "brain /
 * subdural / stroke / bone": those are CT windows, named after Hounsfield
 * ranges that MRI has no equivalent of. A preset that borrowed the name would
 * imply a calibration that does not exist.
 */
export const WINDOW_DISCLAIMER =
  "Window presets here are percentile ranges of this volume, named by " +
  "sequence. They are not calibrated tissue windows: MRI carries no absolute " +
  "intensity units, and these volumes are normalised per case, so values are " +
  "not comparable between studies or between patients. The readout is the " +
  "stored voxel value in arbitrary units. Window and level are display-only; " +
  "the source image is never modified.";

// ─── Reading layout ──────────────────────────────────────────────────────────

/**
 * Which reading pattern the viewer is in. Both are real, and neither replaces
 * the other:
 *
 *  - `"planes"`    — one sequence, three orthogonal planes. For following a
 *                    structure through the volume.
 *  - `"sequences"` — four sequences, one plane. For comparing contrast at a
 *                    fixed location, which is what the diagnostic questions
 *                    actually need: true enhancement cannot be separated from
 *                    intrinsic T1 hyperintensity (subacute blood,
 *                    proteinaceous fluid, melanin) without T1 and T1ce side by
 *                    side, and non-enhancing tumour cannot be separated from
 *                    vasogenic oedema without T2 and FLAIR alongside.
 */
export type ViewerLayout = "planes" | "sequences";

/**
 * Pane order of the multi-sequence grid, and it is not arbitrary.
 *
 * T1 beside T1ce, then T2 beside FLAIR: each pair is the comparison a reader
 * actually makes, so the two halves of each question sit next to each other
 * rather than diagonally across the grid.
 */
export const GRID_SEQUENCES: readonly Modality[] = ["t1", "t1ce", "t2", "flair"] as const;

/** Overlay visibility per pane. All on, matching the single-pane default. */
export function defaultPaneOverlay(): Record<Modality, boolean> {
  return { t1: true, t1ce: true, t2: true, flair: true };
}

/** Overall viewer loading status. */
export type ViewerStatus = "loading" | "loaded" | "error";

/** Complete viewer state managed by ViewerPage. */
export interface ViewerState {
  status: ViewerStatus;
  errorMessage: string | null;

  /** Currently selected MRI modality. */
  modality: Modality;

  /** Loaded MRI volume for the current modality. */
  mriVolume: NiftiVolume | null;

  /** Loaded segmentation volume. */
  segVolume: NiftiVolume | null;

  /** Per-plane slice indices. */
  slices: Record<PlaneId, SliceState>;

  /** Which reading layout is on screen. */
  layout: ViewerLayout;

  /** Whether the segmentation overlay is ON. The master switch for both layouts. */
  overlayVisible: boolean;

  /**
   * Per-pane overlay in the multi-sequence grid, under `overlayVisible`.
   *
   * Two switches rather than one because they answer different questions: the
   * master turns the model's output off entirely, and these let a reader keep
   * it on T1ce while reading T2 clean — the overlay is drawn from the
   * segmentation of one study, so hiding it on one pane hides a drawing, not
   * data.
   */
  paneOverlay: Record<Modality, boolean>;

  /** Overlay opacity 0–1. */
  overlayOpacity: number;

  /** Overlay, contour-only, or mask-only display. */
  segmentationViewMode: SegmentationViewMode;

  /**
   * Display-only window, per sequence. The source NIfTI is never modified.
   *
   * Per sequence rather than one global pair because a reader cannot read four
   * sequences through one window — separating true enhancement on T1ce from
   * intrinsic T1 hyperintensity needs each windowed on its own terms. It is
   * also what lets the multi-sequence grid give each pane its own window
   * without this state being rebuilt underneath it.
   */
  windows: SequenceWindows;

  /** Per-region visibility toggles. */
  regionVisibility: RegionVisibility;

  /** Whether the 3D viewer modal is open. */
  show3D: boolean;
}

/** Default region visibility: all regions visible. */
export function defaultRegionVisibility(): RegionVisibility {
  return {
    [BRATS_LABELS.NCR]: true,
    [BRATS_LABELS.ED]: true,
    [BRATS_LABELS.ET]: true,
  };
}