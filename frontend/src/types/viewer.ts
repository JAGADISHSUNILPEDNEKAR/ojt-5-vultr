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

/** Parsed NIfTI volume with geometry preserved. */
export interface NiftiVolume {
  /** Raw voxel data as a typed array. */
  data: Float32Array;
  /** 3D shape [dim0, dim1, dim2]. */
  shape: [number, number, number];
  /** 4×4 affine matrix (row-major, 16 floats). */
  affine: Float64Array;
  /** Voxel spacing in mm [sx, sy, sz]. */
  spacing: [number, number, number];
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

  /** Whether the segmentation overlay is ON. */
  overlayVisible: boolean;

  /** Overlay opacity 0–1. */
  overlayOpacity: number;

  /** Overlay, contour-only, or mask-only display. */
  segmentationViewMode: SegmentationViewMode;

  /** Display-only window adjustments. The source NIfTI is never modified. */
  brightness: number;
  contrast: number;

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