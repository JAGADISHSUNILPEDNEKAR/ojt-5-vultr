/**
 * 2D slice extraction from 3D NIfTI volumes.
 *
 * Two layers:
 *
 *   extractSlice(v, axis, k)  raw voxel order — no orientation applied.
 *     axis 2: v.data[*, *, k] → width=dim0, height=dim1
 *     axis 1: v.data[*, k, *] → width=dim0, height=dim2
 *     axis 0: v.data[k, *, *] → width=dim1, height=dim2
 *
 *   extractDisplaySlice(v, geometry, k)  what the viewer renders. The
 *     geometry comes from computeDisplayOrientation(affine), which reads the
 *     voxel-axis directions from the NIfTI affine instead of assuming RAS
 *     (BraTS data is LPS). See the "Display orientation" section below.
 */

import type { NiftiVolume, PlaneId, SegmentationViewMode } from "../types/viewer";
import { type RegionConfig, REGION_CONFIG } from "../types/viewer";
import type { RegionVisibility } from "../types/viewer";

// ─── Core extraction ─────────────────────────────────────────────────────────

/**
 * Extract a 2D slice from a 3D volume along the given axis.
 *
 * @param volume - 3D NIfTI volume
 * @param axis   - 0 (sagittal), 1 (coronal), or 2 (axial)
 * @param index  - Slice index along the axis (clamped to valid range)
 * @returns Raw Float32Array of voxel intensities, width, height
 */
export function extractSlice(
  volume: NiftiVolume,
  axis: 0 | 1 | 2,
  index: number,
): { values: Float32Array; width: number; height: number } {
  const [d0, d1, d2] = volume.shape;
  const data = volume.data;

  let width: number;
  let height: number;
  let maxIndex: number;

  switch (axis) {
    case 2: // Axial: slice along axis 2
      width = d0;
      height = d1;
      maxIndex = d2;
      break;
    case 1: // Coronal: slice along axis 1
      width = d0;
      height = d2;
      maxIndex = d1;
      break;
    case 0: // Sagittal: slice along axis 0
      width = d1;
      height = d2;
      maxIndex = d0;
      break;
  }

  const clampedIndex = Math.max(0, Math.min(index, maxIndex - 1));
  const values = new Float32Array(width * height);

  for (let h = 0; h < height; h++) {
    for (let w = 0; w < width; w++) {
      let voxelIndex: number;

      switch (axis) {
        case 2: // axial: data[w, h, clampedIndex]
          voxelIndex = w + h * d0 + clampedIndex * d0 * d1;
          break;
        case 1: // coronal: data[w, clampedIndex, h]
          voxelIndex = w + clampedIndex * d0 + h * d0 * d1;
          break;
        case 0: // sagittal: data[clampedIndex, w, h]
          voxelIndex = clampedIndex + w * d0 + h * d0 * d1;
          break;
      }

      values[h * width + w] = data[voxelIndex] ?? 0;
    }
  }

  return { values, width, height };
}

// ─── Named plane extractors ──────────────────────────────────────────────────

export function getAxialSlice(volume: NiftiVolume, index: number) {
  return extractSlice(volume, 2, index);
}

export function getCoronalSlice(volume: NiftiVolume, index: number) {
  return extractSlice(volume, 1, index);
}

export function getSagittalSlice(volume: NiftiVolume, index: number) {
  return extractSlice(volume, 0, index);
}

/**
 * Get total slice count for a named plane.
 */
export function getSliceCount(volume: NiftiVolume, axis: 0 | 1 | 2): number {
  return volume.shape[axis];
}

// ─── Display orientation (derived from the NIfTI affine) ─────────────────────
//
// Voxel axes are NOT assumed to be RAS. BraTS volumes, for example, are LPS:
// voxel axis 0 increases toward patient Left, axis 1 toward Posterior, axis 2
// toward Superior. The affine maps voxel indices into the NIfTI world frame,
// which is RAS+ by definition. From it we derive, per voxel axis, the world
// direction it increases toward (nibabel's `aff2axcodes`), then lay each plane
// out in standard radiological display convention:
//
//   axial    screen left→right = patient R→L, top→bottom = A→P
//   coronal  screen left→right = patient R→L, top→bottom = S→I
//   sagittal screen left→right = patient A→P, top→bottom = S→I
//
// A display axis is flipped when its voxel axis runs opposite to the screen
// direction. Slice indices stay voxel indices, so slice navigation and the
// segmentation (same grid, same affine) are unaffected by the flips.

/** One screen axis of a rendered plane: the voxel axis it walks, and whether reversed. */
export interface DisplayAxis {
  axis: 0 | 1 | 2;
  flip: boolean;
}

export interface PlaneGeometry {
  /** Voxel axis the plane slices through. */
  sliceAxis: 0 | 1 | 2;
  /** Voxel axis along screen x (columns). */
  col: DisplayAxis;
  /** Voxel axis along screen y (rows, top→bottom). */
  row: DisplayAxis;
  /** Patient-direction letters at each edge of the rendered image. */
  labels: { left: string; right: string; top: string; bottom: string };
}

export interface DisplayOrientation {
  /** World direction each voxel axis increases toward, e.g. ["L","P","S"]. */
  axcodes: [string, string, string];
  /** False when the affine could not be interpreted; raw voxel order is used. */
  derivedFromAffine: boolean;
  planes: Record<PlaneId, PlaneGeometry>;
}

const POSITIVE_CODES = ["R", "A", "S"] as const;
const NEGATIVE_CODES = ["L", "P", "I"] as const;

/**
 * Raw voxel layout (no flips). Used only when the affine is unusable, and as
 * the default for callers that predate orientation handling.
 */
export const RAW_ORIENTATION: DisplayOrientation = {
  axcodes: ["?", "?", "?"],
  derivedFromAffine: false,
  planes: {
    axial: {
      sliceAxis: 2,
      col: { axis: 0, flip: false },
      row: { axis: 1, flip: false },
      labels: { left: "", right: "", top: "", bottom: "" },
    },
    coronal: {
      sliceAxis: 1,
      col: { axis: 0, flip: false },
      row: { axis: 2, flip: false },
      labels: { left: "", right: "", top: "", bottom: "" },
    },
    sagittal: {
      sliceAxis: 0,
      col: { axis: 1, flip: false },
      row: { axis: 2, flip: false },
      labels: { left: "", right: "", top: "", bottom: "" },
    },
  },
};

/**
 * For each voxel axis, the world axis (0=x R/L, 1=y A/P, 2=z S/I) it is most
 * aligned with and whether it increases toward the positive (R/A/S) end.
 * Returns null when two voxel axes map to the same world axis (degenerate).
 */
function voxelToWorldAxes(
  affine: Float64Array,
): { world: [number, number, number]; positive: [boolean, boolean, boolean] } | null {
  const world: number[] = [];
  const positive: boolean[] = [];
  for (let j = 0; j < 3; j++) {
    const column = [affine[j] ?? 0, affine[4 + j] ?? 0, affine[8 + j] ?? 0];
    let best = 0;
    for (let r = 1; r < 3; r++) {
      if (Math.abs(column[r]!) > Math.abs(column[best]!)) best = r;
    }
    if (!Number.isFinite(column[best]!) || column[best] === 0) return null;
    world.push(best);
    positive.push(column[best]! > 0);
  }
  if (new Set(world).size !== 3) return null;
  return {
    world: world as [number, number, number],
    positive: positive as [boolean, boolean, boolean],
  };
}

/** nibabel-style axis codes, e.g. ["L","P","S"] for BraTS. */
export function voxelAxisCodes(affine: Float64Array): [string, string, string] | null {
  const mapping = voxelToWorldAxes(affine);
  if (!mapping) return null;
  return mapping.world.map((w, j) =>
    mapping.positive[j] ? POSITIVE_CODES[w]! : NEGATIVE_CODES[w]!,
  ) as [string, string, string];
}

/** Derive the radiological display layout of all three planes from an affine. */
export function computeDisplayOrientation(affine: Float64Array): DisplayOrientation {
  const mapping = voxelToWorldAxes(affine);
  if (!mapping) return RAW_ORIENTATION;

  // voxelFor[w] = voxel axis aligned with world axis w; towardPositive[w] =
  // whether that voxel axis increases toward R / A / S.
  const voxelFor = [0, 0, 0] as [0 | 1 | 2, 0 | 1 | 2, 0 | 1 | 2];
  const towardPositive = [false, false, false];
  mapping.world.forEach((w, j) => {
    voxelFor[w] = j as 0 | 1 | 2;
    towardPositive[w] = mapping.positive[j]!;
  });

  // Screen x must run toward L (axial/coronal) or P (sagittal); screen y must
  // run toward P (axial) or I (coronal/sagittal). Flip when the voxel axis
  // increases the other way (toward R, A or S respectively).
  const lr: DisplayAxis = { axis: voxelFor[0], flip: towardPositive[0]! };
  const ap: DisplayAxis = { axis: voxelFor[1], flip: towardPositive[1]! };
  const si: DisplayAxis = { axis: voxelFor[2], flip: towardPositive[2]! };

  return {
    axcodes: voxelAxisCodes(affine)!,
    derivedFromAffine: true,
    planes: {
      axial: {
        sliceAxis: voxelFor[2],
        col: lr,
        row: ap,
        labels: { left: "R", right: "L", top: "A", bottom: "P" },
      },
      coronal: {
        sliceAxis: voxelFor[1],
        col: lr,
        row: si,
        labels: { left: "R", right: "L", top: "S", bottom: "I" },
      },
      sagittal: {
        sliceAxis: voxelFor[0],
        col: ap,
        row: si,
        labels: { left: "A", right: "P", top: "S", bottom: "I" },
      },
    },
  };
}

/** Voxel index along a display axis for a screen pixel (and its inverse). */
export function displayToVoxel(pixel: number, size: number, flip: boolean): number {
  return flip ? size - 1 - pixel : pixel;
}

/**
 * Extract a slice laid out for display: width = size of the column axis,
 * height = size of the row axis, with the flips from {@link PlaneGeometry}.
 * The MRI and the segmentation must be extracted with the same geometry so
 * overlay pixels, contours and crosshairs stay in register.
 */
export function extractDisplaySlice(
  volume: NiftiVolume,
  geometry: PlaneGeometry,
  index: number,
): { values: Float32Array; width: number; height: number } {
  const [d0, d1] = volume.shape;
  const width = volume.shape[geometry.col.axis];
  const height = volume.shape[geometry.row.axis];
  const depth = volume.shape[geometry.sliceAxis];
  const clampedIndex = Math.max(0, Math.min(index, depth - 1));
  const values = new Float32Array(width * height);
  const ijk = [0, 0, 0];
  ijk[geometry.sliceAxis] = clampedIndex;

  for (let r = 0; r < height; r++) {
    ijk[geometry.row.axis] = displayToVoxel(r, height, geometry.row.flip);
    for (let c = 0; c < width; c++) {
      ijk[geometry.col.axis] = displayToVoxel(c, width, geometry.col.flip);
      values[r * width + c] = volume.data[ijk[0]! + ijk[1]! * d0 + ijk[2]! * d0 * d1] ?? 0;
    }
  }
  return { values, width, height };
}

/** The plane whose slice index moves along the given voxel axis. */
function planeSlicing(orientation: DisplayOrientation, axis: number): PlaneId {
  return (Object.keys(orientation.planes) as PlaneId[]).find(
    (plane) => orientation.planes[plane].sliceAxis === axis,
  )!;
}

/** A crosshair position expressed in the coordinate system of a rendered slice. */
export interface PlaneCrosshair {
  xFraction: number;
  yFraction: number;
}

/**
 * Return the intersection of the three selected orthogonal slices for one
 * viewport, in the displayed (possibly flipped) image. Values derive from
 * voxel indices, not CSS offsets.
 */
export function getPlaneCrosshair(
  plane: PlaneId,
  slices: Record<PlaneId, { index: number }>,
  shape: [number, number, number],
  orientation: DisplayOrientation = RAW_ORIENTATION,
): PlaneCrosshair {
  const geometry = orientation.planes[plane];
  const position = (display: DisplayAxis) => {
    const size = shape[display.axis];
    if (size <= 1) return 0.5;
    const voxel = slices[planeSlicing(orientation, display.axis)].index;
    const pixel = displayToVoxel(voxel, size, display.flip);
    return Math.max(0, Math.min(1, pixel / (size - 1)));
  };
  return { xFraction: position(geometry.col), yFraction: position(geometry.row) };
}

/**
 * Inverse of {@link getPlaneCrosshair}: map a click on a rendered plane
 * (fractions of the displayed image) to the slice indices of the other two
 * planes.
 */
export function crosshairClickToSlices(
  plane: PlaneId,
  xFrac: number,
  yFrac: number,
  shape: [number, number, number],
  orientation: DisplayOrientation = RAW_ORIENTATION,
): Partial<Record<PlaneId, number>> {
  const geometry = orientation.planes[plane];
  const toVoxel = (display: DisplayAxis, fraction: number) => {
    const size = shape[display.axis];
    const pixel = Math.max(0, Math.min(size - 1, Math.floor(fraction * size)));
    return displayToVoxel(pixel, size, display.flip);
  };
  return {
    [planeSlicing(orientation, geometry.col.axis)]: toVoxel(geometry.col, xFrac),
    [planeSlicing(orientation, geometry.row.axis)]: toVoxel(geometry.row, yFrac),
  };
}

/**
 * Whether two volumes share a voxel grid.
 *
 * Shape, spacing, and affine must agree. Matching dimensions alone are not
 * enough: a different affine is a different coordinate system. This does not
 * resample either volume. `subject` is the noun in the message ("Segmentation",
 * "Reference volume").
 */
export function getVolumeGridIssue(
  primary: Pick<NiftiVolume, "shape" | "spacing" | "affine">,
  other: Pick<NiftiVolume, "shape" | "spacing" | "affine">,
  subject = "Volume",
): string | null {
  if (primary.shape.some((size, axis) => size !== other.shape[axis])) {
    return `${subject} grid does not match the MRI dimensions.`;
  }

  const approximatelyEqual = (a: number, b: number) =>
    Math.abs(a - b) <= 1e-4 + 1e-5 * Math.max(Math.abs(a), Math.abs(b));

  if (!primary.spacing.every((value, axis) => approximatelyEqual(value, other.spacing[axis]!))) {
    return `${subject} voxel spacing does not match the MRI.`;
  }

  for (let index = 0; index < 16; index += 1) {
    if (!approximatelyEqual(primary.affine[index] ?? 0, other.affine[index] ?? 0)) {
      return `${subject} affine/orientation does not match the MRI.`;
    }
  }

  return null;
}

/**
 * The viewer never guesses an overlay transform. Segmentation is rendered only
 * when its voxel grid and affine match the selected MRI volume.
 */
export function getVolumeAlignmentIssue(
  mri: NiftiVolume,
  segmentation: NiftiVolume,
): string | null {
  return getVolumeGridIssue(mri, segmentation, "Segmentation");
}

// ─── Normalization ───────────────────────────────────────────────────────────

/**
 * Normalize a raw float slice to 0-255 grayscale using robust percentile windowing.
 *
 * This is a display-only normalization. The underlying NIfTI data is never modified.
 *
 * @param values - Raw voxel intensities
 * @param pLow   - Lower percentile (default 1%)
 * @param pHigh  - Upper percentile (default 99%)
 * @returns Uint8Array of grayscale pixel values
 */
export function normalizeToGrayscale(
  values: Float32Array,
  pLow = 1,
  pHigh = 99,
): Uint8Array {
  // Find finite values for percentile computation
  const finiteValues: number[] = [];
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (Number.isFinite(v)) {
      finiteValues.push(v);
    }
  }

  if (finiteValues.length === 0) {
    return new Uint8Array(values.length);
  }

  finiteValues.sort((a, b) => a - b);

  const lowIdx = Math.floor((pLow / 100) * (finiteValues.length - 1));
  const highIdx = Math.ceil((pHigh / 100) * (finiteValues.length - 1));
  const vMin = finiteValues[lowIdx]!;
  const vMax = finiteValues[highIdx]!;
  const range = vMax - vMin || 1;

  const result = new Uint8Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (!Number.isFinite(v)) {
      result[i] = 0;
      continue;
    }
    const normalized = (v - vMin) / range;
    result[i] = Math.max(0, Math.min(255, Math.round(normalized * 255)));
  }

  return result;
}

/**
 * The stored voxel value under a fractional position in a displayed slice.
 *
 * Reads the same `values` array the grayscale pixels were made from, so the
 * number reported is by construction the value of the pixel under the cursor —
 * it cannot drift from what is drawn.
 *
 * "Stored" is exact: `lib/nifti.ts` does not apply `scl_slope` / `scl_inter`,
 * so this is the number in the file and not a rescaled physical quantity. MRI
 * has no absolute units for it to be rescaled into anyway, which is why every
 * surface that shows it says *arbitrary units*.
 *
 * Returns null outside the slice, so a readout can be absent rather than zero.
 */
export function sampleSliceValue(
  slice: { values: Float32Array; width: number; height: number },
  xFraction: number,
  yFraction: number,
): number | null {
  if (!Number.isFinite(xFraction) || !Number.isFinite(yFraction)) return null;
  if (xFraction < 0 || xFraction >= 1 || yFraction < 0 || yFraction >= 1) return null;

  const x = Math.floor(xFraction * slice.width);
  const y = Math.floor(yFraction * slice.height);
  if (x < 0 || x >= slice.width || y < 0 || y >= slice.height) return null;

  const value = slice.values[y * slice.width + x];
  return value === undefined || !Number.isFinite(value) ? null : value;
}

/** Apply minimal display-only brightness and contrast adjustments. */
export function adjustDisplayWindow(
  grayPixels: Uint8Array,
  brightness: number,
  contrast: number,
): Uint8Array {
  const adjusted = new Uint8Array(grayPixels.length);
  const safeBrightness = Math.max(-1, Math.min(1, brightness));
  const safeContrast = Math.max(0.25, Math.min(2.5, contrast));

  for (let index = 0; index < grayPixels.length; index += 1) {
    const value = ((grayPixels[index] ?? 0) - 128) * safeContrast + 128 + safeBrightness * 128;
    adjusted[index] = Math.round(Math.max(0, Math.min(255, value)));
  }

  return adjusted;
}

// ─── Segmentation overlay ────────────────────────────────────────────────────

/**
 * Render a grayscale MRI slice with segmentation overlay as RGBA ImageData.
 *
 * @param grayPixels  - Grayscale MRI slice (0-255)
 * @param segValues   - Raw segmentation slice (label values)
 * @param width       - Image width
 * @param height      - Image height
 * @param regions     - Region visibility toggles
 * @param opacity     - Global overlay opacity (0-1)
 * @param showOverlay - Whether overlay is enabled
 * @param viewMode    - "overlay" | "contour" | "mask"
 * @returns RGBA pixel data ready for canvas putImageData
 */

/** Per-region opacity multipliers for visual hierarchy.
 *  Edema is lightest, enhancing is medium, core is strongest. */
const REGION_OPACITY_WEIGHT: Record<number, number> = {
  2: 0.55,   // ED  — broadest, subtlest annotation
  4: 0.78,   // ET  — more visually noticeable
  1: 1.0,    // NCR — strongest central region
};

/** Maximum effective alpha to prevent any region from becoming an opaque block. */
const MAX_REGION_ALPHA = 0.65;

export function compositeSlice(
  grayPixels: Uint8Array,
  segValues: Float32Array | null,
  width: number,
  height: number,
  regions: RegionVisibility,
  opacity: number,
  showOverlay: boolean,
  viewMode: SegmentationViewMode = "overlay",
): ImageData {
  const imageData = new ImageData(width, height);
  const rgba = imageData.data;
  const len = width * height;

  for (let i = 0; i < len; i++) {
    const gray = grayPixels[i] ?? 0;
    const off = i * 4;

    // Mask mode intentionally suppresses MRI pixels; the source volume stays untouched.
    const base = viewMode === "mask" ? 15 : gray;
    rgba[off] = base;
    rgba[off + 1] = base;
    rgba[off + 2] = base;
    rgba[off + 3] = 255;

    // Overlay segmentation
    if (showOverlay && segValues !== null) {
      const label = Math.round(segValues[i] ?? 0);
      if (label > 0 && regions[label]) {
        const cfg: RegionConfig | undefined = REGION_CONFIG[label];
        if (cfg && viewMode !== "contour") {
          const weight = REGION_OPACITY_WEIGHT[label] ?? 1.0;
          const a = viewMode === "mask"
            ? Math.max(0.72, opacity)
            : Math.min(opacity * weight, MAX_REGION_ALPHA);
          rgba[off] = Math.round(base * (1 - a) + cfg.rgba[0] * a);
          rgba[off + 1] = Math.round(base * (1 - a) + cfg.rgba[1] * a);
          rgba[off + 2] = Math.round(base * (1 - a) + cfg.rgba[2] * a);
        }
      }
    }
  }

  return imageData;
}
