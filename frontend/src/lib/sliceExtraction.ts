/**
 * 2D slice extraction from 3D NIfTI volumes.
 *
 * Coordinate convention (RAS+ — NIfTI default):
 *   Axis 0 (dim[1]) → Left-Right      → Sagittal slicing axis
 *   Axis 1 (dim[2]) → Posterior-Anterior → Coronal slicing axis
 *   Axis 2 (dim[3]) → Inferior-Superior  → Axial slicing axis
 *
 * Each extraction function slices perpendicular to its named axis:
 *   getAxialSlice(v, k)    → slice at v.data[*, *, k]  → image width=dim0, height=dim1
 *   getCoronalSlice(v, k)  → slice at v.data[*, k, *]  → image width=dim0, height=dim2
 *   getSagittalSlice(v, k) → slice at v.data[k, *, *]  → image width=dim1, height=dim2
 *
 * All three functions delegate to extractSlice() to avoid duplicated logic.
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

// ─── Plane axis mapping ──────────────────────────────────────────────────────

export const PLANE_AXIS: Record<PlaneId, 0 | 1 | 2> = {
  sagittal: 0,
  coronal: 1,
  axial: 2,
};

/** A crosshair position expressed in the coordinate system of a rendered slice. */
export interface PlaneCrosshair {
  xFraction: number;
  yFraction: number;
}

/**
 * Return the intersection of the three selected orthogonal slices for one
 * viewport. Values derive from voxel indices, not CSS offsets.
 */
export function getPlaneCrosshair(
  plane: PlaneId,
  slices: Record<PlaneId, { index: number }>,
  shape: [number, number, number],
): PlaneCrosshair {
  const [d0, d1, d2] = shape;
  const fraction = (index: number, size: number) =>
    size <= 1 ? 0.5 : Math.max(0, Math.min(1, index / (size - 1)));

  switch (plane) {
    case "axial":
      return {
        xFraction: fraction(slices.sagittal.index, d0),
        yFraction: fraction(slices.coronal.index, d1),
      };
    case "coronal":
      return {
        xFraction: fraction(slices.sagittal.index, d0),
        yFraction: fraction(slices.axial.index, d2),
      };
    case "sagittal":
      return {
        xFraction: fraction(slices.coronal.index, d1),
        yFraction: fraction(slices.axial.index, d2),
      };
  }
}

/**
 * The viewer never guesses an overlay transform. Segmentation is rendered only
 * when its voxel grid and affine match the selected MRI volume.
 */
export function getVolumeAlignmentIssue(
  mri: NiftiVolume,
  segmentation: NiftiVolume,
): string | null {
  if (mri.shape.some((size, axis) => size !== segmentation.shape[axis])) {
    return "Segmentation grid does not match the MRI dimensions.";
  }

  const approximatelyEqual = (a: number, b: number) =>
    Math.abs(a - b) <= 1e-4 + 1e-5 * Math.max(Math.abs(a), Math.abs(b));

  if (!mri.spacing.every((value, axis) => approximatelyEqual(value, segmentation.spacing[axis]!))) {
    return "Segmentation voxel spacing does not match the MRI.";
  }

  for (let index = 0; index < 16; index += 1) {
    if (!approximatelyEqual(mri.affine[index] ?? 0, segmentation.affine[index] ?? 0)) {
      return "Segmentation affine/orientation does not match the MRI.";
    }
  }

  return null;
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
