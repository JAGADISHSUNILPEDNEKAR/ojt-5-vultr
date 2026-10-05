/**
 * Reader measurements on a displayed slice: distance and region statistics.
 *
 * Unlike the automated extents computed from the segmentation mask, these are a
 * reader's own measurement — which makes them the more trustworthy kind, and
 * also means this module must not quietly get the geometry wrong.
 *
 * Two things it is careful about:
 *
 * **Distance is physical, not pixels.** A displayed slice has two in-plane voxel
 * axes with their own spacings, which are often unequal. The distance uses each
 * axis's own spacing. The display flips cancel for a distance — |Δ| is the same
 * either way — but they do not cancel when mapping a region back to voxel
 * indices, so the region path applies them.
 *
 * **It is an in-plane distance, and the module says so.** Two points on one
 * slice are coplanar by construction; this is not a 3D extent, and a lesion
 * running obliquely through the slab is longer than any measurement here.
 *
 * Statistics are of **raw NIfTI values**. MRI signal intensity carries no
 * standard unit — unlike CT Hounsfield numbers it is not comparable between
 * studies, scanners or even sequences — so the caller is required to present
 * them as arbitrary units.
 */

import type { NiftiVolume } from "../types/viewer";
import { displayToVoxel, type PlaneGeometry } from "./sliceExtraction";

/** A point on the displayed slice, as fractions of its width and height. */
export interface DisplayPoint {
  xFraction: number;
  yFraction: number;
}

export interface DistanceMeasurement {
  /** In-plane distance in millimetres. */
  millimetres: number;
  /** Component along the displayed column axis, in mm. */
  columnMm: number;
  /** Component along the displayed row axis, in mm. */
  rowMm: number;
}

export interface RegionStatistics {
  /** Count of voxels inside the region on this slice. */
  voxelCount: number;
  /** In-plane area in mm², from the two in-plane spacings. */
  areaMm2: number;
  mean: number;
  /** Population standard deviation of the values inside the region. */
  standardDeviation: number;
  min: number;
  max: number;
}

function clampFraction(value: number): number {
  return Math.min(1, Math.max(0, value));
}

/** Pixel index on the displayed slice for a fraction of its extent. */
function toPixel(fraction: number, size: number): number {
  if (size <= 1) return 0;
  return Math.round(clampFraction(fraction) * (size - 1));
}

/**
 * Distance between two points on one displayed slice.
 *
 * `width` and `height` are the displayed slice's dimensions, which are the
 * volume's sizes along the geometry's column and row axes respectively.
 */
export function measureDistance(
  from: DisplayPoint,
  to: DisplayPoint,
  volume: NiftiVolume,
  geometry: PlaneGeometry,
): DistanceMeasurement {
  const width = volume.shape[geometry.col.axis]!;
  const height = volume.shape[geometry.row.axis]!;
  const columnSpacing = volume.spacing[geometry.col.axis]!;
  const rowSpacing = volume.spacing[geometry.row.axis]!;

  // The flips cancel for a distance, so they are not applied here.
  const columnVoxels = Math.abs(toPixel(to.xFraction, width) - toPixel(from.xFraction, width));
  const rowVoxels = Math.abs(toPixel(to.yFraction, height) - toPixel(from.yFraction, height));

  const columnMm = columnVoxels * columnSpacing;
  const rowMm = rowVoxels * rowSpacing;

  return {
    millimetres: Math.sqrt(columnMm * columnMm + rowMm * rowMm),
    columnMm,
    rowMm,
  };
}

/**
 * Statistics of the MRI values inside a rectangular region of one slice.
 *
 * The rectangle is given by two opposite corners as display fractions; the order
 * of the corners does not matter. Values are read from the volume through the
 * geometry's flips, so the region covers the voxels the reader actually drew
 * over rather than their mirror image.
 *
 * Returns `null` when the region contains no voxels, rather than a mean of an
 * empty set.
 */
export function measureRegion(
  corner: DisplayPoint,
  opposite: DisplayPoint,
  volume: NiftiVolume,
  geometry: PlaneGeometry,
  sliceIndex: number,
): RegionStatistics | null {
  const width = volume.shape[geometry.col.axis]!;
  const height = volume.shape[geometry.row.axis]!;
  const depth = volume.shape[geometry.sliceAxis]!;
  const [d0, d1] = volume.shape;

  const columnFrom = Math.min(toPixel(corner.xFraction, width), toPixel(opposite.xFraction, width));
  const columnTo = Math.max(toPixel(corner.xFraction, width), toPixel(opposite.xFraction, width));
  const rowFrom = Math.min(toPixel(corner.yFraction, height), toPixel(opposite.yFraction, height));
  const rowTo = Math.max(toPixel(corner.yFraction, height), toPixel(opposite.yFraction, height));

  const slice = Math.max(0, Math.min(sliceIndex, depth - 1));
  const ijk = [0, 0, 0];
  ijk[geometry.sliceAxis] = slice;

  let count = 0;
  let sum = 0;
  let sumSquares = 0;
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;

  for (let row = rowFrom; row <= rowTo; row++) {
    ijk[geometry.row.axis] = displayToVoxel(row, height, geometry.row.flip);
    for (let column = columnFrom; column <= columnTo; column++) {
      ijk[geometry.col.axis] = displayToVoxel(column, width, geometry.col.flip);
      const value = volume.data[ijk[0]! + ijk[1]! * d0 + ijk[2]! * d0 * d1] ?? 0;
      count += 1;
      sum += value;
      sumSquares += value * value;
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }

  if (count === 0) return null;

  const mean = sum / count;
  // Guard against a tiny negative from floating-point cancellation on a
  // constant region, which would make the square root NaN.
  const variance = Math.max(0, sumSquares / count - mean * mean);
  const areaPerVoxel =
    volume.spacing[geometry.col.axis]! * volume.spacing[geometry.row.axis]!;

  return {
    voxelCount: count,
    areaMm2: count * areaPerVoxel,
    mean,
    standardDeviation: Math.sqrt(variance),
    min,
    max,
  };
}
