/**
 * Preparation of a patient's MRI for GPU direct volume rendering.
 *
 * The 3D viewer ray-marches the MRI voxels themselves (no surface model, no
 * template): every sample drawn on screen is a trilinear interpolation of this
 * patient's acquired intensities, and every shading normal is the gradient of
 * those intensities. This module only
 *
 *   1. windows each modality to its own robust tissue percentiles,
 *   2. optionally fuses the four co-registered modalities (documented below),
 *   3. packs the result into two 3D textures (intensity, gradient), and
 *   4. derives the voxel → world matrix and the tissue bounding box used to
 *      place the texture and frame the camera.
 *
 * Nothing here resamples, crops or reorients the voxel grid, and the source
 * NiftiVolume is never modified; measurements keep using the original data.
 */

import type { Modality, NiftiVolume } from "../types/viewer";
import { voxelToWorldMatrix } from "./meshGeneration";

/** What the 3D brain is rendered from: one modality, or all four fused. */
export type BrainSource = Modality | "fused";

/** Voxels at or below this raw intensity are background (BraTS is skull-stripped). */
export const BACKGROUND_NOISE_FLOOR = 1e-3;

/**
 * Tissue intensity window, as percentiles of the non-background voxels of the
 * modality being rendered. The same percentiles are used for every modality —
 * the per-modality transfer function comes from each scan's own statistics,
 * not from hand-tuned per-modality constants.
 */
export const RENDER_WINDOW: { lowPct: number; highPct: number } = { lowPct: 0.005, highPct: 0.995 };

/**
 * Fusion weights for the "Fused" source. Equal weights are deliberate: with no
 * clinical reason to favour one contrast for anatomical context, each
 * modality — after being windowed to its own [0.5, 99.5] tissue percentiles so
 * that all four share one 0..1 scale — contributes equally. Changing these is a
 * visualization choice and must be documented here.
 */
export const FUSION_WEIGHTS: Record<Modality, number> = {
  t1: 0.25,
  t1ce: 0.25,
  t2: 0.25,
  flair: 0.25,
};

/**
 * Gradient magnitudes (window-normalized intensity per mm) are stored
 * sqrt-encoded relative to this ceiling, which keeps precision for the weak
 * sulcal / grey–white interfaces the transfer function relies on.
 */
export const GRADIENT_ENCODING_MAX = 0.6;

/** One volume on a 0..1 scale: 0 = background, (0, 1] = windowed tissue. */
export interface NormalizedVolume {
  values: Float32Array;
  shape: [number, number, number];
  affine: Float64Array;
  spacing: [number, number, number];
}

export interface VoxelBox {
  /** Inclusive voxel-index bounds. */
  min: [number, number, number];
  max: [number, number, number];
}

export interface PreparedVolume {
  /** Windowed intensities, x-fastest (NIfTI order). 0 = background, 1..255 tissue. */
  data: Uint8Array;
  /**
   * Intensity gradient, RGBA8 per voxel: RGB = unit normal × encoded
   * magnitude (mapped from [-1, 1] to [0, 255]), A = encoded magnitude
   * sqrt(|∇|/GRADIENT_ENCODING_MAX). Pre-multiplying the normal by the
   * magnitude makes trilinear interpolation weight strong edges correctly.
   */
  gradient: Uint8Array;
  /**
   * The same intensities after σ ≈ 1 voxel binomial smoothing (0..255). Used
   * only to fade opacity across the tissue/air boundary, so the rendered brain
   * outline does not show the 1 mm slice-wise terraces of the skull-strip mask.
   */
  boundary: Uint8Array;
  shape: [number, number, number];
  spacing: [number, number, number];
  /**
   * Row-major 4×4 matrix mapping texture coordinates [0,1]³ to world mm:
   * affine · translate(-½) · scale(shape). Texture coordinate (i+½)/n lands
   * exactly on voxel centre i, as the NIfTI affine defines it.
   */
  textureToWorld: Float64Array;
  /** Bounding box of non-background voxels. */
  tissueBox: VoxelBox;
  /**
   * 90th percentile of tissue gradient magnitude (same units as
   * GRADIENT_ENCODING_MAX). The transfer function thresholds edges relative
   * to it, so "anatomical detail" means the same thing for every scan.
   */
  gradientReference: number;
}

const PERCENTILE_SAMPLES = 262_144;

function percentilesOf(
  data: ArrayLike<number>,
  include: (v: number) => boolean,
  count: number,
  pcts: number[],
): number[] {
  const stride = Math.max(1, Math.floor(count / PERCENTILE_SAMPLES));
  const sample = new Float32Array(Math.ceil(count / stride));
  let seen = 0;
  let n = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i]!;
    if (!include(v)) continue;
    if (seen++ % stride === 0) sample[n++] = v;
  }
  const sorted = sample.subarray(0, n).sort();
  return pcts.map((p) => sorted[Math.min(n - 1, Math.max(0, Math.round(p * (n - 1))))]!);
}

/**
 * Window one modality to its own tissue percentiles. Background (≤ noise
 * floor) stays exactly 0; tissue maps to (0, 1] preserving intensity order, so
 * a few hot voxels cannot flatten the contrast of the rest of the brain.
 */
export function normalizeModality(
  volume: NiftiVolume,
  { lowPct = RENDER_WINDOW.lowPct, highPct = RENDER_WINDOW.highPct, noiseFloor = BACKGROUND_NOISE_FLOOR } = {},
): NormalizedVolume | null {
  const { data } = volume;
  const isTissue = (v: number) => v > noiseFloor;
  let tissue = 0;
  for (let i = 0; i < data.length; i++) if (isTissue(data[i]!)) tissue++;
  if (tissue === 0) return null;

  const [lo, hi] = percentilesOf(data, isTissue, tissue, [lowPct, highPct]) as [number, number];
  const range = hi > lo ? hi - lo : 1;
  const minTissue = 1 / 255;

  const values = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) {
    const v = data[i]!;
    if (!isTissue(v)) continue;
    const t = Math.min(1, Math.max(0, (v - lo) / range));
    values[i] = minTissue + t * (1 - minTissue);
  }
  return {
    values,
    shape: [volume.shape[0], volume.shape[1], volume.shape[2]],
    affine: volume.affine,
    spacing: [volume.spacing[0], volume.spacing[1], volume.spacing[2]],
  };
}

/**
 * Fuse co-registered modalities voxel by voxel: the FUSION_WEIGHTS-weighted
 * mean of each modality's windowed intensity, taken over the modalities that
 * contain tissue at that voxel (so a one-voxel brain-mask mismatch between
 * sequences does not darken the edge). Callers must check that every input
 * shares one voxel grid and affine.
 */
export function fuseModalities(inputs: { modality: Modality; volume: NormalizedVolume }[]): NormalizedVolume | null {
  if (inputs.length === 0) return null;
  const first = inputs[0]!.volume;
  const n = first.values.length;
  if (inputs.some(({ volume }) => volume.values.length !== n)) return null;

  const values = new Float32Array(n);
  const weights = inputs.map(({ modality }) => FUSION_WEIGHTS[modality]);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    let wsum = 0;
    for (let m = 0; m < inputs.length; m++) {
      const v = inputs[m]!.volume.values[i]!;
      if (v > 0) {
        sum += weights[m]! * v;
        wsum += weights[m]!;
      }
    }
    if (wsum > 0) values[i] = sum / wsum;
  }
  return { ...first, values };
}

/** Pack a normalized volume into GPU-ready intensity and gradient textures. */
export function packForRendering(volume: NormalizedVolume): PreparedVolume | null {
  const { values, shape, spacing } = volume;
  const [nx, ny, nz] = shape;
  const sliceSize = nx * ny;
  const count = values.length;

  const data = new Uint8Array(count);
  const min: [number, number, number] = [nx, ny, nz];
  const max: [number, number, number] = [-1, -1, -1];
  let tissue = 0;
  for (let z = 0, i = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++, i++) {
        const v = values[i]!;
        if (v <= 0) continue;
        data[i] = Math.max(1, Math.round(v * 255));
        tissue++;
        if (x < min[0]) min[0] = x;
        if (x > max[0]) max[0] = x;
        if (y < min[1]) min[1] = y;
        if (y > max[1]) max[1] = y;
        if (z < min[2]) min[2] = z;
        if (z > max[2]) max[2] = z;
      }
    }
  }
  if (tissue === 0) return null;

  // Gradients are taken on a smoothed copy (two separable [1 2 1]/4 binomial
  // passes, σ ≈ 1 voxel) so acquisition noise and the slice-wise staircase of
  // the skull-strip mask do not speckle or band the shading normals. Only the
  // gradient texture uses it; displayed intensities and every measurement use
  // the unsmoothed voxels.
  const smooth = binomialSmooth(binomialSmooth(values, shape), shape);
  const boundary = new Uint8Array(count);
  for (let i = 0; i < count; i++) boundary[i] = Math.round(Math.min(1, smooth[i]!) * 255);

  // Central differences in physical units (per mm), clamped at the grid edge.
  const gradient = new Uint8Array(count * 4);
  const magnitudes = new Float32Array(count);
  const [sx, sy, sz] = spacing.map((s) => (s > 0 ? s : 1)) as [number, number, number];
  for (let z = 0, i = 0; z < nz; z++) {
    const zm = z > 0 ? -sliceSize : 0;
    const zp = z < nz - 1 ? sliceSize : 0;
    const dz = ((zp - zm) / sliceSize) * sz || 1;
    for (let y = 0; y < ny; y++) {
      const ym = y > 0 ? -nx : 0;
      const yp = y < ny - 1 ? nx : 0;
      const dy = ((yp - ym) / nx) * sy || 1;
      for (let x = 0; x < nx; x++, i++) {
        const xm = x > 0 ? -1 : 0;
        const xp = x < nx - 1 ? 1 : 0;
        const dx = (xp - xm) * sx || 1;
        const gx = (smooth[i + xp]! - smooth[i + xm]!) / dx;
        const gy = (smooth[i + yp]! - smooth[i + ym]!) / dy;
        const gz = (smooth[i + zp]! - smooth[i + zm]!) / dz;
        const gm = Math.sqrt(gx * gx + gy * gy + gz * gz);
        const o = i * 4;
        if (gm === 0) {
          gradient[o] = gradient[o + 1] = gradient[o + 2] = 128;
          continue;
        }
        magnitudes[i] = gm;
        const enc = Math.sqrt(Math.min(1, gm / GRADIENT_ENCODING_MAX));
        const k = enc / gm;
        gradient[o] = Math.round(127.5 + 127.5 * gx * k);
        gradient[o + 1] = Math.round(127.5 + 127.5 * gy * k);
        gradient[o + 2] = Math.round(127.5 + 127.5 * gz * k);
        gradient[o + 3] = Math.round(255 * enc);
      }
    }
  }

  const [gradientReference] = percentilesOf(
    magnitudes,
    (g) => g > 0,
    count,
    [0.9],
  ) as [number];

  return {
    data,
    gradient,
    boundary,
    shape: [nx, ny, nz],
    spacing: [sx, sy, sz],
    textureToWorld: textureToWorldMatrix(volume),
    tissueBox: { min, max },
    gradientReference: gradientReference > 0 ? gradientReference : GRADIENT_ENCODING_MAX / 10,
  };
}

/** Separable [1 2 1]/4 smoothing along each axis (edges clamp). */
function binomialSmooth(values: Float32Array, shape: [number, number, number]): Float32Array {
  const [nx, ny, nz] = shape;
  let src: Float32Array = values;
  let dst: Float32Array = new Float32Array(values.length);
  const strides = [1, nx, nx * ny];
  const sizes = [nx, ny, nz];
  for (let axis = 0; axis < 3; axis++) {
    const stride = strides[axis]!;
    const size = sizes[axis]!;
    if (size < 3) continue;
    for (let i = 0; i < src.length; i++) {
      const pos = Math.floor(i / stride) % size;
      const lo = pos > 0 ? src[i - stride]! : src[i]!;
      const hi = pos < size - 1 ? src[i + stride]! : src[i]!;
      dst[i] = 0.25 * lo + 0.5 * src[i]! + 0.25 * hi;
    }
    const next = src === values ? new Float32Array(values.length) : src;
    src = dst;
    dst = next;
  }
  return src;
}

/** Window one modality and pack it for the GPU. */
export function prepareVolumeForRendering(
  volume: NiftiVolume,
  options: { lowPct?: number; highPct?: number; noiseFloor?: number } = {},
): PreparedVolume | null {
  const normalized = normalizeModality(volume, options);
  return normalized ? packForRendering(normalized) : null;
}

/** affine · translate(-½,-½,-½) · scale(nx,ny,nz), row-major. */
export function textureToWorldMatrix(volume: Pick<NiftiVolume, "affine" | "shape">): Float64Array {
  const a = voxelToWorldMatrix(volume as NiftiVolume);
  const [nx, ny, nz] = volume.shape;
  const out = new Float64Array(16);
  for (let r = 0; r < 4; r++) {
    const row = r * 4;
    out[row] = a[row]! * nx;
    out[row + 1] = a[row + 1]! * ny;
    out[row + 2] = a[row + 2]! * nz;
    out[row + 3] = a[row + 3]! - 0.5 * (a[row]! + a[row + 1]! + a[row + 2]!);
  }
  return out;
}

/**
 * World-mm corners of a voxel box (voxel faces, i.e. centres ± ½), via the
 * volume's own affine. Used for camera framing on the actual anatomy.
 */
export function voxelBoxWorldCorners(
  volume: Pick<NiftiVolume, "affine" | "shape">,
  box: VoxelBox,
): [number, number, number][] {
  const a = voxelToWorldMatrix(volume as NiftiVolume);
  const corners: [number, number, number][] = [];
  for (let c = 0; c < 8; c++) {
    const p = [
      c & 1 ? box.max[0] + 0.5 : box.min[0] - 0.5,
      c & 2 ? box.max[1] + 0.5 : box.min[1] - 0.5,
      c & 4 ? box.max[2] + 0.5 : box.min[2] - 0.5,
    ];
    corners.push([0, 1, 2].map(
      (r) => a[r * 4]! * p[0]! + a[r * 4 + 1]! * p[1]! + a[r * 4 + 2]! * p[2]! + a[r * 4 + 3]!,
    ) as [number, number, number]);
  }
  return corners;
}

// ─── Segmentation-derived quantities ────────────────────────────────────────

/** Physical volume of one voxel in mm³, from the header spacing. */
export function voxelVolumeMm3(volume: Pick<NiftiVolume, "spacing">): number {
  const [sx, sy, sz] = volume.spacing;
  return sx * sy * sz;
}

export interface LabelCounts {
  ncr: number;
  ed: number;
  et: number;
}

/** Voxel counts of the BraTS labels 1 (NCR), 2 (ED), 4 (ET). */
export function countBratsLabels(seg: NiftiVolume): LabelCounts {
  let ncr = 0;
  let ed = 0;
  let et = 0;
  for (let i = 0; i < seg.data.length; i++) {
    const label = Math.round(seg.data[i]!);
    if (label === 1) ncr++;
    else if (label === 2) ed++;
    else if (label === 4) et++;
  }
  return { ncr, ed, et };
}

/** Voxel counts → cm³ for the BraTS evaluation regions (WT ⊇ TC ⊇ ET). */
export function bratsRegionVolumes(seg: NiftiVolume): { wt: number; tc: number; et: number } {
  const { ncr, ed, et } = countBratsLabels(seg);
  const cm3 = (voxels: number) => (voxels * voxelVolumeMm3(seg)) / 1000;
  return { wt: cm3(ncr + ed + et), tc: cm3(ncr + et), et: cm3(et) };
}

/** Inclusive voxel bounding box of every voxel whose label is in `labels`. */
export function labelBoundingBox(seg: NiftiVolume, labels: readonly number[]): VoxelBox | null {
  const [nx, ny, nz] = seg.shape;
  const set = new Set(labels);
  const min: [number, number, number] = [nx, ny, nz];
  const max: [number, number, number] = [-1, -1, -1];
  for (let z = 0, i = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++, i++) {
        if (!set.has(Math.round(seg.data[i]!))) continue;
        if (x < min[0]) min[0] = x;
        if (x > max[0]) max[0] = x;
        if (y < min[1]) min[1] = y;
        if (y > max[1]) max[1] = y;
        if (z < min[2]) min[2] = z;
        if (z > max[2]) max[2] = z;
      }
    }
  }
  return max[0] < 0 ? null : { min, max };
}

/** Mean voxel index of every voxel whose label is in `labels`, or null if none. */
export function labelCentroid(seg: NiftiVolume, labels: readonly number[]): [number, number, number] | null {
  const [nx, ny, nz] = seg.shape;
  const set = new Set(labels);
  let sx = 0, sy = 0, sz = 0, n = 0;
  for (let z = 0, i = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++, i++) {
        if (!set.has(Math.round(seg.data[i]!))) continue;
        sx += x; sy += y; sz += z; n++;
      }
    }
  }
  return n === 0 ? null : [sx / n, sy / n, sz / n];
}

/**
 * Segmentation labels packed for the GPU (R8, nearest filtering), used only to
 * draw the segmentation boundary on the 3D slice planes.
 */
export function packLabels(seg: NiftiVolume): Uint8Array {
  const out = new Uint8Array(seg.data.length);
  for (let i = 0; i < seg.data.length; i++) {
    const label = Math.round(seg.data[i]!);
    out[i] = label > 0 && label < 256 ? label : 0;
  }
  return out;
}
