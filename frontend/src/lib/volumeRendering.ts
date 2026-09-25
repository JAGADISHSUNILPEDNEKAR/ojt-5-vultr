/**
 * Preparation of a patient's MRI volume for GPU direct volume rendering.
 *
 * The 3D viewer ray-marches the MRI voxels themselves (no surface model, no
 * template): every sample drawn on screen is a trilinear interpolation of this
 * patient's acquired intensities. This module only rescales those intensities
 * into an 8-bit 3D texture and builds the voxel → world matrix that places the
 * texture in the same NIfTI world frame (RAS+, mm) as the tumor meshes.
 */

import type { NiftiVolume } from "../types/viewer";
import { voxelToWorldMatrix } from "./meshGeneration";

export interface PreparedVolume {
  /** Rescaled intensities, x-fastest (NIfTI order). 0 = background. */
  data: Uint8Array;
  shape: [number, number, number];
  /**
   * Row-major 4×4 matrix mapping texture coordinates [0,1]³ to world mm:
   * affine · translate(-½) · scale(shape). Texture coordinate (i+½)/n lands
   * exactly on voxel centre i, as the NIfTI affine defines it.
   */
  textureToWorld: Float64Array;
  /** Intensity window used for rescaling (robust percentiles of tissue). */
  window: [number, number];
}

const PERCENTILE_SAMPLES = 262_144;

/**
 * Rescale a skull-stripped MRI volume to 8 bits for the GPU.
 *
 * Background (≤ noiseFloor) stays exactly 0 so the shader can tell tissue from
 * air. Tissue is windowed between its `lowPct` and `highPct` intensity
 * percentiles and mapped to 1..255, so a few hot voxels cannot flatten the
 * contrast of the rest of the brain.
 */
export function prepareVolumeForRendering(
  volume: NiftiVolume,
  { lowPct = 0.005, highPct = 0.995, noiseFloor = 1e-3 } = {},
): PreparedVolume | null {
  const { data, shape } = volume;

  let tissue = 0;
  for (let i = 0; i < data.length; i++) if (data[i]! > noiseFloor) tissue++;
  if (tissue === 0) return null;

  // Exact percentiles of an evenly strided sample of tissue voxels (a
  // histogram would collapse all tissue into one bin next to a hot outlier).
  const stride = Math.max(1, Math.floor(tissue / PERCENTILE_SAMPLES));
  const sample = new Float32Array(Math.ceil(tissue / stride));
  let seen = 0;
  let n = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i]!;
    if (!(v > noiseFloor)) continue;
    if (seen++ % stride === 0) sample[n++] = v;
  }
  const sorted = sample.subarray(0, n).sort();
  const at = (pct: number) => sorted[Math.min(n - 1, Math.max(0, Math.round(pct * (n - 1))))]!;
  const lo = at(lowPct);
  const hi = at(highPct);
  const range = hi > lo ? hi - lo : 1;

  const out = new Uint8Array(data.length);
  for (let i = 0; i < data.length; i++) {
    const v = data[i]!;
    if (!(v > noiseFloor)) continue;
    const t = Math.min(1, Math.max(0, (v - lo) / range));
    out[i] = 1 + Math.round(t * 254);
  }

  return {
    data: out,
    shape: [shape[0], shape[1], shape[2]],
    textureToWorld: textureToWorldMatrix(volume),
    window: [lo, hi],
  };
}

/** affine · translate(-½,-½,-½) · scale(nx,ny,nz), row-major. */
export function textureToWorldMatrix(volume: NiftiVolume): Float64Array {
  const a = voxelToWorldMatrix(volume);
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

/** Voxel counts → cm³ for the BraTS evaluation regions (WT ⊇ TC ⊇ ET). */
export function bratsRegionVolumes(seg: NiftiVolume): { wt: number; tc: number; et: number } {
  let ncr = 0;
  let ed = 0;
  let et = 0;
  for (let i = 0; i < seg.data.length; i++) {
    const label = Math.round(seg.data[i]!);
    if (label === 1) ncr++;
    else if (label === 2) ed++;
    else if (label === 4) et++;
  }
  const [sx, sy, sz] = seg.spacing;
  const cm3 = (voxels: number) => (voxels * sx * sy * sz) / 1000;
  return { wt: cm3(ncr + ed + et), tc: cm3(ncr + et), et: cm3(et) };
}
