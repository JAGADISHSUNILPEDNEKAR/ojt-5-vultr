import { describe, expect, it } from "vitest";

import type { NiftiVolume } from "../types/viewer";
import { generateMeshForLabel, generateMeshForLabelSet, smoothMesh } from "./meshGeneration";
import {
  bratsRegionVolumes,
  FUSION_WEIGHTS,
  fuseModalities,
  GRADIENT_ENCODING_MAX,
  labelBoundingBox,
  labelCentroid,
  normalizeModality,
  packLabels,
  prepareVolumeForRendering,
  textureToWorldMatrix,
  voxelBoxWorldCorners,
} from "./volumeRendering";
import { fitDistance, type Vec3 } from "./cameraFraming";
import { REGION_SCHEMES, labelMask } from "./tumorRegions";

function volume(
  n: number,
  fill: (x: number, y: number, z: number) => number,
  affine = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
): NiftiVolume {
  const data = new Float32Array(n * n * n);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) data[x + y * n + z * n * n] = fill(x, y, z);
  return { data, shape: [n, n, n], affine: new Float64Array(affine), spacing: [1, 1, 1] };
}

function apply(m: Float64Array, p: [number, number, number]) {
  return [0, 1, 2].map((r) => m[r * 4]! * p[0] + m[r * 4 + 1]! * p[1] + m[r * 4 + 2]! * p[2] + m[r * 4 + 3]!);
}

describe("prepareVolumeForRendering", () => {
  it("returns null for an all-background volume", () => {
    expect(prepareVolumeForRendering(volume(6, () => 0))).toBeNull();
  });

  it("keeps background at 0 and maps tissue into 1..255 preserving intensity order", () => {
    const vol = volume(8, (x) => (x === 0 ? 0 : x * 100));
    const prepared = prepareVolumeForRendering(vol, { lowPct: 0, highPct: 1 })!;
    const at = (x: number) => prepared.data[x]!;
    expect(at(0)).toBe(0);
    for (let x = 1; x < 7; x++) {
      expect(at(x)).toBeGreaterThanOrEqual(1);
      expect(at(x + 1)).toBeGreaterThan(at(x));
    }
    expect(at(7)).toBe(255);
  });

  it("windows out a few extreme voxels so they cannot flatten tissue contrast", () => {
    const vol = volume(10, (x, y, z) => (x === 0 && y === 0 && z === 0 ? 1e6 : 100 + x * 10));
    const prepared = prepareVolumeForRendering(vol)!;
    // Tissue from 100 to 190 still spans most of the 8-bit range.
    expect(prepared.data[9 + 10]! - prepared.data[1 + 10]!).toBeGreaterThan(150);
  });
});

describe("textureToWorldMatrix", () => {
  it("maps texture coordinates of voxel centres onto the NIfTI affine", () => {
    const affine = [-1, 0, 0, 5, 0, -1, 0, 239, 0, 0, 2, -17, 0, 0, 0, 1];
    const vol = volume(4, () => 1, affine);
    const m = textureToWorldMatrix(vol);
    // Voxel (i,j,k) centre sits at texture coordinate (i+½)/n.
    for (const [i, j, k] of [[0, 0, 0], [3, 1, 2]] as const) {
      const tex = apply(m, [(i + 0.5) / 4, (j + 0.5) / 4, (k + 0.5) / 4]);
      expect(tex[0]).toBeCloseTo(5 - i);
      expect(tex[1]).toBeCloseTo(239 - j);
      expect(tex[2]).toBeCloseTo(-17 + 2 * k);
    }
  });
});

describe("bratsRegionVolumes", () => {
  it("computes nested WT ⊇ TC ⊇ ET volumes in cm³", () => {
    const seg = volume(20, (x) => (x < 2 ? 1 : x < 5 ? 2 : x < 6 ? 4 : 0));
    const v = bratsRegionVolumes(seg);
    // 400 voxels per x-slab at 1 mm³.
    expect(v.wt).toBeCloseTo((6 * 400) / 1000);
    expect(v.tc).toBeCloseTo((3 * 400) / 1000);
    expect(v.et).toBeCloseTo(400 / 1000);
  });
});

describe("smoothMesh", () => {
  const sphere = generateMeshForLabel(
    volume(30, (x, y, z) => ((x - 15) ** 2 + (y - 15) ** 2 + (z - 15) ** 2 <= 100 ? 1 : 0)),
    1,
  )!;

  function radii(vertices: Float32Array) {
    const r: number[] = [];
    for (let i = 0; i < vertices.length; i += 3)
      r.push(Math.hypot(vertices[i]! - 15, vertices[i + 1]! - 15, vertices[i + 2]! - 15));
    const mean = r.reduce((a, b) => a + b, 0) / r.length;
    const sd = Math.sqrt(r.reduce((a, b) => a + (b - mean) ** 2, 0) / r.length);
    return { mean, sd };
  }

  it("keeps connectivity and removes voxel staircase without shrinking the surface", () => {
    const smoothed = smoothMesh(sphere);
    expect(smoothed.indices).toBe(sphere.indices);
    expect(smoothed.vertices.length).toBe(sphere.vertices.length);
    const before = radii(sphere.vertices);
    const after = radii(smoothed.vertices);
    expect(after.sd).toBeLessThan(before.sd * 0.6);
    expect(Math.abs(after.mean - before.mean)).toBeLessThan(0.5);
  });

  it("does not modify the input mesh", () => {
    const copy = Float32Array.from(sphere.vertices);
    smoothMesh(sphere);
    expect(sphere.vertices).toEqual(copy);
  });
});

describe("prepareVolumeForRendering geometry", () => {
  it("bounds the tissue voxels exactly, from this volume's data", () => {
    const vol = volume(12, (x, y, z) => (x >= 3 && x <= 8 && y >= 2 && y <= 5 && z >= 4 && z <= 10 ? 50 : 0));
    const prepared = prepareVolumeForRendering(vol)!;
    expect(prepared.tissueBox).toEqual({ min: [3, 2, 4], max: [8, 5, 10] });
  });

  it("encodes the intensity gradient direction and magnitude", () => {
    // Intensity ramps along +x only: gradient points +x with constant magnitude.
    const vol = volume(10, (x) => 10 + x * 10);
    const p = prepareVolumeForRendering(vol, { lowPct: 0, highPct: 1 })!;
    const i = (5 + 5 * 10 + 5 * 100) * 4;
    const [r, g, b, a] = [p.gradient[i]!, p.gradient[i + 1]!, p.gradient[i + 2]!, p.gradient[i + 3]!];
    expect(r).toBeGreaterThan(160); // +x
    expect(Math.abs(g - 128)).toBeLessThanOrEqual(1);
    expect(Math.abs(b - 128)).toBeLessThanOrEqual(1);
    // Decoded |∇| ≈ window step per mm (1/9 of the 0..1 range per voxel).
    const decoded = (a / 255) ** 2 * GRADIENT_ENCODING_MAX;
    expect(decoded).toBeGreaterThan(0.08);
    expect(decoded).toBeLessThan(0.13);
  });

  it("measures gradients per millimetre on anisotropic grids", () => {
    const fill = (x: number) => 10 + x * 10;
    const iso = prepareVolumeForRendering(volume(10, fill), { lowPct: 0, highPct: 1 })!;
    const aniso = prepareVolumeForRendering({ ...volume(10, fill), spacing: [2, 1, 1] }, { lowPct: 0, highPct: 1 })!;
    const i = (5 + 5 * 10 + 5 * 100) * 4 + 3;
    expect(aniso.gradient[i]!).toBeLessThan(iso.gradient[i]!);
  });
});

describe("fuseModalities", () => {
  it("uses documented equal weights", () => {
    expect(Object.values(FUSION_WEIGHTS)).toEqual([0.25, 0.25, 0.25, 0.25]);
  });

  it("averages windowed modalities voxel by voxel and keeps background at 0", () => {
    const a = normalizeModality(volume(4, (x) => (x === 0 ? 0 : x)), { lowPct: 0, highPct: 1 })!;
    const b = normalizeModality(volume(4, (x) => (x === 0 ? 0 : 4 - x)), { lowPct: 0, highPct: 1 })!;
    const fused = fuseModalities([
      { modality: "t1", volume: a },
      { modality: "t2", volume: b },
    ])!;
    expect(fused.values[0]).toBe(0);
    for (const x of [1, 2, 3]) expect(fused.values[x]).toBeCloseTo((a.values[x]! + b.values[x]!) / 2, 6);
  });

  it("averages only modalities that contain tissue at a voxel", () => {
    const a = normalizeModality(volume(4, (x) => (x === 0 ? 0 : 7)), { lowPct: 0, highPct: 1 })!;
    const b = normalizeModality(volume(4, (x) => (x <= 1 ? 0 : 7)), { lowPct: 0, highPct: 1 })!;
    const fused = fuseModalities([
      { modality: "t1", volume: a },
      { modality: "flair", volume: b },
    ])!;
    expect(fused.values[1]).toBeCloseTo(a.values[1]!, 6);
  });
});

describe("segmentation helpers", () => {
  const seg = volume(10, (x, y, z) => (x >= 2 && x <= 4 && y === 5 && z >= 1 && z <= 2 ? 2 : x === 7 && y === 7 && z === 7 ? 4 : 0));

  it("bounds and centres label sets on the voxel grid", () => {
    expect(labelBoundingBox(seg, [2])).toEqual({ min: [2, 5, 1], max: [4, 5, 2] });
    expect(labelBoundingBox(seg, [1, 2, 4])).toEqual({ min: [2, 5, 1], max: [7, 7, 7] });
    expect(labelBoundingBox(seg, [1])).toBeNull();
    expect(labelCentroid(seg, [2])).toEqual([3, 5, 1.5]);
    expect(labelCentroid(seg, [1])).toBeNull();
  });

  it("packs labels unchanged for the GPU", () => {
    const packed = packLabels(seg);
    expect(packed[2 + 5 * 10 + 1 * 100]).toBe(2);
    expect(packed[7 + 7 * 10 + 7 * 100]).toBe(4);
  });

  it("places voxel-box corners with the volume's affine", () => {
    const affine = [-1, 0, 0, 100, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1];
    const corners = voxelBoxWorldCorners({ affine: new Float64Array(affine), shape: [10, 10, 10] }, { min: [0, 0, 0], max: [3, 3, 3] });
    const xs = corners.map((c) => c[0]);
    const zs = corners.map((c) => c[2]);
    expect(Math.min(...xs)).toBeCloseTo(96.5);
    expect(Math.max(...xs)).toBeCloseTo(100.5);
    expect(Math.min(...zs)).toBeCloseTo(-1);
    expect(Math.max(...zs)).toBeCloseTo(7);
  });
});

describe("nested tumor regions", () => {
  it("defines WT ⊇ TC ⊇ ET and the stored labels from BraTS labels only", () => {
    const [wt, tc, et] = REGION_SCHEMES.brats.regions;
    expect(wt.labels).toEqual([1, 2, 4]);
    expect(tc.labels).toEqual([1, 4]);
    expect(et.labels).toEqual([4]);
    expect(REGION_SCHEMES.labels.regions.map((r) => r.labels)).toEqual([[2], [1], [4]]);
    expect(labelMask([1, 4])).toBe(0b10010);
  });

  it("builds a whole-tumor surface around exactly the union of labels", () => {
    // Two touching slabs: label 2 at x∈[2,4], label 4 at x∈[5,6].
    const seg = volume(12, (x, y, z) => (y >= 3 && y <= 8 && z >= 3 && z <= 8 ? (x >= 2 && x <= 4 ? 2 : x >= 5 && x <= 6 ? 4 : 0) : 0));
    const wt = generateMeshForLabelSet(seg, [1, 2, 4], 0)!;
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < wt.vertices.length; i += 3) {
      min = Math.min(min, wt.vertices[i]!);
      max = Math.max(max, wt.vertices[i]!);
    }
    // Marching cubes at the 0.5 level: half a voxel outside the outer voxel centres.
    expect(min).toBeCloseTo(1.5);
    expect(max).toBeCloseTo(6.5);
    expect(generateMeshForLabelSet(seg, [1], 0)).toBeNull();
  });
});

describe("fitDistance", () => {
  const box: Vec3[] = [];
  for (let c = 0; c < 8; c++) box.push([c & 1 ? 70 : -70, c & 2 ? 60 : -60, c & 4 ? 85 : -85]);

  function projected(dist: number, dir: Vec3, fov: number, aspect: number) {
    const len = Math.hypot(...dir);
    const back: Vec3 = [dir[0] / len, dir[1] / len, dir[2] / len];
    const right = (() => {
      const r: Vec3 = [back[2], 0, -back[0]];
      const l = Math.hypot(...r);
      return [r[0] / l, r[1] / l, r[2] / l] as Vec3;
    })();
    const up: Vec3 = [
      back[1] * right[2] - back[2] * right[1],
      back[2] * right[0] - back[0] * right[2],
      back[0] * right[1] - back[1] * right[0],
    ];
    const t = Math.tan((fov * Math.PI) / 360);
    return box.map((p) => {
      const depth = dist - (p[0] * back[0] + p[1] * back[1] + p[2] * back[2]);
      return [
        (p[0] * right[0] + p[1] * right[1] + p[2] * right[2]) / (depth * t * aspect),
        (p[0] * up[0] + p[1] * up[1] + p[2] * up[2]) / (depth * t),
      ];
    });
  }

  it("keeps every corner inside the viewport and touches its margin", () => {
    const dir: Vec3 = [1, 0.3, 0.22];
    const d = fitDistance(box, dir, [0, 1, 0], 30, 1.6, 0.05);
    const ndc = projected(d, dir, 30, 1.6);
    const extent = Math.max(...ndc.flat().map(Math.abs));
    expect(extent).toBeLessThanOrEqual(0.9 + 1e-6);
    expect(extent).toBeGreaterThan(0.89);
  });

  it("frames tighter than the bounding sphere", () => {
    const d = fitDistance(box, [1, 0, 0], [0, 1, 0], 30, 1.6, 0);
    const radius = Math.hypot(70, 60, 85);
    expect(d).toBeLessThan(radius / Math.sin((15 * Math.PI) / 180));
  });
});
