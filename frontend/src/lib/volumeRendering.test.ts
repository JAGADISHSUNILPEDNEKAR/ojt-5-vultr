import { describe, expect, it } from "vitest";

import type { NiftiVolume } from "../types/viewer";
import { generateMeshForLabel, smoothMesh } from "./meshGeneration";
import {
  bratsRegionVolumes,
  prepareVolumeForRendering,
  textureToWorldMatrix,
} from "./volumeRendering";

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
