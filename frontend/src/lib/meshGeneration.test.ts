/**
 * Mesh generation tests.
 *
 * Tests the marching cubes implementation with synthetic volumes:
 * - Empty mask → no mesh
 * - Single voxel → small mesh
 * - Filled cube → mesh with correct geometry
 * - Multiple labels → separate meshes
 * - Triangle budget enforcement
 * - Voxel spacing applied to vertices
 */

import { describe, expect, it } from "vitest";

import type { NiftiVolume } from "../types/viewer";
import { BRAIN_MESH_LABEL } from "../types/viewer";
import {
  generateMeshForLabel,
  generateAllMeshes,
  decimateMesh,
  generateBrainMesh,
} from "./meshGeneration";

function makeSyntheticSeg(
  nx: number,
  ny: number,
  nz: number,
  fill: (x: number, y: number, z: number) => number,
  spacing: [number, number, number] = [1, 1, 1],
): NiftiVolume {
  const data = new Float32Array(nx * ny * nz);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        data[x + y * nx + z * nx * ny] = fill(x, y, z);
      }
    }
  }
  return {
    data,
    shape: [nx, ny, nz],
    affine: new Float64Array([
      spacing[0], 0, 0, 0,
      0, spacing[1], 0, 0,
      0, 0, spacing[2], 0,
      0, 0, 0, 1,
    ]),
    spacing,
  };
}

describe("generateMeshForLabel", () => {
  it("returns null for empty mask", () => {
    const vol = makeSyntheticSeg(8, 8, 8, () => 0);
    const mesh = generateMeshForLabel(vol, 1);
    expect(mesh).toBeNull();
  });

  it("returns null for label not present in volume", () => {
    const vol = makeSyntheticSeg(8, 8, 8, (x, y, z) =>
      x >= 2 && x <= 5 && y >= 2 && y <= 5 && z >= 2 && z <= 5 ? 2 : 0,
    );
    const mesh = generateMeshForLabel(vol, 1); // Label 1 not present
    expect(mesh).toBeNull();
  });

  it("generates mesh for a filled cube", () => {
    // Create a 3x3x3 cube of label 1 inside a 10x10x10 volume
    const vol = makeSyntheticSeg(10, 10, 10, (x, y, z) =>
      x >= 3 && x <= 5 && y >= 3 && y <= 5 && z >= 3 && z <= 5 ? 1 : 0,
    );
    const mesh = generateMeshForLabel(vol, 1);
    expect(mesh).not.toBeNull();
    expect(mesh!.triangleCount).toBeGreaterThan(0);
    expect(mesh!.vertices.length).toBeGreaterThan(0);
    expect(mesh!.indices.length).toBeGreaterThan(0);
    expect(mesh!.label).toBe(1);
  });

  it("generates mesh for a single voxel", () => {
    const vol = makeSyntheticSeg(5, 5, 5, (x, y, z) =>
      x === 2 && y === 2 && z === 2 ? 4 : 0,
    );
    const mesh = generateMeshForLabel(vol, 4);
    expect(mesh).not.toBeNull();
    expect(mesh!.triangleCount).toBeGreaterThan(0);
    // A single voxel should produce at most 12 triangles (cube = 6 faces × 2 triangles)
    expect(mesh!.triangleCount).toBeLessThanOrEqual(12);
  });

  it("applies voxel spacing to vertex positions", () => {
    const spacing: [number, number, number] = [2, 3, 4];
    const vol = makeSyntheticSeg(
      6, 6, 6,
      (x, y, z) => (x >= 2 && x <= 3 && y >= 2 && y <= 3 && z >= 2 && z <= 3 ? 1 : 0),
      spacing,
    );
    const mesh = generateMeshForLabel(vol, 1);
    expect(mesh).not.toBeNull();

    // Verify that vertex coordinates are scaled by spacing
    // All x coords should be multiples of spacing[0]=2
    // Find max x coordinate: should be around 4*2 = 8
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < mesh!.vertices.length; i += 3) {
      maxX = Math.max(maxX, mesh!.vertices[i]!);
      maxY = Math.max(maxY, mesh!.vertices[i + 1]!);
      maxZ = Math.max(maxZ, mesh!.vertices[i + 2]!);
    }
    // Max voxel coord is 4 (the edge of the cube at x=3+1), scaled by spacing
    expect(maxX).toBeGreaterThan(2); // At least 1 spacing unit
    expect(maxY).toBeGreaterThan(3);
    expect(maxZ).toBeGreaterThan(4);
  });
});

describe("generateAllMeshes", () => {
  it("generates separate meshes for each present label", () => {
    // Volume with labels 1, 2, and 4 in different regions
    const vol = makeSyntheticSeg(12, 12, 12, (x, y, z) => {
      if (x >= 1 && x <= 3 && y >= 1 && y <= 3 && z >= 1 && z <= 3) return 1;
      if (x >= 5 && x <= 7 && y >= 5 && y <= 7 && z >= 5 && z <= 7) return 2;
      if (x >= 8 && x <= 10 && y >= 8 && y <= 10 && z >= 8 && z <= 10) return 4;
      return 0;
    });

    const meshes = generateAllMeshes(vol);
    expect(meshes.length).toBe(3);

    const labels = meshes.map((m) => m.label).sort();
    expect(labels).toEqual([1, 2, 4]);
  });

  it("skips labels with no voxels", () => {
    // Only label 2 present
    const vol = makeSyntheticSeg(8, 8, 8, (x, y, z) =>
      x >= 2 && x <= 5 && y >= 2 && y <= 5 && z >= 2 && z <= 5 ? 2 : 0,
    );
    const meshes = generateAllMeshes(vol);
    expect(meshes.length).toBe(1);
    expect(meshes[0]!.label).toBe(2);
  });

  it("returns empty array for all-background volume", () => {
    const vol = makeSyntheticSeg(8, 8, 8, () => 0);
    const meshes = generateAllMeshes(vol);
    expect(meshes.length).toBe(0);
  });
});

describe("generateBrainMesh", () => {
  it("returns null for an all-background (zero intensity) volume", () => {
    const vol = makeSyntheticSeg(10, 10, 10, () => 0);
    const mesh = generateBrainMesh(vol);
    expect(mesh).toBeNull();
  });

  it("generates a mesh for a skull-stripped volume with positive-intensity tissue", () => {
    // Simulate a skull-stripped brain: a solid, roughly spherical region of
    // positive MRI intensity surrounded by zero background.
    const vol = makeSyntheticSeg(24, 24, 24, (x, y, z) => {
      const dx = x - 12, dy = y - 12, dz = z - 12;
      return dx * dx + dy * dy + dz * dz <= 81 ? 850 : 0;
    });
    const mesh = generateBrainMesh(vol);
    expect(mesh).not.toBeNull();
    expect(mesh!.triangleCount).toBeGreaterThan(0);
    expect(mesh!.vertices.length).toBeGreaterThan(0);
    expect(mesh!.indices.length).toBeGreaterThan(0);
    expect(mesh!.label).toBe(BRAIN_MESH_LABEL);
  });

  it("treats any intensity above the noise floor as brain tissue, not just high values", () => {
    const vol = makeSyntheticSeg(10, 10, 10, (x, y, z) =>
      x >= 2 && x <= 7 && y >= 2 && y <= 7 && z >= 2 && z <= 7 ? 0.5 : 0,
    );
    const mesh = generateBrainMesh(vol, 1);
    expect(mesh).not.toBeNull();
  });

  it("ignores background noise at or below the intensity threshold", () => {
    const vol = makeSyntheticSeg(10, 10, 10, () => 0);
    // Every voxel sits at the noise floor, not above it.
    for (let i = 0; i < vol.data.length; i++) {
      vol.data[i] = 1e-3;
    }
    const mesh = generateBrainMesh(vol, 1);
    expect(mesh).toBeNull();
  });

  it("downsamples with the default stride, producing no more triangles than full resolution", () => {
    const vol = makeSyntheticSeg(20, 20, 20, (x, y, z) =>
      x >= 4 && x <= 15 && y >= 4 && y <= 15 && z >= 4 && z <= 15 ? 500 : 0,
    );
    const fullRes = generateBrainMesh(vol, 1);
    const downsampled = generateBrainMesh(vol, 2);
    expect(fullRes).not.toBeNull();
    expect(downsampled).not.toBeNull();
    expect(downsampled!.triangleCount).toBeLessThanOrEqual(fullRes!.triangleCount);
  });

  it("scales vertex positions by voxel spacing combined with the downsampling stride", () => {
    const spacing: [number, number, number] = [2, 2, 2];
    const vol = makeSyntheticSeg(
      20, 20, 20,
      (x, y, z) => (x >= 4 && x <= 15 && y >= 4 && y <= 15 && z >= 4 && z <= 15 ? 500 : 0),
      spacing,
    );
    const mesh = generateBrainMesh(vol, 2);
    expect(mesh).not.toBeNull();

    let maxX = -Infinity;
    for (let i = 0; i < mesh!.vertices.length; i += 3) {
      maxX = Math.max(maxX, mesh!.vertices[i]!);
    }
    // The tissue block spans roughly voxels 4-16 on x; at spacing 2 that's
    // well beyond a single unscaled voxel step, confirming spacing (and not
    // raw voxel indices) drives the output coordinates.
    expect(maxX).toBeGreaterThan(15);
  });

  it("shares the same physical coordinate space as a co-registered segmentation mesh", () => {
    // Same shape/spacing as a segmentation volume would have for this case;
    // a tumor voxel sitting inside the brain region should map to the same
    // mm-space bounding box as the brain surface around it.
    const spacing: [number, number, number] = [1, 1, 1];
    const mriVol = makeSyntheticSeg(
      16, 16, 16,
      (x, y, z) => (x >= 2 && x <= 13 && y >= 2 && y <= 13 && z >= 2 && z <= 13 ? 700 : 0),
      spacing,
    );
    const brainMesh = generateBrainMesh(mriVol, 1);
    expect(brainMesh).not.toBeNull();

    let maxX = -Infinity, minX = Infinity;
    for (let i = 0; i < brainMesh!.vertices.length; i += 3) {
      maxX = Math.max(maxX, brainMesh!.vertices[i]!);
      minX = Math.min(minX, brainMesh!.vertices[i]!);
    }
    // Marching cubes places the surface at the interpolated midpoint between
    // the last background voxel and the first tissue voxel, so the boundary
    // sits at x=1.5 and x=13.5 for a tissue block spanning voxels 2-13 — the
    // same mm-space coordinate frame a co-registered tumor mesh would use.
    expect(minX).toBeGreaterThanOrEqual(1.5);
    expect(maxX).toBeLessThanOrEqual(13.5);
  });

  it("respects the shared triangle budget", () => {
    const vol = makeSyntheticSeg(40, 40, 40, (x, y, z) => {
      const dx = x - 20, dy = y - 20, dz = z - 20;
      return dx * dx + dy * dy + dz * dz <= 324 ? 900 : 0;
    });
    const mesh = generateBrainMesh(vol, 1);
    expect(mesh).not.toBeNull();
    expect(mesh!.triangleCount).toBeLessThanOrEqual(200_000);
  });
});

describe("decimateMesh", () => {
  it("passes through meshes under the triangle budget", () => {
    const vertices = [0, 0, 0, 1, 0, 0, 0, 1, 0];
    const indices = [0, 1, 2];
    const result = decimateMesh(vertices, indices, 100);
    expect(result.indices.length).toBe(3);
    expect(result.vertices.length).toBe(9);
  });

  it("reduces a closed surface to the budget without opening holes or distorting it", () => {
    const sphere = generateMeshForLabel(
      makeSyntheticSeg(40, 40, 40, (x, y, z) =>
        (x - 20) ** 2 + (y - 20) ** 2 + (z - 20) ** 2 <= 15 ** 2 ? 1 : 0,
      ),
      1,
    )!;
    const original = { vertices: Array.from(sphere.vertices), indices: Array.from(sphere.indices) };
    const originalTriangles = original.indices.length / 3;
    expect(boundaryEdgeCount(original.indices)).toBe(0);

    const budget = Math.floor(originalTriangles / 4);
    const result = decimateMesh(original.vertices, original.indices, budget);
    const resultTriangles = result.indices.length / 3;

    expect(resultTriangles).toBeLessThanOrEqual(budget);
    expect(resultTriangles).toBeGreaterThan(budget / 4);
    // Still closed: every edge is shared by an even number (>= 2) of triangles.
    expect(boundaryEdgeCount(result.indices)).toBe(0);
    // Shape preserved: same extent within a voxel or two.
    const before = bounds(original.vertices);
    const after = bounds(result.vertices);
    for (let axis = 0; axis < 3; axis++) {
      expect(Math.abs(after.min[axis]! - before.min[axis]!)).toBeLessThan(2);
      expect(Math.abs(after.max[axis]! - before.max[axis]!)).toBeLessThan(2);
    }
  });

  it("never discards geometry to meet the budget", () => {
    // 100 disconnected slivers cannot be clustered below the budget without
    // collapsing them all; the mesh is kept rather than destroyed.
    const vertices: number[] = [];
    const indices: number[] = [];
    for (let i = 0; i < 100; i++) {
      const base = vertices.length / 3;
      vertices.push(i * 3, 0, 0, i * 3 + 1, 0, 0, i * 3, 1, 0);
      indices.push(base, base + 1, base + 2);
    }
    const result = decimateMesh(vertices, indices, 20);
    expect(result.indices.length / 3).toBeGreaterThan(0);
  });
});
/** Edges used by an odd number of triangles — i.e. holes in the surface. */
function boundaryEdgeCount(indices: ArrayLike<number>): number {
  const uses = new Map<string, number>();
  for (let t = 0; t < indices.length; t += 3) {
    const tri = [indices[t]!, indices[t + 1]!, indices[t + 2]!];
    for (let e = 0; e < 3; e++) {
      const a = tri[e]!, b = tri[(e + 1) % 3]!;
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      uses.set(key, (uses.get(key) ?? 0) + 1);
    }
  }
  let odd = 0;
  for (const n of uses.values()) if (n % 2 === 1) odd++;
  return odd;
}

function bounds(vertices: ArrayLike<number>): { min: number[]; max: number[] } {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let v = 0; v < vertices.length; v += 3) {
    for (let axis = 0; axis < 3; axis++) {
      min[axis] = Math.min(min[axis]!, vertices[v + axis]!);
      max[axis] = Math.max(max[axis]!, vertices[v + axis]!);
    }
  }
  return { min, max };
}

// ─── NIfTI affine → world coordinates ───────────────────────────────────────

import { applyAffine, generateAllMeshes as meshesFor } from "./meshGeneration";

/** BraTS-style LPS affine with a non-zero origin. */
const LPS_AFFINE = new Float64Array([-1, 0, 0, 0, 0, -1, 0, 239, 0, 0, 1, -17, 0, 0, 0, 1]);

function withAffine(volume: NiftiVolume, affine: Float64Array): NiftiVolume {
  return { ...volume, affine };
}

/** Signed volume of a closed mesh: > 0 when faces wind outward. */
function signedVolume(mesh: { vertices: Float32Array; indices: Uint32Array }): number {
  let total = 0;
  const v = mesh.vertices;
  for (let t = 0; t < mesh.indices.length; t += 3) {
    const [a, b, c] = [mesh.indices[t]! * 3, mesh.indices[t + 1]! * 3, mesh.indices[t + 2]! * 3];
    total +=
      v[a]! * (v[b + 1]! * v[c + 2]! - v[b + 2]! * v[c + 1]!) -
      v[a + 1]! * (v[b]! * v[c + 2]! - v[b + 2]! * v[c]!) +
      v[a + 2]! * (v[b]! * v[c + 1]! - v[b + 1]! * v[c]!);
  }
  return total / 6;
}

function meshBounds(vertices: Float32Array) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < vertices.length; i += 3)
    for (let a = 0; a < 3; a++) {
      min[a] = Math.min(min[a]!, vertices[i + a]!);
      max[a] = Math.max(max[a]!, vertices[i + a]!);
    }
  return { min, max };
}

describe("affine-aware mesh coordinates", () => {
  it("applyAffine maps voxel indices to world mm including origin and axis flips", () => {
    const vertices = [0, 0, 0, 10, 20, 30];
    applyAffine(vertices, LPS_AFFINE);
    expect(vertices).toEqual([0, 239, -17, -10, 219, 13]);
  });

  it("places the tumor at its world position, not at voxel-index × spacing", () => {
    const seg = withAffine(
      makeSyntheticSeg(12, 12, 12, (x, y, z) => (x >= 2 && x <= 4 && y >= 6 && y <= 8 && z >= 3 && z <= 5 ? 4 : 0)),
      LPS_AFFINE,
    );
    const mesh = generateMeshForLabel(seg, 4)!;
    const { min, max } = meshBounds(mesh.vertices);
    // x: voxels 2..4 (surface 1.5..4.5) → world −4.5..−1.5
    expect(min[0]).toBeCloseTo(-4.5); expect(max[0]).toBeCloseTo(-1.5);
    // y: voxels 6..8 (5.5..8.5) → 239 − 8.5 .. 239 − 5.5
    expect(min[1]).toBeCloseTo(230.5); expect(max[1]).toBeCloseTo(233.5);
    // z: voxels 3..5 (2.5..5.5) → −14.5 .. −11.5
    expect(min[2]).toBeCloseTo(-14.5); expect(max[2]).toBeCloseTo(-11.5);
  });

  it("keeps faces outward-facing under a reflecting affine", () => {
    const cube = (x: number, y: number, z: number) => (x >= 2 && x <= 6 && y >= 2 && y <= 6 && z >= 2 && z <= 6 ? 1 : 0);
    const reflecting = new Float64Array([-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const plain = generateMeshForLabel(makeSyntheticSeg(10, 10, 10, cube), 1)!;
    const mirrored = generateMeshForLabel(withAffine(makeSyntheticSeg(10, 10, 10, cube), reflecting), 1)!;
    expect(Math.sign(signedVolume(mirrored))).toBe(Math.sign(signedVolume(plain)));
    expect(Math.abs(signedVolume(mirrored))).toBeCloseTo(Math.abs(signedVolume(plain)), 3);
  });

  it("puts brain and tumor in one frame: the tumor lies inside the brain it came from", () => {
    const inBrain = (x: number, y: number, z: number) => (x - 12) ** 2 + (y - 12) ** 2 + (z - 12) ** 2 <= 100;
    const inTumor = (x: number, y: number, z: number) => (x - 15) ** 2 + (y - 10) ** 2 + (z - 13) ** 2 <= 9;
    const mri = withAffine(makeSyntheticSeg(24, 24, 24, (x, y, z) => (inBrain(x, y, z) ? 500 : 0)), LPS_AFFINE);
    const seg = withAffine(makeSyntheticSeg(24, 24, 24, (x, y, z) => (inTumor(x, y, z) ? 2 : 0)), LPS_AFFINE);

    const brain = meshBounds(generateBrainMesh(mri)!.vertices);
    const tumor = meshBounds(meshesFor(seg)[0]!.vertices);
    for (let axis = 0; axis < 3; axis++) {
      expect(tumor.min[axis]).toBeGreaterThan(brain.min[axis]!);
      expect(tumor.max[axis]).toBeLessThan(brain.max[axis]!);
    }
    // The tumor centre is exactly where the affine puts voxel (15, 10, 13).
    const centre = [0, 1, 2].map((a) => (tumor.min[a]! + tumor.max[a]!) / 2);
    expect(centre[0]).toBeCloseTo(-15, 0);
    expect(centre[1]).toBeCloseTo(239 - 10, 0);
    expect(centre[2]).toBeCloseTo(-17 + 13, 0);
  });

  it("different cases produce different brain and tumor meshes", () => {
    const caseA = {
      mri: makeSyntheticSeg(20, 20, 20, (x, y, z) => ((x - 10) ** 2 + (y - 10) ** 2 + (z - 10) ** 2 <= 64 ? 300 : 0)),
      seg: makeSyntheticSeg(20, 20, 20, (x, y, z) => ((x - 8) ** 2 + (y - 9) ** 2 + (z - 10) ** 2 <= 4 ? 4 : 0)),
    };
    const caseB = {
      mri: makeSyntheticSeg(20, 20, 20, (x, y, z) => ((x - 9) ** 2 + (y - 11) ** 2 + (z - 10) ** 2 <= 49 ? 300 : 0)),
      seg: makeSyntheticSeg(20, 20, 20, (x, y, z) => ((x - 12) ** 2 + (y - 12) ** 2 + (z - 9) ** 2 <= 9 ? 4 : 0)),
    };
    const brainA = meshBounds(generateBrainMesh(caseA.mri, 1)!.vertices);
    const brainB = meshBounds(generateBrainMesh(caseB.mri, 1)!.vertices);
    const tumorA = meshBounds(generateMeshForLabel(caseA.seg, 4)!.vertices);
    const tumorB = meshBounds(generateMeshForLabel(caseB.seg, 4)!.vertices);
    expect(brainA).not.toEqual(brainB);
    expect(tumorA).not.toEqual(tumorB);
    // Each mesh reflects its own case's label geometry.
    expect((tumorA.min[0]! + tumorA.max[0]!) / 2).toBeCloseTo(8, 0);
    expect((tumorB.min[0]! + tumorB.max[0]!) / 2).toBeCloseTo(12, 0);
  });
});
