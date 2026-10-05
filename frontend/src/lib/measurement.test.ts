/**
 * measurement tests.
 *
 * The failure that would be least visible and most wrong is a distance computed
 * in pixels rather than millimetres on an anisotropic volume, so that is pinned
 * first. The region path additionally has to honour the display flips, or it
 * would report statistics for the mirror image of what the reader drew.
 */

import { describe, expect, it } from "vitest";

import { measureDistance, measureRegion } from "./measurement";
import type { NiftiVolume } from "../types/viewer";
import type { PlaneGeometry } from "./sliceExtraction";

/** Axial-like geometry: column along axis 0, row along axis 1, slicing axis 2. */
function geometry(overrides: Partial<PlaneGeometry> = {}): PlaneGeometry {
  return {
    sliceAxis: 2,
    col: { axis: 0, flip: false },
    row: { axis: 1, flip: false },
    labels: { left: "R", right: "L", top: "A", bottom: "P" },
    ...overrides,
  } as PlaneGeometry;
}

/** A volume whose value at (i,j,k) is i + 10j + 100k, so position is readable. */
function volume(
  shape: [number, number, number] = [11, 11, 3],
  spacing: [number, number, number] = [1, 1, 1],
): NiftiVolume {
  const [d0, d1, d2] = shape;
  const data = new Float32Array(d0 * d1 * d2);
  for (let k = 0; k < d2; k++) {
    for (let j = 0; j < d1; j++) {
      for (let i = 0; i < d0; i++) {
        data[i + j * d0 + k * d0 * d1] = i + 10 * j + 100 * k;
      }
    }
  }
  return { data, shape, affine: new Float64Array(16), spacing };
}

describe("measureDistance", () => {
  it("measures along one axis in millimetres", () => {
    // 11 columns, so fractions 0 and 1 are 10 voxels apart.
    const result = measureDistance(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 1, yFraction: 0 },
      volume(),
      geometry(),
    );

    expect(result.millimetres).toBe(10);
    expect(result.columnMm).toBe(10);
    expect(result.rowMm).toBe(0);
  });

  it("uses each axis's own spacing on an anisotropic volume", () => {
    // The failure that would be least visible: treating pixels as millimetres.
    const result = measureDistance(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 1, yFraction: 1 },
      volume([11, 11, 3], [0.5, 2, 5]),
      geometry(),
    );

    // 10 columns × 0.5 mm = 5 mm; 10 rows × 2 mm = 20 mm.
    expect(result.columnMm).toBe(5);
    expect(result.rowMm).toBe(20);
    expect(result.millimetres).toBeCloseTo(Math.sqrt(25 + 400), 10);
  });

  it("takes the spacing of the plane's own axes, not axes 0 and 1", () => {
    // A sagittal-like plane: columns along axis 1, rows along axis 2.
    const result = measureDistance(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 1, yFraction: 0 },
      volume([11, 11, 11], [9, 2, 3]),
      geometry({ sliceAxis: 0, col: { axis: 1, flip: false }, row: { axis: 2, flip: false } }),
    );

    // Axis 1 spacing is 2 mm, so 10 voxels is 20 mm — not 90.
    expect(result.millimetres).toBe(20);
  });

  it("is symmetric and never negative", () => {
    const a = { xFraction: 0.2, yFraction: 0.8 };
    const b = { xFraction: 0.9, yFraction: 0.1 };
    const volumeUnderTest = volume([11, 11, 3], [1, 3, 1]);

    const forward = measureDistance(a, b, volumeUnderTest, geometry());
    const backward = measureDistance(b, a, volumeUnderTest, geometry());

    expect(forward.millimetres).toBe(backward.millimetres);
    expect(forward.millimetres).toBeGreaterThan(0);
  });

  it("is unaffected by display flips", () => {
    const a = { xFraction: 0.1, yFraction: 0.2 };
    const b = { xFraction: 0.7, yFraction: 0.9 };
    const volumeUnderTest = volume([11, 11, 3], [1, 2, 1]);

    const unflipped = measureDistance(a, b, volumeUnderTest, geometry());
    const flipped = measureDistance(
      a,
      b,
      volumeUnderTest,
      geometry({ col: { axis: 0, flip: true }, row: { axis: 1, flip: true } }),
    );

    // Mirroring the display cannot change how far apart two points are.
    expect(flipped.millimetres).toBe(unflipped.millimetres);
  });

  it("is zero for a point measured against itself", () => {
    const point = { xFraction: 0.4, yFraction: 0.6 };

    expect(measureDistance(point, point, volume(), geometry()).millimetres).toBe(0);
  });

  it("clamps fractions outside the slice rather than reading past its edge", () => {
    const inside = measureDistance(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 1, yFraction: 0 },
      volume(),
      geometry(),
    );
    const outside = measureDistance(
      { xFraction: -3, yFraction: 0 },
      { xFraction: 4, yFraction: 0 },
      volume(),
      geometry(),
    );

    expect(outside.millimetres).toBe(inside.millimetres);
  });
});

describe("measureRegion", () => {
  it("reports the voxel count and the physical area", () => {
    // Columns 0-2 and rows 0-2 of an 11×11 slice: fractions 0 to 0.2.
    const result = measureRegion(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 0.2, yFraction: 0.2 },
      volume([11, 11, 3], [2, 3, 1]),
      geometry(),
      0,
    );

    expect(result).not.toBeNull();
    expect(result!.voxelCount).toBe(9);
    expect(result!.areaMm2).toBe(9 * 2 * 3);
  });

  it("computes statistics of the values actually inside the region", () => {
    // Value at (i,j,0) is i + 10j. Columns 0-2, rows 0-2 → 0,1,2,10,11,12,20,21,22.
    const result = measureRegion(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 0.2, yFraction: 0.2 },
      volume(),
      geometry(),
      0,
    );

    expect(result!.min).toBe(0);
    expect(result!.max).toBe(22);
    expect(result!.mean).toBeCloseTo(11, 10);
  });

  it("reads the slice it was asked for", () => {
    // Value at (i,j,k) adds 100 per slice.
    const first = measureRegion(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 0.2, yFraction: 0.2 },
      volume(),
      geometry(),
      0,
    );
    const third = measureRegion(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 0.2, yFraction: 0.2 },
      volume(),
      geometry(),
      2,
    );

    expect(third!.mean - first!.mean).toBeCloseTo(200, 10);
  });

  it("honours display flips so the region is not the mirror image", () => {
    // Unflipped, the top-left corner is low i and low j. Flipped on the column
    // axis, the same screen corner is HIGH i.
    const unflipped = measureRegion(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 0.2, yFraction: 0.2 },
      volume(),
      geometry(),
      0,
    );
    const flipped = measureRegion(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 0.2, yFraction: 0.2 },
      volume(),
      geometry({ col: { axis: 0, flip: true }, row: { axis: 1, flip: false } }),
      0,
    );

    // Columns 8,9,10 instead of 0,1,2 — the same rows, so +8 on the mean.
    expect(flipped!.mean - unflipped!.mean).toBeCloseTo(8, 10);
  });

  it("does not care which corner is given first", () => {
    const a = { xFraction: 0.1, yFraction: 0.7 };
    const b = { xFraction: 0.6, yFraction: 0.2 };

    const forward = measureRegion(a, b, volume(), geometry(), 0);
    const backward = measureRegion(b, a, volume(), geometry(), 0);

    expect(backward).toEqual(forward);
  });

  it("gives a zero deviation for a constant region rather than NaN", () => {
    const flat: NiftiVolume = {
      data: new Float32Array(9 * 9).fill(7),
      shape: [9, 9, 1],
      affine: new Float64Array(16),
      spacing: [1, 1, 1],
    };

    const result = measureRegion(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 1, yFraction: 1 },
      flat,
      geometry(),
      0,
    );

    // Floating-point cancellation can make the variance slightly negative.
    expect(result!.standardDeviation).toBe(0);
    expect(Number.isNaN(result!.standardDeviation)).toBe(false);
  });

  it("measures a single voxel when both corners are the same point", () => {
    const point = { xFraction: 0.5, yFraction: 0.5 };

    const result = measureRegion(point, point, volume(), geometry(), 0);

    expect(result!.voxelCount).toBe(1);
    expect(result!.standardDeviation).toBe(0);
  });

  it("clamps a slice index outside the volume", () => {
    const result = measureRegion(
      { xFraction: 0, yFraction: 0 },
      { xFraction: 0.2, yFraction: 0.2 },
      volume(),
      geometry(),
      99,
    );

    // The last slice, not a read past the end.
    expect(result!.mean).toBeCloseTo(211, 10);
  });
});
