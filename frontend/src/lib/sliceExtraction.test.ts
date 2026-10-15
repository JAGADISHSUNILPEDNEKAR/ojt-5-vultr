/**
 * Slice extraction tests.
 *
 * Uses a synthetic 3D volume where voxel[x][y][z] = x*100 + y*10 + z
 * to verify that each anatomical plane extracts the correct orientation.
 *
 * Coordinate convention (RAS+ — NIfTI default):
 *   Axis 0 (dim0) → Left-Right      → Sagittal slicing axis
 *   Axis 1 (dim1) → Posterior-Anterior → Coronal slicing axis
 *   Axis 2 (dim2) → Inferior-Superior  → Axial slicing axis
 */

import { describe, expect, it } from "vitest";

import type { NiftiVolume } from "../types/viewer";
import {
  extractSlice,
  adjustDisplayWindow,
  getPlaneCrosshair,
  getVolumeAlignmentIssue,
  getAxialSlice,
  getCoronalSlice,
  getSagittalSlice,
  normalizeToGrayscale,
  sampleSliceValue,
  compositeSlice,
} from "./sliceExtraction";
import { extractSegmentationContours } from "./segmentationContours";

/** Create a test volume where data[x + y*nx + z*nx*ny] = x*100 + y*10 + z */
function makeTestVolume(
  nx: number,
  ny: number,
  nz: number,
): NiftiVolume {
  const data = new Float32Array(nx * ny * nz);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        data[x + y * nx + z * nx * ny] = x * 100 + y * 10 + z;
      }
    }
  }
  return {
    data,
    shape: [nx, ny, nz],
    affine: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    spacing: [1, 1, 1],
  };
}

describe("extractSlice", () => {
  const vol = makeTestVolume(4, 5, 6);

  it("extracts axial slice (axis 2) with correct dimensions", () => {
    const result = extractSlice(vol, 2, 3);
    expect(result.width).toBe(4); // dim0
    expect(result.height).toBe(5); // dim1
    // Check specific voxel: data[x=2, y=1, z=3] = 2*100 + 1*10 + 3 = 213
    expect(result.values[1 * 4 + 2]).toBe(213);
  });

  it("extracts coronal slice (axis 1) with correct dimensions", () => {
    const result = extractSlice(vol, 1, 2);
    expect(result.width).toBe(4); // dim0
    expect(result.height).toBe(6); // dim2
    // Check specific voxel: data[x=1, y=2, z=4] = 1*100 + 2*10 + 4 = 124
    // In output: height=z=4, width=x=1 → index = 4*4 + 1 = 17
    expect(result.values[4 * 4 + 1]).toBe(124);
  });

  it("extracts sagittal slice (axis 0) with correct dimensions", () => {
    const result = extractSlice(vol, 0, 3);
    expect(result.width).toBe(5); // dim1
    expect(result.height).toBe(6); // dim2
    // Check specific voxel: data[x=3, y=2, z=5] = 3*100 + 2*10 + 5 = 325
    // In output: height=z=5, width=y=2 → index = 5*5 + 2 = 27
    expect(result.values[5 * 5 + 2]).toBe(325);
  });

  it("clamps slice index to valid range", () => {
    const resultLow = extractSlice(vol, 2, -5);
    const resultHigh = extractSlice(vol, 2, 999);

    // Should not throw
    expect(resultLow.values.length).toBe(4 * 5);
    expect(resultHigh.values.length).toBe(4 * 5);
  });
});

describe("named plane extractors", () => {
  const vol = makeTestVolume(3, 4, 5);

  it("getAxialSlice returns axis-2 slice", () => {
    const s = getAxialSlice(vol, 2);
    expect(s.width).toBe(3);
    expect(s.height).toBe(4);
  });

  it("getCoronalSlice returns axis-1 slice", () => {
    const s = getCoronalSlice(vol, 1);
    expect(s.width).toBe(3);
    expect(s.height).toBe(5);
  });

  it("getSagittalSlice returns axis-0 slice", () => {
    const s = getSagittalSlice(vol, 2);
    expect(s.width).toBe(4);
    expect(s.height).toBe(5);
  });
});

describe("normalizeToGrayscale", () => {
  it("normalizes values to 0-255 range", () => {
    const values = new Float32Array([0, 50, 100, 150, 200]);
    const result = normalizeToGrayscale(values, 0, 100);
    expect(result[0]).toBe(0);
    expect(result[4]).toBe(255);
    // Middle value should be around 128
    expect(result[2]).toBeGreaterThan(100);
    expect(result[2]).toBeLessThan(160);
  });

  it("handles all-zero input", () => {
    const values = new Float32Array([0, 0, 0, 0]);
    const result = normalizeToGrayscale(values, 1, 99);
    // Should not crash, all zeros → all zeros
    expect(result.length).toBe(4);
  });

  it("handles NaN/Infinity in input", () => {
    const values = new Float32Array([NaN, 0, 50, Infinity, 100]);
    const result = normalizeToGrayscale(values);
    expect(result[0]).toBe(0); // NaN → 0
    expect(result[3]).toBe(0); // Infinity → 0
    expect(result.length).toBe(5);
  });

  it("handles single-value input", () => {
    const values = new Float32Array([42]);
    const result = normalizeToGrayscale(values);
    // Single value: range = 0, should normalize to some value without crash
    expect(result.length).toBe(1);
  });
});

describe("compositeSlice", () => {
  it("produces RGBA ImageData of correct dimensions", () => {
    const gray = new Uint8Array([128, 200, 50, 100]);
    const result = compositeSlice(gray, null, 2, 2, { 1: true, 2: true, 4: true }, 0.5, false);
    expect(result.width).toBe(2);
    expect(result.height).toBe(2);
    expect(result.data.length).toBe(2 * 2 * 4); // RGBA
  });

  it("renders grayscale when overlay is off", () => {
    const gray = new Uint8Array([128]);
    const seg = new Float32Array([2]); // ED label
    const result = compositeSlice(gray, seg, 1, 1, { 1: true, 2: true, 4: true }, 0.5, false);
    // Overlay off → pure grayscale
    expect(result.data[0]).toBe(128); // R
    expect(result.data[1]).toBe(128); // G
    expect(result.data[2]).toBe(128); // B
    expect(result.data[3]).toBe(255); // A
  });

  it("blends segmentation color when overlay is on", () => {
    const gray = new Uint8Array([128]);
    const seg = new Float32Array([2]); // ED label (violet)
    const result = compositeSlice(gray, seg, 1, 1, { 1: true, 2: true, 4: true }, 0.5, true);
    // Should be blended: ED violet = [198, 120, 216] at opacity × 0.55 weight.
    // Even with reduced weight, the fill shifts R and B up and G down.
    expect(result.data[0]).toBeGreaterThan(128); // R: violet pushes up
    expect(result.data[1]).toBeLessThan(128);    // G: violet pulls down
    expect(result.data[2]).toBeGreaterThan(128); // B: violet pushes up
  });

  it("respects region visibility", () => {
    const gray = new Uint8Array([128]);
    const seg = new Float32Array([2]); // ED
    // ED disabled
    const result = compositeSlice(gray, seg, 1, 1, { 1: true, 2: false, 4: true }, 0.5, true);
    // Should be pure grayscale because ED is hidden
    expect(result.data[0]).toBe(128);
    expect(result.data[1]).toBe(128);
    expect(result.data[2]).toBe(128);
  });

  it("handles background label (0) without overlay", () => {
    const gray = new Uint8Array([200]);
    const seg = new Float32Array([0]); // Background
    const result = compositeSlice(gray, seg, 1, 1, { 1: true, 2: true, 4: true }, 0.5, true);
    // Background → no overlay
    expect(result.data[0]).toBe(200);
    expect(result.data[1]).toBe(200);
    expect(result.data[2]).toBe(200);
  });
});

describe("orientation consistency", () => {
  it("axial, coronal, sagittal slices at same point yield same voxel", () => {
    // Volume where value = x*100 + y*10 + z
    const vol = makeTestVolume(8, 10, 12);
    const x = 3, y = 5, z = 7;

    // Axial at z=7: pixels[y*width + x] = pixels[5*8 + 3]
    const axial = extractSlice(vol, 2, z);
    expect(axial.values[y * axial.width + x]).toBe(x * 100 + y * 10 + z);

    // Coronal at y=5: pixels[z*width + x] = pixels[7*8 + 3]
    const coronal = extractSlice(vol, 1, y);
    expect(coronal.values[z * coronal.width + x]).toBe(x * 100 + y * 10 + z);

    // Sagittal at x=3: pixels[z*width + y] = pixels[7*10 + 5]
    const sagittal = extractSlice(vol, 0, x);
    expect(sagittal.values[z * sagittal.width + y]).toBe(x * 100 + y * 10 + z);
  });

  it("extracts the same segmentation voxel at its MRI coordinate in all planes", () => {
    const mri = makeTestVolume(8, 10, 12);
    const segmentation = makeTestVolume(8, 10, 12);
    segmentation.data.fill(0);
    const x = 3, y = 5, z = 7;
    segmentation.data[x + y * 8 + z * 8 * 10] = 2;

    expect(extractSlice(segmentation, 2, z).values[y * 8 + x]).toBe(2);
    expect(extractSlice(segmentation, 1, y).values[z * 8 + x]).toBe(2);
    expect(extractSlice(segmentation, 0, x).values[z * 10 + y]).toBe(2);
    expect(getVolumeAlignmentIssue(mri, segmentation)).toBeNull();
  });
});

describe("segmentation contours", () => {
  it("traces an irregular label map with marching-squares segments", () => {
    const values = new Float32Array([
      0, 0, 0, 0, 0,
      0, 2, 2, 0, 0,
      0, 2, 0, 2, 0,
      0, 2, 2, 2, 0,
      0, 0, 0, 0, 0,
    ]);
    const contours = extractSegmentationContours(values, 5, 5, [2, 4]);

    expect(contours[2].length).toBeGreaterThan(0);
    expect(contours[4]).toHaveLength(0);
    // Coordinates are voxel-space edge midpoints, not a hard-coded SVG shape.
    expect(contours[2].some((segment) => segment.x1 % 1 === 0.5 || segment.y1 % 1 === 0.5)).toBe(true);
  });

  it("closes a label contour that reaches the image edge", () => {
    const values = new Float32Array([
      2, 2,
      2, 0,
    ]);
    const contours = extractSegmentationContours(values, 2, 2, [2]);

    expect(contours[2].length).toBeGreaterThan(0);
  });
});

describe("viewer spatial safety", () => {
  it("rejects a mismatched affine rather than applying a visual offset", () => {
    const mri = makeTestVolume(4, 5, 6);
    const segmentation = makeTestVolume(4, 5, 6);
    segmentation.affine[3] = 12;

    expect(getVolumeAlignmentIssue(mri, segmentation)).toMatch(/affine\/orientation/i);
  });

  it("maps the three selected orthogonal slices to one shared voxel", () => {
    const slices = {
      axial: { index: 7 },
      coronal: { index: 5 },
      sagittal: { index: 3 },
    };

    expect(getPlaneCrosshair("axial", slices, [8, 10, 12])).toEqual({
      xFraction: 3 / 7,
      yFraction: 5 / 9,
    });
    expect(getPlaneCrosshair("coronal", slices, [8, 10, 12])).toEqual({
      xFraction: 3 / 7,
      yFraction: 7 / 11,
    });
    expect(getPlaneCrosshair("sagittal", slices, [8, 10, 12])).toEqual({
      xFraction: 5 / 9,
      yFraction: 7 / 11,
    });
  });
});

describe("display window", () => {
  it("adjusts display brightness and contrast without touching the source pixels", () => {
    const source = new Uint8Array([64, 128, 192]);
    const adjusted = adjustDisplayWindow(source, 0.25, 1.5);

    expect(source).toEqual(new Uint8Array([64, 128, 192]));
    expect(adjusted[1]).toBeGreaterThan(128);
    expect(adjusted[2]).toBe(255);
  });
});

// ─── Affine-derived display orientation ─────────────────────────────────────

import {
  computeDisplayOrientation,
  crosshairClickToSlices,
  extractDisplaySlice,
  RAW_ORIENTATION,
  voxelAxisCodes,
} from "./sliceExtraction";
import type { PlaneId } from "../types/viewer";

/** BraTS: voxel axes increase toward Left, Posterior, Superior. */
const LPS_AFFINE = new Float64Array([-1, 0, 0, 0, 0, -1, 0, 239, 0, 0, 1, 0, 0, 0, 0, 1]);
const RAS_AFFINE = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
/** Voxel axis 0 → Superior, 1 → Right, 2 → Anterior (a permuted acquisition). */
const PERMUTED_AFFINE = new Float64Array([0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1]);

function volumeWith(affine: Float64Array, shape: [number, number, number] = [4, 5, 6]) {
  const [d0, d1, d2] = shape;
  const data = new Float32Array(d0 * d1 * d2);
  // Encode each voxel's (i, j, k) so a pixel reveals exactly which voxel it shows.
  for (let k = 0; k < d2; k++)
    for (let j = 0; j < d1; j++)
      for (let i = 0; i < d0; i++) data[i + j * d0 + k * d0 * d1] = i * 10000 + j * 100 + k;
  return { data, shape, affine, spacing: [1, 1, 1] as [number, number, number] };
}
const decode = (value: number) => [Math.floor(value / 10000), Math.floor(value / 100) % 100, value % 100];

describe("computeDisplayOrientation", () => {
  it("reads LPS axis codes from a BraTS affine", () => {
    expect(voxelAxisCodes(LPS_AFFINE)).toEqual(["L", "P", "S"]);
    expect(voxelAxisCodes(RAS_AFFINE)).toEqual(["R", "A", "S"]);
    expect(voxelAxisCodes(PERMUTED_AFFINE)).toEqual(["S", "R", "A"]);
  });

  it("for LPS data flips only the vertical axis of coronal and sagittal", () => {
    const o = computeDisplayOrientation(LPS_AFFINE);
    expect(o.derivedFromAffine).toBe(true);
    expect(o.planes.axial).toMatchObject({ sliceAxis: 2, col: { axis: 0, flip: false }, row: { axis: 1, flip: false } });
    expect(o.planes.coronal).toMatchObject({ sliceAxis: 1, col: { axis: 0, flip: false }, row: { axis: 2, flip: true } });
    expect(o.planes.sagittal).toMatchObject({ sliceAxis: 0, col: { axis: 1, flip: false }, row: { axis: 2, flip: true } });
  });

  it("falls back to raw voxel order for a degenerate affine", () => {
    const degenerate = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(computeDisplayOrientation(degenerate)).toBe(RAW_ORIENTATION);
  });

  it.each([
    ["LPS", LPS_AFFINE],
    ["RAS", RAS_AFFINE],
    ["permuted", PERMUTED_AFFINE],
  ])("renders every plane in radiological orientation for %s data", (_name, affine) => {
    const volume = volumeWith(affine);
    const o = computeDisplayOrientation(affine);
    // World position of a voxel, from the affine itself (the ground truth).
    const world = (ijk: number[]) =>
      [0, 1, 2].map((r) => affine[r * 4]! * ijk[0]! + affine[r * 4 + 1]! * ijk[1]! + affine[r * 4 + 2]! * ijk[2]! + affine[r * 4 + 3]!);
    // Screen right must be patient Left (−x) or Posterior (−y); screen down
    // must be Posterior (−y) or Inferior (−z).
    const expected: Record<PlaneId, { right: [number, number]; down: [number, number] }> = {
      axial: { right: [0, -1], down: [1, -1] },
      coronal: { right: [0, -1], down: [2, -1] },
      sagittal: { right: [1, -1], down: [2, -1] },
    };
    for (const plane of ["axial", "coronal", "sagittal"] as PlaneId[]) {
      const slice = extractDisplaySlice(volume, o.planes[plane], 1);
      const at = (c: number, r: number) => world(decode(slice.values[r * slice.width + c]!));
      const [rightAxis, rightSign] = expected[plane].right;
      const [downAxis, downSign] = expected[plane].down;
      expect(Math.sign(at(1, 0)[rightAxis]! - at(0, 0)[rightAxis]!)).toBe(rightSign);
      expect(Math.sign(at(0, 1)[downAxis]! - at(0, 0)[downAxis]!)).toBe(downSign);
      // Every pixel of the slice lies on the selected slice plane.
      expect(decode(slice.values[0]!)[o.planes[plane].sliceAxis]).toBe(1);
    }
  });

  it("labels each edge with the direction actually displayed there", () => {
    const o = computeDisplayOrientation(LPS_AFFINE);
    expect(o.planes.axial.labels).toEqual({ left: "R", right: "L", top: "A", bottom: "P" });
    expect(o.planes.coronal.labels).toEqual({ left: "R", right: "L", top: "S", bottom: "I" });
    expect(o.planes.sagittal.labels).toEqual({ left: "A", right: "P", top: "S", bottom: "I" });
  });
});

describe("crosshair ↔ click mapping under flips", () => {
  it.each([
    ["LPS", LPS_AFFINE],
    ["RAS", RAS_AFFINE],
    ["permuted", PERMUTED_AFFINE],
  ])("a click lands on the voxel under the cursor and the crosshair returns there (%s)", (_name, affine) => {
    const shape: [number, number, number] = [7, 9, 11];
    const volume = volumeWith(affine, shape);
    const o = computeDisplayOrientation(affine);
    for (const plane of ["axial", "coronal", "sagittal"] as PlaneId[]) {
      const g = o.planes[plane];
      const width = shape[g.col.axis];
      const height = shape[g.row.axis];
      for (const [c, r] of [[0, 0], [2, 5], [width - 1, height - 1]] as const) {
        const updates = crosshairClickToSlices(plane, (c + 0.5) / width, (r + 0.5) / height, shape, o);
        const slices = { axial: { index: 3 }, coronal: { index: 4 }, sagittal: { index: 5 } };
        for (const [target, index] of Object.entries(updates)) slices[target as PlaneId] = { index: index! };

        // The voxel selected by the click is the one drawn at that pixel.
        const pixelVoxel = decode(extractDisplaySlice(volume, g, slices[plane].index).values[r * width + c]!);
        for (const target of ["axial", "coronal", "sagittal"] as PlaneId[]) {
          expect(pixelVoxel[o.planes[target].sliceAxis]).toBe(slices[target].index);
        }
        // And the crosshair is drawn back at the clicked pixel.
        const cross = getPlaneCrosshair(plane, slices, shape, o);
        expect(Math.round(cross.xFraction * (width - 1))).toBe(c);
        expect(Math.round(cross.yFraction * (height - 1))).toBe(r);
      }
    }
  });
});

/**
 * The cursor intensity readout — target.md item 3.
 *
 * It reports the STORED voxel value: `lib/nifti.ts` applies no `scl_slope` or
 * `scl_inter`, and MRI has no absolute units to rescale into. A calibrated
 * readout was struck from scope (§3.2) rather than approximated, so what this
 * must get right is which voxel it read and when it refuses to read one.
 */
describe("sampleSliceValue", () => {
  const slice = {
    // 4x3, value = row * 10 + col, so every pixel is identifiable.
    values: new Float32Array([
      0, 1, 2, 3,
      10, 11, 12, 13,
      20, 21, 22, 23,
    ]),
    width: 4,
    height: 3,
  };

  it("reads the value of the pixel under the cursor", () => {
    // Centre of each cell: fraction (col + 0.5)/width, (row + 0.5)/height.
    expect(sampleSliceValue(slice, 0.5 / 4, 0.5 / 3)).toBe(0);
    expect(sampleSliceValue(slice, 2.5 / 4, 1.5 / 3)).toBe(12);
    expect(sampleSliceValue(slice, 3.5 / 4, 2.5 / 3)).toBe(23);
  });

  it("reads the same array the displayed pixels are built from", () => {
    // The guarantee that makes the readout trustworthy: the value shown is the
    // value that was windowed into the grey pixel at that position.
    const gray = normalizeToGrayscale(slice.values, 0, 100);
    const probed = sampleSliceValue(slice, 2.5 / 4, 1.5 / 3)!;
    const index = 1 * slice.width + 2;

    expect(slice.values[index]).toBe(probed);
    expect(gray[index]).toBe(Math.round((probed / 23) * 255));
  });

  it("returns null outside the slice rather than clamping to an edge voxel", () => {
    for (const [x, y] of [[-0.01, 0.5], [0.5, -0.01], [1, 0.5], [0.5, 1], [1.4, 1.4]]) {
      expect(sampleSliceValue(slice, x!, y!)).toBeNull();
    }
  });

  it("returns null for a non-finite position or value", () => {
    expect(sampleSliceValue(slice, Number.NaN, 0.5)).toBeNull();
    expect(sampleSliceValue(slice, 0.5, Number.POSITIVE_INFINITY)).toBeNull();

    const broken = { values: new Float32Array([Number.NaN]), width: 1, height: 1 };
    expect(sampleSliceValue(broken, 0.5, 0.5)).toBeNull();
  });

  it("reports a negative value as itself, since z-scored volumes have them", () => {
    const zScored = { values: new Float32Array([-2.5]), width: 1, height: 1 };

    expect(sampleSliceValue(zScored, 0.5, 0.5)).toBeCloseTo(-2.5, 5);
  });
});
