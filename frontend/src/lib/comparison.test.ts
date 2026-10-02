/**
 * comparison tests.
 *
 * The decision under test is whether two studies' slices may be linked by index
 * at all. Index linking across different grids is the failure that would look
 * most convincing and be most wrong, so that is where the assertions go.
 */

import { describe, expect, it } from "vitest";

import { compareGeometry, mapSliceIndex } from "./comparison";
import type { NiftiVolume } from "../types/viewer";

function volume(
  shape: [number, number, number],
  spacing: [number, number, number],
): NiftiVolume {
  return {
    data: new Float32Array(1),
    shape,
    affine: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    spacing,
  };
}

const BRATS = (): NiftiVolume => volume([240, 240, 155], [1, 1, 1]);

describe("compareGeometry", () => {
  it("links by index when the grids are identical", () => {
    const geometry = compareGeometry(BRATS(), BRATS());

    expect(geometry.identicalGrid).toBe(true);
    expect(geometry.linkMode).toBe("index");
    expect(geometry.issues).toEqual([]);
  });

  it("still says the studies are not co-registered on an identical grid", () => {
    const geometry = compareGeometry(BRATS(), BRATS());

    // A matching grid is the strongest available statement and is still not
    // anatomical correspondence.
    expect(geometry.note).toMatch(/not co-registered/i);
    expect(geometry.note).toMatch(/not the same as the same\s+anatomical plane/i);
  });

  it("refuses index linking when the dimensions differ", () => {
    const geometry = compareGeometry(
      volume([240, 240, 155], [1, 1, 1]),
      volume([256, 256, 60], [1, 1, 1]),
    );

    // Slice 77 of 155 and slice 77 of 60 are nowhere near each other.
    expect(geometry.linkMode).toBe("fraction");
    expect(geometry.identicalGrid).toBe(false);
    expect(geometry.issues[0]).toMatch(/different dimensions/i);
    expect(geometry.issues[0]).toMatch(/240 × 240 × 155 against 256 × 256 × 60/);
  });

  it("refuses index linking when the spacing differs", () => {
    const geometry = compareGeometry(
      volume([240, 240, 155], [1, 1, 1]),
      volume([240, 240, 155], [1, 1, 5]),
    );

    expect(geometry.linkMode).toBe("fraction");
    expect(geometry.issues[0]).toMatch(/different voxel spacing/i);
  });

  it("reports both differences when both differ", () => {
    const geometry = compareGeometry(
      volume([240, 240, 155], [1, 1, 1]),
      volume([512, 512, 30], [0.5, 0.5, 5]),
    );

    expect(geometry.issues).toHaveLength(2);
  });

  it("tolerates float noise in spacing rather than calling it a difference", () => {
    const geometry = compareGeometry(
      volume([240, 240, 155], [1, 1, 1]),
      volume([240, 240, 155], [1.0000001, 0.9999999, 1]),
    );

    // Two headers' floats are not bit-identical; that is not a real difference.
    expect(geometry.linkMode).toBe("index");
  });

  it("explains that relative-depth linking is rough and not anatomical", () => {
    const geometry = compareGeometry(
      volume([240, 240, 155], [1, 1, 1]),
      volume([256, 256, 60], [1, 1, 1]),
    );

    expect(geometry.note).toMatch(/relative depth/i);
    expect(geometry.note).toMatch(/not an anatomical one/i);
  });

  it("links nothing until both studies are loaded", () => {
    expect(compareGeometry(null, BRATS()).linkMode).toBe("none");
    expect(compareGeometry(BRATS(), null).linkMode).toBe("none");
    expect(compareGeometry(null, null).note).toMatch(/must be loaded/i);
  });
});

describe("mapSliceIndex", () => {
  it("keeps the index on an identical grid", () => {
    expect(mapSliceIndex(77, 155, 155, "index")).toBe(77);
  });

  it("scales by relative depth across different depths", () => {
    // Halfway through 155 slices is halfway through 61.
    expect(mapSliceIndex(77, 155, 61, "fraction")).toBe(30);
    expect(mapSliceIndex(0, 155, 61, "fraction")).toBe(0);
    expect(mapSliceIndex(154, 155, 61, "fraction")).toBe(60);
  });

  it("never returns an index outside the target volume", () => {
    expect(mapSliceIndex(500, 155, 61, "index")).toBe(60);
    expect(mapSliceIndex(-5, 155, 61, "index")).toBe(0);
    expect(mapSliceIndex(500, 155, 61, "fraction")).toBe(60);
  });

  it("maps a single-slice source to the middle of the target", () => {
    // There is no fraction to take from one slice; the first slice would be a
    // worse guess than the middle.
    expect(mapSliceIndex(0, 1, 61, "fraction")).toBe(30);
  });

  it("returns zero for an empty target", () => {
    expect(mapSliceIndex(10, 155, 0, "fraction")).toBe(0);
  });

  it("clamps in 'none' mode too, so a caller cannot read out of bounds", () => {
    expect(mapSliceIndex(999, 155, 61, "none")).toBe(60);
  });
});
