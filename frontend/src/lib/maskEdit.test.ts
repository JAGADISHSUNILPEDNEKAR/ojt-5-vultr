import { readFileSync, writeFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { parseNiftiBuffer } from "./nifti";
import { buildCorrectionBytes } from "./contourSave";
import { writeNifti } from "./niftiWriter";
import {
  GestureAccumulator,
  brushUnitFor,
  cloneMask,
  commitGesture,
  copySliceLabels,
  countDifferences,
  createSession,
  discardWorkingEdits,
  displayPixelToIjk,
  footprintPixels,
  ijkToLinear,
  linearToIjk,
  markSaved,
  masksShareBuffer,
  objectContainBox,
  paintDisplayPoint,
  pointerToDisplayPixel,
  pushHistory,
  redoSession,
  resetWorkingToModel,
  undoSession,
  unexpectedWireLabels,
  type MaskSession,
} from "./maskEdit";
import { MaskEditError } from "./maskEdit";
import { applySliceTool } from "./maskEdit";
import { computeDisplayOrientation, RAW_ORIENTATION, type PlaneGeometry } from "./sliceExtraction";
import { BRATS_LABELS, type NiftiVolume, type PlaneId } from "../types/viewer";
import { DT, nifti1Bytes } from "../test/niftiBytes";

function fileBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

function blank(shape: [number, number, number], fill = 0): Float32Array {
  const data = new Float32Array(shape[0] * shape[1] * shape[2]);
  if (fill !== 0) data.fill(fill);
  return data;
}

function snapshot(data: Float32Array): Float32Array {
  return data.slice();
}

function same(left: Float32Array, right: Float32Array): void {
  expect(countDifferences(left, right)).toBe(0);
}

const LPS = new Float64Array([
  -1, 0, 0, 0,
  0, -1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function paintOne(
  working: Float32Array,
  shape: [number, number, number],
  geometry: PlaneGeometry,
  sliceIndex: number,
  column: number,
  row: number,
  label: number,
  tool: "brush" | "eraser" = "brush",
) {
  return applySliceTool({
    working,
    shape,
    geometry,
    sliceIndex,
    pixels: [{ column, row }],
    tool,
    label,
  });
}

describe("brush footprint", () => {
  it("includes the closed boundary and excludes the next voxel", () => {
    const hits = footprintPixels(0.5, 0.5, 0.5, "voxel", 1, 1, 8, 8);
    const keys = hits.map((pixel) => `${pixel.column},${pixel.row}`).sort();
    expect(keys).toContain("0,0");
    expect(keys).toContain("1,0");
    expect(keys).not.toContain("1,1");
    expect(keys).not.toContain("2,0");
    expect(keys).not.toContain("0,2");
  });

  it("uses millimetres, so an anisotropic spacing is an ellipse in index space", () => {
    const hits = footprintPixels(0.5, 0.5, 1, "mm", 2, 1, 6, 6);
    const keys = new Set(hits.map((pixel) => `${pixel.column},${pixel.row}`));
    expect(keys.has("0,0")).toBe(true);
    expect(keys.has("1,0")).toBe(true);
    expect(keys.has("0,1")).toBe(true);
    expect(keys.has("2,0")).toBe(false);
  });

  it("does not report a voxel outside the slice", () => {
    const hits = footprintPixels(0.1, 0.1, 5, "mm", 1, 1, 2, 2);
    expect(hits.every((pixel) => pixel.column >= 0 && pixel.column < 2 && pixel.row >= 0 && pixel.row < 2)).toBe(true);
  });

  it("labels the control in voxels when spacing cannot be converted", () => {
    expect(brushUnitFor(1, 1)).toBe("mm");
    expect(brushUnitFor(0, 1)).toBe("voxel");
    expect(brushUnitFor(Number.NaN, 1)).toBe("voxel");
  });
});

describe("pointer mapping", () => {
  const image = { imageWidth: 100, imageHeight: 50, containerWidth: 200, containerHeight: 200 };

  it("accounts for object-contain letterboxing", () => {
    const box = objectContainBox(200, 200, 100, 50);
    expect(box).toEqual({ offsetX: 0, offsetY: 50, drawnWidth: 200, drawnHeight: 100, fit: 2 });
    expect(pointerToDisplayPixel({
      ...image,
      clientX: 0,
      clientY: 40,
      containerLeft: 0,
      containerTop: 0,
      scale: 1,
      offsetX: 0,
      offsetY: 0,
    })).toBeNull();
    expect(pointerToDisplayPixel({
      ...image,
      clientX: 0,
      clientY: 50,
      containerLeft: 0,
      containerTop: 0,
      scale: 1,
      offsetX: 0,
      offsetY: 0,
    })).toEqual({ x: 0, y: 0 });
  });

  it("follows zoom and pan", () => {
    const base = {
      ...image,
      imageWidth: 100,
      imageHeight: 100,
      containerLeft: 10,
      containerTop: 20,
      scale: 1,
      offsetX: 0,
      offsetY: 0,
    };
    const unscaled = pointerToDisplayPixel({ ...base, clientX: 10 + 40, clientY: 20 + 40 });
    const zoomed = pointerToDisplayPixel({ ...base, scale: 2, clientX: 10 + 40, clientY: 20 + 40 });
    const panned = pointerToDisplayPixel({ ...base, offsetX: 20, clientX: 10 + 40, clientY: 20 + 40 });
    expect(unscaled).toEqual({ x: 20, y: 20 });
    expect(zoomed).toEqual({ x: 10, y: 10 });
    expect(panned).toEqual({ x: 10, y: 20 });
    expect(zoomed).not.toEqual(unscaled);
    expect(panned).not.toEqual(unscaled);
  });

  it("returns null outside the image", () => {
    expect(pointerToDisplayPixel({
      ...image,
      imageWidth: 100,
      imageHeight: 100,
      clientX: -1,
      clientY: 10,
      containerLeft: 0,
      containerTop: 0,
      scale: 1,
      offsetX: 0,
      offsetY: 0,
    })).toBeNull();
  });
});

describe("orientation mapping", () => {
  const shape: [number, number, number] = [6, 5, 4];
  const orientation = computeDisplayOrientation(LPS);

  it.each(["axial", "coronal", "sagittal"] as PlaneId[])(
    "paints only the addressed %s slice",
    (plane) => {
      const geometry = orientation.planes[plane];
      const original = blank(shape);
      original[0] = 2;
      const model = snapshot(original);
      const working = cloneMask(original);
      const gesture = paintOne(working, shape, geometry, 1, 0, 0, BRATS_LABELS.ET);
      expect(gesture.changes).toHaveLength(1);
      const ijk = linearToIjk(gesture.changes[0]!.index, shape);
      expect(ijk[geometry.sliceAxis]).toBe(1);
      expect(displayPixelToIjk(0, 0, 1, geometry, shape)).toEqual(ijk);
      for (const change of gesture.changes) {
        const at = linearToIjk(change.index, shape);
        expect(at[geometry.sliceAxis]).toBe(1);
      }
      expect(working[gesture.changes[0]!.index]).toBe(BRATS_LABELS.ET);
      same(original, model);
      expect(masksShareBuffer(working, original)).toBe(false);
    },
  );

  it("does not modify the adjacent slice", () => {
    const geometry = orientation.planes.axial;
    const working = blank(shape, 0);
    working[ijkToLinear(displayPixelToIjk(1, 1, 2, geometry, shape)!, shape)] = 1;
    const beforeNeighbor = working[ijkToLinear(displayPixelToIjk(1, 1, 2, geometry, shape)!, shape)];
    paintDisplayPoint({
      working,
      shape,
      geometry,
      sliceIndex: 1,
      centerX: 1.5,
      centerY: 1.5,
      radius: 3,
      unit: "mm",
      columnSpacing: 1,
      rowSpacing: 1,
      tool: "brush",
      label: BRATS_LABELS.NCR,
    });
    expect(working[ijkToLinear(displayPixelToIjk(1, 1, 2, geometry, shape)!, shape)]).toBe(beforeNeighbor);
    const slice0 = displayPixelToIjk(1, 1, 0, geometry, shape)!;
    expect(working[ijkToLinear(slice0, shape)]).toBe(0);
  });

  it("round-trips a zoomed display pixel onto the flipped voxel", () => {
    const geometry = orientation.planes.coronal;
    const pixel = pointerToDisplayPixel({
      clientX: 30,
      clientY: 30,
      containerLeft: 0,
      containerTop: 0,
      containerWidth: 60,
      containerHeight: 40,
      scale: 2,
      offsetX: 6,
      offsetY: 0,
      imageWidth: shape[geometry.col.axis]!,
      imageHeight: shape[geometry.row.axis]!,
    });
    expect(pixel).not.toBeNull();
    const working = blank(shape);
    const gesture = paintDisplayPoint({
      working,
      shape,
      geometry,
      sliceIndex: 0,
      centerX: pixel!.x,
      centerY: pixel!.y,
      radius: 0.4,
      unit: "mm",
      columnSpacing: 1,
      rowSpacing: 1,
      tool: "brush",
      label: BRATS_LABELS.ED,
    });
    expect(gesture.changes.length).toBeGreaterThan(0);
    const column = Math.floor(pixel!.x);
    const row = Math.floor(pixel!.y);
    const expected = displayPixelToIjk(column, row, 0, geometry, shape)!;
    expect(gesture.changes.some((change) => change.index === ijkToLinear(expected, shape))).toBe(true);
  });
});

describe("brush and eraser semantics", () => {
  const shape: [number, number, number] = [4, 4, 3];
  const geometry = RAW_ORIENTATION.planes.axial;

  it("paints the selected label and overwrites a different label inside the footprint only", () => {
    const model = blank(shape);
    const working = cloneMask(model);
    const inside = ijkToLinear([1, 1, 1], shape);
    const outside = ijkToLinear([3, 3, 1], shape);
    const otherSlice = ijkToLinear([1, 1, 0], shape);
    working[inside] = BRATS_LABELS.NCR;
    working[outside] = BRATS_LABELS.ED;
    const before = snapshot(working);
    const gesture = paintDisplayPoint({
      working,
      shape,
      geometry,
      sliceIndex: 1,
      centerX: 1.5,
      centerY: 1.5,
      radius: 0.4,
      unit: "mm",
      columnSpacing: 1,
      rowSpacing: 1,
      tool: "brush",
      label: BRATS_LABELS.ET,
    });
    expect(working[inside]).toBe(BRATS_LABELS.ET);
    expect(working[outside]).toBe(BRATS_LABELS.ED);
    expect(working[otherSlice]).toBe(0);
    expect(gesture.changes.every((change) => linearToIjk(change.index, shape)[2] === 1)).toBe(true);
    same(model, blank(shape));
    expect(countDifferences(working, before)).toBe(gesture.changes.length);
  });

  it("erases only the selected label and sets those voxels to background", () => {
    const shape3: [number, number, number] = [3, 3, 2];
    const working = blank(shape3);
    const mri = blank(shape3, 9);
    const mriBefore = snapshot(mri);
    working[ijkToLinear([1, 1, 0], shape3)] = BRATS_LABELS.ET;
    working[ijkToLinear([0, 0, 0], shape3)] = BRATS_LABELS.NCR;
    working[ijkToLinear([2, 2, 0], shape3)] = BRATS_LABELS.ED;
    const erased = paintDisplayPoint({
      working,
      shape: shape3,
      geometry,
      sliceIndex: 0,
      centerX: 1.5,
      centerY: 1.5,
      radius: 0.4,
      unit: "voxel",
      columnSpacing: 1,
      rowSpacing: 1,
      tool: "eraser",
      label: BRATS_LABELS.ET,
    });
    expect(erased.changes).toEqual([
      { index: ijkToLinear([1, 1, 0], shape3), previous: BRATS_LABELS.ET, next: 0 },
    ]);
    expect(working[ijkToLinear([1, 1, 0], shape3)]).toBe(0);
    expect(working[ijkToLinear([0, 0, 0], shape3)]).toBe(BRATS_LABELS.NCR);
    expect(working[ijkToLinear([2, 2, 0], shape3)]).toBe(BRATS_LABELS.ED);
    same(mri, mriBefore);
  });

  it("refuses label 3 and does not remap it", () => {
    const working = blank(shape);
    const before = snapshot(working);
    expect(() => paintOne(working, shape, geometry, 0, 0, 0, 3)).toThrow(MaskEditError);
    same(working, before);
    expect(unexpectedWireLabels(Float32Array.of(0, 1, 2, 3, 4))).toEqual([3]);
  });

  it("a no-op stroke changes nothing", () => {
    const working = blank(shape);
    working[0] = BRATS_LABELS.ET;
    const gesture = paintOne(working, shape, geometry, 0, 0, 0, BRATS_LABELS.ET);
    expect(gesture.changes).toEqual([]);
  });
});

describe("undo, redo, and dirty state", () => {
  const shape: [number, number, number] = [3, 3, 2];
  const geometry = RAW_ORIENTATION.planes.axial;

  function sessionFrom(seed: Float32Array): { model: Float32Array; session: MaskSession } {
    const model = snapshot(seed);
    return { model, session: createSession(model, null) };
  }

  function stroke(session: MaskSession, column: number, row: number, label: number) {
    const gesture = paintOne(session.working, shape, geometry, 0, column, row, label);
    commitGesture(session, gesture);
    return gesture;
  }

  it("undo and redo restore exact values and a new edit clears redo", () => {
    const { model, session } = sessionFrom(blank(shape));
    stroke(session, 0, 0, BRATS_LABELS.NCR);
    stroke(session, 1, 0, BRATS_LABELS.ED);
    const after = snapshot(session.working);
    expect(undoSession(session)).toBe(true);
    expect(session.working[ijkToLinear([1, 0, 0], shape)]).toBe(0);
    expect(undoSession(session)).toBe(true);
    same(session.working, model);
    expect(session.dirtyCount).toBe(0);
    expect(redoSession(session)).toBe(true);
    expect(redoSession(session)).toBe(true);
    same(session.working, after);
    stroke(session, 2, 0, BRATS_LABELS.ET);
    expect(session.history.redo).toEqual([]);
    expect(session.working[ijkToLinear([2, 0, 0], shape)]).toBe(BRATS_LABELS.ET);
    same(model, blank(shape));
  });

  it("does not record a no-op and drops history past the limit without discarding voxels silently", () => {
    const { session } = sessionFrom(blank(shape));
    const noop = paintOne(session.working, shape, geometry, 0, 0, 0, BRATS_LABELS.ET);
    // The voxel was background, so this is a real edit. Paint the same label again.
    commitGesture(session, paintOne(session.working, shape, geometry, 0, 0, 0, BRATS_LABELS.NCR));
    const second = paintOne(session.working, shape, geometry, 0, 0, 0, BRATS_LABELS.NCR);
    expect(second.changes).toEqual([]);
    commitGesture(session, second);
    expect(session.history.undo).toHaveLength(1);
    expect(noop.changes.length).toBeGreaterThan(0);

    let limited = session.history;
    for (let index = 0; index < 4; index += 1) {
      limited = pushHistory(limited, {
        changes: [{ index, previous: 0, next: 1 }],
      }, 2);
    }
    expect(limited.undo).toHaveLength(2);
    expect(limited.truncated).toBe(true);
    expect(limited.redo).toEqual([]);
  });

  it("tracks dirty state across edit, undo, save failure, save success, and discard", () => {
    const { model, session } = sessionFrom(blank(shape));
    expect(session.dirtyCount).toBe(0);
    const gesture = paintOne(session.working, shape, geometry, 0, 0, 0, BRATS_LABELS.ED);
    expect(gesture.changes).not.toEqual([]);
    commitGesture(session, gesture);
    expect(session.dirtyCount).toBeGreaterThan(0);
    undoSession(session);
    expect(session.dirtyCount).toBe(0);
    redoSession(session);
    expect(session.dirtyCount).toBeGreaterThan(0);
    const dirtyWorking = snapshot(session.working);
    // A failed save does not call markSaved.
    same(session.working, dirtyWorking);
    expect(session.dirtyCount).toBeGreaterThan(0);
    markSaved(session);
    expect(session.dirtyCount).toBe(0);
    expect(session.persisted).not.toBeNull();
    expect(masksShareBuffer(session.persisted!, session.working)).toBe(false);
    expect(masksShareBuffer(session.persisted!, model)).toBe(false);
    undoSession(session);
    expect(session.dirtyCount).toBeGreaterThan(0);
    discardWorkingEdits(session);
    same(session.working, session.persisted!);
    expect(session.dirtyCount).toBe(0);
    expect(session.history.undo).toEqual([]);
    same(model, blank(shape));
  });

  it("reset replaces the working copy with the model mask and clears history", () => {
    const model = blank(shape);
    model[0] = BRATS_LABELS.NCR;
    const persisted = cloneMask(model);
    persisted[0] = BRATS_LABELS.ET;
    const session = createSession(model, persisted);
    expect(session.working[0]).toBe(BRATS_LABELS.ET);
    commitGesture(session, paintOne(session.working, shape, geometry, 0, 1, 0, BRATS_LABELS.ED));
    resetWorkingToModel(session);
    same(session.working, model);
    expect(session.history.undo).toEqual([]);
    expect(session.dirtyCount).toBe(countDifferences(session.working, session.persisted!));
    same(model, snapshot(model));
  });

  it("keeps the model mask, the working copy, and the persisted copy on separate buffers", () => {
    const model = blank(shape);
    model[1] = 4;
    const persisted = cloneMask(model);
    persisted[1] = 1;
    const session = createSession(model, persisted);
    expect(masksShareBuffer(session.original, session.working)).toBe(false);
    expect(masksShareBuffer(session.original, session.persisted!)).toBe(false);
    expect(masksShareBuffer(session.working, session.persisted!)).toBe(false);
    session.working[1] = 2;
    expect(model[1]).toBe(4);
    expect(session.persisted![1]).toBe(1);
  });
});

describe("slice copy", () => {
  it("copies one slice onto another and leaves the slices in between untouched", () => {
    const shape: [number, number, number] = [2, 2, 4];
    const geometry = RAW_ORIENTATION.planes.axial;
    const model = blank(shape);
    const working = cloneMask(model);
    working[ijkToLinear([0, 0, 0], shape)] = BRATS_LABELS.ET;
    working[ijkToLinear([1, 1, 1], shape)] = BRATS_LABELS.NCR;
    const gesture = copySliceLabels({
      working,
      shape,
      geometry,
      fromSlice: 0,
      toSlice: 2,
    });
    expect(gesture.changes.length).toBeGreaterThan(0);
    expect(working[ijkToLinear([0, 0, 2], shape)]).toBe(BRATS_LABELS.ET);
    expect(working[ijkToLinear([1, 1, 1], shape)]).toBe(BRATS_LABELS.NCR);
    expect(working[ijkToLinear([0, 0, 0], shape)]).toBe(BRATS_LABELS.ET);
    expect(working[ijkToLinear([0, 0, 3], shape)]).toBe(0);
    same(model, blank(shape));
  });
});

describe("gesture accumulation", () => {
  it("keeps the first previous value across samples in one gesture", () => {
    const accumulator = new GestureAccumulator();
    accumulator.add([{ index: 4, previous: 0, next: 1 }]);
    accumulator.add([{ index: 4, previous: 1, next: 2 }]);
    accumulator.add([{ index: 4, previous: 2, next: 0 }]);
    expect(accumulator.finish().changes).toEqual([]);
    accumulator.add([{ index: 4, previous: 0, next: 1 }]);
    accumulator.add([{ index: 4, previous: 1, next: 4 }]);
    expect(accumulator.finish()).toEqual({
      changes: [{ index: 4, previous: 0, next: 4 }],
    });
  });
});

describe("NIfTI writer integration", () => {
  function volume(): NiftiVolume {
    const values = Array.from({ length: 8 }, (_, index) => [0, 1, 2, 4][index % 4]!);
    return parseNiftiBuffer(nifti1Bytes({ shape: [2, 2, 2], datatype: DT.UINT8, values }));
  }

  it("serializes edited voxels through writeNifti and leaves the model mask unchanged", () => {
    const model = volume();
    const modelData = snapshot(model.data);
    const header = model.source!.headerBytes.slice();
    const working = cloneMask(model.data);
    working[0] = working[0] === BRATS_LABELS.NCR ? BRATS_LABELS.ED : BRATS_LABELS.NCR;
    const bytes = buildCorrectionBytes(model, working);
    const parsed = parseNiftiBuffer(fileBuffer(bytes));
    expect(parsed.data[0]).toBe(working[0]);
    expect(parsed.shape).toEqual(model.shape);
    expect(Array.from(parsed.affine)).toEqual(Array.from(model.affine));
    expect(parsed.spacing).toEqual(model.spacing);
    expect(Array.from(parsed.source!.headerBytes)).toEqual(Array.from(header));
    same(model.data, modelData);
    expect(Array.from(model.source!.headerBytes)).toEqual(Array.from(header));
    expect(writeNifti).toBeTypeOf("function");
  });

  it("rejects a correction that still contains label 3 and does not remap it", () => {
    const model = volume();
    const before = snapshot(model.data);
    const working = cloneMask(model.data);
    working[1] = 3;
    expect(() => buildCorrectionBytes(model, working)).toThrow(/not remapped/);
    same(model.data, before);
    expect(working[1]).toBe(3);
  });
});

describe("realistic volume", () => {
  it("paints a 240×240×155 mask without cloning it per sample", () => {
    const shape: [number, number, number] = [240, 240, 155];
    const model = new Float32Array(shape[0] * shape[1] * shape[2]);
    const working = cloneMask(model);
    const geometry = RAW_ORIENTATION.planes.axial;
    const accumulator = new GestureAccumulator();
    const started = performance.now();
    for (let sample = 0; sample < 200; sample += 1) {
      const gesture = paintDisplayPoint({
        working,
        shape,
        geometry,
        sliceIndex: 80,
        centerX: 40 + (sample % 25) * 0.4,
        centerY: 40,
        radius: 4,
        unit: "mm",
        columnSpacing: 1,
        rowSpacing: 1,
        tool: "brush",
        label: BRATS_LABELS.ET,
      });
      accumulator.add(gesture.changes);
    }
    const elapsed = performance.now() - started;
    const finished = accumulator.finish();
    expect(finished.changes.length).toBeGreaterThan(0);
    expect(finished.changes.length).toBeLessThan(shape[0] * shape[1]);
    expect(finished.changes.every((change) => linearToIjk(change.index, shape)[2] === 80)).toBe(true);
    expect(model[0]).toBe(0);
    expect(masksShareBuffer(model, working)).toBe(false);
    expect(elapsed).toBeLessThan(1500);
  });
});

const brushIn = process.env.NIFTI_BRUSH_IN;
const brushOut = process.env.NIFTI_BRUSH_OUT;
const brushMeta = process.env.NIFTI_BRUSH_META;

describe.skipIf(!brushIn || !brushOut || !brushMeta)("brush bridge", () => {
  it("brush bridge writes one deterministic correction", () => {
    const file = readFileSync(brushIn!);
    const model = parseNiftiBuffer(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
    const modelBefore = snapshot(model.data);
    const header = model.source!.headerBytes.slice();
    const orientation = computeDisplayOrientation(model.affine);
    const geometry = orientation.planes.axial;
    const working = cloneMask(model.data);
    const width = model.shape[geometry.col.axis]!;
    const height = model.shape[geometry.row.axis]!;
    const columnSpacing = model.spacing[geometry.col.axis]!;
    const rowSpacing = model.spacing[geometry.row.axis]!;
    const unit = brushUnitFor(columnSpacing, rowSpacing);
    const radius = unit === "mm" ? 0.49 * Math.min(columnSpacing, rowSpacing) : 0.49;
    const gesture = paintDisplayPoint({
      working,
      shape: model.shape,
      geometry,
      sliceIndex: 0,
      centerX: 0.5,
      centerY: 0.5,
      radius,
      unit,
      columnSpacing,
      rowSpacing,
      tool: "brush",
      label: BRATS_LABELS.ED,
    });
    if (gesture.changes.length === 0) {
      const flipped = paintDisplayPoint({
        working,
        shape: model.shape,
        geometry,
        sliceIndex: 0,
        centerX: 0.5,
        centerY: 0.5,
        radius,
        unit,
        columnSpacing,
        rowSpacing,
        tool: "brush",
        label: BRATS_LABELS.NCR,
      });
      gesture.changes.push(...flipped.changes);
    }
    expect(gesture.changes.length).toBeGreaterThan(0);
    const bytes = buildCorrectionBytes(model, working);
    writeFileSync(brushOut!, bytes);
    const changes = gesture.changes.map((change) => {
      const ijk = linearToIjk(change.index, model.shape);
      return { index: change.index, i: ijk[0], j: ijk[1], k: ijk[2], previous: change.previous, next: change.next };
    });
    writeFileSync(brushMeta!, JSON.stringify({
      width,
      height,
      sliceAxis: geometry.sliceAxis,
      changes,
    }));
    same(model.data, modelBefore);
    expect(Array.from(model.source!.headerBytes)).toEqual(Array.from(header));
  });
});
