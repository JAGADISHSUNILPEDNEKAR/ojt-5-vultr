/**
 * sliceCapture — target.md item 5.
 *
 * The substrate's whole job is that a stored PNG can always be traced back to
 * the volume and the window that produced it. These tests pin the client half
 * of that rule: the view reference is built from what was actually on screen,
 * and an image is never produced when the view is incomplete — the blob is not
 * created and then rejected, it is never created.
 */

import { describe, expect, it, vi } from "vitest";

import {
  capturableVerdict,
  captureSlice,
  captureView,
  describeCaptureOverlay,
  describeCaptureView,
  missingViewFields,
  VERDICT_LABEL,
} from "./sliceCapture";
import { defaultSequenceWindow } from "../types/viewer";
import type { SliceCaptureView } from "../types/api";

const WINDOW = { pLow: 2, pHigh: 98, brightness: 0.1, contrast: 1.2 };

function view(overrides: Partial<Parameters<typeof captureView>[0]> = {}) {
  return captureView({
    modality: "flair",
    plane: "axial",
    sliceIndex: 92,
    window: WINDOW,
    overlayDrawn: true,
    overlayOpacity: 0.38,
    viewMode: "overlay",
    regionVisibility: { 1: true, 2: true, 4: true },
    verdict: "verified_real",
    ...overrides,
  });
}

/** A canvas whose `toBlob` behaves as the browser's does. */
function fakeCanvas(options: { width?: number; height?: number; blob?: Blob | null } = {}) {
  const toBlob = vi.fn((callback: (blob: Blob | null) => void) => {
    callback(options.blob === undefined ? new Blob(["png"], { type: "image/png" }) : options.blob);
  });
  return {
    canvas: {
      width: options.width ?? 240,
      height: options.height ?? 240,
      toBlob,
    } as unknown as HTMLCanvasElement,
    toBlob,
  };
}

describe("captureView — the view that goes with the pixels", () => {
  it("records the window the image was rendered at, not a default", () => {
    const reference = view();

    expect(reference.window_p_low).toBe(2);
    expect(reference.window_p_high).toBe(98);
    expect(reference.brightness).toBeCloseTo(0.1);
    expect(reference.contrast).toBeCloseTo(1.2);
    // A key image may restore at the viewer's default; a PNG cannot, because
    // the window is already in the pixels.
    expect(reference.window_p_low).not.toBe(defaultSequenceWindow().pLow);
  });

  it("records the sequence and slice of the pane that was captured", () => {
    const reference = view({ modality: "t1ce", plane: "coronal", sliceIndex: 7 });

    expect(reference.modality).toBe("t1ce");
    expect(reference.plane).toBe("coronal");
    expect(reference.slice_index).toBe(7);
  });

  it("lists exactly the labels that were drawn", () => {
    const reference = view({ regionVisibility: { 1: true, 2: false, 4: true } });

    expect(reference.regions_visible).toEqual([1, 4]);
    expect(reference.overlay_visible).toBe(true);
    expect(reference.view_mode).toBe("overlay");
    expect(reference.overlay_opacity).toBe(0.38);
  });

  it("reports no overlay when the segmentation was not drawn", () => {
    const reference = view({ overlayDrawn: false });

    expect(reference.overlay_visible).toBe(false);
    // An overlay that was not drawn has no opacity, no view mode and no
    // regions: those would describe a picture that does not exist.
    expect(reference.overlay_opacity).toBeNull();
    expect(reference.view_mode).toBeNull();
    expect(reference.regions_visible).toEqual([]);
  });

  it("reports an overlay with every region hidden as no overlay", () => {
    const reference = view({ regionVisibility: { 1: false, 2: false, 4: false } });

    // Nothing was drawn, so claiming an overlay would be false — and the two
    // are the same picture.
    expect(reference.overlay_visible).toBe(false);
    expect(reference.regions_visible).toEqual([]);
  });

  it("carries the verdict that was displayed", () => {
    expect(view({ verdict: "synthetic" }).displayed_provenance_verdict).toBe("synthetic");
    expect(view({ verdict: "invalid" }).displayed_provenance_verdict).toBe("invalid");
  });
});

describe("capturableVerdict — what can be captured against", () => {
  it("maps the three displayable viewer states to the server's verdicts", () => {
    expect(capturableVerdict("real")).toBe("verified_real");
    expect(capturableVerdict("synthetic")).toBe("synthetic");
    // An unverified result still shows its MRI, and capturing that is honest
    // as long as the row says the provenance was never verified.
    expect(capturableVerdict("invalid")).toBe("invalid");
  });

  it("refuses to name a verdict where there is none yet", () => {
    expect(capturableVerdict("none")).toBeNull();
    expect(capturableVerdict("loading")).toBeNull();
  });
});

describe("missingViewFields — the rule an image cannot be stored without", () => {
  it("accepts a complete view", () => {
    expect(missingViewFields(view())).toEqual([]);
  });

  it("names every absent part of the view", () => {
    const partial: Partial<SliceCaptureView> = { modality: "t1", plane: "axial" };

    expect(missingViewFields(partial).sort()).toEqual(
      [
        "brightness",
        "contrast",
        "displayed_provenance_verdict",
        "overlay_visible",
        "slice_index",
        "window_p_high",
        "window_p_low",
      ].sort(),
    );
  });

  it("treats a mid-flight numeric value as missing", () => {
    expect(missingViewFields({ ...view(), slice_index: Number.NaN })).toContain("slice_index");
  });

  it("treats an inverted window as no window at all", () => {
    const inverted = { ...view(), window_p_low: 98, window_p_high: 2 };

    expect(missingViewFields(inverted)).toEqual(["window_p_low", "window_p_high"]);
  });

  it("treats an equal pair as no window: it maps every value to one grey", () => {
    expect(missingViewFields({ ...view(), window_p_low: 50, window_p_high: 50 })).toEqual([
      "window_p_low",
      "window_p_high",
    ]);
  });
});

describe("captureSlice — the blob and its refusals", () => {
  it("returns the PNG and the view it is a rendering of", async () => {
    const { canvas, toBlob } = fakeCanvas();

    const result = await captureSlice(canvas, view());

    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.blob.type).toBe("image/png");
    expect(result.view.slice_index).toBe(92);
    expect(toBlob).toHaveBeenCalledWith(expect.any(Function), "image/png");
  });

  it("never produces an image for an incomplete view", async () => {
    const { canvas, toBlob } = fakeCanvas();

    const result = await captureSlice(canvas, { ...view(), slice_index: Number.NaN });

    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.reason).toContain("slice_index");
    // The point: the blob is not made and then thrown away.
    expect(toBlob).not.toHaveBeenCalled();
  });

  it("refuses a pane with nothing drawn in it", async () => {
    const { canvas } = fakeCanvas({ width: 0 });

    const result = await captureSlice(canvas, view());

    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.reason).toMatch(/nothing drawn/i);
  });

  it("refuses a missing canvas rather than throwing", async () => {
    const result = await captureSlice(null, view());

    expect(result.ok).toBe(false);
  });

  it("states the reason when the browser cannot export a canvas", async () => {
    const canvas = { width: 240, height: 240 } as unknown as HTMLCanvasElement;

    const result = await captureSlice(canvas, view());

    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.reason).toMatch(/cannot export/i);
  });

  it("states the reason when the export yields nothing", async () => {
    const { canvas } = fakeCanvas({ blob: null });

    const result = await captureSlice(canvas, view());

    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.reason).toMatch(/could not be exported/i);
  });

  it("survives a canvas whose toBlob throws", async () => {
    const canvas = {
      width: 240,
      height: 240,
      toBlob: () => {
        throw new Error("tainted canvas");
      },
    } as unknown as HTMLCanvasElement;

    const result = await captureSlice(canvas, view());

    expect(result.ok).toBe(false);
  });
});

describe("describing a stored capture", () => {
  const stored = {
    modality: "flair" as const,
    plane: "axial" as const,
    slice_index: 92,
    window_p_low: 2,
    window_p_high: 98,
  };

  it("states the sequence, plane, slice and window in one line", () => {
    // Slice numbering is 1-based for the reader, as the plane header is.
    expect(describeCaptureView(stored)).toBe("FLAIR · axial slice 93 · 2–98%");
  });

  it("says what was drawn over the slice", () => {
    expect(
      describeCaptureOverlay({
        overlay_visible: true,
        view_mode: "contour",
        regions_visible: [1, 4],
      }),
    ).toBe("contours, labels 1/4");
    expect(
      describeCaptureOverlay({ overlay_visible: false, view_mode: null, regions_visible: [] }),
    ).toBe("no overlay");
  });

  it("does not call an unverified capture an unverified segmentation", () => {
    // No segmentation was in the picture at all: the viewer withholds one it
    // cannot verify, so the label must not imply a mask was shown.
    expect(VERDICT_LABEL.invalid).toMatch(/no segmentation was shown/i);
    expect(VERDICT_LABEL.synthetic).toMatch(/synthetic/i);
  });
});
