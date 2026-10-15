/**
 * The display-window model — target.md item 3.
 *
 * Pure logic, tested apart from the components that render it: what a preset
 * is called, what a sequence starts at, and what a stored view restores to.
 * The naming rules are the substance here. §3.2 struck CT tissue windows from
 * scope because MRI has no absolute intensity units for them to name, so a
 * preset label is a percentile range of one volume or it is a claim.
 */

import { describe, expect, it } from "vitest";

import {
  MODALITIES,
  MODALITY_LABEL,
  WINDOW_DISCLAIMER,
  WINDOW_PRESETS,
  defaultSequenceWindow,
  defaultSequenceWindows,
  restoredWindow,
  windowPresetLabel,
  type Modality,
} from "./viewer";

describe("window presets", () => {
  it("labels a preset by sequence and percentile pair", () => {
    expect(windowPresetLabel("flair", { pLow: 2, pHigh: 98 })).toBe("FLAIR, 2–98%");
    expect(windowPresetLabel("t1ce", { pLow: 1, pHigh: 99 })).toBe("T1ce, 1–99%");
  });

  it("offers the same ladder to every sequence", () => {
    // A sequence-specific recommendation would be a claim this project has not
    // measured. What is per-sequence is which preset the reader chose.
    const labels = MODALITIES.map((modality: Modality) =>
      WINDOW_PRESETS.map((preset) => windowPresetLabel(modality, preset).split(", ")[1]),
    );

    for (const ladder of labels) {
      expect(ladder).toEqual(labels[0]);
    }
  });

  it("names no preset after a CT tissue window", () => {
    const allLabels = MODALITIES.flatMap((modality: Modality) =>
      WINDOW_PRESETS.map((preset) => windowPresetLabel(modality, preset)),
    ).join(" ");

    for (const ctName of [/subdural/i, /stroke/i, /bone/i, /brain/i, /lung/i, /\bHU\b/]) {
      expect(allLabels).not.toMatch(ctName);
    }
  });

  it("gives every preset a low percentile below its high", () => {
    for (const preset of WINDOW_PRESETS) {
      expect(preset.pLow).toBeLessThan(preset.pHigh);
      expect(preset.pLow).toBeGreaterThanOrEqual(0);
      expect(preset.pHigh).toBeLessThanOrEqual(100);
    }
  });

  it("includes the viewer's historical default, so nothing silently re-windows", () => {
    const fallback = defaultSequenceWindow();

    expect(fallback).toEqual({ pLow: 1, pHigh: 99, brightness: 0, contrast: 1 });
    expect(
      WINDOW_PRESETS.some((p) => p.pLow === fallback.pLow && p.pHigh === fallback.pHigh),
    ).toBe(true);
  });
});

describe("per-sequence windows", () => {
  it("starts every sequence at the default", () => {
    const windows = defaultSequenceWindows();

    expect(Object.keys(windows).sort()).toEqual([...MODALITIES].sort());
    for (const modality of MODALITIES) {
      expect(windows[modality]).toEqual(defaultSequenceWindow());
    }
  });

  it("gives each sequence its own object, so one cannot mutate another", () => {
    const windows = defaultSequenceWindows();

    windows.flair.pLow = 5;

    expect(windows.t1.pLow).toBe(1);
    expect(windows.t2.pLow).toBe(1);
  });

  it("has a display label for every sequence", () => {
    for (const modality of MODALITIES) {
      expect(MODALITY_LABEL[modality]).toBeTruthy();
    }
  });
});

describe("restoredWindow", () => {
  it("restores a stored window exactly", () => {
    expect(
      restoredWindow({ brightness: 0.2, contrast: 1.3, pLow: 2, pHigh: 98 }),
    ).toEqual({ pLow: 2, pHigh: 98, brightness: 0.2, contrast: 1.3 });
  });

  it("falls back to the default pair when a view carries none", () => {
    // A key image saved before per-sequence windowing existed. It must not
    // inherit whatever is on screen: the reader asked for a stored view.
    expect(restoredWindow({ brightness: 0.2, contrast: 1.3 })).toEqual({
      pLow: 1,
      pHigh: 99,
      brightness: 0.2,
      contrast: 1.3,
    });
  });

  it("completes a half or inverted pair from the default rather than guessing", () => {
    expect(restoredWindow({ brightness: 0, contrast: 1, pLow: 2 }).pHigh).toBe(99);
    expect(restoredWindow({ brightness: 0, contrast: 1, pHigh: 98 }).pLow).toBe(1);
    expect(
      restoredWindow({ brightness: 0, contrast: 1, pLow: 98, pHigh: 2 }),
    ).toEqual(defaultSequenceWindow());
    expect(
      restoredWindow({ brightness: 0, contrast: 1, pLow: null, pHigh: null }),
    ).toEqual(defaultSequenceWindow());
  });

  it("replaces a non-finite brightness or contrast with the default", () => {
    const restored = restoredWindow({
      brightness: Number.NaN,
      contrast: Number.POSITIVE_INFINITY,
      pLow: 5,
      pHigh: 95,
    });

    expect(restored).toEqual({ pLow: 5, pHigh: 95, brightness: 0, contrast: 1 });
  });
});

describe("the window disclaimer", () => {
  it("states every limit the presets rest on", () => {
    expect(WINDOW_DISCLAIMER).toMatch(/percentile ranges of this volume/i);
    expect(WINDOW_DISCLAIMER).toMatch(/not calibrated tissue windows/i);
    expect(WINDOW_DISCLAIMER).toMatch(/no absolute intensity units/i);
    expect(WINDOW_DISCLAIMER).toMatch(/not comparable between studies/i);
    expect(WINDOW_DISCLAIMER).toMatch(/arbitrary units/i);
    expect(WINDOW_DISCLAIMER).toMatch(/the source image is never modified/i);
  });
});
