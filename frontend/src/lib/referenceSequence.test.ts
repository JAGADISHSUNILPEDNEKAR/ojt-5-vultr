import { describe, expect, it } from "vitest";

import { getVolumeGridIssue } from "./sliceExtraction";
import {
  REFERENCE_SEQUENCE_DISCLAIMER,
  gridMeasurementAvailable,
  gridPaneContour,
  referenceDisplayBlock,
  referenceWindowFor,
  sequencePaneKinds,
} from "./referenceSequence";
import { defaultSequenceWindow, type NiftiVolume } from "../types/viewer";

const EXACT_DISCLAIMER =
  "This is a reference sequence, shown for viewing only. It is not part of the " +
  "four-modality input contract: no model received it, no measurement is derived " +
  "from it, and the input-similarity check does not cover it. Parametric maps such " +
  "as ADC and rCBV depend on acquisition and post-processing parameters that this " +
  "application does not read and cannot verify. Interpret it in your own reading " +
  "environment.";

function volume(patch: Partial<Pick<NiftiVolume, "shape" | "spacing" | "affine">> = {}) {
  return {
    shape: patch.shape ?? ([8, 8, 8] as [number, number, number]),
    spacing: patch.spacing ?? [1, 1, 1],
    affine: patch.affine ?? new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
  };
}

describe("reference sequence viewing", () => {
  it("keeps the §7.11 disclaimer verbatim", () => {
    expect(REFERENCE_SEQUENCE_DISCLAIMER).toBe(EXACT_DISCLAIMER);
  });

  it("leaves the four sequence slots in place until the reader replaces one", () => {
    expect(sequencePaneKinds(null, true)).toEqual([
      "modality",
      "modality",
      "modality",
      "modality",
    ]);
    expect(sequencePaneKinds("t2", true)).toEqual([
      "modality",
      "modality",
      "reference",
      "modality",
    ]);
    expect(sequencePaneKinds("t2", false)).toEqual([
      "modality",
      "modality",
      "modality",
      "modality",
    ]);
  });

  it("keeps a reference window apart from every primary sequence", () => {
    const windows = { "ref-adc": { ...defaultSequenceWindow(), pLow: 5, pHigh: 95 } };
    expect(referenceWindowFor(windows, "ref-adc")).toMatchObject({ pLow: 5, pHigh: 95 });
    expect(referenceWindowFor(windows, "ref-rcbv")).toEqual(defaultSequenceWindow());
  });

  it("does not paint or measure a reference pane", () => {
    expect(gridPaneContour(true, { tool: "brush" })).toBeNull();
    expect(gridPaneContour(false, { tool: "brush" })).toEqual({ tool: "brush" });
    expect(gridMeasurementAvailable("sequences", false)).toBe(false);
    expect(gridMeasurementAvailable("planes", false)).toBe(true);
    expect(gridMeasurementAvailable("planes", true)).toBe(false);
    expect(gridMeasurementAvailable("sequences", true)).toBe(false);
  });

  it("withholds a reference volume whose grid does not match, without resampling it", () => {
    const study = volume();
    expect(getVolumeGridIssue(study, volume(), "Reference volume")).toBeNull();
    expect(getVolumeGridIssue(study, volume({ shape: [6, 7, 8] }), "Reference volume")).toMatch(
      /grid does not match/i,
    );
    expect(getVolumeGridIssue(study, volume({ spacing: [2, 2, 2] }), "Reference volume")).toMatch(
      /spacing/i,
    );
    const shifted = new Float64Array([1, 0, 0, 30, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(getVolumeGridIssue(study, volume({ affine: shifted }), "Reference volume")).toMatch(
      /affine\/orientation/i,
    );

    const issue = "Reference volume affine/orientation does not match the MRI.";
    expect(
      referenceDisplayBlock({
        geometryCompatible: true,
        geometryDetail: "matches",
        loadError: null,
        issue,
      }),
    ).toMatch(/withheld rather than resampled/i);
    expect(
      referenceDisplayBlock({
        geometryCompatible: false,
        geometryDetail: "Different affine. It is withheld rather than resampled.",
        loadError: null,
        issue: null,
      }),
    ).toMatch(/Different affine/);
    expect(
      referenceDisplayBlock({
        geometryCompatible: true,
        geometryDetail: "matches",
        loadError: "The reference volume could not be read.",
        issue: null,
      }),
    ).toBe("The reference volume could not be read.");
  });
});
