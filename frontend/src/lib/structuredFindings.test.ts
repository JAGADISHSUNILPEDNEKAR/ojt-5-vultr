/**
 * Structured findings formatter.
 *
 * The assertions run against `formatStructuredFindings` output, using the
 * real measurement fixture and constructed nulls and zeros. A static sentence
 * is not enough: the forbidden-language check reads the lines the formatter
 * actually emits.
 */

import { describe, expect, it } from "vitest";

import { realMeasurements } from "../test/measurementFixtures";
import type {
  CompositeRegionMeasurement,
  DerivedMeasures,
  NonEnhancingMeasurement,
} from "../types/api";
import {
  FINDINGS_NOT_RECORDED,
  FINDINGS_UNAVAILABLE,
  STRUCTURED_FINDINGS_DISCLAIMER_TEMPLATE,
  T2_FLAIR_CAVEAT,
  formatStructuredFindings,
  structuredFindingsDisclaimer,
  type StructuredFindingsSource,
} from "./structuredFindings";

const PROVENANCE = {
  modelVersion: "unet3d-ep19-daebd45d19f8",
  checkpointId: "daebd45d19f8",
};

const FORBIDDEN = [
  "demonstrates",
  "suggests",
  "indicates",
  "consistent with",
  "concerning for",
  "suspicious for",
  "compatible with",
  "represents",
  "shows progression",
  "shows regression",
  "improved",
  "worsened",
  "stable disease",
  "significant",
  "likely",
  "probable",
  "possible recurrence",
  "impression",
  "assessment",
  "diagnosis",
  "recommendation",
  "progression",
  "regression",
];

const FIELD_LABELS = [
  "WT volume",
  "TC volume",
  "ET volume",
  "WT maximal diameter",
  "TC maximal diameter",
  "ET maximal diameter",
  "WT bidimensional product",
  "TC bidimensional product",
  "ET bidimensional product",
  "NE volume",
  "NE maximal diameter",
  "NE bidimensional product",
  "T2/FLAIR signal is not specific to tumour. It may include treatment effect and gliosis.",
  "ET presence",
  "Necrotic fraction",
  "Edema-to-core ratio",
  "Centroid (WT, scanner space)",
];

function source(
  overrides: Partial<StructuredFindingsSource> = {},
): StructuredFindingsSource {
  return {
    composites: realMeasurements.composites,
    derived: realMeasurements.derived,
    provenance: PROVENANCE,
    ...overrides,
  };
}

function block(overrides: Partial<StructuredFindingsSource> = {}): string {
  return formatStructuredFindings(source(overrides));
}

function lines(text: string): string[] {
  return text.split("\n");
}

function measurementLines(text: string): string[] {
  return lines(text).slice(1).filter((line) => line.length > 0);
}

function field(text: string, label: string): string {
  const line = measurementLines(text).find((item) => item.startsWith(`${label}:`));
  expect(line, label).toBeDefined();
  return line!.slice(label.length + 2);
}

function composite(key: "WT" | "TC" | "ET"): CompositeRegionMeasurement {
  return realMeasurements.composites!.find((region) => region.key === key)!;
}

describe("structured findings disclaimer", () => {
  it("is the §7.7 sentence, with the provenance slots still open", () => {
    expect(STRUCTURED_FINDINGS_DISCLAIMER_TEMPLATE).toBe(
      "Automated, mask-derived measurements from {model version}, checkpoint {checkpoint id}. Values only \u2014 this block contains no interpretation, impression or comparison. Verify against the images before use.",
    );
  });

  it("fills model version and checkpoint id from the stored provenance", () => {
    expect(structuredFindingsDisclaimer(PROVENANCE)).toBe(
      "Automated, mask-derived measurements from unet3d-ep19-daebd45d19f8, checkpoint daebd45d19f8. Values only \u2014 this block contains no interpretation, impression or comparison. Verify against the images before use.",
    );
  });

  it("writes not recorded when provenance was not stored", () => {
    expect(structuredFindingsDisclaimer(null)).toContain(
      `from ${FINDINGS_NOT_RECORDED}, checkpoint ${FINDINGS_NOT_RECORDED}.`,
    );
    expect(structuredFindingsDisclaimer({ modelVersion: null, checkpointId: null })).toContain(
      `from ${FINDINGS_NOT_RECORDED}, checkpoint ${FINDINGS_NOT_RECORDED}.`,
    );
    expect(structuredFindingsDisclaimer({ modelVersion: "  ", checkpointId: "" })).toContain(
      `from ${FINDINGS_NOT_RECORDED}, checkpoint ${FINDINGS_NOT_RECORDED}.`,
    );
    expect(structuredFindingsDisclaimer({ modelVersion: "unet3d-ep19", checkpointId: null })).toContain(
      "from unet3d-ep19, checkpoint not recorded.",
    );
  });
});

describe("formatStructuredFindings", () => {
  it("opens with the provenance line", () => {
    const text = block();
    expect(lines(text)[0]).toBe(structuredFindingsDisclaimer(PROVENANCE));
    expect(text.startsWith("Automated, mask-derived measurements from unet3d-ep19-daebd45d19f8, checkpoint daebd45d19f8.")).toBe(true);
  });

  it("formats the stored composite volumes in cm³", () => {
    const text = block();
    expect(field(text, "WT volume")).toBe(`${composite("WT").volume_cm3.toFixed(2)} cm³`);
    expect(field(text, "TC volume")).toBe(`${composite("TC").volume_cm3.toFixed(2)} cm³`);
    expect(field(text, "ET volume")).toBe(`${composite("ET").volume_cm3.toFixed(2)} cm³`);
  });

  it("formats maximal diameter from the stored 3D extent, in mm", () => {
    const text = block();
    for (const key of ["WT", "TC", "ET"] as const) {
      expect(field(text, `${key} maximal diameter`)).toBe(
        `${composite(key).extent!.max_3d_mm.toFixed(1)} mm`,
      );
    }
  });

  it("formats the stored bidimensional product, in mm²", () => {
    const text = block();
    for (const key of ["WT", "TC", "ET"] as const) {
      expect(field(text, `${key} bidimensional product`)).toBe(
        `${composite(key).extent!.bidimensional_product_mm2.toFixed(0)} mm²`,
      );
    }
  });

  it("represents ET presence with the existing categorical value", () => {
    expect(field(block(), "ET presence")).toBe("Present");
    expect(
      field(
        block({
          derived: {
            enhancing_tumor_present: false,
            necrotic_fraction_of_core: null,
            edema_to_core_ratio: null,
          },
        }),
        "ET presence",
      ),
    ).toBe("Not segmented");
  });

  it("represents necrotic fraction and the edema-to-core ratio as stored", () => {
    const derived = realMeasurements.derived!;
    const text = block();
    expect(field(text, "Necrotic fraction")).toBe(
      `${(derived.necrotic_fraction_of_core! * 100).toFixed(1)}%`,
    );
    expect(field(text, "Edema-to-core ratio")).toBe(derived.edema_to_core_ratio!.toFixed(2));
  });

  it("formats the whole-tumour scanner-space centroid in mm", () => {
    const [x, y, z] = composite("WT").centroid_scanner_mm!;
    expect(field(block(), "Centroid (WT, scanner space)")).toBe(
      `(${x!.toFixed(1)}, ${y!.toFixed(1)}, ${z!.toFixed(1)}) mm`,
    );
  });

  it("keeps a stored zero distinct from an unavailable measurement", () => {
    const zeroed = realMeasurements.composites!.map((region) =>
      region.key === "ET"
        ? {
            ...region,
            voxel_count: 1,
            volume_mm3: 0,
            volume_cm3: 0,
            present: true,
            centroid_scanner_mm: [0, 0, 0],
            extent: {
              ...region.extent!,
              max_3d_mm: 0,
              bidimensional_product_mm2: 0,
            },
          }
        : region,
    );
    const derived: DerivedMeasures = {
      enhancing_tumor_present: false,
      necrotic_fraction_of_core: 0,
      edema_to_core_ratio: 0,
    };
    const text = block({ composites: zeroed, derived });

    expect(field(text, "ET volume")).toBe("0.00 cm³");
    expect(field(text, "ET maximal diameter")).toBe("0.0 mm");
    expect(field(text, "ET bidimensional product")).toBe("0 mm²");
    expect(field(text, "Necrotic fraction")).toBe("0.0%");
    expect(field(text, "Edema-to-core ratio")).toBe("0.00");
    expect(field(text, "Centroid (WT, scanner space)")).toBe("(72.0, 52.0, -10.0) mm");

    const et = zeroed.find((region) => region.key === "ET")!;
    const withEtCentroid = zeroed.map((region) =>
      region.key === "WT" ? { ...region, centroid_scanner_mm: et.centroid_scanner_mm } : region,
    );
    expect(field(block({ composites: withEtCentroid, derived }), "Centroid (WT, scanner space)")).toBe(
      "(0.0, 0.0, 0.0) mm",
    );
  });

  it("writes unavailable for null measurements and does not treat them as zero", () => {
    const withoutShape = realMeasurements.composites!.map((region) => ({
      ...region,
      centroid_voxel_mm_offset: [9, 8, 7],
      centroid_scanner_mm: null,
      extent: null,
    }));
    const text = block({
      composites: withoutShape,
      derived: {
        enhancing_tumor_present: true,
        necrotic_fraction_of_core: null,
        edema_to_core_ratio: null,
      },
    });

    expect(field(text, "WT maximal diameter")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "TC bidimensional product")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "ET bidimensional product")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "Necrotic fraction")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "Edema-to-core ratio")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "Centroid (WT, scanner space)")).toBe(FINDINGS_UNAVAILABLE);
    expect(text).not.toContain("9.0, 8.0, 7.0");
    expect(field(text, "WT volume")).not.toBe(`0.00 cm³`);
    expect(field(text, "Necrotic fraction")).not.toContain("0");
  });

  it("writes unavailable when a requested region or the derived block is absent", () => {
    const text = block({
      composites: realMeasurements.composites!.filter((region) => region.key !== "TC"),
      derived: null,
    });
    expect(field(text, "TC volume")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "TC maximal diameter")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "TC bidimensional product")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "ET presence")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "Necrotic fraction")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(text, "Edema-to-core ratio")).toBe(FINDINGS_UNAVAILABLE);
  });

  it("does not invent a provenance string", () => {
    const text = block({ provenance: null });
    expect(lines(text)[0]).toContain(`from ${FINDINGS_NOT_RECORDED}, checkpoint ${FINDINGS_NOT_RECORDED}.`);
    expect(lines(text)[0]).not.toContain("unet3d");
    expect(lines(text)[0]).not.toContain("daebd45d19f8");
  });

  it("emits only the requested fields", () => {
    const labels = measurementLines(block()).map((line) => line.split(":")[0]);
    expect(labels).toEqual(FIELD_LABELS);
  });

  it("does not change the stored measurements while formatting", () => {
    const composites = structuredClone(realMeasurements.composites);
    const derived = structuredClone(realMeasurements.derived);
    const before = JSON.stringify({ composites, derived });
    formatStructuredFindings({ composites, derived, provenance: PROVENANCE });
    expect(JSON.stringify({ composites, derived })).toBe(before);
  });

  it("keeps interpretive language out of the measurement lines", () => {
    const samples = [
      block(),
      block({ provenance: null, derived: null }),
      block({
        composites: realMeasurements.composites!.map((region) =>
          region.key === "ET"
            ? { ...region, present: false, volume_cm3: 0, volume_mm3: 0, voxel_count: 0, extent: null }
            : region,
        ),
        derived: {
          enhancing_tumor_present: false,
          necrotic_fraction_of_core: null,
          edema_to_core_ratio: null,
        },
      }),
    ];

    for (const text of samples) {
      const body = measurementLines(text).join("\n").toLowerCase();
      for (const phrase of FORBIDDEN) {
        expect(body, phrase).not.toContain(phrase);
      }
      expect(body).not.toMatch(/\b(impression|assessment|diagnosis)\b/);
      expect(lines(text)[0]).toContain("no interpretation, impression or comparison");
    }
  });

  it("copies the stored non-enhancing measurement and keeps a missing one unavailable", () => {
    const missing = block();
    expect(field(missing, "NE volume")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(missing, "NE maximal diameter")).toBe(FINDINGS_UNAVAILABLE);
    expect(field(missing, "NE bidimensional product")).toBe(FINDINGS_UNAVAILABLE);
    expect(missing).not.toContain("NE volume: 0.00");
    expect(missing).toContain(T2_FLAIR_CAVEAT);
    expect(field(missing, "WT volume")).toBe(`${composite("WT").volume_cm3.toFixed(2)} cm³`);

    const measured: NonEnhancingMeasurement = {
      key: "NE",
      region: "NE (Non-enhancing / T2-FLAIR signal)",
      labels: [1, 2],
      source: "segmentation_mask",
      voxel_count: 1250,
      volume_mm3: 1250,
      volume_cm3: 1.25,
      present: true,
      bounding_box: null,
      centroid_voxel_mm_offset: null,
      centroid_scanner_mm: null,
      extent: {
        max_3d_mm: 6,
        major_axis_mm: 6,
        minor_axis_mm: 0,
        bidimensional_product_mm2: 0,
        reference_slice_index: 2,
        reference_slice_axis: 2,
      },
      caveat: T2_FLAIR_CAVEAT,
    };
    const text = block({ nonEnhancing: measured });
    expect(field(text, "NE volume")).toBe("1.25 cm³");
    expect(field(text, "NE maximal diameter")).toBe("6.0 mm");
    expect(field(text, "NE bidimensional product")).toBe("0 mm²");
    const empty: NonEnhancingMeasurement = {
      ...measured,
      voxel_count: 0,
      volume_mm3: 0,
      volume_cm3: 0,
      present: false,
      extent: null,
    };
    expect(field(block({ nonEnhancing: empty }), "NE volume")).toBe("0.00 cm³");
    expect(field(block({ nonEnhancing: empty }), "NE maximal diameter")).toBe(FINDINGS_UNAVAILABLE);
    expect(text).toContain(T2_FLAIR_CAVEAT);
    expect(text).not.toMatch(/confirmed non-enhancing tumour|active tumour volume|true infiltrative/i);
  });
});
