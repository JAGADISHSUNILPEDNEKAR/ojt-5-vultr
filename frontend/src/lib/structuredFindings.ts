/**
 * Plain-text structured findings for a dictation system.
 *
 * The block formats measurements `MeasurementService` already stored on the
 * result. It does not segment, does not recompute a volume or an extent, and
 * does not read a human-edited mask. Display rounding matches the tumour
 * burden table: it does not replace the stored number.
 *
 * Field sources, all on the model's own composites and derived measures:
 *
 * - WT / TC / ET volume: `volume_cm3`, cm³.
 * - NE volume, diameter and product: `non_enhancing`, the stored labels 1+2
 *   measurement. A missing object is `unavailable`, not zero. The T2/FLAIR
 *   specificity sentence is the measurement's label, not an impression.
 * - Maximal diameter: `extent.max_3d_mm`, the longest voxel-centre distance, mm.
 * - Bidimensional product: `extent.bidimensional_product_mm2`, mm². This is
 *   the stored product. It is not recomputed from the in-plane axes, and it
 *   is not a RANO product. The in-plane major and minor axes stay in the
 *   tumour-burden table; restating them here would add lines the block was
 *   not asked to carry.
 * - ET presence, necrotic fraction, edema-to-core ratio: `derived`.
 * - Centroid: whole-tumour `centroid_scanner_mm`. That is the mask centre of
 *   mass mapped through the NIfTI affine (`geometry.to_scanner_mm`), in
 *   millimetres in that affine's scanner space. `centroid_voxel_mm_offset`
 *   is voxel index × spacing with no affine origin or direction, so it is
 *   not a position and is not quoted. A missing affine leaves the scanner
 *   centroid null, and the line says `unavailable`.
 *
 * A null or non-finite value is `unavailable`. A stored zero stays zero.
 * Model version and checkpoint id are the strings passed in from the stored
 * result provenance. An empty value is `not recorded`.
 */

import type {
  CompositeRegionKey,
  CompositeRegionMeasurement,
  DerivedMeasures,
  NonEnhancingMeasurement,
} from "../types/api";

/** Required beside the non-enhancing measurement. Not an impression. */
export const T2_FLAIR_CAVEAT =
  "T2/FLAIR signal is not specific to tumour. It may include treatment effect and gliosis.";

/** §7.7, with the two provenance slots left for the stored result. */
export const STRUCTURED_FINDINGS_DISCLAIMER_TEMPLATE =
  "Automated, mask-derived measurements from {model version}, checkpoint {checkpoint id}. Values only \u2014 this block contains no interpretation, impression or comparison. Verify against the images before use.";

export const FINDINGS_UNAVAILABLE = "unavailable";
export const FINDINGS_NOT_RECORDED = "not recorded";

const REGION_KEYS: readonly CompositeRegionKey[] = ["WT", "TC", "ET"];

export interface StructuredFindingsProvenance {
  modelVersion: string | null | undefined;
  checkpointId: string | null | undefined;
}

export interface StructuredFindingsSource {
  composites: readonly CompositeRegionMeasurement[] | null | undefined;
  derived: DerivedMeasures | null | undefined;
  /**
   * Stored non-enhancing measurement. Omitted on results that predate it.
   * The formatter does not invent a volume for that case.
   */
  nonEnhancing?: NonEnhancingMeasurement | null;
  provenance?: StructuredFindingsProvenance | null;
}

function recorded(value: string | null | undefined): string {
  if (value == null) return FINDINGS_NOT_RECORDED;
  const text = value.replace(/[\r\n]+/g, " ").trim();
  return text.length > 0 ? text : FINDINGS_NOT_RECORDED;
}

/** The §7.7 sentence, filled from stored provenance and nothing else. */
export function structuredFindingsDisclaimer(
  provenance?: StructuredFindingsProvenance | null,
): string {
  return STRUCTURED_FINDINGS_DISCLAIMER_TEMPLATE.replace(
    "{model version}",
    recorded(provenance?.modelVersion),
  ).replace("{checkpoint id}", recorded(provenance?.checkpointId));
}

function regionByKey(
  composites: readonly CompositeRegionMeasurement[] | null | undefined,
  key: CompositeRegionKey,
): CompositeRegionMeasurement | null {
  return composites?.find((region) => region.key === key) ?? null;
}

function quantity(
  value: number | null | undefined,
  digits: number,
  unit: string,
): string {
  if (value == null || !Number.isFinite(value)) return FINDINGS_UNAVAILABLE;
  const formatted = value.toFixed(digits);
  return unit ? `${formatted} ${unit}` : formatted;
}

function volumeLine(region: { volume_cm3: number } | null): string {
  if (!region) return FINDINGS_UNAVAILABLE;
  return quantity(region.volume_cm3, 2, "cm\u00b3");
}

function diameterLine(region: { extent: { max_3d_mm: number } | null } | null): string {
  return quantity(region?.extent?.max_3d_mm, 1, "mm");
}

function productLine(
  region: { extent: { bidimensional_product_mm2: number } | null } | null,
): string {
  return quantity(region?.extent?.bidimensional_product_mm2, 0, "mm\u00b2");
}

function percentLine(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return FINDINGS_UNAVAILABLE;
  return `${(value * 100).toFixed(1)}%`;
}

function presenceLine(derived: DerivedMeasures | null | undefined): string {
  if (!derived || typeof derived.enhancing_tumor_present !== "boolean") {
    return FINDINGS_UNAVAILABLE;
  }
  return derived.enhancing_tumor_present ? "Present" : "Not segmented";
}

/**
 * Whole-tumour centre of mass in scanner space.
 *
 * Three finite millimetre components are required. Any other shape, including
 * a present voxel-offset centroid with no scanner centroid, is unavailable.
 */
function centroidLine(region: CompositeRegionMeasurement | null): string {
  const value = region?.centroid_scanner_mm;
  if (!value || value.length !== 3 || value.some((component) => !Number.isFinite(component))) {
    return FINDINGS_UNAVAILABLE;
  }
  const [x, y, z] = value;
  if (x === undefined || y === undefined || z === undefined) return FINDINGS_UNAVAILABLE;
  return `(${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)}) mm`;
}

/** The copyable block. The §7.7 disclaimer is the first line. */
export function formatStructuredFindings(source: StructuredFindingsSource): string {
  const regions = Object.fromEntries(
    REGION_KEYS.map((key) => [key, regionByKey(source.composites, key)]),
  ) as Record<CompositeRegionKey, CompositeRegionMeasurement | null>;

  const lines = [
    structuredFindingsDisclaimer(source.provenance),
    "",
    `WT volume: ${volumeLine(regions.WT)}`,
    `TC volume: ${volumeLine(regions.TC)}`,
    `ET volume: ${volumeLine(regions.ET)}`,
    `WT maximal diameter: ${diameterLine(regions.WT)}`,
    `TC maximal diameter: ${diameterLine(regions.TC)}`,
    `ET maximal diameter: ${diameterLine(regions.ET)}`,
    `WT bidimensional product: ${productLine(regions.WT)}`,
    `TC bidimensional product: ${productLine(regions.TC)}`,
    `ET bidimensional product: ${productLine(regions.ET)}`,
    `NE volume: ${volumeLine(source.nonEnhancing ?? null)}`,
    `NE maximal diameter: ${diameterLine(source.nonEnhancing ?? null)}`,
    `NE bidimensional product: ${productLine(source.nonEnhancing ?? null)}`,
    T2_FLAIR_CAVEAT,
    `ET presence: ${presenceLine(source.derived)}`,
    `Necrotic fraction: ${percentLine(source.derived?.necrotic_fraction_of_core)}`,
    `Edema-to-core ratio: ${quantity(source.derived?.edema_to_core_ratio, 2, "")}`,
    `Centroid (WT, scanner space): ${centroidLine(regions.WT)}`,
  ];
  return lines.join("\n");
}
