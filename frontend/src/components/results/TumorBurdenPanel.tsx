/**
 * Tumour burden: the nested BraTS regions (WT ⊇ TC ⊇ ET) with their volumes
 * and extents, plus the ratios derived from them.
 *
 * These are the regions the BraTS evaluation convention and clinical reading
 * both use; the per-label NCR / ED / ET breakdown stays available beside this
 * panel as detail. Region names and colours come from `REGION_SCHEMES.brats`,
 * the same table the 3D viewer renders from, so one region has one name and
 * one colour everywhere.
 *
 * Every number here is an automated mask measurement. Distances are between
 * voxel centres, so they read up to one voxel width short of an edge-to-edge
 * caliper measurement, and the bidimensional product is not a RANO
 * measurement — RANO requires a reader-chosen slice and reader-drawn
 * perpendiculars. The panel says so rather than leaving it to be assumed.
 *
 * The structured findings block below the table is the same stored numbers,
 * as plain text, for pasting into a dictation system. Its wording is built
 * in `lib/structuredFindings.ts`.
 */

import { useState } from "react";
import { Check, Copy } from "lucide-react";

import {
  T2_FLAIR_CAVEAT,
  formatStructuredFindings,
  type StructuredFindingsProvenance,
} from "../../lib/structuredFindings";
import { REGION_SCHEMES } from "../../lib/tumorRegions";
import type {
  CompositeRegionKey,
  CompositeRegionMeasurement,
  DerivedMeasures,
  NonEnhancingMeasurement,
} from "../../types/api";

interface TumorBurdenPanelProps {
  composites: CompositeRegionMeasurement[] | null | undefined;
  /**
   * Stored non-enhancing / T2-FLAIR measurement. Omitted on older results.
   * Missing is unavailable, not zero, and it is not drawn inside WT/TC/ET.
   */
  nonEnhancing?: NonEnhancingMeasurement | null;
  derived: DerivedMeasures | null | undefined;
  /**
   * Stored result provenance. Model version and checkpoint id are read from
   * here only; the panel has no field a reader can type them into.
   */
  provenance?: StructuredFindingsProvenance | null;
  /** "report" drops the card chrome so the print stylesheet owns the page. */
  variant?: "results" | "report";
}

const PLANE_BY_AXIS: Record<number, string> = {
  0: "sagittal",
  1: "coronal",
  2: "axial",
};

/** Ordered outermost first, as the scheme lists them. */
const SCHEME_BY_KEY = new Map<CompositeRegionKey, (typeof REGION_SCHEMES.brats.regions)[number]>(
  REGION_SCHEMES.brats.regions.map((region) => [region.short as CompositeRegionKey, region]),
);

function formatPercent(value: number | null | undefined): string {
  if (value == null) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function formatRatio(value: number | null | undefined): string {
  if (value == null) return "—";
  return value.toFixed(2);
}

export function TumorBurdenPanel({
  composites,
  nonEnhancing = null,
  derived,
  provenance = null,
  variant = "results",
}: TumorBurdenPanelProps) {
  if (!composites || composites.length === 0) {
    return null;
  }

  const ordered = REGION_SCHEMES.brats.regions
    .map((region) => composites.find((c) => c.key === region.short))
    .filter((c): c is CompositeRegionMeasurement => c != null);

  if (ordered.length === 0) return null;

  const isReport = variant === "report";

  return (
    <section
      aria-label="Tumour burden"
      data-testid="tumor-burden-panel"
      className={
        isReport
          ? "space-y-4"
          : "space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
      }
    >
      <div className="space-y-1">
        <h3 className="text-sm font-medium text-ink-500">
          Tumour burden (WT · TC · ET)
        </h3>
        <p className="text-xs text-ink-500">
          {REGION_SCHEMES.brats.description} Nested, so each region contains the
          one below it and the volumes are not additive.
        </p>
      </div>

      <div className="overflow-x-auto">
        <table className="min-w-full text-left text-sm">
          <thead>
            <tr className="text-ink-500">
              <th scope="col" className="pb-2 pr-4 font-medium">Region</th>
              <th scope="col" className="pb-2 pr-4 font-medium">Volume</th>
              <th scope="col" className="pb-2 pr-4 font-medium">Max 3D extent</th>
              <th scope="col" className="pb-2 pr-4 font-medium">
                Major × minor
              </th>
              <th scope="col" className="pb-2 font-medium">Product</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {ordered.map((region) => {
              const scheme = SCHEME_BY_KEY.get(region.key);
              const extent = region.extent;
              return (
                <tr key={region.key} data-testid={`burden-row-${region.key}`}>
                  <th scope="row" className="py-2.5 pr-4 text-left font-medium text-ink-900">
                    <span className="flex items-center gap-2">
                      <span
                        className="inline-block h-3 w-3 flex-shrink-0 rounded-full"
                        style={{ backgroundColor: scheme?.color ?? "#64748b" }}
                        aria-hidden
                      />
                      <span>{scheme?.name ?? region.region}</span>
                      <span className="font-mono text-xs font-normal text-ink-500">
                        {region.key}
                      </span>
                    </span>
                  </th>
                  <td className="py-2.5 pr-4 tabular-nums text-ink-700">
                    {region.present ? (
                      <>
                        {region.volume_cm3.toFixed(2)}{" "}
                        <span className="text-xs text-ink-500">cm³</span>
                      </>
                    ) : (
                      <span className="text-ink-500">Not present</span>
                    )}
                  </td>
                  <td className="py-2.5 pr-4 tabular-nums text-ink-700">
                    {extent ? `${extent.max_3d_mm.toFixed(1)} mm` : "—"}
                  </td>
                  <td className="py-2.5 pr-4 tabular-nums text-ink-700">
                    {extent
                      ? `${extent.major_axis_mm.toFixed(1)} × ${extent.minor_axis_mm.toFixed(1)} mm`
                      : "—"}
                  </td>
                  <td className="py-2.5 tabular-nums text-ink-700">
                    {extent ? `${extent.bidimensional_product_mm2.toFixed(0)} mm²` : "—"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <NonEnhancingSignal measurement={nonEnhancing} />

      {derived && (
        <dl className="grid gap-x-6 gap-y-2 border-t border-slate-100 pt-4 text-sm sm:grid-cols-3">
          <div className="flex justify-between gap-3 sm:flex-col sm:justify-start sm:gap-1">
            <dt className="text-ink-500">Enhancing tumour</dt>
            <dd className="font-medium text-ink-900" data-testid="derived-et-present">
              {derived.enhancing_tumor_present ? "Present" : "Not segmented"}
            </dd>
          </div>
          <div className="flex justify-between gap-3 sm:flex-col sm:justify-start sm:gap-1">
            <dt className="text-ink-500">Necrotic fraction of core</dt>
            <dd
              className="font-medium tabular-nums text-ink-900"
              data-testid="derived-necrotic-fraction"
            >
              {formatPercent(derived.necrotic_fraction_of_core)}
            </dd>
          </div>
          <div className="flex justify-between gap-3 sm:flex-col sm:justify-start sm:gap-1">
            <dt className="text-ink-500">Edema : core ratio</dt>
            <dd
              className="font-medium tabular-nums text-ink-900"
              data-testid="derived-edema-ratio"
            >
              {formatRatio(derived.edema_to_core_ratio)}
            </dd>
          </div>
        </dl>
      )}

      <StructuredFindings
        composites={ordered}
        nonEnhancing={nonEnhancing}
        derived={derived}
        provenance={provenance}
      />

      <ExtentProvenance composites={ordered} />
    </section>
  );
}

/**
 * The dictation block. The text in the frame is the text that is copied,
 * including the §7.7 disclaimer on the first line.
 */
function NonEnhancingSignal({
  measurement,
}: {
  measurement: NonEnhancingMeasurement | null;
}) {
  const extent = measurement?.present ? measurement.extent : null;
  const stored = measurement != null;

  return (
    <div
      className="space-y-2 border-t border-slate-100 pt-4"
      data-testid="non-enhancing-measurement"
    >
      <div className="space-y-1">
        <h4 className="text-sm font-medium text-ink-500">
          Non-enhancing / T2-FLAIR signal
          <span className="ml-2 font-mono text-xs font-normal">NE</span>
        </h4>
        <p className="text-xs text-ink-500">
          Union of the stored NCR label (1) and edema label (2). Enhancing
          tumour (label 4) is excluded. Reported separately from WT, TC and ET.
          Not an additional model prediction.
        </p>
      </div>
      <div className="overflow-x-auto">
        <table className="min-w-full text-left text-sm">
          <thead>
            <tr className="text-ink-500">
              <th scope="col" className="pb-2 pr-4 font-medium">Region</th>
              <th scope="col" className="pb-2 pr-4 font-medium">Volume</th>
              <th scope="col" className="pb-2 pr-4 font-medium">Max 3D extent</th>
              <th scope="col" className="pb-2 pr-4 font-medium">Major × minor</th>
              <th scope="col" className="pb-2 font-medium">Product</th>
            </tr>
          </thead>
          <tbody>
            <tr data-testid="non-enhancing-row">
              <th scope="row" className="py-2.5 pr-4 text-left font-medium text-ink-900">
                Non-enhancing / T2-FLAIR signal
              </th>
              <td className="py-2.5 pr-4 tabular-nums text-ink-700" data-testid="non-enhancing-volume">
                {!stored ? (
                  <span className="text-ink-500">Unavailable</span>
                ) : measurement.present ? (
                  <>
                    {measurement.volume_cm3.toFixed(2)}{" "}
                    <span className="text-xs text-ink-500">cm³</span>
                  </>
                ) : (
                  <span className="text-ink-500">Not present</span>
                )}
              </td>
              <td className="py-2.5 pr-4 tabular-nums text-ink-700" data-testid="non-enhancing-diameter">
                {!stored ? "Unavailable" : extent ? `${extent.max_3d_mm.toFixed(1)} mm` : "—"}
              </td>
              <td className="py-2.5 pr-4 tabular-nums text-ink-700">
                {!stored
                  ? "Unavailable"
                  : extent
                    ? `${extent.major_axis_mm.toFixed(1)} × ${extent.minor_axis_mm.toFixed(1)} mm`
                    : "—"}
              </td>
              <td className="py-2.5 tabular-nums text-ink-700" data-testid="non-enhancing-product">
                {!stored
                  ? "Unavailable"
                  : extent
                    ? `${extent.bidimensional_product_mm2.toFixed(0)} mm²`
                    : "—"}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="text-xs leading-relaxed text-ink-700" data-testid="non-enhancing-caveat">
        {T2_FLAIR_CAVEAT}
      </p>
    </div>
  );
}

function StructuredFindings({
  composites,
  nonEnhancing,
  derived,
  provenance,
}: {
  composites: CompositeRegionMeasurement[];
  nonEnhancing: NonEnhancingMeasurement | null;
  derived: DerivedMeasures | null | undefined;
  provenance: StructuredFindingsProvenance | null;
}) {
  const block = formatStructuredFindings({
    composites,
    nonEnhancing,
    derived,
    provenance,
  });
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");

  async function copyBlock() {
    try {
      const clipboard = navigator.clipboard;
      if (!clipboard || typeof clipboard.writeText !== "function") {
        throw new Error("Clipboard is not available.");
      }
      await clipboard.writeText(block);
      setCopyState("copied");
    } catch {
      setCopyState("failed");
    }
  }

  return (
    <div className="space-y-2 border-t border-slate-100 pt-4" data-testid="structured-findings">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-sm font-medium text-ink-500">Structured findings</h4>
        <button
          type="button"
          onClick={() => void copyBlock()}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm font-semibold text-ink-700 transition-colors hover:bg-slate-50 print:hidden"
          data-testid="structured-findings-copy"
        >
          {copyState === "copied" ? (
            <Check className="h-4 w-4" aria-hidden />
          ) : (
            <Copy className="h-4 w-4" aria-hidden />
          )}
          {copyState === "copied" ? "Copied" : "Copy"}
        </button>
      </div>
      <pre
        data-testid="structured-findings-block"
        className="overflow-x-auto whitespace-pre-wrap rounded-md bg-slate-50 p-3 font-mono text-xs leading-relaxed text-ink-900"
      >{block}</pre>
      {copyState === "copied" && (
        <p role="status" className="text-xs text-ink-500 print:hidden" data-testid="structured-findings-copied">
          Copied.
        </p>
      )}
      {copyState === "failed" && (
        <p role="alert" className="text-xs text-red-700 print:hidden" data-testid="structured-findings-copy-error">
          The findings block could not be copied.
        </p>
      )}
    </div>
  );
}

/** States what the extent numbers are, and what they are not. */
function ExtentProvenance({ composites }: { composites: CompositeRegionMeasurement[] }) {
  const withExtent = composites.find((c) => c.extent != null);
  const axis = withExtent?.extent?.reference_slice_axis;
  const plane = axis != null ? PLANE_BY_AXIS[axis] : undefined;

  return (
    <p className="border-t border-slate-100 pt-3 text-xs leading-relaxed text-ink-500">
      Automated mask measurements, not caliper readings: distances run between
      voxel centres, so each is up to one voxel width shorter than an
      edge-to-edge measurement. Major and minor are taken on the largest
      {plane ? ` ${plane} ` : " "}cross-section, the minor as the widest
      crossing perpendicular to the major axis. The product is{" "}
      <strong className="font-semibold">not a RANO measurement</strong> — RANO
      requires a reader-chosen slice and reader-drawn perpendiculars, and no
      response category is computed anywhere in this application.
    </p>
  );
}
