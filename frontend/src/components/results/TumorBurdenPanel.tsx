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
 */

import { REGION_SCHEMES } from "../../lib/tumorRegions";
import type {
  CompositeRegionKey,
  CompositeRegionMeasurement,
  DerivedMeasures,
} from "../../types/api";

interface TumorBurdenPanelProps {
  composites: CompositeRegionMeasurement[] | null | undefined;
  derived: DerivedMeasures | null | undefined;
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
  derived,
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

      <ExtentProvenance composites={ordered} />
    </section>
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
