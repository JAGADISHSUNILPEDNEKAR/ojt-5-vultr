/**
 * TumorBurdenPanel tests.
 *
 * The panel's job is to present the nested regions a reader acts on without
 * overclaiming what the numbers are. Both halves are covered: the volumes and
 * extents render from the real backend payload, and the panel states that the
 * bidimensional product is not a RANO measurement.
 */

import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";

import { TumorBurdenPanel } from "./TumorBurdenPanel";
import { realMeasurements } from "../../test/measurementFixtures";
import type { CompositeRegionMeasurement, DerivedMeasures } from "../../types/api";

const composites = realMeasurements.composites!;
const derived = realMeasurements.derived!;

function renderPanel(
  overrides: {
    composites?: CompositeRegionMeasurement[] | null;
    derived?: DerivedMeasures | null;
  } = {},
) {
  return render(
    <TumorBurdenPanel
      composites={overrides.composites === undefined ? composites : overrides.composites}
      derived={overrides.derived === undefined ? derived : overrides.derived}
    />,
  );
}

describe("TumorBurdenPanel", () => {
  it("renders the nested regions outermost first", () => {
    renderPanel();

    const rows = screen.getAllByTestId(/^burden-row-/);
    expect(rows.map((row) => row.getAttribute("data-testid"))).toEqual([
      "burden-row-WT",
      "burden-row-TC",
      "burden-row-ET",
    ]);
  });

  it("shows each region's volume in cm³ from the backend payload", () => {
    renderPanel();

    const whole = composites.find((c) => c.key === "WT")!;
    const core = composites.find((c) => c.key === "TC")!;

    expect(
      within(screen.getByTestId("burden-row-WT")).getByText(whole.volume_cm3.toFixed(2)),
    ).toBeInTheDocument();
    expect(
      within(screen.getByTestId("burden-row-TC")).getByText(core.volume_cm3.toFixed(2)),
    ).toBeInTheDocument();
  });

  it("renders the maximal extent and the major × minor pair in mm", () => {
    renderPanel();

    const whole = composites.find((c) => c.key === "WT")!;
    const row = within(screen.getByTestId("burden-row-WT"));

    expect(row.getByText(`${whole.extent!.max_3d_mm.toFixed(1)} mm`)).toBeInTheDocument();
    expect(
      row.getByText(
        `${whole.extent!.major_axis_mm.toFixed(1)} × ${whole.extent!.minor_axis_mm.toFixed(1)} mm`,
      ),
    ).toBeInTheDocument();
    expect(
      row.getByText(`${whole.extent!.bidimensional_product_mm2.toFixed(0)} mm²`),
    ).toBeInTheDocument();
  });

  it("names regions and colours them from the same table the 3D viewer uses", () => {
    renderPanel();

    // REGION_SCHEMES.brats, so a region cannot be named one thing here and
    // another in the viewer.
    expect(
      within(screen.getByTestId("burden-row-WT")).getByText("Whole tumor"),
    ).toBeInTheDocument();
    expect(
      within(screen.getByTestId("burden-row-TC")).getByText("Tumor core"),
    ).toBeInTheDocument();
    expect(
      within(screen.getByTestId("burden-row-ET")).getByText("Enhancing tumor"),
    ).toBeInTheDocument();
  });

  it("states that the regions are nested and not additive", () => {
    renderPanel();

    expect(screen.getByText(/not additive/i)).toBeInTheDocument();
  });

  it("refuses to present the bidimensional product as a RANO measurement", () => {
    renderPanel();

    expect(screen.getByText(/not a RANO measurement/i)).toBeInTheDocument();
    expect(screen.getByText(/reader-chosen slice/i)).toBeInTheDocument();
    expect(screen.getByText(/no response category is computed/i)).toBeInTheDocument();
  });

  it("says the distances are voxel-centre measurements, not caliper readings", () => {
    renderPanel();

    expect(screen.getByText(/not caliper readings/i)).toBeInTheDocument();
    expect(screen.getByText(/one voxel width shorter/i)).toBeInTheDocument();
  });

  it("names the plane the cross-section was taken on", () => {
    renderPanel();

    // reference_slice_axis 2 is the axial plane under this project's RAS+
    // convention.
    expect(screen.getByText(/axial/)).toBeInTheDocument();
  });

  it("renders the derived ratios as percentages and ratios", () => {
    renderPanel();

    expect(screen.getByTestId("derived-et-present")).toHaveTextContent("Present");
    expect(screen.getByTestId("derived-necrotic-fraction")).toHaveTextContent(
      `${(derived.necrotic_fraction_of_core! * 100).toFixed(1)}%`,
    );
    expect(screen.getByTestId("derived-edema-ratio")).toHaveTextContent(
      derived.edema_to_core_ratio!.toFixed(2),
    );
  });

  it("shows an em dash, not a zero, when a ratio has no denominator", () => {
    renderPanel({
      derived: {
        enhancing_tumor_present: false,
        necrotic_fraction_of_core: null,
        edema_to_core_ratio: null,
      },
    });

    // "no core was segmented" must not read as "the core is 0% necrotic".
    expect(screen.getByTestId("derived-necrotic-fraction")).toHaveTextContent("—");
    expect(screen.getByTestId("derived-edema-ratio")).toHaveTextContent("—");
    expect(screen.getByTestId("derived-et-present")).toHaveTextContent("Not segmented");
  });

  it("marks an absent region rather than printing a zero volume", () => {
    const withoutEnhancement = composites.map((c) =>
      c.key === "ET"
        ? { ...c, voxel_count: 0, volume_mm3: 0, volume_cm3: 0, present: false, extent: null }
        : c,
    );

    renderPanel({ composites: withoutEnhancement });

    const row = within(screen.getByTestId("burden-row-ET"));
    expect(row.getByText("Not present")).toBeInTheDocument();
    expect(row.queryByText("0.00")).not.toBeInTheDocument();
  });

  it("renders nothing when the backend sent no composites", () => {
    const { container } = renderPanel({ composites: null });

    expect(container).toBeEmptyDOMElement();
    expect(screen.queryByTestId("tumor-burden-panel")).not.toBeInTheDocument();
  });

  it("renders the table without the derived block when derived is absent", () => {
    renderPanel({ derived: null });

    expect(screen.getByTestId("tumor-burden-panel")).toBeInTheDocument();
    expect(screen.queryByTestId("derived-necrotic-fraction")).not.toBeInTheDocument();
  });
});
