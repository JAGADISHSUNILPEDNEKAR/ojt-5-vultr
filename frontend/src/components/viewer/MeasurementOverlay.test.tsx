/**
 * MeasurementOverlay tests.
 *
 * The readout's job is to state what each number is. A distance in millimetres
 * is a physical quantity; the intensity statistics beside it are not, because
 * MRI signal has no standard scale — so the label must say so rather than leave
 * a bare mean to be read as a unit.
 */

import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";

import { MeasurementOverlay, type MeasurementState } from "./MeasurementOverlay";

const FIRST = { xFraction: 0.2, yFraction: 0.3 };
const SECOND = { xFraction: 0.7, yFraction: 0.8 };

function state(overrides: Partial<MeasurementState> = {}): MeasurementState {
  return { tool: "distance", first: FIRST, second: SECOND, ...overrides };
}

const DISTANCE = { millimetres: 42.42, columnMm: 30, rowMm: 30 };
const REGION = {
  voxelCount: 1234,
  areaMm2: 2468,
  mean: 412.5,
  standardDeviation: 88.25,
  min: 120,
  max: 910,
};

describe("MeasurementOverlay", () => {
  it("renders nothing with no tool selected", () => {
    const { container } = render(
      <MeasurementOverlay state={state({ tool: "none" })} distance={null} region={null} />,
    );

    expect(container).toBeEmptyDOMElement();
  });

  it("renders nothing before the first point is placed", () => {
    const { container } = render(
      <MeasurementOverlay state={state({ first: null, second: null })} distance={null} region={null} />,
    );

    expect(container).toBeEmptyDOMElement();
  });

  it("prompts for the second point once the first is placed", () => {
    render(
      <MeasurementOverlay state={state({ second: null })} distance={null} region={null} />,
    );

    expect(screen.getByTestId("measurement-readout")).toHaveTextContent(
      /click a second point/i,
    );
  });

  it("shows a distance in millimetres with its components", () => {
    render(<MeasurementOverlay state={state()} distance={DISTANCE} region={null} />);

    const readout = screen.getByTestId("measurement-readout");
    expect(readout).toHaveTextContent("42.4 mm");
    expect(readout).toHaveTextContent("30.0 × 30.0 mm");
  });

  it("says a distance is in-plane only", () => {
    render(<MeasurementOverlay state={state()} distance={DISTANCE} region={null} />);

    // A lesion running obliquely through the slab is longer than this.
    expect(screen.getByTestId("measurement-readout")).toHaveTextContent(
      /within this slice only/i,
    );
    expect(screen.getByTestId("measurement-readout")).toHaveTextContent(/obliquely/i);
  });

  it("labels intensity statistics as arbitrary units", () => {
    render(
      <MeasurementOverlay state={state({ tool: "region" })} distance={null} region={REGION} />,
    );

    const readout = screen.getByTestId("measurement-readout");
    // A bare "mean 412.5" would read as a unit it does not have.
    expect(readout).toHaveTextContent(/arbitrary units/i);
    expect(readout).toHaveTextContent(/no standard scale/i);
    expect(readout).toHaveTextContent(/not\s+comparable between studies/i);
  });

  it("shows the region's area, voxel count and spread", () => {
    render(
      <MeasurementOverlay state={state({ tool: "region" })} distance={null} region={REGION} />,
    );

    const readout = screen.getByTestId("measurement-readout");
    expect(readout).toHaveTextContent("2468 mm²");
    expect(readout).toHaveTextContent("1,234 voxels");
    expect(readout).toHaveTextContent("412.5");
    expect(readout).toHaveTextContent("88.3");
    expect(readout).toHaveTextContent("120–910");
  });

  it("draws a dashed line for a distance and a rectangle for a region", () => {
    const { container, rerender } = render(
      <MeasurementOverlay state={state()} distance={DISTANCE} region={null} />,
    );
    expect(container.querySelector("line")).not.toBeNull();
    expect(container.querySelector("rect")).toBeNull();

    rerender(
      <MeasurementOverlay state={state({ tool: "region" })} distance={null} region={REGION} />,
    );
    expect(container.querySelector("rect")).not.toBeNull();
    expect(container.querySelector("line")).toBeNull();
  });

  it("draws the rectangle from the corners whichever order they were given", () => {
    const { container } = render(
      <MeasurementOverlay
        state={state({ tool: "region", first: SECOND, second: FIRST })}
        distance={null}
        region={REGION}
      />,
    );

    const rect = container.querySelector("rect")!;
    // Top-left is the smaller of the two corners, not the first one clicked.
    expect(rect.getAttribute("x")).toBe("20.000%");
    expect(rect.getAttribute("y")).toBe("30.000%");
  });

  it("is not part of the rendered slice and takes no pointer events", () => {
    const { container } = render(
      <MeasurementOverlay state={state()} distance={DISTANCE} region={null} />,
    );

    // Drawn above the canvas so it can never become image content.
    const svg = screen.getByTestId("measurement-overlay");
    expect(svg.className.baseVal ?? svg.getAttribute("class")).toContain("pointer-events-none");
    expect(container.querySelector("canvas")).toBeNull();
  });
});
