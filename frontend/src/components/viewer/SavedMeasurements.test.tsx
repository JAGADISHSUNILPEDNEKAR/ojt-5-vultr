/**
 * SavedMeasurements tests.
 *
 * Each row has to name the sequence and the slice: the same rectangle over T1
 * and over FLAIR are different measurements, and a distance belongs to one
 * slice. The units note comes from the backend verbatim.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { SavedMeasurements } from "./SavedMeasurements";
import type { ReaderMeasurementResponse } from "../../types/api";

const NOTE =
  "Distances are in millimetres and are in-plane only. Intensity statistics are " +
  "in arbitrary units: MRI signal carries no standard scale.";

function measurement(
  overrides: Partial<ReaderMeasurementResponse> = {},
): ReaderMeasurementResponse {
  return {
    measurement_id: "m-1",
    case_id: "case-1",
    created_at: "2026-10-05T10:00:00Z",
    tool: "distance",
    plane: "axial",
    slice_index: 76,
    modality: "t1ce",
    x1: 0.2, y1: 0.3, x2: 0.7, y2: 0.8,
    millimetres: 34.25,
    area_mm2: null,
    voxel_count: null,
    mean_intensity: null,
    sd_intensity: null,
    min_intensity: null,
    max_intensity: null,
    label: "Largest axial diameter",
    ...overrides,
  };
}

describe("SavedMeasurements", () => {
  it("says when nothing is saved", () => {
    render(
      <SavedMeasurements measurements={[]} unitsNote={NOTE} busyId={null} onDelete={vi.fn()} />,
    );

    expect(screen.getByTestId("no-measurements")).toBeInTheDocument();
    expect(screen.queryByTestId("units-note")).not.toBeInTheDocument();
  });

  it("shows a distance with its label", () => {
    render(
      <SavedMeasurements
        measurements={[measurement()]}
        unitsNote={NOTE}
        busyId={null}
        onDelete={vi.fn()}
      />,
    );

    const row = within(screen.getByTestId("measurement-m-1"));
    expect(row.getByText(/34\.3 mm/)).toBeInTheDocument();
    expect(row.getByText(/Largest axial diameter/)).toBeInTheDocument();
  });

  it("names the sequence and the slice, counted from one", () => {
    render(
      <SavedMeasurements
        measurements={[measurement()]}
        unitsNote={NOTE}
        busyId={null}
        onDelete={vi.fn()}
      />,
    );

    // The same rectangle over T1 and over FLAIR are different measurements.
    expect(screen.getByText(/T1ce · axial slice 77/)).toBeInTheDocument();
  });

  it("shows a region's area and its intensity statistics as arbitrary units", () => {
    render(
      <SavedMeasurements
        measurements={[
          measurement({
            measurement_id: "m-2",
            tool: "region",
            modality: "flair",
            millimetres: null,
            area_mm2: 268,
            voxel_count: 268,
            mean_intensity: 412.5,
            sd_intensity: 88.25,
            label: null,
          }),
        ]}
        unitsNote={NOTE}
        busyId={null}
        onDelete={vi.fn()}
      />,
    );

    const row = within(screen.getByTestId("measurement-m-2"));
    expect(row.getByText(/268 mm²/)).toBeInTheDocument();
    expect(row.getByText(/mean 412\.5 ± 88\.3 a\.u\./)).toBeInTheDocument();
  });

  it("renders the backend's units note verbatim", () => {
    render(
      <SavedMeasurements
        measurements={[measurement()]}
        unitsNote={NOTE}
        busyId={null}
        onDelete={vi.fn()}
      />,
    );

    expect(screen.getByTestId("units-note")).toHaveTextContent(NOTE);
  });

  it("deletes one measurement", async () => {
    const onDelete = vi.fn();
    render(
      <SavedMeasurements
        measurements={[measurement()]}
        unitsNote={NOTE}
        busyId={null}
        onDelete={onDelete}
      />,
    );

    await userEvent.click(screen.getByRole("button", { name: /delete measurement m-1/i }));

    expect(onDelete).toHaveBeenCalledWith("m-1");
  });

  it("disables deletion while one is in flight", () => {
    render(
      <SavedMeasurements
        measurements={[measurement()]}
        unitsNote={NOTE}
        busyId="m-1"
        onDelete={vi.fn()}
      />,
    );

    expect(screen.getByRole("button", { name: /delete measurement m-1/i })).toBeDisabled();
  });
});
