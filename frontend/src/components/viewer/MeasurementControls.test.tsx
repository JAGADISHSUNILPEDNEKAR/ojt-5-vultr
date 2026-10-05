/**
 * MeasurementControls tests.
 *
 * The note about measurements not being saved belongs at the point of use: a
 * reader who measures something reasonably expects it kept, and nowhere else
 * reliably tells them otherwise.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { MeasurementControls } from "./MeasurementControls";

function renderControls(
  tool: "none" | "distance" | "region" = "none",
  hasMeasurement = false,
  canSave = false,
) {
  const onToolChange = vi.fn();
  const onClear = vi.fn();
  const onSave = vi.fn();
  render(
    <MeasurementControls
      tool={tool}
      onToolChange={onToolChange}
      onClear={onClear}
      hasMeasurement={hasMeasurement}
      canSave={canSave}
      onSave={onSave}
    />,
  );
  return { onToolChange, onClear, onSave };
}

describe("MeasurementControls", () => {
  it("offers a distance and a region tool", () => {
    renderControls();

    expect(screen.getByRole("button", { name: /distance/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /region/i })).toBeInTheDocument();
  });

  it("selects a tool", async () => {
    const { onToolChange } = renderControls();

    await userEvent.click(screen.getByRole("button", { name: /distance/i }));

    expect(onToolChange).toHaveBeenCalledWith("distance");
  });

  it("clicking the active tool turns it off", async () => {
    const { onToolChange } = renderControls("distance");

    await userEvent.click(screen.getByRole("button", { name: /distance/i }));

    expect(onToolChange).toHaveBeenCalledWith("none");
  });

  it("marks the active tool as pressed", () => {
    renderControls("region");

    expect(screen.getByRole("button", { name: /region/i })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("button", { name: /distance/i })).toHaveAttribute(
      "aria-pressed",
      "false",
    );
  });

  it("explains what saving does and what losing it means", () => {
    renderControls("distance");

    const note = screen.getByTestId("measurement-note");
    expect(note).toHaveTextContent(/in-plane only/i);
    expect(note).toHaveTextContent(/unsaved measurement is cleared/i);
    // The sequence and slice are part of the measurement, not incidental.
    expect(note).toHaveTextContent(/with the sequence and\s+slice it was measured on/i);
  });

  it("offers no Save until both points are placed", () => {
    renderControls("distance", true, false);

    expect(screen.queryByRole("button", { name: /^save$/i })).not.toBeInTheDocument();
  });

  it("saves with an optional label", async () => {
    const { onSave } = renderControls("distance", true, true);

    await userEvent.type(screen.getByLabelText(/measurement label/i), "Largest diameter");
    await userEvent.click(screen.getByRole("button", { name: /^save$/i }));

    expect(onSave).toHaveBeenCalledWith("Largest diameter");
  });

  it("saves an empty label as an empty string rather than whitespace", async () => {
    const { onSave } = renderControls("region", true, true);

    await userEvent.type(screen.getByLabelText(/measurement label/i), "   ");
    await userEvent.click(screen.getByRole("button", { name: /^save$/i }));

    expect(onSave).toHaveBeenCalledWith("");
  });

  it("shows no note until a tool is chosen", () => {
    renderControls("none");

    expect(screen.queryByTestId("measurement-note")).not.toBeInTheDocument();
  });

  it("offers no Clear until something has been measured", () => {
    renderControls("distance", false);

    expect(screen.queryByRole("button", { name: /clear/i })).not.toBeInTheDocument();
  });

  it("clears an existing measurement", async () => {
    const { onClear } = renderControls("distance", true);

    await userEvent.click(screen.getByRole("button", { name: /clear/i }));

    expect(onClear).toHaveBeenCalled();
  });
});
