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

function renderControls(tool: "none" | "distance" | "region" = "none", hasMeasurement = false) {
  const onToolChange = vi.fn();
  const onClear = vi.fn();
  render(
    <MeasurementControls
      tool={tool}
      onToolChange={onToolChange}
      onClear={onClear}
      hasMeasurement={hasMeasurement}
    />,
  );
  return { onToolChange, onClear };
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

  it("says measurements are not saved, where they are made", () => {
    renderControls("distance");

    const note = screen.getByTestId("measurement-note");
    expect(note).toHaveTextContent(/not saved with the result/i);
    expect(note).toHaveTextContent(/in-plane only/i);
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
