/**
 * LayoutControls — target.md item 4.
 *
 * Both layouts are kept, and the control has to make that legible: the
 * three-plane view is not a fallback and the four-sequence grid is not a
 * replacement. These also pin that a sequence the case does not have is named
 * before the reader goes looking for its pane.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { LayoutControls } from "./LayoutControls";
import type { Modality, ViewerLayout } from "../../types/viewer";

function renderControls(
  layout: ViewerLayout = "planes",
  unavailable: readonly Modality[] = [],
) {
  const onLayoutChange = vi.fn();
  const onPlaneChange = vi.fn();
  render(
    <LayoutControls
      layout={layout}
      onLayoutChange={onLayoutChange}
      plane="axial"
      onPlaneChange={onPlaneChange}
      unavailable={unavailable}
    />,
  );
  return { onLayoutChange, onPlaneChange };
}

describe("LayoutControls", () => {
  it("offers both layouts and marks the active one", () => {
    renderControls("planes");

    expect(screen.getByRole("button", { name: /3 planes/i })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("button", { name: /4 sequences/i })).toHaveAttribute(
      "aria-pressed",
      "false",
    );
  });

  it("switches layout on click", async () => {
    const user = userEvent.setup();
    const { onLayoutChange } = renderControls("planes");

    await user.click(screen.getByRole("button", { name: /4 sequences/i }));

    expect(onLayoutChange).toHaveBeenCalledWith("sequences");
  });

  it("asks which plane only in the four-sequence layout", () => {
    // In the three-plane layout all three are on screen already, and the
    // active one is chosen by scrolling or clicking a pane.
    renderControls("planes");
    expect(screen.queryByLabelText(/plane/i)).not.toBeInTheDocument();
  });

  it("selects the plane every pane shows", async () => {
    const user = userEvent.setup();
    const { onPlaneChange } = renderControls("sequences");

    await user.selectOptions(screen.getByLabelText(/plane/i), "coronal");

    expect(onPlaneChange).toHaveBeenCalledWith("coronal");
  });

  it("names sequences the case does not have", () => {
    renderControls("sequences", ["t2"]);

    expect(screen.getByTestId("layout-unavailable")).toHaveTextContent(
      /T2 is not available for this case/i,
    );
  });

  it("pluralises correctly for several missing sequences", () => {
    renderControls("sequences", ["t1ce", "t2"]);

    expect(screen.getByTestId("layout-unavailable")).toHaveTextContent(
      /T1ce, T2 are not available/i,
    );
  });

  it("says nothing about availability when every sequence is there", () => {
    renderControls("sequences", []);

    expect(screen.queryByTestId("layout-unavailable")).not.toBeInTheDocument();
  });
});
