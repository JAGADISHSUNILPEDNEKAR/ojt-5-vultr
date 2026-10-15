/**
 * ImageControls — target.md item 3.
 *
 * The controls themselves are sliders and buttons; what these tests pin is the
 * honesty of their labels. §3.2 struck "brain / subdural / stroke / bone"
 * presets from scope because they are CT windows named after Hounsfield
 * ranges, and MRI has no absolute intensity scale to name a window after. A
 * preset that borrowed one of those names would assert a calibration this
 * application does not have, so the ban is a test and not a convention.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ImageControls } from "./ImageControls";
import {
  WINDOW_DISCLAIMER,
  defaultSequenceWindow,
  type Modality,
  type SequenceWindow,
} from "../../types/viewer";

function renderControls(
  modality: Modality = "flair",
  displayWindow: SequenceWindow = defaultSequenceWindow(),
) {
  const onWindowChange = vi.fn();
  render(
    <ImageControls
      modality={modality}
      displayWindow={displayWindow}
      onWindowChange={onWindowChange}
    />,
  );
  return { onWindowChange };
}

describe("ImageControls — preset naming", () => {
  it("names every preset by sequence and percentile pair", () => {
    renderControls("flair");

    expect(screen.getByRole("button", { name: "FLAIR, 2–98%" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "FLAIR, 1–99%" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "FLAIR, 5–95%" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "FLAIR, 0–100%" })).toBeInTheDocument();
  });

  it("renames the presets when the sequence changes", () => {
    renderControls("t1ce");

    expect(screen.getByRole("button", { name: "T1ce, 2–98%" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /FLAIR/ })).not.toBeInTheDocument();
  });

  it("never names a preset after a CT tissue window", () => {
    // §3.2 and §6: these cannot be built as named, and the reason is not
    // cosmetic — MRI has no Hounsfield equivalent for them to mean anything.
    const panel = render(
      <ImageControls
        modality="t1"
        displayWindow={defaultSequenceWindow()}
        onWindowChange={vi.fn()}
      />,
    ).container;

    for (const ctName of [/subdural/i, /stroke/i, /\bbone\b/i, /\bbrain window\b/i, /hounsfield/i, /\bHU\b/]) {
      expect(panel.textContent).not.toMatch(ctName);
    }
  });

  it("marks the active percentile pair as pressed", () => {
    renderControls("t2", { pLow: 5, pHigh: 95, brightness: 0, contrast: 1 });

    expect(screen.getByRole("button", { name: "T2, 5–95%" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("button", { name: "T2, 1–99%" })).toHaveAttribute(
      "aria-pressed",
      "false",
    );
  });
});

describe("ImageControls — what it reports and changes", () => {
  it("sends only the percentile pair when a preset is clicked", async () => {
    const user = userEvent.setup();
    const { onWindowChange } = renderControls("flair");

    await user.click(screen.getByRole("button", { name: "FLAIR, 2–98%" }));

    // Brightness and contrast are a separate adjustment and must survive a
    // preset click: a preset re-windows, it does not reset the fine controls.
    expect(onWindowChange).toHaveBeenCalledWith({ pLow: 2, pHigh: 98 });
  });

  it("labels the sliders with the sequence they act on", () => {
    renderControls("t1ce");

    expect(screen.getByLabelText("T1ce brightness")).toBeInTheDocument();
    expect(screen.getByLabelText("T1ce contrast")).toBeInTheDocument();
  });

  it("ships the disclaimer in the same view as the controls", () => {
    renderControls();

    expect(screen.getByTestId("window-disclaimer")).toHaveTextContent(WINDOW_DISCLAIMER);
    expect(screen.getByTestId("window-disclaimer")).toHaveTextContent(
      /not calibrated tissue windows/i,
    );
    expect(screen.getByTestId("window-disclaimer")).toHaveTextContent(
      /the source image is never modified/i,
    );
  });

  it("offers a per-sequence reset only once the window has moved", async () => {
    const user = userEvent.setup();
    const { onWindowChange } = renderControls("t2", {
      pLow: 5,
      pHigh: 95,
      brightness: 0.3,
      contrast: 1.4,
    });

    await user.click(screen.getByRole("button", { name: /reset T2/i }));

    expect(onWindowChange).toHaveBeenCalledWith(defaultSequenceWindow());
  });

  it("hides the reset when the sequence is at the default window", () => {
    renderControls("t2", defaultSequenceWindow());

    expect(screen.queryByTestId("window-reset")).not.toBeInTheDocument();
  });
});
