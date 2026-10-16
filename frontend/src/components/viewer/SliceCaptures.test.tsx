/**
 * SliceCaptures — target.md item 5.
 *
 * A stored picture of imaging data is only defensible if it says what it is a
 * picture of. These tests pin that: every row states the view it was rendered
 * at and the provenance verdict that was on screen, §7.4 is present before any
 * capture exists, and nothing here ever calls an unverified capture a verified
 * one.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { SliceCaptures } from "./SliceCaptures";
import { capture, CAPTURE_NOTE, CAPTURE_STORAGE_NOTE } from "../../test/captureFixtures";
import type { SliceCaptureResponse } from "../../types/api";

function renderPanel(
  captures: SliceCaptureResponse[] = [capture()],
  overrides: Partial<React.ComponentProps<typeof SliceCaptures>> = {},
) {
  const onDelete = vi.fn();
  const onDownload = vi.fn();
  render(
    <SliceCaptures
      captures={captures}
      captureNote={CAPTURE_NOTE}
      storageNote={CAPTURE_STORAGE_NOTE}
      busyId={null}
      onDelete={onDelete}
      onDownload={onDownload}
      {...overrides}
    />,
  );
  return { onDelete, onDownload };
}

describe("SliceCaptures — the note ships with the feature", () => {
  it("states what a captured image is before there is one", () => {
    renderPanel([]);

    // §7.4, in the same view as the capture button, not in a footer.
    expect(screen.getByTestId("capture-note")).toHaveTextContent(
      /picture of the data at one display setting, not the data/i,
    );
    expect(screen.getByTestId("capture-note")).toHaveTextContent(
      /Measure on the volume in the viewer, never on this image/i,
    );
    expect(screen.getByTestId("no-slice-captures")).toBeInTheDocument();
  });

  it("renders the server's wording rather than its own", () => {
    renderPanel();

    expect(screen.getByTestId("capture-note").textContent).toBe(CAPTURE_NOTE);
    expect(screen.getByTestId("capture-storage-note").textContent).toBe(
      CAPTURE_STORAGE_NOTE,
    );
  });

  it("says that zoom and pan are not in the picture", () => {
    renderPanel();

    // A reader who thinks the capture is their magnified view would read a
    // measurement off it at an unstated scale.
    expect(screen.getByTestId("capture-storage-note")).toHaveTextContent(
      /zoom and pan are display transforms and are not baked into it/i,
    );
  });
});

describe("SliceCaptures — every row states its view", () => {
  it("states the sequence, plane, slice, window and what was drawn", () => {
    renderPanel();

    const row = screen.getByTestId("slice-capture-cap-1");
    expect(row).toHaveTextContent("FLAIR · axial slice 93 · 2–98%");
    expect(row).toHaveTextContent("overlay, labels 1/2/4");
    expect(row).toHaveTextContent("240×240 px");
  });

  it("states the provenance verdict and the model that produced it", () => {
    renderPanel();

    expect(screen.getByTestId("capture-verdict-cap-1")).toHaveTextContent(
      /Verified model output · unet3d-ep19-daebd45d19f8 · daebd45d19f8/,
    );
  });

  it("marks a synthetic capture as synthetic", () => {
    renderPanel([
      capture({
        provenance_verdict: "synthetic",
        model_version: null,
        checkpoint_id: null,
      }),
    ]);

    expect(screen.getByTestId("capture-verdict-cap-1")).toHaveTextContent(
      /Synthetic \(mock\) output/i,
    );
  });

  it("says no segmentation was shown when provenance was unverified", () => {
    renderPanel([
      capture({
        provenance_verdict: "invalid",
        overlay_visible: false,
        overlay_opacity: null,
        view_mode: null,
        regions_visible: [],
        segmentation_sha256: null,
      }),
    ]);

    const row = screen.getByTestId("slice-capture-cap-1");
    expect(row).toHaveTextContent(/no segmentation was shown/i);
    expect(row).toHaveTextContent("no overlay");
    // Never the word "verified" on its own for an unverified capture.
    expect(screen.getByTestId("capture-verdict-cap-1").textContent).not.toMatch(
      /^Verified/,
    );
  });

  it("falls back to a neutral title when the reader wrote no caption", () => {
    renderPanel([capture({ caption: null })]);

    // Not a clinical description: the panel never invents what is in the image.
    expect(screen.getByTestId("slice-capture-cap-1")).toHaveTextContent("Captured slice");
  });
});

describe("SliceCaptures — thumbnails never hide the view", () => {
  it("renders the stated view even when no thumbnail can be loaded", () => {
    renderPanel();

    // jsdom has no object URLs; the row must still be complete.
    expect(screen.getByTestId("capture-thumbnail-placeholder-cap-1")).toBeInTheDocument();
    expect(screen.getByTestId("slice-capture-cap-1")).toHaveTextContent("axial slice 93");
  });

  it("survives a thumbnail that fails to load", () => {
    const loadImage = vi.fn().mockRejectedValue(new Error("gone"));

    renderPanel([capture()], { loadImage });

    expect(screen.getByTestId("slice-capture-cap-1")).toBeInTheDocument();
  });
});

describe("SliceCaptures — actions", () => {
  it("downloads and deletes by capture id", async () => {
    const { onDelete, onDownload } = renderPanel();
    const row = screen.getByTestId("slice-capture-cap-1");

    await userEvent.click(within(row).getByRole("button", { name: /download/i }));
    await userEvent.click(within(row).getByRole("button", { name: /delete/i }));

    expect(onDownload).toHaveBeenCalledWith("cap-1");
    expect(onDelete).toHaveBeenCalledWith("cap-1");
  });

  it("disables deletion while one is in flight", () => {
    renderPanel([capture(), capture({ capture_id: "cap-2" })], { busyId: "cap-1" });

    expect(
      screen.getByRole("button", { name: /delete captured image cap-2/i }),
    ).toBeDisabled();
  });
});

describe("SliceCaptures — stated unavailability", () => {
  it("says why a capture cannot be taken instead of hiding the panel", () => {
    renderPanel([], {
      unavailableReason: "A capture attaches to an inference result.",
    });

    expect(screen.getByTestId("capture-unavailable")).toHaveTextContent(
      /attaches to an inference result/i,
    );
  });

  it("surfaces a refusal from the server as an alert", () => {
    renderPanel([], { error: "The provenance verdict is no longer this result's." });

    expect(screen.getByRole("alert")).toHaveTextContent(/no longer this result/i);
  });
});
