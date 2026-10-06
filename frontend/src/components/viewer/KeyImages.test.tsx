/**
 * KeyImages tests.
 *
 * "Key image" normally means a saved picture, and these are references instead.
 * A reader who assumed otherwise would also assume one stays fixed if the study
 * changed, so the panel has to say what it is — and restoring one has to put
 * back the whole view, not just its slice.
 */

import { describe, expect, it, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { KeyImages } from "./KeyImages";
import type { KeyImageResponse } from "../../types/api";

const NOTE =
  "A key image is a reference to a view — sequence, plane, slice and the display " +
  "window — and is re-rendered from the study's own volume. No picture is stored.";

function keyImage(overrides: Partial<KeyImageResponse> = {}): KeyImageResponse {
  return {
    key_image_id: "k-1",
    case_id: "case-1",
    created_at: "2026-10-06T09:00:00Z",
    modality: "t1ce",
    plane: "axial",
    slice_index: 76,
    brightness: 0.2,
    contrast: 1.3,
    overlay_visible: true,
    caption: "Enhancing rim",
    ...overrides,
  };
}

function renderPanel(keyImages: KeyImageResponse[] = [keyImage()], busyId: string | null = null) {
  const onSave = vi.fn();
  const onRestore = vi.fn();
  const onDelete = vi.fn();
  render(
    <KeyImages
      keyImages={keyImages}
      storageNote={NOTE}
      saving={false}
      busyId={busyId}
      onSave={onSave}
      onRestore={onRestore}
      onDelete={onDelete}
    />,
  );
  return { onSave, onRestore, onDelete };
}

describe("KeyImages", () => {
  it("says when none are marked", () => {
    renderPanel([]);

    expect(screen.getByTestId("no-key-images")).toBeInTheDocument();
    // Nothing to qualify yet.
    expect(screen.queryByTestId("key-image-note")).not.toBeInTheDocument();
  });

  it("says a key image is a reference rather than a picture", () => {
    renderPanel();

    const note = screen.getByTestId("key-image-note");
    expect(note).toHaveTextContent(/reference to a view/i);
    expect(note).toHaveTextContent(/no picture is stored/i);
  });

  it("shows the sequence, plane and slice counted from one", () => {
    renderPanel();

    const row = within(screen.getByTestId("key-image-k-1"));
    expect(row.getByText(/T1ce · axial slice 77/)).toBeInTheDocument();
    expect(row.getByText(/Enhancing rim/)).toBeInTheDocument();
  });

  it("says whether the overlay was on", () => {
    const { } = renderPanel([keyImage({ overlay_visible: false })]);

    expect(screen.getByText(/overlay off/)).toBeInTheDocument();
  });

  it("falls back to a neutral label when there is no caption", () => {
    renderPanel([keyImage({ caption: null })]);

    expect(screen.getByText("Marked view")).toBeInTheDocument();
  });

  it("marks the current view with an optional caption", async () => {
    const { onSave } = renderPanel([]);

    await userEvent.type(screen.getByLabelText(/key image caption/i), "Largest cross-section");
    await userEvent.click(screen.getByRole("button", { name: /mark this view/i }));

    expect(onSave).toHaveBeenCalledWith("Largest cross-section");
  });

  it("trims a whitespace-only caption to empty", async () => {
    const { onSave } = renderPanel([]);

    await userEvent.type(screen.getByLabelText(/key image caption/i), "   ");
    await userEvent.click(screen.getByRole("button", { name: /mark this view/i }));

    expect(onSave).toHaveBeenCalledWith("");
  });

  it("restores the whole key image when its entry is clicked", async () => {
    const { onRestore } = renderPanel();

    await userEvent.click(screen.getByText("Enhancing rim"));

    // The window settings travel with it: a key image is the view, not the slice.
    expect(onRestore).toHaveBeenCalledWith(
      expect.objectContaining({ key_image_id: "k-1", brightness: 0.2, contrast: 1.3 }),
    );
  });

  it("deletes one key image", async () => {
    const { onDelete } = renderPanel();

    await userEvent.click(screen.getByRole("button", { name: /delete key image k-1/i }));

    expect(onDelete).toHaveBeenCalledWith("k-1");
  });

  it("disables deletion while one is in flight", () => {
    renderPanel([keyImage()], "k-1");

    expect(screen.getByRole("button", { name: /delete key image k-1/i })).toBeDisabled();
  });
});
