import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ComponentProps } from "react";
import { describe, expect, it, vi } from "vitest";

import { ContourEditor } from "./ContourEditor";
import { CONTOUR_EDITING_DISCLAIMER, HISTORY_TRUNCATED_MESSAGE } from "../../lib/maskEdit";
import { BRATS_LABELS } from "../../types/viewer";

function renderEditor(overrides: Partial<ComponentProps<typeof ContourEditor>> = {}) {
  const props: ComponentProps<typeof ContourEditor> = {
    mode: "model",
    canEdit: true,
    unavailableReason: null,
    correctionLoading: false,
    hasSaved: false,
    startedFromSaved: false,
    tool: "brush",
    label: BRATS_LABELS.ET,
    radius: 4,
    unit: "mm",
    dirty: false,
    saving: false,
    saveError: null,
    loadError: null,
    savedDetail: null,
    baseSha: null,
    gradeRecomputed: null,
    canUndo: false,
    canRedo: false,
    historyTruncated: false,
    canCopyPrevious: false,
    canCopyNext: false,
    onEnter: vi.fn(),
    onExit: vi.fn(),
    onShowModel: vi.fn(),
    onShowSaved: vi.fn(),
    onTool: vi.fn(),
    onLabel: vi.fn(),
    onRadius: vi.fn(),
    onUndo: vi.fn(),
    onRedo: vi.fn(),
    onSave: vi.fn(),
    onCopyPrevious: vi.fn(),
    onCopyNext: vi.fn(),
    onResetToModel: vi.fn(),
    ...overrides,
  };
  render(<ContourEditor {...props} />);
  return props;
}

describe("ContourEditor", () => {
  it("shows the §7.8 disclaimer at the entry point", () => {
    renderEditor();
    expect(screen.getByTestId("contour-disclaimer")).toHaveTextContent(CONTOUR_EDITING_DISCLAIMER);
    expect(screen.getByRole("button", { name: "Edit contours" })).toBeEnabled();
  });

  it("disables undo and save until there is something to do, and reports a failed save", async () => {
    const user = userEvent.setup();
    const props = renderEditor({
      mode: "editing",
      dirty: false,
      canUndo: false,
      canRedo: false,
      saveError: "The correction could not be stored. The working copy is unchanged.",
    });
    expect(screen.getByRole("button", { name: "Undo" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Redo" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Save correction" })).toBeDisabled();
    expect(screen.getByTestId("contour-save-error")).toHaveTextContent(/working copy is unchanged/);
    expect(screen.queryByTestId("contour-saved")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Save correction" }));
    expect(props.onSave).not.toHaveBeenCalled();
  });

  it("shows unsaved changes, the history limit, and the selected label", () => {
    renderEditor({
      mode: "editing",
      dirty: true,
      historyTruncated: true,
      tool: "eraser",
      unit: "voxel",
    });
    expect(screen.getByTestId("contour-dirty")).toHaveTextContent("Unsaved changes");
    expect(screen.getByTestId("contour-history-limit")).toHaveTextContent(HISTORY_TRUNCATED_MESSAGE);
    expect(screen.getByTestId("brush-radius-readout")).toHaveTextContent("4 voxels");
    expect(screen.getByLabelText("Segmentation label")).toHaveValue(String(BRATS_LABELS.ET));
    expect(screen.getByTestId("contour-eraser")).toHaveAttribute("aria-pressed", "true");
  });

  it("asks before discarding an unsaved edit", async () => {
    const user = userEvent.setup();
    const props = renderEditor({ mode: "editing", dirty: true });
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await user.click(screen.getByRole("button", { name: "Exit contour editing" }));
    expect(props.onExit).not.toHaveBeenCalled();
    confirm.mockReturnValue(true);
    await user.click(screen.getByRole("button", { name: "Exit contour editing" }));
    expect(props.onExit).toHaveBeenCalledTimes(1);
    confirm.mockRestore();
  });
});
