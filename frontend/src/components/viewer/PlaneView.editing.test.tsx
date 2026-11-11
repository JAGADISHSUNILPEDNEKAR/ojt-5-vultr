import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { PlaneView } from "./PlaneView";
import { RAW_ORIENTATION } from "../../lib/sliceExtraction";
import { BRATS_LABELS, defaultSequenceWindow, type NiftiVolume } from "../../types/viewer";
import type { ContourPaintProps } from "./PlaneView";

function pointer(target: Element, type: string, init: MouseEventInit) {
  const EventCtor = typeof PointerEvent === "function" ? PointerEvent : MouseEvent;
  fireEvent(target, new EventCtor(type, { bubbles: true, cancelable: true, ...init }));
}

function volume(): NiftiVolume {
  return {
    data: new Float32Array(8 * 8 * 8),
    shape: [8, 8, 8],
    affine: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    spacing: [1, 1, 1],
  };
}

function renderPlane(working: Float32Array, contour: ContourPaintProps | null, extra?: {
  onCrosshairClick?: () => void;
  onMeasurementPoint?: () => void;
}) {
  const mri = volume();
  return render(
    <PlaneView
      plane="axial"
      mriVolume={mri}
      segVolume={{ ...mri, data: working }}
      sliceIndex={0}
      totalSlices={8}
      loading={false}
      error={null}
      overlayVisible
      overlayOpacity={0.5}
      regionVisibility={{ 1: true, 2: true, 4: true }}
      viewMode="overlay"
      displayWindow={defaultSequenceWindow()}
      crosshair={{ xFraction: 0.5, yFraction: 0.5 }}
      geometry={RAW_ORIENTATION.planes.axial}
      contour={contour}
      onCrosshairClick={extra?.onCrosshairClick}
      onMeasurementPoint={extra?.onMeasurementPoint}
    />,
  );
}

function stubRect(container: HTMLElement) {
  const area = container.querySelector(".viewer-plane-canvas-area") as HTMLElement;
  area.setPointerCapture = () => {};
  area.releasePointerCapture = () => {};
  area.getBoundingClientRect = () => ({
    x: 0,
    y: 0,
    left: 0,
    top: 0,
    right: 80,
    bottom: 80,
    width: 80,
    height: 80,
    toJSON() {
      return {};
    },
  });
  return area;
}

describe("PlaneView contour painting", () => {
  it("paints the voxel under the pointer and does not measure or move the crosshair", () => {
    const working = new Float32Array(8 * 8 * 8);
    const onCommit = vi.fn();
    const onCrosshairClick = vi.fn();
    const onMeasurementPoint = vi.fn();
    const contour: ContourPaintProps = {
      tool: "brush",
      label: BRATS_LABELS.ET,
      radius: 0.4,
      unit: "mm",
      columnSpacing: 1,
      rowSpacing: 1,
      working,
      shape: [8, 8, 8],
      onCommit,
    };
    const view = renderPlane(working, contour, { onCrosshairClick, onMeasurementPoint });
    const area = stubRect(view.container);
    pointer(area, "pointerdown", { clientX: 5, clientY: 5, button: 0 });
    pointer(area, "pointerup", { clientX: 5, clientY: 5, button: 0 });
    pointer(area, "click", { clientX: 5, clientY: 5, button: 0 });
    expect(working[0]).toBe(BRATS_LABELS.ET);
    expect(onCommit).toHaveBeenCalled();
    const gesture = onCommit.mock.calls.at(-1)?.[0] as { changes: { index: number }[] };
    expect(gesture.changes.some((change) => change.index === 0)).toBe(true);
    expect(onCrosshairClick).not.toHaveBeenCalled();
    expect(onMeasurementPoint).not.toHaveBeenCalled();
    expect(view.container.querySelector("[data-contour='on']")).not.toBeNull();
  });

  it("does not paint on shift-drag, which remains pan", () => {
    const working = new Float32Array(8 * 8 * 8);
    const onCommit = vi.fn();
    const view = renderPlane(working, {
      tool: "brush",
      label: BRATS_LABELS.NCR,
      radius: 4,
      unit: "mm",
      columnSpacing: 1,
      rowSpacing: 1,
      working,
      shape: [8, 8, 8],
      onCommit,
    });
    const area = stubRect(view.container);
    pointer(area, "pointerdown", { clientX: 5, clientY: 5, button: 0, shiftKey: true });
    pointer(area, "pointermove", { clientX: 30, clientY: 5, button: 0, shiftKey: true });
    pointer(area, "pointerup", { clientX: 30, clientY: 5, button: 0, shiftKey: true });
    expect(Array.from(working).every((value) => value === 0)).toBe(true);
    expect(onCommit).not.toHaveBeenCalled();
  });

  it("shows an eraser cursor that is not the brush", () => {
    const working = new Float32Array(8 * 8 * 8);
    const view = renderPlane(working, {
      tool: "eraser",
      label: BRATS_LABELS.ED,
      radius: 2,
      unit: "mm",
      columnSpacing: 1,
      rowSpacing: 1,
      working,
      shape: [8, 8, 8],
      onCommit: vi.fn(),
    });
    expect(screen.getByTestId("contour-cursor")).toHaveAttribute("data-tool", "eraser");
    expect(view.container.querySelector("[data-tool='brush']")).toBeNull();
  });
});
