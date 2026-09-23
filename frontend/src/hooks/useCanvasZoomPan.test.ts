import { describe, it, expect } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useCanvasZoomPan, MIN_SCALE, MAX_SCALE } from "./useCanvasZoomPan";

describe("useCanvasZoomPan", () => {
  it("initializes with default scale 1 and zero offset", () => {
    const { result } = renderHook(() => useCanvasZoomPan());

    expect(result.current.scale).toBe(1);
    expect(result.current.offset).toEqual({ x: 0, y: 0 });
    expect(result.current.transformStyle.transform).toBe("translate(0px, 0px) scale(1)");
  });

  it("initializes with custom initialScale", () => {
    const { result } = renderHook(() => useCanvasZoomPan(2));

    expect(result.current.scale).toBe(2);
    expect(result.current.offset).toEqual({ x: 0, y: 0 });
    expect(result.current.transformStyle.transform).toBe("translate(0px, 0px) scale(2)");
  });

  it("zooms in with negative deltaY centered around pointer", () => {
    const { result } = renderHook(() => useCanvasZoomPan(1));

    act(() => {
      // Zoom in at point (100, 100) relative to container at (0, 0)
      result.current.zoomAtPoint(-100, 100, 100, { left: 0, top: 0 });
    });

    // Scale should have increased (> 1)
    expect(result.current.scale).toBeGreaterThan(1);
    // Offset should have shifted left/up to keep (100, 100) invariant
    expect(result.current.offset.x).toBeLessThan(0);
    expect(result.current.offset.y).toBeLessThan(0);
  });

  it("zooms out with positive deltaY centered around pointer", () => {
    const { result } = renderHook(() => useCanvasZoomPan(2));

    act(() => {
      // Zoom out at point (100, 100)
      result.current.zoomAtPoint(100, 100, 100, { left: 0, top: 0 });
    });

    // Scale should have decreased (< 2)
    expect(result.current.scale).toBeLessThan(2);
    expect(result.current.scale).toBeGreaterThanOrEqual(MIN_SCALE);
  });

  it("enforces minimum scale constraint (0.5)", () => {
    const { result } = renderHook(() => useCanvasZoomPan(1));

    act(() => {
      // Extreme zoom out
      result.current.zoomAtPoint(10000, 100, 100, { left: 0, top: 0 });
    });

    expect(result.current.scale).toBe(MIN_SCALE);
  });

  it("enforces maximum scale constraint (10)", () => {
    const { result } = renderHook(() => useCanvasZoomPan(1));

    act(() => {
      // Extreme zoom in
      result.current.zoomAtPoint(-10000, 100, 100, { left: 0, top: 0 });
    });

    expect(result.current.scale).toBe(MAX_SCALE);
  });

  it("resets scale and offset to initial values", () => {
    const { result } = renderHook(() => useCanvasZoomPan(1));

    act(() => {
      result.current.zoomAtPoint(-100, 50, 50, { left: 0, top: 0 });
    });

    expect(result.current.scale).not.toBe(1);

    act(() => {
      result.current.reset();
    });

    expect(result.current.scale).toBe(1);
    expect(result.current.offset).toEqual({ x: 0, y: 0 });
    expect(result.current.transformStyle.transform).toBe("translate(0px, 0px) scale(1)");
  });

  it("updates transformStyle consistently with scale and offset", () => {
    const { result } = renderHook(() => useCanvasZoomPan(1));

    act(() => {
      result.current.zoomAtPoint(-50, 100, 100, { left: 0, top: 0 });
    });

    const { scale, offset, transformStyle } = result.current;
    expect(transformStyle.transform).toBe(`translate(${offset.x}px, ${offset.y}px) scale(${scale})`);
  });

  it("computes fractions from click accounting for offset and scale", () => {
    const { result } = renderHook(() => useCanvasZoomPan(1));

    const mockElement = {
      getBoundingClientRect: () => ({
        left: 50,
        top: 50,
        width: 200,
        height: 200,
        right: 250,
        bottom: 250,
        x: 50,
        y: 50,
        toJSON: () => {},
      }),
    };

    const mockEvent = {
      currentTarget: mockElement,
      clientX: 150,
      clientY: 150,
    } as unknown as React.MouseEvent<HTMLDivElement>;

    const fractions = result.current.getFractionsFromClick(mockEvent);
    // (150 - 50) / 200 = 0.5
    expect(fractions.xFrac).toBeCloseTo(0.5);
    expect(fractions.yFrac).toBeCloseTo(0.5);
  });
});
