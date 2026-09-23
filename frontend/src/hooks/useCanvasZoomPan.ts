import { useState, useCallback, useRef } from "react";

export interface Point {
  x: number;
  y: number;
}

export interface TransformState {
  scale: number;
  offset: Point;
}

export interface ContainerRect {
  left: number;
  top: number;
}

export const MIN_SCALE = 0.5;
export const MAX_SCALE = 10;
export const ZOOM_SENSITIVITY = 0.005;

export function useCanvasZoomPan(initialScale = 1) {
  const [transform, setTransform] = useState<TransformState>({
    scale: initialScale,
    offset: { x: 0, y: 0 },
  });

  const isDragging = useRef(false);
  const lastMousePos = useRef<Point>({ x: 0, y: 0 });

  /**
   * Pointer-centered zoom helper.
   *
   * Takes captured primitive coordinates and applies an atomic update to
   * { scale, offset } in a single state pass without nested setState calls
   * or asynchronous event property access.
   */
  const zoomAtPoint = useCallback(
    (
      deltaY: number,
      clientX: number,
      clientY: number,
      containerRect: ContainerRect,
    ) => {
      const zoomDelta = -deltaY * ZOOM_SENSITIVITY;
      const mouseX = clientX - containerRect.left;
      const mouseY = clientY - containerRect.top;

      setTransform((prev) => {
        const newScale = Math.min(
          Math.max(MIN_SCALE, prev.scale * Math.exp(zoomDelta)),
          MAX_SCALE,
        );
        const scaleRatio = newScale / prev.scale;

        return {
          scale: newScale,
          offset: {
            x: mouseX - (mouseX - prev.offset.x) * scaleRatio,
            y: mouseY - (mouseY - prev.offset.y) * scaleRatio,
          },
        };
      });
    },
    [],
  );

  /**
   * React wheel handler that synchronously extracts primitive values before
   * any state update. Never accesses e.currentTarget inside an updater.
   */
  const handleWheel = useCallback(
    (e: React.WheelEvent<HTMLDivElement>) => {
      const clientX = e.clientX;
      const clientY = e.clientY;
      const deltaY = e.deltaY;
      const rect = e.currentTarget.getBoundingClientRect();
      const containerRect = { left: rect.left, top: rect.top };

      zoomAtPoint(deltaY, clientX, clientY, containerRect);
    },
    [zoomAtPoint],
  );

  const handlePointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    // Drag on middle click (button 1) or Shift+LeftClick (button 0 + shift)
    if (e.button === 1 || (e.button === 0 && e.shiftKey)) {
      e.preventDefault();
      isDragging.current = true;
      lastMousePos.current = { x: e.clientX, y: e.clientY };
      e.currentTarget.setPointerCapture(e.pointerId);
    }
  }, []);

  const handlePointerMove = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging.current) return;

    const dx = e.clientX - lastMousePos.current.x;
    const dy = e.clientY - lastMousePos.current.y;
    lastMousePos.current = { x: e.clientX, y: e.clientY };

    setTransform((prev) => ({
      ...prev,
      offset: { x: prev.offset.x + dx, y: prev.offset.y + dy },
    }));
  }, []);

  const handlePointerUp = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if (isDragging.current) {
      isDragging.current = false;
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  }, []);

  const reset = useCallback(() => {
    setTransform({
      scale: initialScale,
      offset: { x: 0, y: 0 },
    });
  }, [initialScale]);

  // Convert a client click back to the unscaled, unpanned fraction coordinates
  const getFractionsFromClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>): { xFrac: number; yFrac: number } => {
      const rect = e.currentTarget.getBoundingClientRect();
      const clickX = e.clientX - rect.left;
      const clickY = e.clientY - rect.top;

      // Inverse transform: remove offset, then divide by scale
      const unscaledX = (clickX - transform.offset.x) / transform.scale;
      const unscaledY = (clickY - transform.offset.y) / transform.scale;

      const xFrac = unscaledX / rect.width;
      const yFrac = unscaledY / rect.height;

      return { xFrac, yFrac };
    },
    [transform.offset.x, transform.offset.y, transform.scale],
  );

  const transformStyle = {
    transform: `translate(${transform.offset.x}px, ${transform.offset.y}px) scale(${transform.scale})`,
    transformOrigin: "0 0",
    willChange: "transform",
  };

  return {
    scale: transform.scale,
    offset: transform.offset,
    zoomAtPoint,
    handleWheel,
    handlePointerDown,
    handlePointerMove,
    handlePointerUp,
    reset,
    transformStyle,
    getFractionsFromClick,
  };
}
