import { useEffect, useRef, useCallback } from "react";
import { Loader2, AlertTriangle, Maximize } from "lucide-react";

import type { NiftiVolume, PlaneId, RegionVisibility } from "../../types/viewer";
import {
  extractSlice,
  normalizeToGrayscale,
  compositeSlice,
  PLANE_AXIS,
} from "../../lib/sliceExtraction";
import { useCanvasZoomPan } from "../../hooks/useCanvasZoomPan";

interface PlaneViewProps {
  /** Which anatomical plane this viewport shows. */
  plane: PlaneId;
  /** Current MRI volume (null while loading). */
  mriVolume: NiftiVolume | null;
  /** Current segmentation volume (null if unavailable). */
  segVolume: NiftiVolume | null;
  /** Current slice index for this plane. */
  sliceIndex: number;
  /** Total slices for this plane. */
  totalSlices: number;
  /** Whether loading. */
  loading: boolean;
  /** Error message. */
  error: string | null;
  /** Whether segmentation overlay is visible. */
  overlayVisible: boolean;
  /** Overlay opacity (0-1). */
  overlayOpacity: number;
  /** Per-region visibility. */
  regionVisibility: RegionVisibility;
  /** Called when user clicks on the canvas to set crosshair. */
  onCrosshairClick?: (plane: PlaneId, xFrac: number, yFrac: number) => void;
  /** Whether this plane currently receives KeyJ / KeyL slice steps. */
  active?: boolean;
  /** Called when this plane should become the keyboard target. */
  onActivate?: (plane: PlaneId) => void;
}

const PLANE_LABELS: Record<PlaneId, string> = {
  axial: "AXIAL",
  coronal: "CORONAL",
  sagittal: "SAGITTAL",
};

/** Orientation corner labels for each plane: [topLeft, topRight, bottomLeft, bottomRight] */
const ORIENTATION_LABELS: Record<PlaneId, [string, string, string, string]> = {
  axial: ["A", "R", "P", "L"],
  coronal: ["S", "R", "I", "L"],
  sagittal: ["S", "A", "I", "P"],
};

/** Accent color per plane for visual differentiation */
const PLANE_ACCENT: Record<PlaneId, string> = {
  axial: "#4fc3f7",
  coronal: "#81c784",
  sagittal: "#ffb74d",
};

export function PlaneView({
  plane,
  mriVolume,
  segVolume,
  sliceIndex,
  totalSlices,
  loading,
  error,
  overlayVisible,
  overlayOpacity,
  regionVisibility,
  onCrosshairClick,
  active = false,
  onActivate,
}: PlaneViewProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const {
    scale,
    handleWheel,
    handlePointerDown,
    handlePointerMove,
    handlePointerUp,
    reset,
    transformStyle,
    getFractionsFromClick,
  } = useCanvasZoomPan();

  const renderSlice = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !mriVolume) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const axis = PLANE_AXIS[plane];
    const mriSlice = extractSlice(mriVolume, axis, sliceIndex);
    const grayPixels = normalizeToGrayscale(mriSlice.values);

    // Extract segmentation slice if available
    let segValues: Float32Array | null = null;
    if (segVolume) {
      const segSlice = extractSlice(segVolume, axis, sliceIndex);
      segValues = segSlice.values;
    }

    // Composite MRI + overlay
    const imageData = compositeSlice(
      grayPixels,
      segValues,
      mriSlice.width,
      mriSlice.height,
      regionVisibility,
      overlayOpacity,
      overlayVisible,
    );

    // Size canvas to match slice dimensions
    canvas.width = mriSlice.width;
    canvas.height = mriSlice.height;
    ctx.putImageData(imageData, 0, 0);
  }, [mriVolume, segVolume, plane, sliceIndex, overlayVisible, overlayOpacity, regionVisibility]);

  useEffect(() => {
    renderSlice();
  }, [renderSlice]);

  const handleContainerClick = (e: React.MouseEvent<HTMLDivElement>) => {
    onActivate?.(plane);
    if (!onCrosshairClick) return;
    
    // Ignore clicks if Shift is held (user is panning)
    if (e.shiftKey) return;
    
    const { xFrac, yFrac } = getFractionsFromClick(e);
    // Ensure clicks outside the image bounds are clamped
    const clampedX = Math.max(0, Math.min(1, xFrac));
    const clampedY = Math.max(0, Math.min(1, yFrac));
    onCrosshairClick(plane, clampedX, clampedY);
  };

  const accent = PLANE_ACCENT[plane];
  const orientLabels = ORIENTATION_LABELS[plane];

  return (
    <div
      className="viewer-plane-card"
      style={{
        "--plane-accent": accent,
        borderColor: active ? accent : "rgba(100, 120, 130, 0.2)",
        boxShadow: active ? `0 0 20px ${accent}33, 0 0 40px ${accent}11` : "0 2px 12px rgba(0,0,0,0.15)",
      } as React.CSSProperties}
    >
      {/* Header */}
      <div className="viewer-plane-header" style={{ borderBottomColor: active ? `${accent}44` : "rgba(100,120,130,0.15)" }}>
        <div className="viewer-plane-title-group">
          <span className="viewer-plane-dot" style={{ backgroundColor: accent }} />
          <span className="viewer-plane-label" style={{ color: accent }}>
            {PLANE_LABELS[plane]}
            {active && <span className="sr-only"> (active for keyboard navigation)</span>}
          </span>
        </div>
        <div className="viewer-plane-meta">
          {scale !== 1 && (
            <button
              onClick={reset}
              className="viewer-plane-reset"
              aria-label={`Reset ${PLANE_LABELS[plane]} view`}
              title="Reset Zoom/Pan"
            >
              <Maximize className="h-3 w-3" aria-hidden="true" />
              <span>Reset</span>
            </button>
          )}
          <span className="viewer-plane-slice-counter">
            {sliceIndex + 1}<span className="viewer-plane-slice-sep">/</span>{totalSlices}
          </span>
        </div>
      </div>

      {/* Canvas area container - handles events and clipping */}
      <div 
        className="viewer-plane-canvas-area"
        onWheel={handleWheel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={handlePointerUp}
        onClick={handleContainerClick}
        title="Scroll to zoom, Shift+Drag to pan"
      >
        {/* Orientation corner labels */}
        <span className="viewer-orient viewer-orient-top">{orientLabels[0]}</span>
        <span className="viewer-orient viewer-orient-right">{orientLabels[1]}</span>
        <span className="viewer-orient viewer-orient-bottom">{orientLabels[2]}</span>
        <span className="viewer-orient viewer-orient-left">{orientLabels[3]}</span>

        {/* Crosshair lines */}
        <div className="viewer-crosshair-h" style={{ borderColor: `${accent}33` }} />
        <div className="viewer-crosshair-v" style={{ borderColor: `${accent}33` }} />

        {loading && (
          <div className="viewer-plane-loading">
            <Loader2 className="h-6 w-6 animate-spin" style={{ color: accent }} aria-hidden="true" />
            <p className="viewer-plane-loading-text">
              Loading {PLANE_LABELS[plane].toLowerCase()} view…
            </p>
          </div>
        )}

        {error && (
          <div className="viewer-plane-error">
            <AlertTriangle className="h-6 w-6 text-red-400" aria-hidden="true" />
            <p className="mt-2 text-xs text-red-300">{error}</p>
          </div>
        )}

        {/* Transformed inner container */}
        <div 
          className="h-full w-full flex items-center justify-center origin-top-left"
          style={transformStyle}
        >
          <canvas
            ref={canvasRef}
            className="h-full w-full cursor-crosshair object-contain pointer-events-none"
            style={{ imageRendering: "pixelated" }}
            aria-label={`${PLANE_LABELS[plane]} MRI slice ${sliceIndex + 1} of ${totalSlices}`}
          />
        </div>
      </div>
    </div>
  );
}
