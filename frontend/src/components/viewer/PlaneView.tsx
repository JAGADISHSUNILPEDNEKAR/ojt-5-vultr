import { useEffect, useRef, useCallback, useMemo, useState } from "react";
import { Loader2, AlertTriangle, Camera, Maximize } from "lucide-react";

import type {
  NiftiVolume,
  PlaneId,
  RegionVisibility,
  SegmentationViewMode,
  SequenceWindow,
} from "../../types/viewer";
import { REGION_CONFIG } from "../../types/viewer";
import {
  adjustDisplayWindow,
  extractDisplaySlice,
  getVolumeAlignmentIssue,
  normalizeToGrayscale,
  compositeSlice,
  sampleSliceValue,
  type PlaneCrosshair,
  type PlaneGeometry,
} from "../../lib/sliceExtraction";
import { extractSegmentationContours } from "../../lib/segmentationContours";
import { MeasurementOverlay, type MeasurementState } from "./MeasurementOverlay";
import type { DistanceMeasurement, RegionStatistics } from "../../lib/measurement";
import { useCanvasZoomPan, type ZoomPanLink } from "../../hooks/useCanvasZoomPan";
import {
  GestureAccumulator,
  brushScreenRadii,
  objectContainBox,
  paintDisplayPoint,
  pointerToDisplayPixel,
  type BrushUnit,
  type EditGesture,
  type MaskTool,
} from "../../lib/maskEdit";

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
  /** Whether to show fill + contours, contours only, or the label mask. */
  viewMode: SegmentationViewMode;
  /**
   * Display-only window for the sequence this plane is showing. Percentile
   * pair plus brightness/contrast; see `SequenceWindow`.
   */
  displayWindow: SequenceWindow;
  /** Voxel-space intersection with the other two selected planes. */
  crosshair: PlaneCrosshair;
  /**
   * Display layout of this plane, derived from the MRI affine: which voxel
   * axes run along screen x/y, their flips, and the edge direction letters.
   */
  geometry: PlaneGeometry;
  /** Called when user clicks on the canvas to set crosshair. */
  onCrosshairClick?: (plane: PlaneId, xFrac: number, yFrac: number) => void;
  /** Whether this plane currently receives KeyJ / KeyL slice steps. */
  active?: boolean;
  /** Called when this plane should become the keyboard target. */
  onActivate?: (plane: PlaneId) => void;
  /** Called when the user scrolls the wheel over this plane to change slices. */
  onSliceChange?: (plane: PlaneId, index: number) => void;
  /**
   * Reader measurement on this plane. When a tool is active, a click places a
   * measurement point instead of moving the crosshair — the two would otherwise
   * fight over the same gesture.
   */
  measurement?: MeasurementState;
  measurementDistance?: DistanceMeasurement | null;
  measurementRegion?: RegionStatistics | null;
  onMeasurementPoint?: (plane: PlaneId, xFraction: number, yFraction: number) => void;
  /**
   * Replaces the plane name in the header. The multi-sequence grid shows four
   * panes of the SAME plane, so the plane name would identify none of them —
   * the sequence does.
   */
  label?: string;
  /**
   * A shared zoom/pan transform. Given one, this pane zooms and pans in lock
   * step with every other pane holding the same link, which is what makes the
   * grid a single view rather than four. Omitted, the pane owns its own.
   */
  zoomPanLink?: ZoomPanLink;
  /** Rendered in the header's right-hand group, e.g. a per-pane overlay toggle. */
  headerAction?: React.ReactNode;
  /**
   * Called with this pane's canvas when the reader asks for a capture, which
   * also puts the capture button in the header. The canvas is handed over
   * rather than copied: it already holds the slice, the overlay and the
   * crosshair as drawn, so a PNG of it is what the reader saw.
   *
   * Omitted where a capture has nothing to attach to — no result is open — and
   * the button is then not offered at all.
   */
  onCapture?: (canvas: HTMLCanvasElement, plane: PlaneId) => void;
  /** True while that capture is being stored, to disable a second click. */
  capturing?: boolean;
  /**
   * Why this pane has no image, when that is a known and statable fact rather
   * than a load in progress. Rendered instead of an empty canvas: a pane that
   * is simply blank reads as "nothing here to see", which is the one thing it
   * must never mean.
   */
  emptyMessage?: string | null;
  /**
   * Contour painting for this pane. While set, a primary drag paints the
   * working mask and does not pan, measure, or move the crosshair. Shift+drag
   * still pans, through the same zoom/pan transform.
   */
  contour?: ContourPaintProps | null;
  /**
   * `reference` marks a view-only parametric map. It is drawn with its own
   * accent, it is not a primary sequence, and it does not accept paint.
   */
  frame?: "sequence" | "reference";
  /** User-selected reference type, when `frame` is `reference`. */
  referenceType?: string | null;
  /** Suffix on the cursor readout. Primary sequences stay "a.u.". */
  intensityUnit?: string;
  /** Tooltip for the cursor readout. */
  intensityTitle?: string;
}

/**
 * A brush stroke on this pane. `working` is the correction copy, never the
 * model mask. `shape` is that mask's voxel grid.
 */
export interface ContourPaintProps {
  tool: MaskTool;
  label: number;
  radius: number;
  unit: BrushUnit;
  columnSpacing: number;
  rowSpacing: number;
  working: Float32Array;
  shape: [number, number, number];
  onCommit: (gesture: EditGesture) => void;
}

const PLANE_LABELS: Record<PlaneId, string> = {
  axial: "AXIAL",
  coronal: "CORONAL",
  sagittal: "SAGITTAL",
};

/**
 * A stored voxel value, at a readable width.
 *
 * Magnitudes vary by orders of magnitude between sources — a raw scanner
 * export against a z-scored research volume — so the format follows the number
 * rather than fixing a decimal count. Small values keep their precision;
 * large ones do not grow the header.
 */
function formatStoredValue(value: number): string {
  const magnitude = Math.abs(value);
  if (magnitude === 0) return "0";
  if (magnitude >= 10000 || magnitude < 0.001) return value.toExponential(1);
  if (magnitude >= 100) return value.toFixed(0);
  if (magnitude >= 1) return value.toFixed(1);
  return value.toFixed(3);
}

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
  viewMode,
  displayWindow,
  crosshair,
  geometry,
  onCrosshairClick,
  active = false,
  onActivate,
  onSliceChange,
  measurement,
  measurementDistance = null,
  measurementRegion = null,
  onMeasurementPoint,
  label,
  zoomPanLink,
  headerAction,
  onCapture,
  capturing = false,
  emptyMessage = null,
  contour = null,
  frame = "sequence",
  referenceType = null,
  intensityUnit = "a.u.",
  intensityTitle = "Stored voxel value under the cursor, in arbitrary units",
}: PlaneViewProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const canvasAreaRef = useRef<HTMLDivElement>(null);
  const accumulatedDeltaYRef = useRef(0);
  /**
   * The stored voxel value under the cursor, or null when it is off the image.
   *
   * Local to this plane on purpose. Lifting it to the page would re-render the
   * whole viewer on every pointer move, and nothing outside this plane needs
   * it — the readout is where the cursor is.
   */
  const [probedValue, setProbedValue] = useState<number | null>(null);
  /** Forces this pane to re-read the working mask during a stroke, without a page render per sample. */
  const [strokeEpoch, setStrokeEpoch] = useState(0);

  const {
    scale,
    offset,
    zoomAtPoint,
    handlePointerDown,
    handlePointerMove,
    handlePointerUp,
    reset,
    transformStyle,
    getFractionsFromClick,
  } = useCanvasZoomPan(1, zoomPanLink);
  const accent = frame === "reference" ? "#b45309" : PLANE_ACCENT[plane];
  // Edge letters come from the same affine-derived geometry that lays out the
  // pixels, so they always describe the image actually drawn.
  const orientLabels = geometry.labels;

  // Ref to hold latest props for wheel handler without re-attaching listeners
  const latestPropsRef = useRef({
    sliceIndex,
    totalSlices,
    onSliceChange,
    onActivate,
    plane,
    zoomAtPoint,
  });

  latestPropsRef.current = {
    sliceIndex,
    totalSlices,
    onSliceChange,
    onActivate,
    plane,
    zoomAtPoint,
  };
  const endStrokeRef = useRef<() => void>(() => {});

  // Attach non-passive wheel listener directly to canvas area DOM node
  useEffect(() => {
    const element = canvasAreaRef.current;
    if (!element) return;

    const handleNativeWheel = (e: WheelEvent) => {
      // Step 1: Prevent default browser scrolling and macOS pull-to-refresh
      e.preventDefault();
      e.stopPropagation();

      const {
        sliceIndex: curSlice,
        totalSlices: total,
        onSliceChange: changeSlice,
        onActivate: activate,
        plane: curPlane,
        zoomAtPoint: zoom,
      } = latestPropsRef.current;

      // Step 2: Zoom on Ctrl+wheel or Cmd+wheel
      if (e.ctrlKey || e.metaKey) {
        const rect = element.getBoundingClientRect();
        zoom(e.deltaY, e.clientX, e.clientY, { left: rect.left, top: rect.top });
        return;
      }

      // Step 3: Horizontal trackpad drift
      if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        return;
      }

      // Step 4: Normal vertical wheel for slice navigation
      activate?.(curPlane);

      if (!changeSlice || total <= 1) return;

      // Accumulate trackpad deltas so high-precision trackpads do not jump excessive slices
      accumulatedDeltaYRef.current += e.deltaY;
      const STEP_THRESHOLD = 30; // pixels of delta per slice step

      if (Math.abs(accumulatedDeltaYRef.current) >= STEP_THRESHOLD) {
        const steps = Math.trunc(accumulatedDeltaYRef.current / STEP_THRESHOLD);
        const clampedSteps = Math.min(Math.max(steps, -5), 5);
        accumulatedDeltaYRef.current -= steps * STEP_THRESHOLD;

        const nextIndex = Math.max(0, Math.min(total - 1, curSlice + clampedSteps));
        if (nextIndex !== curSlice) {
          // Finish a stroke on the slice it started on before the index moves.
          endStrokeRef.current();
          changeSlice(curPlane, nextIndex);
        }
      }
    };

    element.addEventListener("wheel", handleNativeWheel, { passive: false });
    return () => {
      element.removeEventListener("wheel", handleNativeWheel);
    };
  }, []);

  // Expensive source extraction and marching-squares geometry are cached until
  // a volume, plane, or slice changes. Opacity/window changes reuse this data.
  const sourceSlice = useMemo(() => {
    if (!mriVolume) return null;

    // MRI and segmentation are extracted with the identical geometry, so
    // overlay pixels and marching-squares contours share the display frame.
    const mriSlice = extractDisplaySlice(mriVolume, geometry, sliceIndex);
    const alignmentIssue = segVolume
      ? getVolumeAlignmentIssue(mriVolume, segVolume)
      : null;
    const segSlice = segVolume && !alignmentIssue
      ? extractDisplaySlice(segVolume, geometry, sliceIndex)
      : null;

    return {
      mriSlice,
      segValues: segSlice?.values ?? null,
      contours: segSlice
        ? extractSegmentationContours(segSlice.values, segSlice.width, segSlice.height)
        : null,
      alignmentIssue,
    };
  }, [mriVolume, segVolume, geometry, sliceIndex, strokeEpoch]);

  // The percentile window is its own memo, deliberately: it re-maps voxel
  // values to grey, which must not drag the marching-squares contour
  // extraction above along with it every time a preset is clicked.
  const grayPixels = useMemo(
    () => sourceSlice
      ? normalizeToGrayscale(
          sourceSlice.mriSlice.values,
          displayWindow.pLow,
          displayWindow.pHigh,
        )
      : null,
    [sourceSlice, displayWindow.pLow, displayWindow.pHigh],
  );

  const displayPixels = useMemo(
    () => grayPixels
      ? adjustDisplayWindow(grayPixels, displayWindow.brightness, displayWindow.contrast)
      : null,
    [grayPixels, displayWindow.brightness, displayWindow.contrast],
  );

  const renderSlice = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !sourceSlice || !displayPixels) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imageData = compositeSlice(
      displayPixels,
      sourceSlice.segValues,
      sourceSlice.mriSlice.width,
      sourceSlice.mriSlice.height,
      regionVisibility,
      overlayOpacity,
      overlayVisible,
      viewMode,
    );

    // Size canvas to match slice dimensions
    canvas.width = sourceSlice.mriSlice.width;
    canvas.height = sourceSlice.mriSlice.height;
    ctx.imageSmoothingEnabled = true;
    ctx.putImageData(imageData, 0, 0);

    // The contour is traced from label voxels with marching squares, never an
    // SVG primitive or a hand-authored lesion geometry.
    if (overlayVisible && sourceSlice.contours) {
      ctx.lineWidth = 1;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      for (const [labelText, segments] of Object.entries(sourceSlice.contours)) {
        const label = Number(labelText);
        const cfg = REGION_CONFIG[label];
        if (!cfg || !regionVisibility[label] || segments.length === 0) continue;

        ctx.strokeStyle = cfg.color;
        ctx.globalAlpha = viewMode === "mask" ? 1 : 0.85;
        ctx.beginPath();
        for (const segment of segments) {
          ctx.moveTo(segment.x1, segment.y1);
          ctx.lineTo(segment.x2, segment.y2);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Draw the crosshair in the same voxel coordinate system as the MRI and
    // segmentation. It therefore remains correct after zoom/pan transforms.
    const x = crosshair.xFraction * (canvas.width - 1);
    const y = crosshair.yFraction * (canvas.height - 1);
    ctx.strokeStyle = `${accent}33`;
    ctx.lineWidth = 0.5;
    ctx.setLineDash([4, 5]);
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, canvas.height);
    ctx.moveTo(0, y);
    ctx.lineTo(canvas.width, y);
    ctx.stroke();
    ctx.setLineDash([]);
  }, [
    sourceSlice,
    displayPixels,
    regionVisibility,
    overlayOpacity,
    overlayVisible,
    viewMode,
    crosshair,
    accent,
  ]);

  useEffect(() => {
    renderSlice();
  }, [renderSlice]);

  const contourRef = useRef(contour);
  contourRef.current = contour;
  const geometryRef = useRef(geometry);
  geometryRef.current = geometry;
  const sliceRef = useRef(sliceIndex);
  sliceRef.current = sliceIndex;
  const transformRef = useRef({ scale, offset });
  transformRef.current = { scale, offset };
  const imageSizeRef = useRef<{ width: number; height: number } | null>(
    sourceSlice ? { width: sourceSlice.mriSlice.width, height: sourceSlice.mriSlice.height } : null,
  );
  imageSizeRef.current = sourceSlice
    ? { width: sourceSlice.mriSlice.width, height: sourceSlice.mriSlice.height }
    : null;

  const paintingRef = useRef(false);
  const strokeSliceRef = useRef<number | null>(null);
  const accumulatorRef = useRef(new GestureAccumulator());
  const pendingRef = useRef<{ x: number; y: number }[]>([]);
  const frameRef = useRef<number | null>(null);
  const cursorRef = useRef<HTMLDivElement>(null);

  const displayPointFromClient = useCallback((clientX: number, clientY: number) => {
    const area = canvasAreaRef.current;
    const image = imageSizeRef.current;
    if (!area || !image || !contourRef.current) return null;
    const rect = area.getBoundingClientRect();
    const transform = transformRef.current;
    return pointerToDisplayPixel({
      clientX,
      clientY,
      containerLeft: rect.left,
      containerTop: rect.top,
      containerWidth: rect.width,
      containerHeight: rect.height,
      scale: transform.scale,
      offsetX: transform.offset.x,
      offsetY: transform.offset.y,
      imageWidth: image.width,
      imageHeight: image.height,
    });
  }, []);

  const applyPoints = useCallback((points: readonly { x: number; y: number }[]) => {
    const current = contourRef.current;
    const slice = strokeSliceRef.current;
    if (!current || slice === null || points.length === 0) return false;
    let changed = false;
    for (const point of points) {
      const sample = paintDisplayPoint({
        working: current.working,
        shape: current.shape,
        geometry: geometryRef.current,
        sliceIndex: slice,
        centerX: point.x,
        centerY: point.y,
        radius: current.radius,
        unit: current.unit,
        columnSpacing: current.columnSpacing,
        rowSpacing: current.rowSpacing,
        tool: current.tool,
        label: current.label,
      });
      if (sample.changes.length > 0) {
        accumulatorRef.current.add(sample.changes);
        changed = true;
      }
    }
    return changed;
  }, []);

  const flushPending = useCallback(() => {
    if (frameRef.current !== null) {
      cancelAnimationFrame(frameRef.current);
      frameRef.current = null;
    }
    const points = pendingRef.current.splice(0);
    if (applyPoints(points)) setStrokeEpoch((value) => value + 1);
  }, [applyPoints]);

  const endStroke = useCallback(() => {
    if (!paintingRef.current) return;
    paintingRef.current = false;
    flushPending();
    const gesture = accumulatorRef.current.finish();
    strokeSliceRef.current = null;
    contourRef.current?.onCommit(gesture);
  }, [flushPending]);
  endStrokeRef.current = endStroke;

  const queuePoint = useCallback((point: { x: number; y: number }) => {
    pendingRef.current.push(point);
    if (frameRef.current !== null) return;
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = null;
      const points = pendingRef.current.splice(0);
      if (applyPoints(points)) setStrokeEpoch((value) => value + 1);
    });
  }, [applyPoints]);

  useEffect(() => () => {
    if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
    if (!paintingRef.current) return;
    paintingRef.current = false;
    const points = pendingRef.current.splice(0);
    applyPoints(points);
    const gesture = accumulatorRef.current.finish();
    strokeSliceRef.current = null;
    contourRef.current?.onCommit(gesture);
  }, [applyPoints]);

  useEffect(() => {
    if (strokeSliceRef.current !== null && strokeSliceRef.current !== sliceIndex) {
      endStroke();
    }
  }, [sliceIndex, endStroke]);

  const moveCursor = (clientX: number, clientY: number) => {
    const node = cursorRef.current;
    const area = canvasAreaRef.current;
    const current = contourRef.current;
    const image = imageSizeRef.current;
    if (!node || !area || !current || !image) return;
    const rect = area.getBoundingClientRect();
    const box = objectContainBox(rect.width, rect.height, image.width, image.height);
    const radii = box
      ? brushScreenRadii({
          radius: current.radius,
          unit: current.unit,
          columnSpacing: current.columnSpacing,
          rowSpacing: current.rowSpacing,
          fit: box.fit,
          scale: transformRef.current.scale,
        })
      : null;
    const point = displayPointFromClient(clientX, clientY);
    if (!radii || !point) {
      node.style.display = "none";
      return;
    }
    const color = REGION_CONFIG[current.label]?.color ?? "#ffffff";
    node.style.display = "block";
    node.style.left = `${clientX - rect.left}px`;
    node.style.top = `${clientY - rect.top}px`;
    node.style.width = `${radii.rx * 2}px`;
    node.style.height = `${radii.ry * 2}px`;
    node.dataset.tool = current.tool;
    node.style.borderColor = color;
    node.style.background = current.tool === "eraser" ? "transparent" : `${color}33`;
    node.style.borderStyle = current.tool === "eraser" ? "dashed" : "solid";
  };

  const releaseCapture = (event: React.PointerEvent<HTMLDivElement>) => {
    try {
      if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
    } catch {
      // Capture was not taken.
    }
  };

  const onCanvasPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    // jsdom's pointer events omit button and isPrimary. A real pointer always
    // has them; a missing button is the primary button, and only an explicit
    // non-primary pointer is ignored.
    const button = typeof event.button === "number" ? event.button : 0;
    const primary = event.isPrimary !== false && button === 0 && !event.shiftKey;
    if (contour && primary) {
      event.preventDefault();
      if (paintingRef.current) endStroke();
      onActivate?.(plane);
      paintingRef.current = true;
      strokeSliceRef.current = sliceRef.current;
      accumulatorRef.current = new GestureAccumulator();
      const point = displayPointFromClient(event.clientX, event.clientY);
      if (point) applyPoints([point]);
      try {
        event.currentTarget.setPointerCapture(event.pointerId);
      } catch {
        // jsdom and some browsers reject capture; pointerup still ends the stroke.
      }
      if (paintingRef.current && point && accumulatorRef.current.pending) {
        setStrokeEpoch((value) => value + 1);
      }
      moveCursor(event.clientX, event.clientY);
      return;
    }
    handlePointerDown(event);
  };

  const onCanvasPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (contour) moveCursor(event.clientX, event.clientY);
    if (paintingRef.current) {
      const point = displayPointFromClient(event.clientX, event.clientY);
      if (point) queuePoint(point);
      return;
    }
    handlePointerMove(event);
  };

  const onCanvasPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    if (paintingRef.current) {
      endStroke();
      releaseCapture(event);
      return;
    }
    handlePointerUp(event);
  };

  const onCanvasPointerLeave = (event: React.PointerEvent<HTMLDivElement>) => {
    if (cursorRef.current) cursorRef.current.style.display = "none";
    if (paintingRef.current) {
      const captured = event.currentTarget.hasPointerCapture?.(event.pointerId) === true;
      if (!captured) onCanvasPointerUp(event);
      return;
    }
    handlePointerUp(event);
  };

  // Reads the same array the grey pixels were built from, so the number
  // reported is the value of the pixel drawn under the cursor.
  const handleProbe = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!sourceSlice) return;
    const { xFrac, yFrac } = getFractionsFromClick(e);
    setProbedValue(sampleSliceValue(sourceSlice.mriSlice, xFrac, yFrac));
  };

  const handleContainerClick = (e: React.MouseEvent<HTMLDivElement>) => {
    onActivate?.(plane);

    // A paint stroke owns the primary button. Shift is pan, not a crosshair.
    if (contour) return;

    // Ignore clicks if Shift is held (user is panning)
    if (e.shiftKey) return;

    const { xFrac, yFrac } = getFractionsFromClick(e);
    // Ensure clicks outside the image bounds are clamped
    const clampedX = Math.max(0, Math.min(1, xFrac));
    const clampedY = Math.max(0, Math.min(1, yFrac));

    // A measurement tool takes the click: it and the crosshair would otherwise
    // fight over the same gesture.
    if (onMeasurementPoint) {
      onMeasurementPoint(plane, clampedX, clampedY);
      return;
    }

    if (!onCrosshairClick) return;
    onCrosshairClick(plane, clampedX, clampedY);
  };

  return (
    <div
      className="viewer-plane-card"
      data-plane={plane}
      data-role={frame}
      data-editable={frame === "reference" ? "false" : "true"}
      data-reference-type={referenceType ?? undefined}
      data-testid={frame === "reference" ? "reference-pane" : undefined}
      data-contour={contour ? "on" : "off"}
      // The percentile pair this pane is windowed at. Exposed because in a
      // grid of four, "which window is this pane on" is otherwise only
      // answerable by eye.
      data-window={`${displayWindow.pLow}-${displayWindow.pHigh}`}
      style={{
        "--plane-accent": accent,
        borderColor:
          frame === "reference" ? "#b45309" : active ? `${accent}44` : "rgba(148, 163, 184, 0.24)",
      } as React.CSSProperties}
    >
      {/* Header */}
      <div className="viewer-plane-header" style={{ borderBottomColor: active ? `${accent}22` : "rgba(100,120,130,0.12)" }}>
        <div className="viewer-plane-title-group">
          <span className="viewer-plane-dot" style={{ backgroundColor: accent }} />
          <span className="viewer-plane-label" style={{ color: accent }}>
            {label ?? PLANE_LABELS[plane]}
            {active && <span className="sr-only"> (active for keyboard navigation)</span>}
          </span>
        </div>
        <div className="viewer-plane-meta">
          {headerAction}
          {onCapture && !emptyMessage && sourceSlice && (
            <button
              type="button"
              onClick={() => {
                if (canvasRef.current) onCapture(canvasRef.current, plane);
              }}
              disabled={capturing}
              className="viewer-plane-reset"
              data-testid={`${plane}-capture-button`}
              aria-label={`Capture this ${label ?? PLANE_LABELS[plane]} slice as an image`}
              title="Capture this slice as a PNG, with the view it was rendered at"
            >
              {capturing ? (
                <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
              ) : (
                <Camera className="h-3 w-3" aria-hidden="true" />
              )}
              <span>Capture</span>
            </button>
          )}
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
          {/*
            The cursor readout. Labelled "a.u." because that is all it can be:
            `lib/nifti.ts` applies no `scl_slope`/`scl_inter`, MRI has no
            absolute intensity units to be rescaled into, and these volumes are
            per-case normalised besides. A calibrated readout was struck from
            scope rather than approximated — see target.md §3.2.
          */}
          {probedValue !== null && (
            <span
              className="viewer-plane-probe"
              data-testid={`${plane}-intensity-readout`}
              title={intensityTitle}
            >
              {formatStoredValue(probedValue)}
              <span className="viewer-plane-probe-unit" data-testid={`${plane}-intensity-unit`}>
                {intensityUnit}
              </span>
            </span>
          )}
          <span className="viewer-plane-slice-counter">
            {sliceIndex + 1}<span className="viewer-plane-slice-sep">/</span>{totalSlices}
          </span>
        </div>
      </div>

      {/* Canvas area container - handles events and clipping */}
      <div 
        ref={canvasAreaRef}
        className="viewer-plane-canvas-area"
        onPointerDown={onCanvasPointerDown}
        onPointerMove={onCanvasPointerMove}
        onPointerUp={onCanvasPointerUp}
        onPointerCancel={onCanvasPointerUp}
        onLostPointerCapture={onCanvasPointerUp}
        onPointerLeave={onCanvasPointerLeave}
        // The readout tracks a hovering cursor, which is a mouse concern, and
        // is kept off the pointer handlers so panning and probing stay
        // independent of each other.
        onMouseMove={handleProbe}
        onMouseLeave={() => setProbedValue(null)}
        onClick={handleContainerClick}
        title={
          contour
            ? "Drag to paint this slice · Shift+drag to pan · Scroll to change slice · Ctrl/Cmd+scroll to zoom"
            : "Scroll to navigate slices · Ctrl/Cmd+Scroll to zoom · Shift+Drag to pan"
        }
        style={contour ? { cursor: "none" } : undefined}
      >
        {/* Orientation corner labels */}
        <span className="viewer-orient viewer-orient-top" data-testid={`${plane}-orient-top`}>{orientLabels.top}</span>
        <span className="viewer-orient viewer-orient-right" data-testid={`${plane}-orient-right`}>{orientLabels.right}</span>
        <span className="viewer-orient viewer-orient-bottom" data-testid={`${plane}-orient-bottom`}>{orientLabels.bottom}</span>
        <span className="viewer-orient viewer-orient-left" data-testid={`${plane}-orient-left`}>{orientLabels.left}</span>

        {contour && (
          <div
            ref={cursorRef}
            data-testid="contour-cursor"
            data-tool={contour.tool}
            style={{
              display: "none",
              position: "absolute",
              transform: "translate(-50%, -50%)",
              borderRadius: "50%",
              borderWidth: 1.5,
              pointerEvents: "none",
              zIndex: 6,
              boxSizing: "border-box",
            }}
          />
        )}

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

        {/*
          An empty pane says why it is empty. In a grid of four, a pane that is
          merely black is indistinguishable from a sequence with no finding in
          it, and the reader has no way to tell that they are looking at an
          absence of data rather than an absence of disease.
        */}
        {!loading && !error && emptyMessage && (
          <div className="viewer-plane-empty" data-testid={`${plane}-empty-pane`}>
            <AlertTriangle className="h-5 w-5 text-amber-400/80" aria-hidden="true" />
            <p className="viewer-plane-empty-text">{emptyMessage}</p>
          </div>
        )}

        {/* Transformed inner container */}
        <div 
          className="h-full w-full flex items-center justify-center origin-top-left"
          style={{ ...transformStyle, visibility: emptyMessage ? "hidden" : "visible" }}
        >
          <canvas
            ref={canvasRef}
            className="h-full w-full cursor-crosshair object-contain pointer-events-none"
            aria-label={`${PLANE_LABELS[plane]} MRI slice ${sliceIndex + 1} of ${totalSlices}`}
          />
        </div>

        {measurement && (
          <MeasurementOverlay
            state={measurement}
            distance={measurementDistance}
            region={measurementRegion}
          />
        )}
      </div>
      {sourceSlice?.alignmentIssue && (
        <p className="viewer-plane-alignment-warning" role="status">
          Overlay withheld: {sourceSlice.alignmentIssue}
        </p>
      )}
    </div>
  );
}
