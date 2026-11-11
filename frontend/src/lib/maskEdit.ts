/**
 * Voxel edits for a reader correction mask.
 *
 * The model segmentation array is never an argument of a mutating function.
 * Callers keep it immutable and pass a separate working copy. Painting is
 * 2D: one display slice, no neighbouring slice, no interpolation.
 *
 * Brush footprint — closed disk, voxel squares include their boundary:
 * a display pixel (column, row) covers the rectangle
 * [column, column + 1] × [row, row + 1] in continuous display-pixel space.
 * That rectangle is scaled by the in-plane spacing into millimetres. The
 * pixel is inside the brush when the distance from the brush centre to the
 * rectangle is less than or equal to the radius. The comparison is inclusive.
 * When either in-plane spacing is not a positive finite number, the same
 * rule runs in voxel units (spacing treated as 1) and the control must say so.
 */

import { displayToVoxel, type PlaneGeometry } from "./sliceExtraction";
import { BRATS_LABELS } from "../types/viewer";

/** Wire labels `correction_service.py` and `writeNifti` accept. Label 3 is not one of them. */
export const CORRECTION_WIRE_LABELS = [0, 1, 2, 4] as const;

/** Labels a brush may paint. Background is produced by the eraser, not chosen as a paint label. */
export const EDITABLE_LABELS = [BRATS_LABELS.NCR, BRATS_LABELS.ED, BRATS_LABELS.ET] as const;

export type EditableLabel = (typeof EDITABLE_LABELS)[number];
export type MaskTool = "brush" | "eraser";
export type BrushUnit = "mm" | "voxel";

/**
 * Oldest gestures are dropped after this many. The voxels stay in the working
 * mask; only the ability to undo them is dropped, and the UI says so.
 */
export const MAX_UNDO_GESTURES = 50;

/**
 * §7.8, verbatim. Rendered where contour editing is entered and performed.
 * Interpolation is not offered; the sentence is still required.
 */
export const CONTOUR_EDITING_DISCLAIMER =
  "You are editing a copy. The model's own segmentation is preserved unchanged " +
  "beside your edit and both remain available — they are different claims. " +
  "Volumes are recomputed from your edited mask; the WHO grade and the tumour type " +
  "on this result are not recomputed, because they were produced from the " +
  "model's mask and running them on an edited mask would be a different inference " +
  "that has not been performed. Slices you did not edit are unchanged. Any " +
  "interpolated slice is marked as interpolated.";

export const HISTORY_TRUNCATED_MESSAGE =
  "Undo keeps the latest 50 gestures. Older gestures remain in the working mask and can no longer be undone.";

export class MaskEditError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "MaskEditError";
  }
}

export function isEditableLabel(value: number): value is EditableLabel {
  return value === BRATS_LABELS.NCR || value === BRATS_LABELS.ED || value === BRATS_LABELS.ET;
}

export function isWireLabel(value: number): boolean {
  return value === 0 || value === 1 || value === 2 || value === 4;
}

/** Labels present in `data` that a correction upload must refuse. Nothing is rewritten. */
export function unexpectedWireLabels(data: Float32Array): number[] {
  const found = new Set<number>();
  for (let index = 0; index < data.length; index += 1) {
    const value = data[index] ?? Number.NaN;
    if (!isWireLabel(value)) found.add(value);
  }
  return [...found].sort((a, b) => a - b);
}

export function cloneMask(data: Float32Array): Float32Array {
  return data.slice();
}

export function countDifferences(left: Float32Array, right: Float32Array): number {
  const shared = Math.min(left.length, right.length);
  let count = Math.abs(left.length - right.length);
  for (let index = 0; index < shared; index += 1) {
    if (left[index] !== right[index]) count += 1;
  }
  return count;
}

export function masksShareBuffer(left: Float32Array, right: Float32Array): boolean {
  return left.buffer === right.buffer && left.byteOffset === right.byteOffset && left.length === right.length;
}

/** +1 when a voxel starts differing from the baseline, −1 when it returns, otherwise 0. */
export function dirtyDelta(baseline: number, before: number, after: number): number {
  const was = before !== baseline;
  const now = after !== baseline;
  if (was === now) return 0;
  return now ? 1 : -1;
}

export interface ContentBox {
  offsetX: number;
  offsetY: number;
  drawnWidth: number;
  drawnHeight: number;
  /** Unzoomed CSS pixels per display pixel. */
  fit: number;
}

/**
 * Letterbox of an `object-fit: contain` bitmap inside a container.
 *
 * `useCanvasZoomPan.getFractionsFromClick` divides by the container box. The
 * canvas bitmap does not fill that box when the slice aspect ratio differs,
 * so painting must not use that fraction as a voxel coordinate.
 */
export function objectContainBox(
  containerWidth: number,
  containerHeight: number,
  imageWidth: number,
  imageHeight: number,
): ContentBox | null {
  if (!(containerWidth > 0) || !(containerHeight > 0) || !(imageWidth > 0) || !(imageHeight > 0)) {
    return null;
  }
  const fit = Math.min(containerWidth / imageWidth, containerHeight / imageHeight);
  if (!(fit > 0) || !Number.isFinite(fit)) return null;
  const drawnWidth = imageWidth * fit;
  const drawnHeight = imageHeight * fit;
  return {
    offsetX: (containerWidth - drawnWidth) / 2,
    offsetY: (containerHeight - drawnHeight) / 2,
    drawnWidth,
    drawnHeight,
    fit,
  };
}

export interface PointerMapping {
  clientX: number;
  clientY: number;
  containerLeft: number;
  containerTop: number;
  containerWidth: number;
  containerHeight: number;
  /** Zoom scale from `useCanvasZoomPan`. */
  scale: number;
  /** Pan translation, in CSS pixels, from `useCanvasZoomPan`. */
  offsetX: number;
  offsetY: number;
  imageWidth: number;
  imageHeight: number;
}

/**
 * Continuous display-pixel position under a pointer.
 *
 * Inverse of the existing zoom/pan transform, then the object-contain
 * letterbox. Returns null when the pointer is outside the rendered bitmap,
 * including the letterbox bars. Display pixel (0, 0) is the top-left voxel
 * of the slice as `extractDisplaySlice` laid it out — not a NIfTI index
 * until {@link displayPixelToIjk} applies the plane flips.
 */
export function pointerToDisplayPixel(mapping: PointerMapping): { x: number; y: number } | null {
  if (!(mapping.scale > 0) || !Number.isFinite(mapping.scale)) return null;
  if (!Number.isFinite(mapping.clientX) || !Number.isFinite(mapping.clientY)) return null;
  const box = objectContainBox(
    mapping.containerWidth,
    mapping.containerHeight,
    mapping.imageWidth,
    mapping.imageHeight,
  );
  if (!box) return null;
  const localX = (mapping.clientX - mapping.containerLeft - mapping.offsetX) / mapping.scale;
  const localY = (mapping.clientY - mapping.containerTop - mapping.offsetY) / mapping.scale;
  const x = (localX - box.offsetX) / box.fit;
  const y = (localY - box.offsetY) / box.fit;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  if (x < 0 || y < 0 || x >= mapping.imageWidth || y >= mapping.imageHeight) return null;
  return { x, y };
}

export function usableMillimetreSpacing(columnSpacing: number, rowSpacing: number): boolean {
  return (
    Number.isFinite(columnSpacing) &&
    Number.isFinite(rowSpacing) &&
    columnSpacing > 0 &&
    rowSpacing > 0
  );
}

export function brushUnitFor(columnSpacing: number, rowSpacing: number): BrushUnit {
  return usableMillimetreSpacing(columnSpacing, rowSpacing) ? "mm" : "voxel";
}

function inPlaneScale(
  unit: BrushUnit,
  columnSpacing: number,
  rowSpacing: number,
): { sx: number; sy: number } | null {
  if (unit === "voxel") return { sx: 1, sy: 1 };
  if (!usableMillimetreSpacing(columnSpacing, rowSpacing)) return null;
  return { sx: columnSpacing, sy: rowSpacing };
}

/** Distance from a point to a closed axis-aligned rectangle. */
function distanceToRect(
  px: number,
  py: number,
  left: number,
  top: number,
  right: number,
  bottom: number,
): number {
  const dx = px < left ? left - px : px > right ? px - right : 0;
  const dy = py < top ? top - py : py > bottom ? py - bottom : 0;
  return Math.hypot(dx, dy);
}

export interface DisplayPixel {
  column: number;
  row: number;
}

/**
 * Display pixels whose voxel square intersects the brush disk.
 * Pixels outside the slice are omitted. The slice index is not part of
 * this footprint: the caller writes one slice only.
 */
export function footprintPixels(
  centerX: number,
  centerY: number,
  radius: number,
  unit: BrushUnit,
  columnSpacing: number,
  rowSpacing: number,
  width: number,
  height: number,
): DisplayPixel[] {
  if (!Number.isFinite(centerX) || !Number.isFinite(centerY) || !(radius > 0) || !Number.isFinite(radius)) {
    return [];
  }
  if (!(width > 0) || !(height > 0)) return [];
  const scale = inPlaneScale(unit, columnSpacing, rowSpacing);
  if (!scale) return [];

  const radiusPxX = radius / scale.sx;
  const radiusPxY = radius / scale.sy;
  const columnStart = Math.max(0, Math.floor(centerX - radiusPxX) - 1);
  const columnEnd = Math.min(width - 1, Math.ceil(centerX + radiusPxX));
  const rowStart = Math.max(0, Math.floor(centerY - radiusPxY) - 1);
  const rowEnd = Math.min(height - 1, Math.ceil(centerY + radiusPxY));
  const centerMmX = centerX * scale.sx;
  const centerMmY = centerY * scale.sy;
  const hits: DisplayPixel[] = [];

  for (let row = rowStart; row <= rowEnd; row += 1) {
    const top = row * scale.sy;
    const bottom = (row + 1) * scale.sy;
    for (let column = columnStart; column <= columnEnd; column += 1) {
      const left = column * scale.sx;
      const right = (column + 1) * scale.sx;
      if (distanceToRect(centerMmX, centerMmY, left, top, right, bottom) <= radius) {
        hits.push({ column, row });
      }
    }
  }
  return hits;
}

export function brushScreenRadii(args: {
  radius: number;
  unit: BrushUnit;
  columnSpacing: number;
  rowSpacing: number;
  fit: number;
  scale: number;
}): { rx: number; ry: number } | null {
  const spacing = inPlaneScale(args.unit, args.columnSpacing, args.rowSpacing);
  if (!spacing || !(args.radius > 0) || !(args.fit > 0) || !(args.scale > 0)) return null;
  return {
    rx: (args.radius / spacing.sx) * args.fit * args.scale,
    ry: (args.radius / spacing.sy) * args.fit * args.scale,
  };
}

export function geometryAxesDistinct(geometry: PlaneGeometry): boolean {
  return new Set([geometry.sliceAxis, geometry.col.axis, geometry.row.axis]).size === 3;
}

export function samePlaneGeometry(left: PlaneGeometry, right: PlaneGeometry): boolean {
  return (
    left.sliceAxis === right.sliceAxis &&
    left.col.axis === right.col.axis &&
    left.col.flip === right.col.flip &&
    left.row.axis === right.row.axis &&
    left.row.flip === right.row.flip
  );
}

export function displayPixelToIjk(
  column: number,
  row: number,
  sliceIndex: number,
  geometry: PlaneGeometry,
  shape: [number, number, number],
): [number, number, number] | null {
  if (!geometryAxesDistinct(geometry)) return null;
  const width = shape[geometry.col.axis]!;
  const height = shape[geometry.row.axis]!;
  const depth = shape[geometry.sliceAxis]!;
  if (!Number.isInteger(column) || !Number.isInteger(row) || !Number.isInteger(sliceIndex)) return null;
  if (column < 0 || row < 0 || column >= width || row >= height) return null;
  if (sliceIndex < 0 || sliceIndex >= depth) return null;
  const ijk: [number, number, number] = [0, 0, 0];
  ijk[geometry.sliceAxis] = sliceIndex;
  ijk[geometry.col.axis] = displayToVoxel(column, width, geometry.col.flip);
  ijk[geometry.row.axis] = displayToVoxel(row, height, geometry.row.flip);
  return ijk;
}

export function ijkToLinear(ijk: readonly [number, number, number], shape: readonly [number, number, number]): number {
  const [d0, d1] = shape;
  return ijk[0] + ijk[1] * d0 + ijk[2] * d0 * d1;
}

export function linearToIjk(index: number, shape: readonly [number, number, number]): [number, number, number] {
  const [d0, d1] = shape;
  const plane = d0 * d1;
  const k = Math.floor(index / plane);
  const remainder = index - k * plane;
  const j = Math.floor(remainder / d0);
  const i = remainder - j * d0;
  return [i, j, k];
}

export interface VoxelChange {
  index: number;
  previous: number;
  next: number;
}

/** One pointer gesture, or one slice copy. Not one pointer sample. */
export interface EditGesture {
  changes: VoxelChange[];
}

export interface HistoryState {
  undo: EditGesture[];
  redo: EditGesture[];
  /** Stays true once an older gesture has been dropped. */
  truncated: boolean;
}

export function emptyHistory(): HistoryState {
  return { undo: [], redo: [], truncated: false };
}

/**
 * One brush or eraser sample on the active slice.
 *
 * Brush writes `label` onto every intersecting voxel, including voxels that
 * already hold a different tumour label. Eraser sets voxels that currently
 * equal `label` to background and leaves every other label alone. Neither
 * reads or writes any other slice. An invalid label throws; it is not mapped
 * onto a legal one.
 */
export function applySliceTool(args: {
  working: Float32Array;
  shape: [number, number, number];
  geometry: PlaneGeometry;
  sliceIndex: number;
  pixels: readonly DisplayPixel[];
  tool: MaskTool;
  label: number;
}): EditGesture {
  if (!isEditableLabel(args.label)) {
    throw new MaskEditError(
      `Label ${String(args.label)} is not an editable BraTS wire label. ` +
        "Painting accepts 1, 2 and 4 only. Label 3 is not written and is not remapped.",
    );
  }
  if (!geometryAxesDistinct(args.geometry)) return { changes: [] };

  const changes: VoxelChange[] = [];
  const seen = new Set<number>();
  for (const pixel of args.pixels) {
    const ijk = displayPixelToIjk(pixel.column, pixel.row, args.sliceIndex, args.geometry, args.shape);
    if (!ijk) continue;
    const index = ijkToLinear(ijk, args.shape);
    if (seen.has(index) || index < 0 || index >= args.working.length) continue;
    seen.add(index);
    const previous = args.working[index] ?? 0;
    const next = args.tool === "brush" ? args.label : previous === args.label ? 0 : previous;
    if (previous === next) continue;
    args.working[index] = next;
    changes.push({ index, previous, next });
  }
  return { changes };
}

export function paintDisplayPoint(args: {
  working: Float32Array;
  shape: [number, number, number];
  geometry: PlaneGeometry;
  sliceIndex: number;
  centerX: number;
  centerY: number;
  radius: number;
  unit: BrushUnit;
  columnSpacing: number;
  rowSpacing: number;
  tool: MaskTool;
  label: number;
}): EditGesture {
  const width = args.shape[args.geometry.col.axis]!;
  const height = args.shape[args.geometry.row.axis]!;
  const pixels = footprintPixels(
    args.centerX,
    args.centerY,
    args.radius,
    args.unit,
    args.columnSpacing,
    args.rowSpacing,
    width,
    height,
  );
  return applySliceTool({
    working: args.working,
    shape: args.shape,
    geometry: args.geometry,
    sliceIndex: args.sliceIndex,
    pixels,
    tool: args.tool,
    label: args.label,
  });
}

/**
 * Copy one displayed slice's labels onto another slice of the same plane.
 * This is an explicit copy, not an interpolation: no slice between them is
 * filled, and the source slice is not modified.
 */
export function copySliceLabels(args: {
  working: Float32Array;
  shape: [number, number, number];
  geometry: PlaneGeometry;
  fromSlice: number;
  toSlice: number;
}): EditGesture {
  if (args.fromSlice === args.toSlice) return { changes: [] };
  const width = args.shape[args.geometry.col.axis]!;
  const height = args.shape[args.geometry.row.axis]!;
  const changes: VoxelChange[] = [];
  for (let row = 0; row < height; row += 1) {
    for (let column = 0; column < width; column += 1) {
      const from = displayPixelToIjk(column, row, args.fromSlice, args.geometry, args.shape);
      const to = displayPixelToIjk(column, row, args.toSlice, args.geometry, args.shape);
      if (!from || !to) continue;
      const fromIndex = ijkToLinear(from, args.shape);
      const toIndex = ijkToLinear(to, args.shape);
      const previous = args.working[toIndex] ?? 0;
      const next = args.working[fromIndex] ?? 0;
      if (previous === next) continue;
      args.working[toIndex] = next;
      changes.push({ index: toIndex, previous, next });
    }
  }
  return { changes };
}

/** Merges pointer samples into one gesture, keeping the first previous value of each voxel. */
export class GestureAccumulator {
  private readonly map = new Map<number, { previous: number; next: number }>();

  add(changes: readonly VoxelChange[]): void {
    for (const change of changes) {
      const existing = this.map.get(change.index);
      if (existing) existing.next = change.next;
      else this.map.set(change.index, { previous: change.previous, next: change.next });
    }
  }

  get pending(): boolean {
    for (const value of this.map.values()) {
      if (value.previous !== value.next) return true;
    }
    return false;
  }

  finish(): EditGesture {
    const changes: VoxelChange[] = [];
    for (const [index, value] of this.map) {
      if (value.previous !== value.next) {
        changes.push({ index, previous: value.previous, next: value.next });
      }
    }
    this.map.clear();
    return { changes };
  }
}

export function pushHistory(
  history: HistoryState,
  gesture: EditGesture,
  limit = MAX_UNDO_GESTURES,
): HistoryState {
  if (gesture.changes.length === 0) return history;
  const undo = history.undo.concat(gesture);
  let truncated = history.truncated;
  if (undo.length > limit) {
    undo.splice(0, undo.length - limit);
    truncated = true;
  }
  return { undo, redo: [], truncated };
}

export interface MaskSession {
  /** The model mask. Mutating functions in this module are not given it. */
  readonly original: Float32Array;
  working: Float32Array;
  /** Last successfully saved correction, or null when the viewer has none. */
  persisted: Float32Array | null;
  history: HistoryState;
  dirtyCount: number;
}

export function createSession(original: Float32Array, persisted: Float32Array | null): MaskSession {
  if (persisted && persisted.length !== original.length) {
    throw new MaskEditError("The saved correction does not match the model mask length.");
  }
  const baseline = persisted ?? original;
  return {
    original,
    working: baseline.slice(),
    persisted: persisted ? persisted.slice() : null,
    history: emptyHistory(),
    dirtyCount: 0,
  };
}

export function sessionBaseline(session: MaskSession): Float32Array {
  return session.persisted ?? session.original;
}

export function commitGesture(session: MaskSession, gesture: EditGesture, limit = MAX_UNDO_GESTURES): void {
  if (gesture.changes.length === 0) return;
  const baseline = sessionBaseline(session);
  for (const change of gesture.changes) {
    session.dirtyCount += dirtyDelta(baseline[change.index] ?? 0, change.previous, change.next);
  }
  session.history = pushHistory(session.history, gesture, limit);
}

function applyRecorded(
  session: MaskSession,
  gesture: EditGesture,
  from: "previous" | "next",
  to: "previous" | "next",
): void {
  const baseline = sessionBaseline(session);
  for (const change of gesture.changes) {
    session.dirtyCount += dirtyDelta(baseline[change.index] ?? 0, change[from], change[to]);
    session.working[change.index] = change[to];
  }
}

export function undoSession(session: MaskSession): boolean {
  const gesture = session.history.undo[session.history.undo.length - 1];
  if (!gesture) return false;
  applyRecorded(session, gesture, "next", "previous");
  session.history = {
    undo: session.history.undo.slice(0, -1),
    redo: session.history.redo.concat(gesture),
    truncated: session.history.truncated,
  };
  return true;
}

export function redoSession(session: MaskSession): boolean {
  const gesture = session.history.redo[session.history.redo.length - 1];
  if (!gesture) return false;
  applyRecorded(session, gesture, "previous", "next");
  session.history = {
    undo: session.history.undo.concat(gesture),
    redo: session.history.redo.slice(0, -1),
    truncated: session.history.truncated,
  };
  return true;
}

/** Drop the working edits and the undo stack. The model mask and the saved correction stay. */
export function discardWorkingEdits(session: MaskSession): void {
  session.working.set(sessionBaseline(session));
  session.history = emptyHistory();
  session.dirtyCount = 0;
}

/**
 * Replace the working copy with the model mask and clear undo history.
 * A saved correction is left stored until the next successful save.
 */
export function resetWorkingToModel(session: MaskSession): void {
  session.working.set(session.original);
  session.history = emptyHistory();
  session.dirtyCount = countDifferences(session.working, sessionBaseline(session));
}

/** Call only after the correction endpoint has accepted the working mask. */
export function markSaved(session: MaskSession): void {
  session.persisted = session.working.slice();
  session.dirtyCount = 0;
}
