/**
 * Contours for a labelled segmentation slice.
 *
 * This is deliberately independent of the canvas.  It applies marching
 * squares to the *actual label values* extracted from a NIfTI slice, so the
 * same implementation is used for trained and deterministic-demo results.
 */

import { FOREGROUND_LABELS } from "../types/viewer";

export interface ContourSegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export type LabelContours = Record<number, readonly ContourSegment[]>;

type Edge = "top" | "right" | "bottom" | "left";

const CASE_SEGMENTS: Readonly<Record<number, readonly [Edge, Edge][]>> = {
  0: [],
  1: [["top", "left"]],
  2: [["top", "right"]],
  3: [["left", "right"]],
  4: [["right", "bottom"]],
  5: [["top", "left"], ["right", "bottom"]],
  6: [["top", "bottom"]],
  7: [["left", "bottom"]],
  8: [["left", "bottom"]],
  9: [["top", "bottom"]],
  10: [["top", "right"], ["left", "bottom"]],
  11: [["right", "bottom"]],
  12: [["left", "right"]],
  13: [["top", "right"]],
  14: [["top", "left"]],
  15: [],
};

function edgePoint(edge: Edge, x: number, y: number): [number, number] {
  switch (edge) {
    case "top":
      return [x + 0.5, y];
    case "right":
      return [x + 1, y + 0.5];
    case "bottom":
      return [x + 0.5, y + 1];
    case "left":
      return [x, y + 0.5];
  }
}

/**
 * Trace every foreground label in a 2D label map with marching squares.
 * Segment coordinates are in source-voxel space, ready for a same-size canvas.
 */
export function extractSegmentationContours(
  values: Float32Array,
  width: number,
  height: number,
  labels: readonly number[] = FOREGROUND_LABELS,
): LabelContours {
  const result: Record<number, ContourSegment[]> = {};

  for (const label of labels) {
    const segments: ContourSegment[] = [];
    result[label] = segments;

    const isLabel = (sampleX: number, sampleY: number) =>
      sampleX >= 0 && sampleX < width && sampleY >= 0 && sampleY < height
        ? Math.round(values[sampleY * width + sampleX] ?? 0) === label
        : false;

    // An implicit zero-valued one-voxel border closes contours that meet an
    // image edge instead of dropping their boundary.
    for (let y = -1; y < height; y += 1) {
      for (let x = -1; x < width; x += 1) {
        // Bits follow the conventional TL, TR, BR, BL order.
        const topLeft = isLabel(x, y) ? 1 : 0;
        const topRight = isLabel(x + 1, y) ? 2 : 0;
        const bottomRight = isLabel(x + 1, y + 1) ? 4 : 0;
        const bottomLeft = isLabel(x, y + 1) ? 8 : 0;
        const cellCase = topLeft | topRight | bottomRight | bottomLeft;

        for (const [from, to] of CASE_SEGMENTS[cellCase] ?? []) {
          const [x1, y1] = edgePoint(from, x, y);
          const [x2, y2] = edgePoint(to, x, y);
          segments.push({ x1, y1, x2, y2 });
        }
      }
    }
  }

  return result;
}
