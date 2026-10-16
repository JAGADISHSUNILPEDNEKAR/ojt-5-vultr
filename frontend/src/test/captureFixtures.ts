/**
 * Captured-slice-image fixtures.
 *
 * The notes are the server's own constants, copied from
 * `backend/app/schemas/slice_captures.py`, because the client renders what the
 * server sends and a test that invented its own wording would not notice the
 * two drifting apart.
 */

import type { SliceCaptureResponse } from "../types/api";

export const CAPTURE_NOTE =
  "This image is a rendering of a stated view — sequence, plane, slice and " +
  "window are recorded with it. It is a picture of the data at one display " +
  "setting, not the data. Measure on the volume in the viewer, never on this " +
  "image.";

export const CAPTURE_STORAGE_NOTE =
  "A capture is a PNG of the slice as it was drawn, stored beside the view " +
  "reference rather than in place of it: sequence, plane, slice index, the " +
  "percentile window, brightness, contrast and the overlay state are recorded " +
  "with every image, so it can always be traced back to the volume and the " +
  "window that produced it. The provenance verdict, model version and " +
  "checkpoint that were on screen are stamped by the server, so an image " +
  "cannot be separated from whether its segmentation was verified. The file is " +
  "the slice at its own voxel resolution with the crosshair as drawn; zoom and " +
  "pan are display transforms and are not baked into it.";

export function capture(
  overrides: Partial<SliceCaptureResponse> = {},
): SliceCaptureResponse {
  return {
    capture_id: "cap-1",
    result_id: "res-123",
    case_id: "test-case-123",
    created_at: "2026-01-01T10:05:00Z",
    modality: "flair",
    plane: "axial",
    slice_index: 92,
    window_p_low: 2,
    window_p_high: 98,
    brightness: 0,
    contrast: 1,
    overlay_visible: true,
    overlay_opacity: 0.38,
    view_mode: "overlay",
    regions_visible: [1, 2, 4],
    caption: "Enhancing rim",
    provenance_verdict: "verified_real",
    model_version: "unet3d-ep19-daebd45d19f8",
    checkpoint_id: "daebd45d19f8",
    segmentation_sha256: "e".repeat(64),
    sha256: "f".repeat(64),
    byte_size: 4096,
    width: 240,
    height: 240,
    note: CAPTURE_NOTE,
    ...overrides,
  };
}

export function captureList(captures: SliceCaptureResponse[] = [capture()]) {
  return {
    captures,
    total: captures.length,
    capture_note: CAPTURE_NOTE,
    storage_note: CAPTURE_STORAGE_NOTE,
  };
}
