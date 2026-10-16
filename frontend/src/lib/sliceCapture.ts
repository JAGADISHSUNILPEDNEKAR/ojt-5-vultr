/**
 * Capturing a rendered slice to a PNG.
 *
 * The browser is already the renderer: `PlaneView` draws the slice, the
 * overlay and the crosshair onto a 2D canvas, so `toBlob()` yields exactly
 * what the reader saw. Nothing here re-implements the affine-derived
 * orientation, the percentile normalisation or the overlay compositing — a
 * second renderer could drift from the screen, and an export may never
 * disagree with it.
 *
 * What this module is really for is the rule that goes with the pixels: a
 * capture is **a rendering of a stated view**, and the view is not optional.
 * `captureSlice` refuses to produce a blob whose view reference is incomplete,
 * and the server refuses to store one — the same rule on both sides, so a PNG
 * with no provenance cannot exist even if one end is wrong.
 *
 * Two things are deliberately NOT in the picture:
 *
 *  - **Zoom and pan.** The canvas is the slice at its own voxel resolution and
 *    the transform is CSS on its container, so a capture is the whole slice,
 *    never the magnified crop. That is the honest option: cropping to the
 *    viewport would need resampling, and a zoomed PNG would invite measuring
 *    off a picture at an unstated magnification.
 *  - **Any measurement.** Marks are drawn in a React overlay above the canvas,
 *    not on it. A measurement belongs on the volume, which is where §7.4 says
 *    to make it.
 */

import type {
  CaptureViewMode,
  ProvenanceVerdict,
  SliceCaptureResponse,
  SliceCaptureView,
} from "../types/api";
import type { ProvenanceKind } from "./provenance";
import {
  MODALITY_LABEL,
  type Modality,
  type PlaneId,
  type RegionVisibility,
  type SequenceWindow,
} from "../types/viewer";

export const CAPTURE_MIME = "image/png";

/** Fields a capture cannot be stored without. Mirrors `SliceCaptureView`. */
const REQUIRED_VIEW_FIELDS = [
  "modality",
  "plane",
  "slice_index",
  "window_p_low",
  "window_p_high",
  "brightness",
  "contrast",
  "overlay_visible",
  "displayed_provenance_verdict",
] as const satisfies readonly (keyof SliceCaptureView)[];

export type CaptureResult =
  | { ok: true; blob: Blob; view: SliceCaptureView }
  /** Why no image was produced — shown to the reader, never swallowed. */
  | { ok: false; reason: string };

/**
 * The server's verdict for a viewer provenance state, or null when there is
 * nothing to capture against.
 *
 * `none` and `loading` are not verdicts: the first means no result is open, and
 * a capture attaches to a result because the overlay pixels in it are one job's
 * output. The second means the answer has not arrived, and a capture labelled
 * with a verdict that was still loading would be a guess.
 */
export function capturableVerdict(kind: ProvenanceKind): ProvenanceVerdict | null {
  if (kind === "real") return "verified_real";
  if (kind === "synthetic") return "synthetic";
  if (kind === "invalid") return "invalid";
  return null;
}

/**
 * Build the view reference for what is on screen.
 *
 * `overlayDrawn` is the caller's statement that overlay pixels are actually in
 * the canvas — the segmentation was displayable AND the toggle was on — not
 * that the toggle was on. The three overlay fields are null/empty unless it is
 * true, because an overlay that was not drawn has no opacity, no view mode and
 * no regions.
 */
export function captureView(input: {
  modality: Modality;
  plane: PlaneId;
  sliceIndex: number;
  window: SequenceWindow;
  overlayDrawn: boolean;
  overlayOpacity: number;
  viewMode: CaptureViewMode;
  regionVisibility: RegionVisibility;
  verdict: ProvenanceVerdict;
  caption?: string | null;
}): SliceCaptureView {
  const regions = input.overlayDrawn
    ? Object.entries(input.regionVisibility)
        .filter(([, visible]) => visible)
        .map(([label]) => Number(label))
        .filter((label) => Number.isFinite(label))
        .sort((a, b) => a - b)
    : [];
  // An overlay with every region hidden draws nothing, so it is not an
  // overlay. Reported as off rather than as an overlay of no regions, which
  // the server refuses — and rightly: the two would be the same picture.
  const overlayVisible = input.overlayDrawn && regions.length > 0;
  return {
    modality: input.modality,
    plane: input.plane,
    slice_index: input.sliceIndex,
    window_p_low: input.window.pLow,
    window_p_high: input.window.pHigh,
    brightness: input.window.brightness,
    contrast: input.window.contrast,
    overlay_visible: overlayVisible,
    overlay_opacity: overlayVisible ? input.overlayOpacity : null,
    view_mode: overlayVisible ? input.viewMode : null,
    regions_visible: overlayVisible ? regions : [],
    displayed_provenance_verdict: input.verdict,
    caption: input.caption ?? null,
  };
}

/**
 * Which parts of the view reference are missing or unusable.
 *
 * Checked at runtime rather than trusted to the type, because the values come
 * from viewer state that can legitimately be mid-flight — a slice index of NaN
 * while a volume loads, a window not yet computed. An incomplete view is the
 * one thing that must never reach a stored image.
 */
export function missingViewFields(view: Partial<SliceCaptureView>): string[] {
  const missing = REQUIRED_VIEW_FIELDS.filter((field) => {
    const value = view[field];
    if (value === undefined || value === null) return true;
    return typeof value === "number" && !Number.isFinite(value);
  });
  const low = view.window_p_low;
  const high = view.window_p_high;
  if (
    typeof low === "number" &&
    typeof high === "number" &&
    Number.isFinite(low) &&
    Number.isFinite(high) &&
    !(low < high)
  ) {
    // Half a window, or an inverted one, would describe a picture that does
    // not exist. Reported as a missing window rather than silently repaired.
    missing.push("window_p_low");
    missing.push("window_p_high");
  }
  return [...new Set<string>(missing)];
}

/**
 * The canvas as a PNG, with its view reference — or a stated refusal.
 *
 * The view is validated **before** the blob is produced: an image that cannot
 * say what it is a rendering of is never created in the first place.
 */
export async function captureSlice(
  canvas: HTMLCanvasElement | null,
  view: SliceCaptureView,
): Promise<CaptureResult> {
  const missing = missingViewFields(view);
  if (missing.length > 0) {
    return {
      ok: false,
      reason:
        `This view cannot be captured: ${missing.join(", ")} ` +
        "is not known yet. A captured image is only ever stored with the " +
        "whole view it is a rendering of.",
    };
  }
  if (!canvas || canvas.width === 0 || canvas.height === 0) {
    return { ok: false, reason: "There is nothing drawn in this pane to capture." };
  }
  if (typeof canvas.toBlob !== "function") {
    return {
      ok: false,
      reason: "This browser cannot export the canvas, so no image was produced.",
    };
  }
  const blob = await new Promise<Blob | null>((resolve) => {
    try {
      canvas.toBlob((result) => resolve(result), CAPTURE_MIME);
    } catch {
      resolve(null);
    }
  });
  if (!blob || blob.size === 0) {
    return { ok: false, reason: "The canvas could not be exported as a PNG." };
  }
  return { ok: true, blob, view };
}

/** `"FLAIR · axial slice 93 · 2–98%"` — the view in one line. */
export function describeCaptureView(
  capture: Pick<
    SliceCaptureResponse,
    "modality" | "plane" | "slice_index" | "window_p_low" | "window_p_high"
  >,
): string {
  const label = MODALITY_LABEL[capture.modality as Modality] ?? capture.modality;
  return (
    `${label} · ${capture.plane} slice ${capture.slice_index + 1} · ` +
    `${capture.window_p_low}–${capture.window_p_high}%`
  );
}

/** What was drawn over the slice, in the reader's words. */
export function describeCaptureOverlay(
  capture: Pick<SliceCaptureResponse, "overlay_visible" | "view_mode" | "regions_visible">,
): string {
  if (!capture.overlay_visible) return "no overlay";
  const mode =
    capture.view_mode === "contour"
      ? "contours"
      : capture.view_mode === "mask"
        ? "label mask"
        : "overlay";
  return `${mode}, labels ${capture.regions_visible.join("/")}`;
}

/** How a stored capture's provenance reads in the panel. */
export const VERDICT_LABEL: Record<ProvenanceVerdict, string> = {
  verified_real: "Verified model output",
  synthetic: "Synthetic (mock) output",
  // Not "unverified segmentation": no segmentation was in the picture at all,
  // because the viewer withholds one it cannot verify.
  invalid: "Provenance unverified — no segmentation was shown",
};
