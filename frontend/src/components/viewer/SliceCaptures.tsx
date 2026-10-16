/**
 * Slice images a reader captured, and what they are.
 *
 * The companion to `KeyImages` and its opposite trade. A key image stores a
 * view and no pixels, so it can never disagree with the study it points at. A
 * capture stores pixels **and** the whole view, because a PDF report and a
 * tumour-board packet are read where there is no volume to re-render from.
 *
 * Every row therefore states the view it is a rendering of — sequence, plane,
 * slice, window, what was drawn over it — and the provenance verdict that was
 * on screen when it was taken. The verdict is the server's, stamped onto the
 * image: a picture of an unverified result says so here and will say so in any
 * document it reaches.
 */

import { useEffect, useState } from "react";
import { Camera, Download, Loader2, Trash2 } from "lucide-react";

import type { ProvenanceVerdict, SliceCaptureResponse } from "../../types/api";
import {
  describeCaptureOverlay,
  describeCaptureView,
  VERDICT_LABEL,
} from "../../lib/sliceCapture";

interface SliceCapturesProps {
  captures: SliceCaptureResponse[];
  /** §7.4, from the server's own constant. Rendered as sent. */
  captureNote: string | null;
  /** What is stored with a capture, including what is not in the picture. */
  storageNote: string | null;
  /**
   * Why no capture can be taken right now, when that is the case. Stated
   * rather than left as an absent button.
   */
  unavailableReason?: string | null;
  /** A refusal from the last attempt — the reader is told, never left guessing. */
  error?: string | null;
  busyId: string | null;
  onDelete: (captureId: string) => void;
  onDownload: (captureId: string) => void;
  /** Fetches one capture's bytes for its thumbnail. */
  loadImage?: (captureId: string) => Promise<Blob>;
}

/** Amber for anything that was captured without a verified segmentation. */
const VERDICT_CLASS: Record<ProvenanceVerdict, string> = {
  verified_real: "text-ink-500",
  synthetic: "text-amber-700",
  invalid: "text-amber-700",
};

/**
 * One capture's thumbnail.
 *
 * The bytes are fetched through the API client, not pointed at with an `<img
 * src>`: the endpoint is session-authenticated. Where object URLs are
 * unavailable the row still renders its whole view reference — the description
 * is the part that must never go missing, not the picture.
 */
function CaptureThumbnail({
  capture,
  loadImage,
}: {
  capture: SliceCaptureResponse;
  loadImage?: (captureId: string) => Promise<Blob>;
}) {
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!loadImage || typeof URL?.createObjectURL !== "function") return;
    let objectUrl: string | null = null;
    let cancelled = false;
    loadImage(capture.capture_id).then(
      (blob) => {
        if (cancelled) return;
        try {
          objectUrl = URL.createObjectURL(blob);
          setUrl(objectUrl);
        } catch {
          // No thumbnail; the row's stated view is unaffected.
        }
      },
      () => {
        // A thumbnail that will not load must not take the list down with it.
      },
    );
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [capture.capture_id, loadImage]);

  if (!url) {
    return (
      <span
        className="flex h-14 w-14 flex-shrink-0 items-center justify-center rounded border border-slate-200 bg-slate-50 text-ink-500"
        data-testid={`capture-thumbnail-placeholder-${capture.capture_id}`}
        aria-hidden
      >
        <Camera className="h-4 w-4" />
      </span>
    );
  }

  return (
    <img
      src={url}
      width={56}
      height={56}
      data-testid={`capture-thumbnail-${capture.capture_id}`}
      className="h-14 w-14 flex-shrink-0 rounded border border-slate-200 bg-black object-contain"
      // The view, not a description of the finding: this is a picture of data
      // at one display setting.
      alt={`Captured ${describeCaptureView(capture)}`}
    />
  );
}

export function SliceCaptures({
  captures,
  captureNote,
  storageNote,
  unavailableReason = null,
  error = null,
  busyId,
  onDelete,
  onDownload,
  loadImage,
}: SliceCapturesProps) {
  return (
    <div className="space-y-2" data-testid="slice-captures">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-500">
        Captured slice images
      </h3>

      {/*
        §7.4, in the same view as the feature and before any capture exists: a
        reader deciding whether to capture a slice needs to know what a capture
        is, and the one thing it is not is the data.
      */}
      {captureNote && (
        <p
          className="rounded border border-slate-200 bg-slate-50 p-2.5 text-xs leading-relaxed text-ink-700"
          data-testid="capture-note"
        >
          {captureNote}
        </p>
      )}

      {unavailableReason && (
        <p className="text-xs text-ink-500" data-testid="capture-unavailable">
          {unavailableReason}
        </p>
      )}

      {error && (
        <p
          className="rounded border border-amber-300 bg-amber-50 p-2.5 text-xs text-amber-800"
          role="alert"
          data-testid="capture-error"
        >
          {error}
        </p>
      )}

      {captures.length === 0 ? (
        <p className="text-xs text-ink-500" data-testid="no-slice-captures">
          No slice images captured from this result yet. Use <em>Capture</em> on a
          pane to store the slice as it is drawn, with the view it was drawn at.
        </p>
      ) : (
        <ul className="space-y-1.5" data-testid="slice-capture-list">
          {captures.map((capture) => (
            <li
              key={capture.capture_id}
              data-testid={`slice-capture-${capture.capture_id}`}
              className="flex items-start gap-2.5 rounded border border-slate-200 bg-white px-2.5 py-2"
            >
              <CaptureThumbnail capture={capture} loadImage={loadImage} />
              <div className="min-w-0 flex-1">
                <span className="block text-xs font-medium text-ink-900">
                  {capture.caption ?? "Captured slice"}
                </span>
                {/* The stated view: enough to re-open it in the viewer. */}
                <span className="block text-xs text-ink-500">
                  {describeCaptureView(capture)} · {describeCaptureOverlay(capture)}
                </span>
                <span
                  className={`block text-xs ${VERDICT_CLASS[capture.provenance_verdict]}`}
                  data-testid={`capture-verdict-${capture.capture_id}`}
                >
                  {VERDICT_LABEL[capture.provenance_verdict]}
                  {capture.model_version ? ` · ${capture.model_version}` : ""}
                  {capture.checkpoint_id ? ` · ${capture.checkpoint_id}` : ""}
                </span>
                <span className="block text-xs text-ink-500">
                  {capture.width}×{capture.height} px
                </span>
              </div>
              <button
                type="button"
                aria-label={`Download captured image ${capture.capture_id}`}
                onClick={() => onDownload(capture.capture_id)}
                className="rounded border border-slate-200 p-1 text-ink-700 transition-colors hover:bg-slate-50"
              >
                <Download className="h-3 w-3" aria-hidden />
              </button>
              <button
                type="button"
                aria-label={`Delete captured image ${capture.capture_id}`}
                disabled={busyId !== null}
                onClick={() => onDelete(capture.capture_id)}
                className="rounded border border-slate-200 p-1 text-red-700 transition-colors hover:bg-red-50 disabled:opacity-60"
              >
                {busyId === capture.capture_id ? (
                  <Loader2 className="h-3 w-3 animate-spin" aria-hidden />
                ) : (
                  <Trash2 className="h-3 w-3" aria-hidden />
                )}
              </button>
            </li>
          ))}
        </ul>
      )}

      {storageNote && captures.length > 0 && (
        <p
          className="text-xs leading-relaxed text-ink-500"
          data-testid="capture-storage-note"
        >
          {storageNote}
        </p>
      )}
    </div>
  );
}
