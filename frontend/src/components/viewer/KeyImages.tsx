/**
 * Views a reader marked as worth returning to.
 *
 * A key image here is a **reference**, not a picture, and the panel says so:
 * "key image" normally means a saved snapshot, and a reader who assumed that
 * would also assume it stays fixed if the study changed. It does not exist
 * independently of the volume — it is re-rendered from it.
 *
 * Restoring one puts back the whole view, including the display window, because
 * the window is part of what the reader was looking at — and the percentile
 * pair most of all: the same slice at 1-99% and at 5-95% are two different
 * pictures. The window is restored onto the key image's own sequence, so a
 * saved T1ce view does not re-window FLAIR on its way back.
 */

import { Bookmark, BookmarkPlus, Loader2, Trash2 } from "lucide-react";
import { useState } from "react";

import type { KeyImageResponse } from "../../types/api";

interface KeyImagesProps {
  keyImages: KeyImageResponse[];
  storageNote: string | null;
  saving: boolean;
  busyId: string | null;
  onSave: (caption: string) => void;
  onRestore: (keyImage: KeyImageResponse) => void;
  onDelete: (keyImageId: string) => void;
}

const MODALITY_LABEL: Record<string, string> = {
  t1: "T1",
  t1ce: "T1ce",
  t2: "T2",
  flair: "FLAIR",
};

export function KeyImages({
  keyImages,
  storageNote,
  saving,
  busyId,
  onSave,
  onRestore,
  onDelete,
}: KeyImagesProps) {
  const [caption, setCaption] = useState("");

  return (
    <div className="space-y-2" data-testid="key-images">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-500">
        Key images
      </h3>

      <div className="flex flex-wrap items-center gap-2">
        <input
          type="text"
          value={caption}
          maxLength={200}
          onChange={(event) => setCaption(event.target.value)}
          placeholder="Caption (optional)"
          aria-label="Key image caption"
          className="min-w-44 flex-1 rounded border border-slate-300 px-2.5 py-1.5 text-xs text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
        />
        <button
          type="button"
          disabled={saving}
          onClick={() => {
            onSave(caption.trim());
            setCaption("");
          }}
          className="inline-flex items-center gap-1.5 rounded border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50 disabled:opacity-60"
        >
          {saving ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
          ) : (
            <BookmarkPlus className="h-3.5 w-3.5" aria-hidden />
          )}
          Mark this view
        </button>
      </div>

      {keyImages.length === 0 ? (
        <p className="text-xs text-ink-500" data-testid="no-key-images">
          No key images marked on this case yet.
        </p>
      ) : (
        <ul className="space-y-1.5" data-testid="key-image-list">
          {keyImages.map((keyImage) => (
            <li
              key={keyImage.key_image_id}
              data-testid={`key-image-${keyImage.key_image_id}`}
              className="flex items-start gap-2 rounded border border-slate-200 bg-white px-2.5 py-2"
            >
              <Bookmark className="mt-0.5 h-3.5 w-3.5 flex-shrink-0 text-accent-700" aria-hidden />
              <button
                type="button"
                onClick={() => onRestore(keyImage)}
                className="min-w-0 flex-1 text-left"
              >
                <span className="block text-xs font-medium text-accent-700 hover:underline">
                  {keyImage.caption ?? "Marked view"}
                </span>
                <span className="block text-xs text-ink-500">
                  {MODALITY_LABEL[keyImage.modality] ?? keyImage.modality} ·{" "}
                  {keyImage.plane} slice {keyImage.slice_index + 1}
                  {keyImage.overlay_visible ? " · overlay on" : " · overlay off"}
                </span>
              </button>
              <button
                type="button"
                aria-label={`Delete key image ${keyImage.key_image_id}`}
                disabled={busyId !== null}
                onClick={() => onDelete(keyImage.key_image_id)}
                className="rounded border border-slate-200 p-1 text-red-700 transition-colors hover:bg-red-50 disabled:opacity-60"
              >
                {busyId === keyImage.key_image_id ? (
                  <Loader2 className="h-3 w-3 animate-spin" aria-hidden />
                ) : (
                  <Trash2 className="h-3 w-3" aria-hidden />
                )}
              </button>
            </li>
          ))}
        </ul>
      )}

      {storageNote && keyImages.length > 0 && (
        <p className="text-xs leading-relaxed text-ink-500" data-testid="key-image-note">
          {storageNote}
        </p>
      )}
    </div>
  );
}
