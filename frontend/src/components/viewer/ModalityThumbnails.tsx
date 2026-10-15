import { useEffect, useMemo, useRef } from "react";
import { Loader2 } from "lucide-react";

import type { Modality, NiftiVolume } from "../../types/viewer";
import { ALL_MODALITY_LABELS } from "../../types/viewer";
import type { BrainSource } from "../../lib/volumeRendering";
import {
  computeDisplayOrientation,
  extractDisplaySlice,
  normalizeToGrayscale,
} from "../../lib/sliceExtraction";

/** Accent per modality, used only to tie a thumbnail to the active-source ring. */
const MODALITY_ACCENT: Record<Modality, string> = {
  t1: "#60a5fa",
  t1ce: "#4ade80",
  t2: "#fbbf24",
  flair: "#c084fc",
};

function AxialThumbnail({ volume, index }: { volume: NiftiVolume; index: number | null }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // The patient's own axial slice, laid out radiologically from the affine
  // and windowed exactly as the 2D viewer windows it.
  const slice = useMemo(() => {
    const orientation = computeDisplayOrientation(volume.affine);
    const geometry = orientation.planes.axial;
    const depth = volume.shape[geometry.sliceAxis];
    const k = index ?? Math.floor(depth / 2);
    const { values, width, height } = extractDisplaySlice(volume, geometry, k);
    // The viewer's default window, not the reader's: these identify a
    // sequence rather than being read from. Panes that are read from carry
    // their own per-sequence window (`SequenceWindow`).
    return { pixels: normalizeToGrayscale(values), width, height, k, depth };
  }, [volume, index]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    canvas.width = slice.width;
    canvas.height = slice.height;
    const image = new ImageData(slice.width, slice.height);
    for (let i = 0; i < slice.pixels.length; i++) {
      const g = slice.pixels[i]!;
      image.data[i * 4] = g;
      image.data[i * 4 + 1] = g;
      image.data[i * 4 + 2] = g;
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }, [slice]);

  return (
    <>
      <canvas ref={canvasRef} className="v3d-thumb-canvas" aria-hidden="true" />
      <span className="v3d-thumb-slice">
        Axial {slice.k + 1}/{slice.depth}
      </span>
    </>
  );
}

interface ModalityThumbnailsProps {
  volumes: Partial<Record<Modality, NiftiVolume>>;
  failed: Partial<Record<Modality, boolean>>;
  active: BrainSource;
  /** Axial slice to show (voxel index); null = centre slice. */
  axialIndex: number | null;
  onSelect: (source: BrainSource) => void;
  fusedAvailable: boolean;
}

export function ModalityThumbnails({
  volumes,
  failed,
  active,
  axialIndex,
  onSelect,
  fusedAvailable,
}: ModalityThumbnailsProps) {
  return (
    <div className="v3d-thumbs" role="group" aria-label="MRI source for 3D rendering">
      {ALL_MODALITY_LABELS.map(({ key, label }) => {
        const modality = key as Modality;
        const volume = volumes[modality];
        const isActive = active === modality;
        return (
          <button
            key={modality}
            type="button"
            className={`v3d-thumb ${isActive ? "active" : ""}`}
            style={{ ["--thumb-accent" as string]: MODALITY_ACCENT[modality] }}
            aria-pressed={isActive}
            aria-label={`Render brain from ${label}`}
            disabled={!volume}
            onClick={() => onSelect(modality)}
          >
            {volume ? (
              <AxialThumbnail volume={volume} index={axialIndex} />
            ) : (
              <span className="v3d-thumb-empty">
                {failed[modality] ? "Unavailable" : <Loader2 className="h-4 w-4 animate-spin" />}
              </span>
            )}
            <span className="v3d-thumb-label">{label}</span>
          </button>
        );
      })}
      <button
        type="button"
        className={`v3d-thumb-fused ${active === "fused" ? "active" : ""}`}
        aria-pressed={active === "fused"}
        aria-label="Render brain from all four modalities fused"
        disabled={!fusedAvailable}
        onClick={() => onSelect("fused")}
      >
        <span className="v3d-fused-dots" aria-hidden="true">
          {(Object.keys(MODALITY_ACCENT) as Modality[]).map((m) => (
            <i key={m} style={{ background: MODALITY_ACCENT[m] }} />
          ))}
        </span>
        <span>
          <strong>Fused</strong>
          <small>T1 + T1ce + T2 + FLAIR, equal weights</small>
        </span>
      </button>
    </div>
  );
}
