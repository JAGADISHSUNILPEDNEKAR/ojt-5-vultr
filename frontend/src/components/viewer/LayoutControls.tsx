/**
 * Which reading layout the viewer is in.
 *
 * Both layouts are kept because both are real reading patterns, and neither is
 * a lesser version of the other:
 *
 *  - **3 planes** follows one sequence through the volume — axial, coronal and
 *    sagittal at the same point. This is how you establish where something is.
 *  - **4 sequences** holds one plane and shows all four contrasts of it. This
 *    is how you establish what something is: true enhancement cannot be
 *    separated from intrinsic T1 hyperintensity without T1 and T1ce together,
 *    and non-enhancing tumour cannot be separated from vasogenic oedema
 *    without T2 and FLAIR alongside.
 *
 * The plane selector appears only in the four-sequence layout. In the
 * three-plane layout all three planes are already on screen and the active one
 * is chosen by scrolling or clicking a pane.
 */

import { Columns2, Grid2x2 } from "lucide-react";

import { MODALITY_LABEL, type Modality, type PlaneId, type ViewerLayout } from "../../types/viewer";

const PLANES: readonly PlaneId[] = ["axial", "coronal", "sagittal"] as const;

const PLANE_LABEL: Record<PlaneId, string> = {
  axial: "Axial",
  coronal: "Coronal",
  sagittal: "Sagittal",
};

interface LayoutControlsProps {
  layout: ViewerLayout;
  onLayoutChange: (layout: ViewerLayout) => void;
  /** In the four-sequence layout, the one plane every pane shows. */
  plane: PlaneId;
  onPlaneChange: (plane: PlaneId) => void;
  /** Sequences with no volume to show, named so the reader is told up front. */
  unavailable?: readonly Modality[];
}

export function LayoutControls({
  layout,
  onLayoutChange,
  plane,
  onPlaneChange,
  unavailable = [],
}: LayoutControlsProps) {
  return (
    <div
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white p-3"
      data-testid="layout-controls"
      data-layout={layout}
    >
      <div
        className="flex items-center gap-1.5"
        role="group"
        aria-label="Reading layout"
      >
        <Button
          active={layout === "planes"}
          onClick={() => onLayoutChange("planes")}
          icon={<Columns2 className="h-3.5 w-3.5" aria-hidden />}
        >
          3 planes
        </Button>
        <Button
          active={layout === "sequences"}
          onClick={() => onLayoutChange("sequences")}
          icon={<Grid2x2 className="h-3.5 w-3.5" aria-hidden />}
        >
          4 sequences
        </Button>
      </div>

      {layout === "sequences" && (
        <div className="flex items-center gap-2">
          <label
            htmlFor="grid-plane"
            className="text-xs font-medium uppercase tracking-wider text-ink-500"
          >
            Plane
          </label>
          <select
            id="grid-plane"
            value={plane}
            onChange={(event) => onPlaneChange(event.target.value as PlaneId)}
            className="rounded border border-slate-300 bg-white px-2 py-1 text-sm text-ink-700"
          >
            {PLANES.map((id) => (
              <option key={id} value={id}>
                {PLANE_LABEL[id]}
              </option>
            ))}
          </select>
        </div>
      )}

      {layout === "sequences" && unavailable.length > 0 && (
        <p className="text-xs text-caution-800" data-testid="layout-unavailable">
          {unavailable.map((modality) => MODALITY_LABEL[modality]).join(", ")}{" "}
          {unavailable.length === 1 ? "is" : "are"} not available for this case.
        </p>
      )}
    </div>
  );
}

function Button({
  active,
  onClick,
  icon,
  children,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-xs font-semibold transition ${
        active
          ? "border-accent-700 bg-accent-700/10 text-accent-700"
          : "border-slate-300 text-ink-700 hover:border-slate-400"
      }`}
    >
      {icon}
      {children}
    </button>
  );
}
