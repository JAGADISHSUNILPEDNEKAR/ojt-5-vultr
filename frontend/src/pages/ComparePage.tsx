/**
 * Prior and current study side by side.
 *
 * The caveat that has lived in a footnote until now becomes literal here. On the
 * volume timeline, "the images are not co-registered" qualified a *number*. In
 * two linked panes it qualifies what the reader is looking at: a reader scrolling
 * linked slices will assume the two panes show the same anatomical plane, and
 * nothing in this application has established that.
 *
 * So the linking control states what it links — slice index on an identical
 * grid, or scaled relative depth when the grids differ — and `lib/comparison.ts`
 * decides which of those is even defensible. The banner is above the images, not
 * below them.
 *
 * One sequence is shown on both sides at once, because comparing T1ce against
 * T1ce is the clinical reading; the selector changes both panes together.
 */

import { ArrowLeft, Link2, Link2Off, Loader2, TriangleAlert } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";

import { fetchSubjectTimeline } from "../lib/api";
import { loadNiftiFromUrl, loadResultSegmentation } from "../lib/nifti";
import { compareGeometry, mapSliceIndex } from "../lib/comparison";
import { computeDisplayOrientation } from "../lib/sliceExtraction";
import { ApiError, type TimelineEntry } from "../types/api";
import {
  ALL_MODALITY_LABELS,
  FOREGROUND_LABELS,
  defaultSequenceWindow,
  type Modality,
  type NiftiVolume,
  type PlaneId,
  type SequenceWindow,
} from "../types/viewer";
import { PlaneView } from "../components/viewer/PlaneView";

const PLANES: PlaneId[] = ["axial", "coronal", "sagittal"];
/**
 * The comparison view windows both studies identically and does not expose
 * controls: a prior/current comparison is only readable if the two sides are
 * windowed the same way. This is the viewer's default — 1-99%, unadjusted —
 * so the two pages agree on what an unwindowed study looks like.
 */
const COMPARE_WINDOW: SequenceWindow = defaultSequenceWindow();

const ALL_REGIONS_VISIBLE = Object.fromEntries(
  FOREGROUND_LABELS.map((label) => [label, true]),
);

interface SideState {
  entry: TimelineEntry;
  mri: NiftiVolume | null;
  seg: NiftiVolume | null;
  error: string | null;
}

function formatDate(iso: string | null): string {
  if (!iso) return "No acquisition date";
  const [year, month, day] = iso.split("-").map(Number);
  if (!year || !month || !day) return iso;
  return new Date(Date.UTC(year, month - 1, day)).toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

export function ComparePage() {
  const { subjectId } = useParams<{ subjectId: string }>();
  const [params] = useSearchParams();
  const priorId = params.get("prior");
  const currentId = params.get("current");

  const [prior, setPrior] = useState<SideState | null>(null);
  const [current, setCurrent] = useState<SideState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const [plane, setPlane] = useState<PlaneId>("axial");
  const [modality, setModality] = useState<Modality>("t1ce");
  const [linked, setLinked] = useState(true);
  const [overlayVisible, setOverlayVisible] = useState(true);
  const [currentSlice, setCurrentSlice] = useState(0);
  const [priorSlice, setPriorSlice] = useState(0);

  // Load both studies' volumes for the selected sequence.
  useEffect(() => {
    if (!subjectId || !priorId || !currentId) return;
    let cancelled = false;
    setLoading(true);

    async function load() {
      try {
        const timeline = await fetchSubjectTimeline(subjectId!);
        const priorEntry = timeline.entries.find((e) => e.case_id === priorId);
        const currentEntry = timeline.entries.find((e) => e.case_id === currentId);
        if (!priorEntry || !currentEntry) {
          if (!cancelled) {
            setError("One of the selected studies does not belong to this subject.");
            setLoading(false);
          }
          return;
        }

        const sides = await Promise.all(
          [priorEntry, currentEntry].map(async (entry): Promise<SideState> => {
            try {
              const mri = await loadNiftiFromUrl(entry.case_id, modality);
              // A study with no completed result has no segmentation to show;
              // that is not an error for the comparison.
              const seg = entry.result_id
                ? await loadResultSegmentation(entry.result_id).catch(() => null)
                : null;
              return { entry, mri, seg, error: null };
            } catch (err) {
              return {
                entry,
                mri: null,
                seg: null,
                error:
                  err instanceof ApiError
                    ? err.message
                    : `Could not load the ${modality.toUpperCase()} volume for this study.`,
              };
            }
          }),
        );

        if (cancelled) return;
        setPrior(sides[0]!);
        setCurrent(sides[1]!);
        setError(null);
        setLoading(false);
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof ApiError ? err.message : "Could not load the studies to compare.",
          );
          setLoading(false);
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
    };
  }, [subjectId, priorId, currentId, modality]);

  const geometry = useMemo(
    () => compareGeometry(prior?.mri ?? null, current?.mri ?? null),
    [prior?.mri, current?.mri],
  );

  const priorLayout = useMemo(
    () => (prior?.mri ? computeDisplayOrientation(prior.mri.affine) : null),
    [prior?.mri],
  );
  const currentLayout = useMemo(
    () => (current?.mri ? computeDisplayOrientation(current.mri.affine) : null),
    [current?.mri],
  );

  const priorTotal = prior?.mri && priorLayout
    ? prior.mri.shape[priorLayout.planes[plane].sliceAxis]
    : 0;
  const currentTotal = current?.mri && currentLayout
    ? current.mri.shape[currentLayout.planes[plane].sliceAxis]
    : 0;

  // Centre both panes whenever the plane or the volumes change.
  useEffect(() => {
    if (currentTotal > 0) setCurrentSlice(Math.floor(currentTotal / 2));
    if (priorTotal > 0) setPriorSlice(Math.floor(priorTotal / 2));
  }, [plane, priorTotal, currentTotal]);

  const handleCurrentSlice = useCallback(
    (_plane: PlaneId, index: number) => {
      setCurrentSlice(index);
      if (linked && geometry.linkMode !== "none") {
        setPriorSlice(mapSliceIndex(index, currentTotal, priorTotal, geometry.linkMode));
      }
    },
    [linked, geometry.linkMode, currentTotal, priorTotal],
  );

  const handlePriorSlice = useCallback(
    (_plane: PlaneId, index: number) => {
      setPriorSlice(index);
      if (linked && geometry.linkMode !== "none") {
        setCurrentSlice(mapSliceIndex(index, priorTotal, currentTotal, geometry.linkMode));
      }
    },
    [linked, geometry.linkMode, priorTotal, currentTotal],
  );

  if (!subjectId || !priorId || !currentId) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16 text-center">
        <h1 className="font-display text-2xl text-ink-950">No studies selected</h1>
        <p className="mt-2 text-sm text-ink-500">
          Choose a prior and a current study from the subject&apos;s timeline.
        </p>
        <Link
          to={subjectId ? `/app/subjects/${subjectId}` : "/app/subjects"}
          className="mt-6 inline-flex text-accent-700 hover:underline"
        >
          Back to the subject
        </Link>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl space-y-5 px-4 py-8">
      <Link
        to={`/app/subjects/${subjectId}`}
        className="inline-flex items-center gap-1.5 text-sm font-medium text-ink-500 transition-colors hover:text-ink-950"
      >
        <ArrowLeft className="h-4 w-4" aria-hidden />
        Back to the subject
      </Link>

      <header>
        <h1 className="font-display text-2xl text-ink-950">Compare studies</h1>
        <p className="mt-1 text-sm text-ink-500">
          Prior on the left, current on the right, same sequence on both.
        </p>
      </header>

      {/* The caveat sits above the images. A reader who scrolls two linked panes
          assumes anatomical correspondence, and this is the only place that can
          be corrected before they do. */}
      <div
        role="status"
        data-testid="registration-banner"
        className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4"
      >
        <TriangleAlert className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-700" aria-hidden />
        <div className="space-y-1">
          <h2 className="text-sm font-semibold text-caution-800">
            These studies are not co-registered
          </h2>
          <p className="text-sm leading-relaxed text-caution-800" data-testid="link-note">
            {geometry.note}
          </p>
          {geometry.issues.length > 0 && (
            <ul className="list-disc pl-5 text-sm text-caution-800" data-testid="geometry-issues">
              {geometry.issues.map((issue) => (
                <li key={issue}>{issue}</li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          {error}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-3 rounded-lg border border-slate-200 bg-white p-3">
        <div className="flex items-center gap-1.5">
          {PLANES.map((candidate) => (
            <button
              key={candidate}
              type="button"
              onClick={() => setPlane(candidate)}
              aria-pressed={plane === candidate}
              className={`rounded px-2.5 py-1.5 text-xs font-semibold capitalize transition-colors ${
                plane === candidate
                  ? "bg-accent-700 text-white"
                  : "border border-slate-200 text-ink-700 hover:bg-slate-50"
              }`}
            >
              {candidate}
            </button>
          ))}
        </div>

        <div className="h-5 w-px bg-slate-200" aria-hidden />

        <div className="flex items-center gap-1.5">
          {ALL_MODALITY_LABELS.filter(({ key }) => key !== "seg").map(({ key, label }) => (
            <button
              key={key}
              type="button"
              onClick={() => setModality(key as Modality)}
              aria-pressed={modality === key}
              className={`rounded px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                modality === key
                  ? "bg-ink-900 text-white"
                  : "border border-slate-200 text-ink-700 hover:bg-slate-50"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="h-5 w-px bg-slate-200" aria-hidden />

        <button
          type="button"
          onClick={() => setLinked((value) => !value)}
          disabled={geometry.linkMode === "none"}
          aria-pressed={linked && geometry.linkMode !== "none"}
          data-testid="link-toggle"
          className="inline-flex items-center gap-1.5 rounded border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {linked && geometry.linkMode !== "none" ? (
            <Link2 className="h-3.5 w-3.5" aria-hidden />
          ) : (
            <Link2Off className="h-3.5 w-3.5" aria-hidden />
          )}
          {geometry.linkMode === "fraction"
            ? "Linked by relative depth"
            : "Linked by slice index"}
          {!linked && " (off)"}
        </button>

        <label className="inline-flex items-center gap-2 text-xs font-semibold text-ink-700">
          <input
            type="checkbox"
            checked={overlayVisible}
            onChange={(changed) => setOverlayVisible(changed.target.checked)}
          />
          Segmentation overlay
        </label>
      </div>

      {loading ? (
        <div className="flex items-center justify-center gap-3 rounded-lg border border-slate-200 bg-white p-16">
          <Loader2 className="h-5 w-5 animate-spin text-accent-700" aria-hidden />
          <p className="text-sm text-ink-500">Loading both studies…</p>
        </div>
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          {[
            { side: prior, slice: priorSlice, total: priorTotal, layout: priorLayout, role: "Prior", onSlice: handlePriorSlice },
            { side: current, slice: currentSlice, total: currentTotal, layout: currentLayout, role: "Current", onSlice: handleCurrentSlice },
          ].map(({ side, slice, total, layout, role, onSlice }) => (
            <section
              key={role}
              aria-label={`${role} study`}
              data-testid={`compare-side-${role.toLowerCase()}`}
              className="space-y-2"
            >
              <header className="flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-ink-900">
                    {role}
                    {side?.entry.timepoint_label ? ` · ${side.entry.timepoint_label}` : ""}
                  </h2>
                  <p className="text-xs text-ink-500">
                    {formatDate(side?.entry.study_date ?? null)}
                    {side?.entry.volumes?.whole_tumor_cm3 != null
                      ? ` · whole tumour ${side.entry.volumes.whole_tumor_cm3.toFixed(2)} cm³`
                      : ""}
                  </p>
                </div>
                {side?.entry.input_similarity_status === "below_reference" && (
                  <span
                    data-testid={`similarity-${role.toLowerCase()}`}
                    className="rounded bg-caution-50 px-1.5 py-0.5 text-xs font-medium text-caution-800"
                  >
                    Less similar to reference data
                  </span>
                )}
              </header>

              {side?.error ? (
                <p role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
                  {side.error}
                </p>
              ) : (
                side?.mri &&
                layout && (
                  <PlaneView
                    plane={plane}
                    mriVolume={side.mri}
                    segVolume={overlayVisible ? side.seg : null}
                    sliceIndex={Math.min(slice, Math.max(0, total - 1))}
                    totalSlices={total}
                    loading={false}
                    error={null}
                    overlayVisible={overlayVisible && side.seg !== null}
                    overlayOpacity={0.45}
                    regionVisibility={ALL_REGIONS_VISIBLE}
                    viewMode="overlay"
                    displayWindow={COMPARE_WINDOW}
                    crosshair={{ xFraction: 0.5, yFraction: 0.5 }}
                    geometry={layout.planes[plane]}
                    onSliceChange={onSlice}
                  />
                )
              )}
            </section>
          ))}
        </div>
      )}

      <p className="text-xs leading-relaxed text-ink-500">
        Scrolling either pane moves the other while linking is on. Each pane reads
        its own volume at its own index; no resampling, reorientation or
        registration is applied to either study.
      </p>
    </div>
  );
}
