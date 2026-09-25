/**
 * Exposes the viewer to the imaging assistant without duplicating its state.
 *
 * The returned controller is referentially stable, so passing it down does
 * not re-render the assistant when the viewer changes; its getters read the
 * page's latest render through a ref, so the assistant always sees what is on
 * screen now. Actions go through the page's own handlers.
 */

import { useEffect, useMemo, useRef } from "react";

import { canDisplaySegmentation, type ProvenanceAssessment } from "../lib/provenance";
import type { JobStatusResponse, Measurements } from "../types/api";
import type {
  AssistantInferenceSource,
  AssistantInferenceStatus,
  AssistantModality,
  AssistantView,
  ViewerController,
  ViewerSnapshot,
} from "../types/voice";
import type { Modality, PlaneId, ViewerState } from "../types/viewer";

export interface ViewerControllerInputs {
  caseId: string;
  jobId: string | null;
  state: ViewerState;
  activePlane: PlaneId;
  provenance: ProvenanceAssessment;
  job: JobStatusResponse | null;
  measurements: Measurements | null;
  onModalityChange: (modality: Modality) => void;
  onSliceChange: (plane: PlaneId, index: number) => void;
  onActivePlaneChange: (plane: PlaneId) => void;
  onShow3DChange: (show: boolean) => void;
  onOverlayVisibleChange: (visible: boolean) => void;
}

const TO_VIEWER: Record<AssistantModality, Modality> = { T1: "t1", T1CE: "t1ce", T2: "t2", FLAIR: "flair" };
const TO_ASSISTANT: Record<Modality, AssistantModality> = { t1: "T1", t1ce: "T1CE", t2: "T2", flair: "FLAIR" };

const SOURCE_BY_KIND: Record<ProvenanceAssessment["kind"], AssistantInferenceSource> = {
  real: "real",
  synthetic: "mock",
  invalid: "unverified",
  none: "none",
  loading: "loading",
};

function inferenceStatusOf(jobId: string | null, job: JobStatusResponse | null): AssistantInferenceStatus {
  if (!jobId) return "idle";
  switch (job?.status) {
    case "QUEUED": return "queued";
    case "RUNNING": return "running";
    case "COMPLETED": return "completed";
    case "FAILED": return "failed";
    default: return "unknown";
  }
}

export function buildViewerSnapshot(i: Omit<ViewerControllerInputs, `on${string}`>): ViewerSnapshot {
  const { state } = i;
  const mriStatus =
    state.status === "error" ? "error" : state.mriVolume && state.status === "loaded" ? "loaded" : "loading";
  const segmentationAvailable = canDisplaySegmentation(i.provenance) && state.segVolume !== null;
  const anyRegionVisible = Object.values(state.regionVisibility).some(Boolean);
  const slices = mriStatus === "loaded"
    ? {
        axial: { current: state.slices.axial.index + 1, total: state.slices.axial.total },
        coronal: { current: state.slices.coronal.index + 1, total: state.slices.coronal.total },
        sagittal: { current: state.slices.sagittal.index + 1, total: state.slices.sagittal.total },
      }
    : null;
  const view: AssistantView = state.show3D ? "3d" : i.activePlane;

  return {
    context: {
      caseId: i.caseId,
      jobId: i.jobId,
      modality: TO_ASSISTANT[state.modality],
      mriStatus,
      view,
      activePlane: i.activePlane,
      currentSlice: slices ? slices[i.activePlane].current : null,
      totalSlices: slices ? slices[i.activePlane].total : null,
      slices,
      segmentationAvailable,
      segmentationVisible: segmentationAvailable && state.overlayVisible && anyRegionVisible,
      inferenceStatus: inferenceStatusOf(i.jobId, i.job),
      inferenceSource: SOURCE_BY_KIND[i.provenance.kind],
      modelVersion: i.provenance.modelVersion,
    },
    measurements: i.measurements,
    provenanceIssues: i.provenance.kind === "invalid" ? i.provenance.issues : [],
  };
}

const POLL_MS = 100;

export function useViewerController(inputs: ViewerControllerInputs): ViewerController {
  const latest = useRef(inputs);
  latest.current = inputs;
  const listeners = useRef(new Set<() => void>());

  // Wake any pending waitFor() after each committed render.
  useEffect(() => {
    listeners.current.forEach((notify) => notify());
  });

  return useMemo<ViewerController>(() => {
    const snapshot = () => buildViewerSnapshot(latest.current);
    return {
      getSnapshot: snapshot,
      setModality: (modality) => latest.current.onModalityChange(TO_VIEWER[modality]),
      setSlice: (plane, index) => latest.current.onSliceChange(plane, index),
      setView: (view) => {
        const i = latest.current;
        if (view === "3d") {
          i.onShow3DChange(true);
          scrollIntoViewSoon('[data-viewer-3d]');
          return;
        }
        i.onShow3DChange(false);
        i.onActivePlaneChange(view);
        scrollIntoViewSoon(`[data-plane="${view}"]`);
      },
      setSegmentationVisible: (visible) => latest.current.onOverlayVisibleChange(visible),
      waitFor: (predicate, timeoutMs) =>
        new Promise<ViewerSnapshot>((resolve, reject) => {
          const current = snapshot();
          if (predicate(current)) {
            resolve(current);
            return;
          }
          const check = () => {
            const s = snapshot();
            if (predicate(s)) {
              done();
              resolve(s);
            }
          };
          // Renders drive the check; the interval covers state that settles
          // without a further render of this page.
          const interval = setInterval(check, POLL_MS);
          const timer = setTimeout(() => {
            done();
            reject(new Error("timeout"));
          }, timeoutMs);
          const done = () => {
            clearInterval(interval);
            clearTimeout(timer);
            listeners.current.delete(check);
          };
          listeners.current.add(check);
        }),
    };
  }, []);
}

function scrollIntoViewSoon(selector: string): void {
  if (typeof window === "undefined") return;
  window.setTimeout(() => {
    const el = document.querySelector(selector);
    if (el && typeof (el as HTMLElement).scrollIntoView === "function") {
      (el as HTMLElement).scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, 50);
}
