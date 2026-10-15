import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useParams, Link, useSearchParams } from "react-router-dom";
import { ArrowLeft, Box, Loader2, AlertTriangle, FileText } from "lucide-react";

import type {
  Modality,
  NiftiVolume,
  PlaneId,
  SegmentationViewMode,
  SequenceWindow,
  SliceState,
  ViewerState,
} from "../types/viewer";
import {
  defaultRegionVisibility,
  defaultSequenceWindows,
  MODALITIES,
  restoredWindow,
} from "../types/viewer";
import { loadNiftiFromUrl, loadResultSegmentation } from "../lib/nifti";
import { fetchCase, fetchJob, fetchResult } from "../lib/api";
import type { CaseResponse, EvaluationInfo, JobStatusResponse, Measurements } from "../types/api";
import {
  computeDisplayOrientation,
  crosshairClickToSlices,
  getPlaneCrosshair,
  getSliceCount,
  RAW_ORIENTATION,
  type DisplayOrientation,
} from "../lib/sliceExtraction";
import {
  assessResultProvenance,
  canDisplaySegmentation,
  checkJob,
  invalidResult,
  LOADING_RESULT,
  NO_RESULT,
  type ProvenanceAssessment,
} from "../lib/provenance";
import { useSliceKeyboard } from "../hooks/useSliceKeyboard";
import { useViewerController } from "../hooks/useViewerController";

import { ViewerToolbar } from "../components/viewer/ViewerToolbar";
import { CaseMetadataPanel } from "../components/viewer/CaseMetadataPanel";
import { ViewerDisclaimer } from "../components/viewer/ViewerDisclaimer";
import { ModalitySelector } from "../components/viewer/ModalitySelector";
import { PlaneView } from "../components/viewer/PlaneView";
import { MeasurementControls } from "../components/viewer/MeasurementControls";
import { SavedMeasurements } from "../components/viewer/SavedMeasurements";
import { KeyImages } from "../components/viewer/KeyImages";
import type { MeasurementState, MeasurementTool } from "../components/viewer/MeasurementOverlay";
import { measureDistance, measureRegion } from "../lib/measurement";
import {
  deleteKeyImage,
  deleteMeasurement,
  fetchKeyImages,
  fetchMeasurementsForCase,
  saveKeyImage,
  saveMeasurement,
} from "../lib/api";
import type { KeyImageResponse, ReaderMeasurementResponse } from "../types/api";
import { SliceControls } from "../components/viewer/SliceControls";
import { OverlayControls } from "../components/viewer/OverlayControls";
import { ImageControls } from "../components/viewer/ImageControls";
import { RegionVisibility } from "../components/viewer/RegionVisibility";
import { Tumor3DViewer } from "../components/viewer/Tumor3DViewer";
import { ViewerErrorBoundary } from "../components/common/ErrorBoundary";
import { VoiceAssistant } from "../components/voice/VoiceAssistant";

/** Default slice state when volume is unknown. */
function defaultSlices(): Record<PlaneId, SliceState> {
  return {
    axial: { index: 0, total: 1 },
    coronal: { index: 0, total: 1 },
    sagittal: { index: 0, total: 1 },
  };
}

/** Compute initial slice indices at the center of each plane's slicing axis. */
function computeSlices(
  volume: NiftiVolume,
  orientation: DisplayOrientation,
): Record<PlaneId, SliceState> {
  const center = (plane: PlaneId): SliceState => {
    const total = getSliceCount(volume, orientation.planes[plane].sliceAxis);
    return { index: Math.floor(total / 2), total };
  };
  return { axial: center("axial"), coronal: center("coronal"), sagittal: center("sagittal") };
}

function describeError(err: unknown): string {
  return err instanceof Error && err.message ? err.message : "unknown error";
}

export function ViewerPage() {
  const { caseId } = useParams<{ caseId: string }>();
  const [searchParams] = useSearchParams();
  const queryJobId = searchParams.get("job");
  const storedJobId =
    typeof window !== "undefined" && caseId
      ? window.sessionStorage?.getItem(`last_job_${caseId}`)
      : null;
  const effectiveJobId = queryJobId || storedJobId || null;

  const [state, setState] = useState<ViewerState>({
    status: "loading",
    errorMessage: null,
    modality: "flair",
    mriVolume: null,
    segVolume: null,
    slices: defaultSlices(),
    overlayVisible: true,
    overlayOpacity: 0.38,
    segmentationViewMode: "overlay",
    windows: defaultSequenceWindows(),
    regionVisibility: defaultRegionVisibility(),
    show3D: false,
  });

  const [loadingModality, setLoadingModality] = useState(false);
  const [activePlane, setActivePlane] = useState<PlaneId>("axial");
  const [caseData, setCaseData] = useState<CaseResponse | null>(null);
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [measurements, setMeasurements] = useState<Measurements | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationInfo | null>(null);
  // Every modality of this case parsed so far, shared by the 2D planes and the
  // 3D viewer (one copy per volume). Keyed by case so nothing survives a switch.
  const [volumeCache, setVolumeCache] = useState<{
    caseId: string | undefined;
    volumes: Partial<Record<Modality, NiftiVolume>>;
    failed: Partial<Record<Modality, boolean>>;
  }>({ caseId, volumes: {}, failed: {} });
  const caseVolumes = useMemo(
    () => (volumeCache.caseId === caseId ? volumeCache : { caseId, volumes: {}, failed: {} }),
    [volumeCache, caseId],
  );
  const volumeCacheRef = useRef(caseVolumes);
  volumeCacheRef.current = caseVolumes;
  const cacheVolume = useCallback(
    (forCase: string, modality: Modality, volume: NiftiVolume | null) => {
      setVolumeCache((prev) => {
        const base = prev.caseId === forCase ? prev : { caseId: forCase, volumes: {}, failed: {} };
        return volume
          ? { ...base, volumes: { ...base.volumes, [modality]: volume } }
          : { ...base, failed: { ...base.failed, [modality]: true } };
      });
    },
    [],
  );
  const [metadataLoading, setMetadataLoading] = useState(true);
  const [metadataError, setMetadataError] = useState<string | null>(null);
  const [provenance, setProvenance] = useState<ProvenanceAssessment>(
    effectiveJobId ? LOADING_RESULT : NO_RESULT,
  );

  // Load case metadata (modalities, upload time) and the latest job status
  useEffect(() => {
    if (!caseId) return;
    let cancelled = false;

    async function loadMetadata() {
      setMetadataLoading(true);
      try {
        const data = await fetchCase(caseId!);
        if (cancelled) return;
        setCaseData(data);
        setMetadataError(null);
      } catch {
        if (!cancelled) {
          setMetadataError("Case details are unavailable. The viewer still works.");
        }
      } finally {
        if (!cancelled) setMetadataLoading(false);
      }
    }

    loadMetadata();
    return () => { cancelled = true; };
  }, [caseId]);

  // Remember the job ID in sessionStorage for this case if present
  useEffect(() => {
    if (caseId && queryJobId) {
      try {
        sessionStorage.setItem(`last_job_${caseId}`, queryJobId);
      } catch {
        // Storage might be disabled
      }
    }
  }, [caseId, queryJobId]);

  // Job → result → provenance → segmentation, for exactly the job this viewer
  // was opened for. The segmentation is fetched from that result's own
  // (hash-verified) artifact and only when provenance is verified real or
  // explicitly synthetic. Everything is reset when the case or job changes so
  // a previous case's segmentation can never be shown under a new case.
  useEffect(() => {
    if (!caseId) return;
    let cancelled = false;
    setJob(null);
    setMeasurements(null);
    setEvaluation(null);
    setState((prev) => ({ ...prev, segVolume: null }));

    if (!effectiveJobId) {
      setProvenance(NO_RESULT);
      return;
    }
    setProvenance(LOADING_RESULT);
    const jobId = effectiveJobId;

    async function loadResult() {
      let jobData: JobStatusResponse;
      try {
        jobData = await fetchJob(jobId);
      } catch (err) {
        if (!cancelled) {
          setProvenance(invalidResult([`The inference job could not be loaded (${describeError(err)}).`]));
        }
        return;
      }
      if (cancelled) return;
      if (!jobData) {
        setProvenance(invalidResult(["The inference job could not be loaded."]));
        return;
      }
      setJob(jobData);

      const jobIssues = checkJob(jobData, caseId!, jobId);
      if (jobIssues.length > 0) {
        setProvenance(invalidResult(jobIssues));
        return;
      }

      let assessment: ProvenanceAssessment;
      try {
        const result = await fetchResult(jobData.result_id!);
        if (cancelled) return;
        assessment = assessResultProvenance(result, { caseId: caseId!, jobId });
        setMeasurements(result.measurements ?? null);
        setEvaluation(result.evaluation ?? null);
      } catch (err) {
        if (!cancelled) {
          setProvenance(invalidResult([`The inference result could not be loaded (${describeError(err)}).`]));
        }
        return;
      }
      setProvenance(assessment);
      if (!canDisplaySegmentation(assessment) || !assessment.resultId) return;

      try {
        const seg = await loadResultSegmentation(assessment.resultId);
        if (!cancelled) setState((prev) => ({ ...prev, segVolume: seg }));
      } catch (err) {
        if (!cancelled) {
          setProvenance({
            ...assessment,
            kind: "invalid",
            issues: [`The segmentation artifact could not be loaded (${describeError(err)}).`],
          });
        }
      }
    }

    loadResult();
    return () => { cancelled = true; };
  }, [caseId, effectiveJobId]);

  // Load MRI volume when modality changes
  useEffect(() => {
    if (!caseId) return;
    let cancelled = false;

    async function loadMRI() {
      setLoadingModality(true);
      // Drop the previous volume first: a new case (or modality) must never be
      // rendered with the last one's voxels while its own are loading.
      setState((prev) => ({ ...prev, status: "loading", mriVolume: null }));
      try {
        const volume = volumeCacheRef.current.caseId === caseId && volumeCacheRef.current.volumes[state.modality]
          ? volumeCacheRef.current.volumes[state.modality]!
          : await loadNiftiFromUrl(caseId!, state.modality);
        if (!cancelled) {
          cacheVolume(caseId!, state.modality, volume);
          const slices = computeSlices(volume, computeDisplayOrientation(volume.affine));
          setState((prev) => ({
            ...prev,
            status: "loaded",
            errorMessage: null,
            mriVolume: volume,
            slices,
          }));
        }
      } catch (err) {
        if (!cancelled) {
          setState((prev) => ({
            ...prev,
            status: "error",
            errorMessage:
              err instanceof Error ? err.message : "Failed to load MRI volume",
          }));
        }
      } finally {
        if (!cancelled) setLoadingModality(false);
      }
    }

    loadMRI();
    return () => { cancelled = true; };
  }, [caseId, state.modality, cacheVolume]);

  // The 3D viewer renders from any of the four modalities (and their fusion)
  // and previews all four, so load the rest of this case's MRI when it opens.
  useEffect(() => {
    if (!caseId || !state.show3D) return;
    let cancelled = false;
    for (const modality of MODALITIES) {
      const { volumes, failed } = volumeCacheRef.current;
      if (volumes[modality] || failed[modality] || modality === state.modality) continue;
      loadNiftiFromUrl(caseId, modality).then(
        (volume) => !cancelled && cacheVolume(caseId, modality, volume),
        () => !cancelled && cacheVolume(caseId, modality, null),
      );
    }
    return () => { cancelled = true; };
  }, [caseId, state.show3D, state.modality, cacheVolume]);

  const handleModalityChange = useCallback((modality: Modality) => {
    setState((prev) => ({ ...prev, modality, mriVolume: null }));
  }, []);

  const handleSliceChange = useCallback((plane: PlaneId, index: number) => {
    setState((prev) => ({
      ...prev,
      slices: {
        ...prev.slices,
        [plane]: { ...prev.slices[plane], index },
      },
    }));
  }, []);

  const handleToggleOverlay = useCallback(() => {
    setState((prev) => ({
      ...prev,
      overlayVisible: !prev.overlayVisible,
    }));
  }, []);

  const handleOpacityChange = useCallback((opacity: number) => {
    setState((prev) => ({ ...prev, overlayOpacity: opacity }));
  }, []);

  // Reader measurements are per-plane and are NOT saved with the result: they
  // are a reading aid, and persisting them would need a provenance design of
  // their own (whose measurement, on which study, at which slice).
  const [measurementTool, setMeasurementTool] = useState<MeasurementTool>("none");
  const [measurementPlane, setMeasurementPlane] = useState<PlaneId | null>(null);
  const [measurementPoints, setMeasurementPoints] = useState<MeasurementState["first"][]>([]);

  const [keyImages, setKeyImages] = useState<KeyImageResponse[]>([]);
  const [keyImageNote, setKeyImageNote] = useState<string | null>(null);
  const [savingKeyImage, setSavingKeyImage] = useState(false);
  const [deletingKeyImage, setDeletingKeyImage] = useState<string | null>(null);
  const [savedMeasurements, setSavedMeasurements] = useState<ReaderMeasurementResponse[]>([]);
  const [unitsNote, setUnitsNote] = useState<string | null>(null);
  const [savingMeasurement, setSavingMeasurement] = useState(false);
  const [deletingMeasurement, setDeletingMeasurement] = useState<string | null>(null);

  const loadMeasurements = useCallback(async () => {
    if (!caseId) return;
    try {
      const body = await fetchMeasurementsForCase(caseId);
      setSavedMeasurements(body.measurements);
      setUnitsNote(body.intensity_units_note);
    } catch {
      // A failed load must not take the viewer down with it; the measuring
      // tools keep working and the list simply stays empty.
      setSavedMeasurements([]);
    }
  }, [caseId]);

  const loadKeyImages = useCallback(async () => {
    if (!caseId) return;
    try {
      const body = await fetchKeyImages(caseId);
      setKeyImages(body.key_images);
      setKeyImageNote(body.storage_note);
    } catch {
      // A failed load must not take the viewer down with it.
      setKeyImages([]);
    }
  }, [caseId]);

  useEffect(() => {
    void loadMeasurements();
    void loadKeyImages();
  }, [loadMeasurements, loadKeyImages]);

  const clearMeasurement = useCallback(() => {
    setMeasurementPoints([]);
    setMeasurementPlane(null);
  }, []);

  const handleMeasurementTool = useCallback(
    (tool: MeasurementTool) => {
      setMeasurementTool(tool);
      clearMeasurement();
    },
    [clearMeasurement],
  );

  const handleMeasurementPoint = useCallback(
    (plane: PlaneId, xFraction: number, yFraction: number) => {
      setMeasurementPlane((current) => {
        // Starting on a different plane abandons the previous measurement:
        // two points on different planes are not a distance.
        if (current !== null && current !== plane) {
          setMeasurementPoints([{ xFraction, yFraction }]);
          return plane;
        }
        setMeasurementPoints((points) =>
          points.length >= 2 ? [{ xFraction, yFraction }] : [...points, { xFraction, yFraction }],
        );
        return plane;
      });
    },
    [],
  );

  const handleSaveKeyImage = useCallback(
    async (caption: string) => {
      if (!caseId) return;
      setSavingKeyImage(true);
      try {
        const saved = state.windows[state.modality];
        await saveKeyImage(caseId, {
          modality: state.modality,
          plane: activePlane,
          slice_index: state.slices[activePlane].index,
          // Display-only, but part of what the reader was looking at. The
          // percentile pair goes with them: without it the restored view is a
          // different picture of the same slice.
          brightness: saved.brightness,
          contrast: saved.contrast,
          window_p_low: saved.pLow,
          window_p_high: saved.pHigh,
          overlay_visible: state.overlayVisible,
          caption: caption || null,
        });
        await loadKeyImages();
      } finally {
        setSavingKeyImage(false);
      }
    },
    [caseId, state.modality, state.slices, state.windows, state.overlayVisible, activePlane, loadKeyImages],
  );

  const handleRestoreKeyImage = useCallback(
    (keyImage: KeyImageResponse) => {
      // Restores the whole view, window included: a key image is the view, not
      // just its slice.
      setActivePlane(keyImage.plane as PlaneId);
      const restored = keyImage.modality as Modality;
      setState((prev) => ({
        ...prev,
        modality: restored,
        // The window is restored onto the key image's OWN sequence, not the
        // one on screen: a saved T1ce view must not re-window FLAIR on its way
        // back. A key image written before the percentile pair was recorded
        // restores at the default rather than at whatever is on screen.
        windows: {
          ...prev.windows,
          [restored]: restoredWindow({
            brightness: keyImage.brightness,
            contrast: keyImage.contrast,
            pLow: keyImage.window_p_low,
            pHigh: keyImage.window_p_high,
          }),
        },
        overlayVisible: keyImage.overlay_visible,
        slices: {
          ...prev.slices,
          [keyImage.plane]: {
            ...prev.slices[keyImage.plane as PlaneId],
            index: Math.min(
              keyImage.slice_index,
              Math.max(0, prev.slices[keyImage.plane as PlaneId].total - 1),
            ),
          },
        },
      }));
    },
    [],
  );

  const handleDeleteKeyImage = useCallback(
    async (keyImageId: string) => {
      setDeletingKeyImage(keyImageId);
      try {
        await deleteKeyImage(keyImageId);
        await loadKeyImages();
      } finally {
        setDeletingKeyImage(null);
      }
    },
    [loadKeyImages],
  );

  const handleViewModeChange = useCallback((segmentationViewMode: SegmentationViewMode) => {
    setState((prev) => ({ ...prev, segmentationViewMode }));
  }, []);

  /**
   * Patch the window of the sequence on screen, leaving the other three alone.
   *
   * Scoped to `prev.modality` rather than taking a modality argument: the
   * controls act on what the reader is looking at, and reading the modality
   * from the same state update that writes the window means the two cannot
   * disagree if a sequence switch is in flight.
   */
  const handleWindowChange = useCallback((change: Partial<SequenceWindow>) => {
    setState((prev) => ({
      ...prev,
      windows: {
        ...prev.windows,
        [prev.modality]: { ...prev.windows[prev.modality], ...change },
      },
    }));
  }, []);

  const handleToggleRegion = useCallback((label: number) => {
    setState((prev) => ({
      ...prev,
      regionVisibility: {
        ...prev.regionVisibility,
        [label]: !prev.regionVisibility[label],
      },
    }));
  }, []);

  const handleShowAll = useCallback(() => {
    setState((prev) => ({
      ...prev,
      regionVisibility: defaultRegionVisibility(),
    }));
  }, []);

  const handleHideAll = useCallback(() => {
    setState((prev) => ({
      ...prev,
      regionVisibility: { 1: false, 2: false, 4: false },
    }));
  }, []);

  const handleToggle3D = useCallback(() => {
    setState((prev) => ({ ...prev, show3D: !prev.show3D }));
  }, []);

  const handleShow3DChange = useCallback((show3D: boolean) => {
    setState((prev) => (prev.show3D === show3D ? prev : { ...prev, show3D }));
  }, []);

  // Showing the segmentation on request also restores the region toggles if
  // every region was hidden, otherwise "show" would display nothing.
  const handleOverlayVisibleChange = useCallback((visible: boolean) => {
    setState((prev) => ({
      ...prev,
      overlayVisible: visible,
      regionVisibility:
        visible && !Object.values(prev.regionVisibility).some(Boolean)
          ? defaultRegionVisibility()
          : prev.regionVisibility,
    }));
  }, []);

  // KeyJ / KeyL step through the active plane; KeyI / KeyK cycle planes.
  useSliceKeyboard({
    activePlane,
    slices: state.slices,
    onSliceChange: handleSliceChange,
    onActivePlaneChange: setActivePlane,
    enabled: state.mriVolume !== null,
  });

  // Display layout of the three planes, derived from the MRI affine (not an
  // assumed RAS layout). The segmentation shares the MRI's grid and affine.
  const orientation = useMemo<DisplayOrientation>(
    () => (state.mriVolume ? computeDisplayOrientation(state.mriVolume.affine) : RAW_ORIENTATION),
    [state.mriVolume],
  );


  const handleSaveMeasurement = useCallback(
    async (label: string) => {
      if (!caseId || !measurementPlane || !state.mriVolume || measurementPoints.length !== 2) {
        return;
      }
      const [first, second] = measurementPoints as [
        { xFraction: number; yFraction: number },
        { xFraction: number; yFraction: number },
      ];
      const geometry = orientation.planes[measurementPlane];
      const sliceIndex = state.slices[measurementPlane].index;

      const distance =
        measurementTool === "distance"
          ? measureDistance(first, second, state.mriVolume, geometry)
          : null;
      const region =
        measurementTool === "region"
          ? measureRegion(first, second, state.mriVolume, geometry, sliceIndex)
          : null;

      setSavingMeasurement(true);
      try {
        await saveMeasurement(caseId, {
          tool: measurementTool === "distance" ? "distance" : "region",
          plane: measurementPlane,
          slice_index: sliceIndex,
          // Part of the measurement: intensity statistics are of this sequence.
          modality: state.modality,
          x1: first.xFraction,
          y1: first.yFraction,
          x2: second.xFraction,
          y2: second.yFraction,
          millimetres: distance?.millimetres ?? null,
          area_mm2: region?.areaMm2 ?? null,
          voxel_count: region?.voxelCount ?? null,
          mean_intensity: region?.mean ?? null,
          sd_intensity: region?.standardDeviation ?? null,
          min_intensity: region?.min ?? null,
          max_intensity: region?.max ?? null,
          label: label || null,
        });
        clearMeasurement();
        await loadMeasurements();
      } finally {
        setSavingMeasurement(false);
      }
    },
    [
      caseId,
      measurementPlane,
      measurementPoints,
      measurementTool,
      orientation,
      state.mriVolume,
      state.modality,
      state.slices,
      clearMeasurement,
      loadMeasurements,
    ],
  );

  const handleDeleteMeasurement = useCallback(
    async (measurementId: string) => {
      setDeletingMeasurement(measurementId);
      try {
        await deleteMeasurement(measurementId);
        await loadMeasurements();
      } finally {
        setDeletingMeasurement(null);
      }
    },
    [loadMeasurements],
  );

  // Belt and braces: even if a segmentation were in state, it is only handed
  // to the 2D and 3D views while provenance permits displaying it.
  const displayedSegVolume = canDisplaySegmentation(provenance) ? state.segVolume : null;

  /**
   * Crosshair synchronization: clicking on one plane updates the other two
   * planes' slice indices. The click is in displayed-image coordinates, so it
   * is mapped back through the same flips used to render the plane.
   */
  const handleCrosshairClick = useCallback(
    (plane: PlaneId, xFrac: number, yFrac: number) => {
      if (!state.mriVolume) return;
      setActivePlane(plane);
      const updates = crosshairClickToSlices(plane, xFrac, yFrac, state.mriVolume.shape, orientation);

      setState((prev) => {
        const newSlices = { ...prev.slices };
        for (const [target, index] of Object.entries(updates) as [PlaneId, number][]) {
          newSlices[target] = { ...newSlices[target], index };
        }
        return { ...prev, slices: newSlices };
      });
    },
    [state.mriVolume, orientation],
  );

  const assistantController = useViewerController({
    caseId: caseId ?? "",
    jobId: effectiveJobId,
    state,
    activePlane,
    provenance,
    job,
    measurements,
    onModalityChange: handleModalityChange,
    onSliceChange: handleSliceChange,
    onActivePlaneChange: setActivePlane,
    onShow3DChange: handleShow3DChange,
    onOverlayVisibleChange: handleOverlayVisibleChange,
  });

  if (!caseId) {
    return (
      <div className="mx-auto max-w-2xl px-4 py-20 text-center">
        <h1 className="font-display text-2xl text-ink-950">No case selected yet</h1>
        <p className="mt-2 text-sm text-ink-500">
          Upload a four-modality BraTS case to generate a segmentation you can
          review here.
        </p>
        <Link
          to="/app/upload"
          className="mt-6 inline-flex items-center gap-2 rounded-lg bg-accent-700 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-accent-600"
        >
          Go to upload
        </Link>
      </div>
    );
  }

  return (
    <ViewerErrorBoundary>
      <div className="viewer-page-root flex min-h-screen flex-col bg-paper-50">
        <ViewerToolbar
          caseId={caseId}
          jobId={effectiveJobId || job?.job_id}
          provenanceKind={provenance.kind}
        />

        <div className="mx-auto w-full max-w-7xl space-y-6 px-4 py-6">
          {/* Navigation / Back link */}
          <div className="flex items-center justify-between">
            {(effectiveJobId || job?.job_id) ? (
              <Link
                to={`/app/cases/${caseId}/jobs/${effectiveJobId || job?.job_id}`}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-accent-700 transition-colors hover:text-accent-600"
              >
                <ArrowLeft className="h-4 w-4" />
                Back to inference results
              </Link>
            ) : (
              <Link
                to="/app"
                className="inline-flex items-center gap-1.5 text-sm font-medium text-accent-700 transition-colors hover:text-accent-600"
              >
                <ArrowLeft className="h-4 w-4" />
                Back to home
              </Link>
            )}

            {(effectiveJobId || job?.job_id) && (
              <Link
                to={`/app/cases/${caseId}/jobs/${effectiveJobId || job?.job_id}/report`}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-ink-500 transition-colors hover:text-ink-900"
              >
                <FileText className="h-4 w-4" />
                View full report
              </Link>
            )}
          </div>

          {/* What the displayed segmentation is, from verified provenance */}
          <ViewerDisclaimer provenance={provenance} />

          {state.mriVolume && !orientation.derivedFromAffine && (
            <p className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-800" role="status">
              Anatomical orientation could not be derived from this volume&apos;s affine;
              slices are shown in raw voxel order without orientation labels.
            </p>
          )}

          {/* Case metadata */}
          <CaseMetadataPanel
            caseId={caseId}
            caseData={caseData}
            job={job}
            loading={metadataLoading}
            error={metadataError}
          />

          {/* Controls row: modality + overlay */}
          <div className="grid gap-6 rounded-lg border border-slate-200 bg-white p-4 md:grid-cols-2 xl:grid-cols-3">
            <ModalitySelector
              value={state.modality}
              onChange={handleModalityChange}
              disabled={loadingModality}
            />
            <OverlayControls
              overlayVisible={state.overlayVisible}
              onToggleOverlay={handleToggleOverlay}
              overlayOpacity={state.overlayOpacity}
              onOpacityChange={handleOpacityChange}
              viewMode={state.segmentationViewMode}
              onViewModeChange={handleViewModeChange}
            />
            <ImageControls
              modality={state.modality}
              displayWindow={state.windows[state.modality]}
              onWindowChange={handleWindowChange}
            />
          </div>

          {/* Error state */}
          {state.status === "error" && state.errorMessage && (
            <div className="flex items-center gap-3 rounded-lg border border-red-200 bg-red-50 p-4">
              <AlertTriangle className="h-5 w-5 flex-shrink-0 text-red-500" />
              <div>
                <p className="text-sm font-medium text-red-800">
                  Failed to load viewer
                </p>
                <p className="text-xs text-red-600">{state.errorMessage}</p>
              </div>
            </div>
          )}

          {/* Loading state */}
          {state.status === "loading" && !state.mriVolume && (
            <div className="flex flex-col items-center justify-center py-20">
              <Loader2 className="h-8 w-8 animate-spin text-accent-600" />
              <p className="mt-3 text-sm text-ink-500">Loading MRI volumes…</p>
            </div>
          )}

          {/* Three planes */}
          {state.mriVolume && (
            <>
              {/* Legend and class toggles use the same centralized colors as the canvas. */}
              <div className="rounded-lg border border-slate-200 bg-white p-4">
                <RegionVisibility
                  visibility={state.regionVisibility}
                  onToggle={handleToggleRegion}
                  onShowAll={handleShowAll}
                  onHideAll={handleHideAll}
                />
              </div>

              <div className="grid gap-4 md:grid-cols-3">
                {(["axial", "coronal", "sagittal"] as PlaneId[]).map((plane) => (
                  <PlaneView
                    key={plane}
                    plane={plane}
                    active={plane === activePlane}
                    onActivate={setActivePlane}
                    mriVolume={state.mriVolume}
                    segVolume={displayedSegVolume}
                    sliceIndex={state.slices[plane].index}
                    totalSlices={state.slices[plane].total}
                    loading={loadingModality}
                    error={null}
                    overlayVisible={state.overlayVisible}
                    overlayOpacity={state.overlayOpacity}
                    regionVisibility={state.regionVisibility}
                    viewMode={state.segmentationViewMode}
                    displayWindow={state.windows[state.modality]}
                    crosshair={getPlaneCrosshair(plane, state.slices, state.mriVolume!.shape, orientation)}
                    geometry={orientation.planes[plane]}
                    onCrosshairClick={handleCrosshairClick}
                    onSliceChange={handleSliceChange}
                    measurement={{
                      tool:
                        measurementPlane === null || measurementPlane === plane
                          ? measurementTool
                          : "none",
                      first: measurementPlane === plane ? (measurementPoints[0] ?? null) : null,
                      second: measurementPlane === plane ? (measurementPoints[1] ?? null) : null,
                    }}
                    measurementDistance={
                      measurementPlane === plane &&
                      measurementTool === "distance" &&
                      measurementPoints.length === 2 &&
                      state.mriVolume
                        ? measureDistance(
                            measurementPoints[0]!,
                            measurementPoints[1]!,
                            state.mriVolume,
                            orientation.planes[plane],
                          )
                        : null
                    }
                    measurementRegion={
                      measurementPlane === plane &&
                      measurementTool === "region" &&
                      measurementPoints.length === 2 &&
                      state.mriVolume
                        ? measureRegion(
                            measurementPoints[0]!,
                            measurementPoints[1]!,
                            state.mriVolume,
                            orientation.planes[plane],
                            state.slices[plane].index,
                          )
                        : null
                    }
                    onMeasurementPoint={
                      measurementTool === "none" ? undefined : handleMeasurementPoint
                    }
                  />
                ))}
              </div>

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <MeasurementControls
                tool={measurementTool}
                onToolChange={handleMeasurementTool}
                onClear={clearMeasurement}
                hasMeasurement={measurementPoints.length > 0}
                canSave={measurementTool !== "none" && measurementPoints.length === 2}
                saving={savingMeasurement}
                onSave={(label) => void handleSaveMeasurement(label)}
              />
              <div className="mt-3 border-t border-slate-100 pt-3">
                <KeyImages
                  keyImages={keyImages}
                  storageNote={keyImageNote}
                  saving={savingKeyImage}
                  busyId={deletingKeyImage}
                  onSave={(caption) => void handleSaveKeyImage(caption)}
                  onRestore={handleRestoreKeyImage}
                  onDelete={(id) => void handleDeleteKeyImage(id)}
                />
              </div>

              <div className="mt-3 border-t border-slate-100 pt-3">
                <SavedMeasurements
                  measurements={savedMeasurements}
                  unitsNote={unitsNote}
                  busyId={deletingMeasurement}
                  onDelete={(id) => void handleDeleteMeasurement(id)}
                />
              </div>
            </div>

            {/* Slice controls */}
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <SliceControls
                slices={state.slices}
                onSliceChange={handleSliceChange}
                activePlane={activePlane}
                onActivePlaneChange={setActivePlane}
              />
            </div>

            {/* 3D viewer toggle */}
            <div className="flex justify-center">
              <button
                onClick={handleToggle3D}
                className="inline-flex items-center gap-2 rounded-lg border border-accent-700 bg-accent-700 px-6 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-accent-600"
                aria-label={state.show3D ? "Close 3D viewer" : "Open 3D viewer"}
              >
                <Box className="h-4 w-4" />
                {state.show3D ? "Close 3D View" : "Open 3D View"}
              </button>
            </div>

            {/* 3D Viewer */}
            {state.show3D && (
              <div data-viewer-3d>
              <Tumor3DViewer
                caseId={caseId}
                segVolume={displayedSegVolume}
                mriVolume={state.mriVolume}
                modalityVolumes={caseVolumes.volumes}
                failedModalities={caseVolumes.failed}
                segmentationKind={provenance.kind}
                evaluation={displayedSegVolume ? evaluation : null}
                slices={state.slices}
                orientation={orientation}
                onSliceChange={handleSliceChange}
                loading={provenance.kind === "loading" && displayedSegVolume === null}
                error={
                  displayedSegVolume !== null || provenance.kind === "loading"
                    ? null
                    : provenance.kind === "none"
                      ? "No inference result selected. Open the viewer from a result to see its tumor segmentation."
                      : provenance.kind === "invalid"
                        ? "Segmentation withheld: this result's provenance could not be verified."
                        : "No segmentation available for 3D visualization."
                }
                onClose={handleToggle3D}
                modality={state.modality}
              />
              </div>
            )}
          </>
        )}
      </div>
      <VoiceAssistant controller={assistantController} />
    </div>
    </ViewerErrorBoundary>
  );
}