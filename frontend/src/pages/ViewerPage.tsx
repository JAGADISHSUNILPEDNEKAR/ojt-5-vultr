import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useParams, Link, useSearchParams } from "react-router-dom";
import { ArrowLeft, Box, Eye, EyeOff, Loader2, AlertTriangle, FileText } from "lucide-react";

import type {
  Modality,
  NiftiVolume,
  PlaneId,
  SegmentationViewMode,
  SequenceWindow,
  SliceState,
  ViewerLayout,
  ViewerState,
} from "../types/viewer";
import {
  defaultPaneOverlay,
  defaultRegionVisibility,
  defaultSequenceWindows,
  GRID_SEQUENCES,
  MODALITY_LABEL,
  MODALITIES,
  restoredWindow,
} from "../types/viewer";
import { loadNiftiFromUrl, loadReferenceNifti, loadResultSegmentation } from "../lib/nifti";
import { fetchCase, fetchJob, fetchReferenceVolume, fetchResult } from "../lib/api";
import type {
  CaseResponse,
  EvaluationInfo,
  JobStatusResponse,
  Measurements,
  ReferenceVolumeView,
  ResearchDemoInfo,
} from "../types/api";
import { ApiError } from "../types/api";
import {
  computeDisplayOrientation,
  crosshairClickToSlices,
  getPlaneCrosshair,
  getSliceCount,
  getVolumeAlignmentIssue,
  getVolumeGridIssue,
  RAW_ORIENTATION,
  type DisplayOrientation,
} from "../lib/sliceExtraction";
import {
  REFERENCE_INTENSITY_TITLE,
  REFERENCE_INTENSITY_UNIT,
  REFERENCE_SEQUENCE_DISCLAIMER,
  gridMeasurementAvailable,
  gridPaneContour,
  referenceDisplayBlock,
  referencePaneLabel,
  referenceWindowFor,
  sequencePaneKind,
} from "../lib/referenceSequence";
import {
  assessResultProvenance,
  canDisplaySegmentation,
  checkJob,
  invalidResult,
  LOADING_RESULT,
  NO_RESULT,
  type ProvenanceAssessment,
} from "../lib/provenance";
import type { TransformState, ZoomPanLink } from "../hooks/useCanvasZoomPan";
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
import { SliceCaptures } from "../components/viewer/SliceCaptures";
import type { MeasurementState, MeasurementTool } from "../components/viewer/MeasurementOverlay";
import { measureDistance, measureRegion } from "../lib/measurement";
import {
  deleteKeyImage,
  deleteMeasurement,
  deleteSliceCapture,
  downloadSliceCapture,
  fetchKeyImages,
  fetchMeasurementsForCase,
  fetchSliceCaptureImage,
  fetchSliceCaptures,
  saveKeyImage,
  saveMeasurement,
  uploadSliceCapture,
} from "../lib/api";
import type {
  KeyImageResponse,
  ReaderMeasurementResponse,
  SliceCaptureResponse,
} from "../types/api";
import {
  capturableVerdict,
  captureSlice,
  captureView,
} from "../lib/sliceCapture";
import { SliceControls } from "../components/viewer/SliceControls";
import { OverlayControls } from "../components/viewer/OverlayControls";
import { ImageControls } from "../components/viewer/ImageControls";
import { LayoutControls } from "../components/viewer/LayoutControls";
import { ReferenceSequencePanel } from "../components/viewer/ReferenceSequencePanel";
import { RegionVisibility } from "../components/viewer/RegionVisibility";
import { Tumor3DViewer } from "../components/viewer/Tumor3DViewer";
import { ContourEditor } from "../components/viewer/ContourEditor";
import type { ContourPaintProps } from "../components/viewer/PlaneView";
import { ViewerErrorBoundary } from "../components/common/ErrorBoundary";
import { VoiceAssistant } from "../components/voice/VoiceAssistant";
import { brushUnitForVolume, useContourEditing } from "../hooks/useContourEditing";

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
    layout: "planes",
    overlayVisible: true,
    paneOverlay: defaultPaneOverlay(),
    overlayOpacity: 0.38,
    segmentationViewMode: "overlay",
    windows: defaultSequenceWindows(),
    regionVisibility: defaultRegionVisibility(),
    show3D: false,
  });

  const [loadingModality, setLoadingModality] = useState(false);
  const [activePlane, setActivePlane] = useState<PlaneId>("axial");
  /**
   * One zoom/pan transform for every pane of the multi-sequence grid.
   *
   * Held here rather than in each pane because the panes must move together:
   * four sequences of the same slice are only comparable if they are showing
   * the same part of it. The three-plane layout deliberately does NOT share
   * one — those panes show different geometry, and locking their pans together
   * would be meaningless.
   */
  const [gridTransform, setGridTransform] = useState<TransformState>({
    scale: 1,
    offset: { x: 0, y: 0 },
  });
  const gridZoomPanLink = useMemo<ZoomPanLink>(
    () => ({
      transform: gridTransform,
      // Updater form, so two panes reacting to one gesture cannot clobber
      // each other.
      setTransform: (update) => setGridTransform((previous) => update(previous)),
    }),
    [gridTransform],
  );
  const [caseData, setCaseData] = useState<CaseResponse | null>(null);
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [measurements, setMeasurements] = useState<Measurements | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationInfo | null>(null);
  const [correctionAvailable, setCorrectionAvailable] = useState(false);
  const [modelSegmentationSha, setModelSegmentationSha] = useState<string | null>(null);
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
  const [referenceView, setReferenceView] = useState<ReferenceVolumeView | null>(null);
  const [referenceError, setReferenceError] = useState<string | null>(null);
  /** Which primary slot the reader has temporarily given to the reference volume. */
  const [replacedModality, setReplacedModality] = useState<Modality | null>(null);
  const [referenceWindows, setReferenceWindows] = useState<Record<string, SequenceWindow>>({});
  const [referenceVolume, setReferenceVolume] = useState<NiftiVolume | null>(null);
  const [referenceVolumeLoading, setReferenceVolumeLoading] = useState(false);
  const [referenceVolumeError, setReferenceVolumeError] = useState<string | null>(null);
  const [provenance, setProvenance] = useState<ProvenanceAssessment>(
    effectiveJobId ? LOADING_RESULT : NO_RESULT,
  );
  // ED-15: a DICOM-derived research-demonstration result carries its own label.
  const [researchDemo, setResearchDemo] = useState<ResearchDemoInfo | null>(null);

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

  // The reference volume is a separate study asset. Loading it does not load
  // a modality and does not start inference. A failed lookup is shown in the
  // reference panel; the four sequences still open.
  useEffect(() => {
    if (!caseId) return;
    let cancelled = false;
    setReferenceView(null);
    setReferenceError(null);
    setReplacedModality(null);
    setReferenceVolume(null);
    setReferenceVolumeError(null);

    fetchReferenceVolume(caseId).then(
      (view) => {
        if (cancelled) return;
        setReferenceView(view);
        setReferenceError(null);
      },
      (err) => {
        if (cancelled) return;
        setReferenceView(null);
        setReferenceError(
          err instanceof ApiError ? err.message : "The reference volume could not be loaded.",
        );
      },
    );
    return () => {
      cancelled = true;
    };
  }, [caseId]);

  // Parse the reference NIfTI only after the reader asks to see it, and only
  // when the stored header already matches the study. An incompatible volume
  // is never fetched into a pane.
  useEffect(() => {
    const record = referenceView?.volume;
    if (!caseId || !replacedModality || !record?.geometry_compatible) {
      setReferenceVolume(null);
      setReferenceVolumeLoading(false);
      setReferenceVolumeError(null);
      return;
    }
    let cancelled = false;
    setReferenceVolume(null);
    setReferenceVolumeLoading(true);
    setReferenceVolumeError(null);
    loadReferenceNifti(caseId).then(
      (volume) => {
        if (cancelled) return;
        setReferenceVolume(volume);
        setReferenceVolumeLoading(false);
      },
      (err) => {
        if (cancelled) return;
        setReferenceVolume(null);
        setReferenceVolumeLoading(false);
        setReferenceVolumeError(
          err instanceof Error && err.message
            ? err.message
            : "The reference volume could not be read.",
        );
      },
    );
    return () => {
      cancelled = true;
    };
  }, [
    caseId,
    replacedModality,
    referenceView?.volume?.reference_id,
    referenceView?.volume?.geometry_compatible,
  ]);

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
    setCorrectionAvailable(false);
    setModelSegmentationSha(null);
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
        setCorrectionAvailable(Boolean(result.correction?.available));
        setModelSegmentationSha(result.provenance?.segmentation_sha256 ?? null);
        setResearchDemo(result.research_demo ?? null);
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
  // and previews all four; the multi-sequence grid shows all four at once.
  // Either one needs the rest of this case's MRI, so load it on demand.
  //
  // §3.1 of target.md is why the grid was an M and not an L: the cache, the
  // parsing and the affine handling were already here for the 3D view, and a
  // grid pane reads the same `volumeCacheRef` the 3D view does.
  useEffect(() => {
    if (!caseId || (!state.show3D && state.layout !== "sequences")) return;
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
  }, [caseId, state.show3D, state.layout, state.modality, cacheVolume]);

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

  const handleLayoutChange = useCallback((layout: ViewerLayout) => {
    // The shared pan is reset on the way in: a zoom left over from a previous
    // visit would put every pane somewhere the reader did not choose.
    // Leaving the grid also puts the four sequences back. A reference pane
    // belongs to that grid and does not follow the reader into 3 planes.
    setGridTransform({ scale: 1, offset: { x: 0, y: 0 } });
    if (layout !== "sequences") setReplacedModality(null);
    setState((prev) => ({ ...prev, layout }));
  }, []);

  const handleShowReference = useCallback((modality: Modality) => {
    setGridTransform({ scale: 1, offset: { x: 0, y: 0 } });
    setReplacedModality(modality);
    setState((prev) => ({ ...prev, layout: "sequences" }));
  }, []);

  const handleReturnToSequences = useCallback(() => {
    setGridTransform({ scale: 1, offset: { x: 0, y: 0 } });
    setReplacedModality(null);
  }, []);

  const handleReferenceWindow = useCallback(
    (referenceId: string, change: Partial<SequenceWindow>) => {
      setReferenceWindows((prev) => ({
        ...prev,
        [referenceId]: { ...referenceWindowFor(prev, referenceId), ...change },
      }));
    },
    [],
  );

  const handleTogglePaneOverlay = useCallback((modality: Modality) => {
    setState((prev) => ({
      ...prev,
      paneOverlay: { ...prev.paneOverlay, [modality]: !prev.paneOverlay[modality] },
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

  // Measurement is unavailable in the four-sequence layout, so a half-placed
  // mark is dropped on the way in rather than waiting to reappear on return,
  // where it would be a point the reader no longer remembers placing.
  useEffect(() => {
    if (state.layout !== "planes") {
      setMeasurementTool("none");
      clearMeasurement();
    }
  }, [state.layout, clearMeasurement]);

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

  // ── Captured slice images ──────────────────────────────────────────────────
  //
  // Attached to the result rather than the case, unlike key images and reader
  // measurements: the overlay pixels in a capture are one job's output, and
  // the provenance stamped beside them is that job's.

  const [captures, setCaptures] = useState<SliceCaptureResponse[]>([]);
  const [captureNote, setCaptureNote] = useState<string | null>(null);
  const [captureStorageNote, setCaptureStorageNote] = useState<string | null>(null);
  /** `plane:modality` of the pane being captured, so only its button spins. */
  const [capturing, setCapturing] = useState<string | null>(null);
  const [captureError, setCaptureError] = useState<string | null>(null);
  const [deletingCapture, setDeletingCapture] = useState<string | null>(null);

  const captureResultId = provenance.resultId;

  const loadCaptures = useCallback(async () => {
    if (!captureResultId) {
      setCaptures([]);
      return;
    }
    try {
      const body = await fetchSliceCaptures(captureResultId);
      setCaptures(body.captures);
      // Both notes come from the server's own constants, so what the reader is
      // told a capture is cannot drift from what the server stores.
      setCaptureNote(body.capture_note);
      setCaptureStorageNote(body.storage_note);
    } catch {
      // A failed load must not take the viewer down with it.
      setCaptures([]);
    }
  }, [captureResultId]);

  useEffect(() => {
    void loadCaptures();
  }, [loadCaptures]);

  /**
   * Store the canvas of one pane as a PNG, with the view it was drawn at.
   *
   * `overlayDrawn` comes from the call site because the two layouts answer it
   * differently — the grid has a per-pane toggle — and because it means
   * "overlay pixels are in this canvas", not "the overlay toggle is on". A
   * withheld segmentation leaves the toggle untouched and the canvas without
   * overlay pixels, and the stored view must describe the canvas.
   */
  const handleCapture = useCallback(
    async (
      canvas: HTMLCanvasElement,
      target: {
        plane: PlaneId;
        modality: Modality;
        sliceIndex: number;
        overlayDrawn: boolean;
      },
    ) => {
      const verdict = capturableVerdict(provenance.kind);
      if (!captureResultId || !verdict) {
        setCaptureError(
          "A capture attaches to an inference result, because the provenance of " +
            "what is on screen is stored with it. Open the viewer from a result " +
            "to capture a slice.",
        );
        return;
      }
      const key = `${target.plane}:${target.modality}`;
      setCapturing(key);
      setCaptureError(null);
      try {
        const prepared = await captureSlice(
          canvas,
          captureView({
            modality: target.modality,
            plane: target.plane,
            sliceIndex: target.sliceIndex,
            window: state.windows[target.modality],
            overlayDrawn: target.overlayDrawn,
            overlayOpacity: state.overlayOpacity,
            viewMode: state.segmentationViewMode,
            regionVisibility: state.regionVisibility,
            verdict,
          }),
        );
        if (!prepared.ok) {
          setCaptureError(prepared.reason);
          return;
        }
        await uploadSliceCapture(captureResultId, prepared.blob, prepared.view);
        await loadCaptures();
      } catch (err) {
        // Including the server's own refusals — a stale verdict in particular,
        // which the reader resolves by reloading, so they must be told.
        setCaptureError(describeError(err));
      } finally {
        setCapturing(null);
      }
    },
    [
      captureResultId,
      provenance.kind,
      state.windows,
      state.overlayOpacity,
      state.segmentationViewMode,
      state.regionVisibility,
      loadCaptures,
    ],
  );

  const handleDeleteCapture = useCallback(
    async (captureId: string) => {
      if (!captureResultId) return;
      setDeletingCapture(captureId);
      try {
        await deleteSliceCapture(captureResultId, captureId);
        await loadCaptures();
      } catch (err) {
        setCaptureError(describeError(err));
      } finally {
        setDeletingCapture(null);
      }
    },
    [captureResultId, loadCaptures],
  );

  const handleDownloadCapture = useCallback(
    async (captureId: string) => {
      if (!captureResultId) return;
      try {
        await downloadSliceCapture(captureResultId, captureId);
      } catch (err) {
        setCaptureError(describeError(err));
      }
    },
    [captureResultId],
  );

  const loadCaptureImage = useCallback(
    (captureId: string) => fetchSliceCaptureImage(captureResultId!, captureId),
    [captureResultId],
  );

  /**
   * Why a capture cannot be taken, when it cannot.
   *
   * The third branch is deliberate: without the server's statement of what a
   * captured image is, capturing is off. §7.4 ships *with* the feature, so a
   * reader is never invited to store a picture of imaging data before being
   * told that it is a picture at one display setting and not the data.
   */
  const captureUnavailableReason = useMemo(() => {
    if (captureResultId && capturableVerdict(provenance.kind) && captureNote) {
      return null;
    }
    if (provenance.kind === "loading") {
      return (
        "Waiting for this result's provenance. A capture records the verdict " +
        "that was on screen, so none can be taken until it is known."
      );
    }
    if (!captureResultId || !capturableVerdict(provenance.kind)) {
      return (
        "A capture attaches to an inference result. Open the viewer from a " +
        "result to capture a slice with its provenance."
      );
    }
    return (
      "Captured images are unavailable: what a capture is could not be read " +
      "from the server, and an image is never stored without the statement " +
      "that goes with it."
    );
  }, [captureResultId, provenance.kind, captureNote]);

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

  /**
   * One descriptor per pane of the multi-sequence grid.
   *
   * Every pane resolves to exactly one of four states, and none of them is a
   * blank canvas: a volume to draw, a load in progress, a sequence that is not
   * part of this case, or a sequence that could not be loaded. The last two
   * carry their reason, because in a grid of four a black pane is
   * indistinguishable from a sequence with nothing in it.
   *
   * The panes share `orientation`, which is derived from the displayed
   * sequence's affine. That is sound rather than convenient: the upload path
   * refuses a case whose modalities differ in shape, spacing or affine
   * (`validation/nifti.py: assert_spatially_compatible`), so the four volumes
   * of a ready case are on one voxel grid and one slice index means the same
   * thing in all of them. A volume that somehow disagrees anyway is reported
   * and withheld — this application resamples nothing.
   */
  const gridPanes = useMemo(() => {
    const present = caseData?.modalities_present ?? null;
    const primary = state.mriVolume;
    const record = referenceView?.volume ?? null;
    return GRID_SEQUENCES.map((modality) => {
      if (sequencePaneKind(modality, replacedModality, record !== null) === "reference" && record) {
        const study = caseVolumes.volumes.t1 ?? primary;
        const issue =
          record.geometry_compatible && referenceVolume && study
            ? getVolumeGridIssue(study, referenceVolume, "Reference volume")
            : null;
        const blocked = referenceDisplayBlock({
          geometryCompatible: record.geometry_compatible,
          geometryDetail: record.geometry_detail,
          loadError: referenceVolumeError,
          issue,
        });
        const missingStudy =
          record.geometry_compatible && referenceVolume && !study
            ? "The study MRI geometry is not available, so the reference volume is not shown in a corresponding position. Nothing was resampled."
            : null;
        const emptyMessage = blocked ?? missingStudy;
        const drawable = emptyMessage ? null : referenceVolume;
        return {
          key: `reference:${record.reference_id}`,
          modality,
          label: referencePaneLabel(record),
          volume: drawable,
          loading: !drawable && !emptyMessage && (referenceVolumeLoading || !referenceVolume),
          emptyMessage,
          reference: true,
          referenceType: record.reference_type,
          displayWindow: referenceWindowFor(referenceWindows, record.reference_id),
        };
      }

      const volume =
        caseVolumes.volumes[modality] ??
        (modality === state.modality ? primary : null) ??
        null;

      let emptyMessage: string | null = null;
      if (present && !present.includes(modality)) {
        emptyMessage = `${MODALITY_LABEL[modality]} was not uploaded for this case.`;
      } else if (caseVolumes.failed[modality]) {
        emptyMessage = `${MODALITY_LABEL[modality]} could not be loaded.`;
      } else if (volume && primary && modality !== state.modality) {
        const issue = getVolumeAlignmentIssue(primary, volume);
        if (issue) {
          emptyMessage =
            `${MODALITY_LABEL[modality]} is not on the same voxel grid as ` +
            `${MODALITY_LABEL[state.modality]}: ${issue} It is withheld rather ` +
            `than resampled, so nothing here is compared across different grids.`;
        }
      }

      return {
        key: modality,
        modality,
        label: MODALITY_LABEL[modality],
        volume: emptyMessage ? null : volume,
        loading: !volume && !emptyMessage,
        emptyMessage,
        reference: false,
        referenceType: null as string | null,
        displayWindow: state.windows[modality],
      };
    });
  }, [
    caseVolumes,
    caseData,
    state.modality,
    state.mriVolume,
    state.windows,
    referenceView,
    replacedModality,
    referenceVolume,
    referenceVolumeLoading,
    referenceVolumeError,
    referenceWindows,
  ]);

  const unavailableSequences = useMemo(
    () => gridPanes.filter((pane) => pane.emptyMessage && !pane.reference).map((pane) => pane.modality),
    [gridPanes],
  );

  /**
   * Measurement is off in the four-sequence layout, deliberately.
   *
   * A measurement belongs to one sequence — its intensity statistics are of
   * whichever volume was displayed — but the measurement state is keyed by
   * plane, and in this layout four panes share one plane. Rather than let a
   * mark placed on T1ce be attributed to whichever pane the plane id happens
   * to resolve to, the tools are unavailable here and the three-plane layout
   * keeps them. "No measurement is implied across panes" is the requirement,
   * and not offering one is the only way to mean it today.
   */
  const showingReference = replacedModality !== null && Boolean(referenceView?.volume);
  const measurementAvailable = gridMeasurementAvailable(state.layout, showingReference);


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

  const contour = useContourEditing({
    resultId: provenance.resultId,
    modelVolume: displayedSegVolume,
    correctionAvailable: Boolean(displayedSegVolume) && correctionAvailable,
    modelSegmentationSha,
  });

  const editBlock =
    displayedSegVolume && state.mriVolume
      ? getVolumeAlignmentIssue(state.mriVolume, displayedSegVolume)
      : null;

  const contourOverlay = useMemo(() => {
    if (!displayedSegVolume) return null;
    if (contour.mode === "editing" && contour.working) {
      return { ...displayedSegVolume, data: contour.working };
    }
    if (contour.mode === "saved" && contour.persisted) {
      return { ...displayedSegVolume, data: contour.persisted };
    }
    return null;
  }, [displayedSegVolume, contour.mode, contour.working, contour.persisted, contour.epoch]);

  const segForPlanes = contourOverlay ?? displayedSegVolume;
  const brushGeometry = orientation.planes[activePlane];
  const brushUnit = brushUnitForVolume(displayedSegVolume?.spacing, brushGeometry);

  const paintFor = (plane: PlaneId): ContourPaintProps | null => {
    if (contour.mode !== "editing" || !contour.working || !displayedSegVolume || editBlock) return null;
    const geometry = orientation.planes[plane];
    const unit = brushUnitForVolume(displayedSegVolume.spacing, geometry);
    if (unit !== brushUnit) return null;
    return {
      tool: contour.tool,
      label: contour.label,
      radius: contour.radius,
      unit,
      columnSpacing: displayedSegVolume.spacing[geometry.col.axis]!,
      rowSpacing: displayedSegVolume.spacing[geometry.row.axis]!,
      working: contour.working,
      shape: displayedSegVolume.shape,
      onCommit: contour.commit,
    };
  };

  const leaveIfClean = (event: { preventDefault: () => void }) => {
    if (!contour.dirty) return;
    if (!window.confirm(
      "You have unsaved contour edits. Leave this page without saving? The model segmentation will stay as it was.",
    )) {
      event.preventDefault();
    }
  };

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
          onLeave={leaveIfClean}
        />

        <div className="mx-auto w-full max-w-7xl space-y-6 px-4 py-6">
          {/* Navigation / Back link */}
          <div className="flex items-center justify-between">
            {(effectiveJobId || job?.job_id) ? (
              <Link
                to={`/app/cases/${caseId}/jobs/${effectiveJobId || job?.job_id}`}
                onClick={leaveIfClean}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-accent-700 transition-colors hover:text-accent-600"
              >
                <ArrowLeft className="h-4 w-4" />
                Back to inference results
              </Link>
            ) : (
              <Link
                to="/app"
                onClick={leaveIfClean}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-accent-700 transition-colors hover:text-accent-600"
              >
                <ArrowLeft className="h-4 w-4" />
                Back to home
              </Link>
            )}

            {(effectiveJobId || job?.job_id) && (
              <Link
                to={`/app/cases/${caseId}/jobs/${effectiveJobId || job?.job_id}/report`}
                onClick={leaveIfClean}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-ink-500 transition-colors hover:text-ink-900"
              >
                <FileText className="h-4 w-4" />
                View full report
              </Link>
            )}
          </div>

          {/* What the displayed segmentation is, from verified provenance */}
          <ViewerDisclaimer provenance={provenance} />

          {researchDemo ? (
            <div
              role="note"
              data-testid="viewer-research-demo"
              className="rounded-lg border border-amber-400/60 bg-caution-50 p-3 text-sm text-ink-800"
            >
              <span className="font-semibold uppercase tracking-[0.08em] text-ink-950">{researchDemo.label}.</span>{" "}
              Converted from DICOM ({researchDemo.profile ?? "unknown profile"})
              {researchDemo.display_space ? `; shown on the ${researchDemo.display_space}` : ""}.
            </div>
          ) : null}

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

              {caseId && (
                <ReferenceSequencePanel
                  caseId={caseId}
                  view={referenceView}
                  error={referenceError}
                  replacedModality={replacedModality}
                  displayWindow={
                    referenceView?.volume
                      ? referenceWindowFor(referenceWindows, referenceView.volume.reference_id)
                      : null
                  }
                  windowing={
                    showingReference && Boolean(referenceView?.volume?.geometry_compatible)
                  }
                  onUploaded={(view) => {
                    setReferenceView(view);
                    setReferenceError(null);
                  }}
                  onRemoved={() => {
                    setReferenceView({
                      present: false,
                      disclaimer: REFERENCE_SEQUENCE_DISCLAIMER,
                      volume: null,
                    });
                    setReferenceError(null);
                    setReplacedModality(null);
                  }}
                  onError={setReferenceError}
                  onShow={handleShowReference}
                  onReturn={handleReturnToSequences}
                  onWindowChange={(change) => {
                    const referenceId = referenceView?.volume?.reference_id;
                    if (referenceId) handleReferenceWindow(referenceId, change);
                  }}
                />
              )}

              <LayoutControls
                layout={state.layout}
                onLayoutChange={handleLayoutChange}
                plane={activePlane}
                onPlaneChange={setActivePlane}
                unavailable={unavailableSequences}
              />

              {displayedSegVolume && (
                <ContourEditor
                  mode={contour.mode}
                  canEdit={editBlock === null}
                  unavailableReason={
                    editBlock
                      ? `${editBlock} Contour editing is disabled so a stroke cannot land on the wrong grid.`
                      : null
                  }
                  correctionLoading={contour.correctionLoading}
                  hasSaved={contour.hasSaved}
                  startedFromSaved={contour.editingFromSaved}
                  tool={contour.tool}
                  label={contour.label}
                  radius={contour.radius}
                  unit={brushUnit}
                  dirty={contour.dirty}
                  saving={contour.saving}
                  saveError={contour.saveError}
                  loadError={contour.loadError}
                  savedDetail={contour.savedDetail}
                  baseSha={contour.baseSha}
                  gradeRecomputed={contour.gradeRecomputed}
                  canUndo={contour.canUndo}
                  canRedo={contour.canRedo}
                  historyTruncated={contour.historyTruncated}
                  canCopyPrevious={contour.mode === "editing" && state.slices[activePlane].index > 0}
                  canCopyNext={
                    contour.mode === "editing" &&
                    state.slices[activePlane].index < state.slices[activePlane].total - 1
                  }
                  onEnter={() => {
                    setState((prev) => ({
                      ...prev,
                      show3D: false,
                      overlayVisible: true,
                      regionVisibility: { ...prev.regionVisibility, [contour.label]: true },
                    }));
                    contour.enter();
                  }}
                  onExit={contour.exit}
                  onShowModel={contour.showModel}
                  onShowSaved={contour.showSaved}
                  onTool={contour.setTool}
                  onLabel={(value) => {
                    if (value !== 1 && value !== 2 && value !== 4) return;
                    contour.setLabel(value);
                    setState((prev) => ({
                      ...prev,
                      regionVisibility: { ...prev.regionVisibility, [value]: true },
                    }));
                  }}
                  onRadius={contour.setRadius}
                  onUndo={contour.undo}
                  onRedo={contour.redo}
                  onSave={(note) => void contour.save(note)}
                  onCopyPrevious={() =>
                    contour.copyAdjacent(
                      -1,
                      orientation.planes[activePlane],
                      state.slices[activePlane].index,
                      state.slices[activePlane].total,
                    )
                  }
                  onCopyNext={() =>
                    contour.copyAdjacent(
                      1,
                      orientation.planes[activePlane],
                      state.slices[activePlane].index,
                      state.slices[activePlane].total,
                    )
                  }
                  onResetToModel={contour.resetToModel}
                />
              )}

              {state.layout === "sequences" && (
                <div className="grid gap-4 sm:grid-cols-2" data-testid="sequence-grid">
                  {showingReference && (
                    <p
                      className="rounded border border-amber-300 bg-amber-50 p-3 text-sm leading-relaxed text-amber-950 sm:col-span-2"
                      data-testid="reference-disclaimer"
                    >
                      {REFERENCE_SEQUENCE_DISCLAIMER}
                    </p>
                  )}
                  {gridPanes.map((pane) => {
                    const geometry = orientation.planes[activePlane];
                    const total = pane.volume
                      ? getSliceCount(pane.volume, geometry.sliceAxis)
                      : state.slices[activePlane].total;
                    const paneSlice = Math.min(
                      state.slices[activePlane].index,
                      Math.max(0, total - 1),
                    );
                    // Overlay pixels are in THIS pane's canvas only when the
                    // segmentation is displayable and this pane's own toggle
                    // is on. A reference pane never receives them.
                    const paneOverlayDrawn =
                      !pane.reference &&
                      Boolean(displayedSegVolume) &&
                      state.overlayVisible &&
                      state.paneOverlay[pane.modality];
                    return (
                      <PlaneView
                        key={pane.key}
                        plane={activePlane}
                        label={pane.label}
                        frame={pane.reference ? "reference" : "sequence"}
                        referenceType={pane.referenceType}
                        intensityUnit={pane.reference ? REFERENCE_INTENSITY_UNIT : "a.u."}
                        intensityTitle={pane.reference ? REFERENCE_INTENSITY_TITLE : undefined}
                        mriVolume={pane.volume}
                        segVolume={pane.reference ? null : segForPlanes}
                        contour={gridPaneContour(
                          pane.reference,
                          pane.volume ? paintFor(activePlane) : null,
                        )}
                        // One index for every pane: the four volumes are on one
                        // voxel grid, so the same slice is the same anatomy.
                        // A reference volume is drawn here only when that grid
                        // matches. Otherwise the pane states why it is empty.
                        sliceIndex={paneSlice}
                        totalSlices={total}
                        loading={pane.loading}
                        error={null}
                        emptyMessage={pane.emptyMessage}
                        overlayVisible={
                          pane.reference
                            ? false
                            : state.overlayVisible && state.paneOverlay[pane.modality]
                        }
                        overlayOpacity={state.overlayOpacity}
                        regionVisibility={state.regionVisibility}
                        viewMode={state.segmentationViewMode}
                        // Item 3's per-sequence window, which is the whole
                        // reason this grid is readable: each contrast is
                        // windowed on its own terms. A reference map keeps a
                        // window of its own, keyed by the stored volume.
                        displayWindow={pane.displayWindow}
                        crosshair={getPlaneCrosshair(
                          activePlane,
                          state.slices,
                          (pane.volume ?? state.mriVolume!).shape,
                          orientation,
                        )}
                        geometry={geometry}
                        onCrosshairClick={handleCrosshairClick}
                        onSliceChange={handleSliceChange}
                        zoomPanLink={gridZoomPanLink}
                        onCapture={
                          pane.reference || captureUnavailableReason
                            ? undefined
                            : (canvas) =>
                                void handleCapture(canvas, {
                                  plane: activePlane,
                                  modality: pane.modality,
                                  sliceIndex: paneSlice,
                                  overlayDrawn: paneOverlayDrawn,
                                })
                        }
                        capturing={capturing === `${activePlane}:${pane.modality}`}
                        headerAction={
                          pane.reference ? (
                            <span className="viewer-plane-reset" data-testid="reference-pane-slot">
                              {`In place of ${MODALITY_LABEL[pane.modality]}`}
                            </span>
                          ) : (
                          <button
                            type="button"
                            onClick={() => handleTogglePaneOverlay(pane.modality)}
                            aria-pressed={state.paneOverlay[pane.modality]}
                            className="viewer-plane-reset"
                            data-testid={`pane-overlay-${pane.modality}`}
                            title={`Segmentation overlay on the ${MODALITY_LABEL[pane.modality]} pane`}
                          >
                            {state.paneOverlay[pane.modality] ? (
                              <Eye className="h-3 w-3" aria-hidden />
                            ) : (
                              <EyeOff className="h-3 w-3" aria-hidden />
                            )}
                            <span className="sr-only">
                              {`Segmentation overlay on ${MODALITY_LABEL[pane.modality]}`}
                            </span>
                          </button>
                          )
                        }
                      />
                    );
                  })}
                </div>
              )}

              {state.layout === "planes" && (
              <div className="grid gap-4 md:grid-cols-3" data-testid="plane-grid">
                {(["axial", "coronal", "sagittal"] as PlaneId[]).map((plane) => (
                  <PlaneView
                    key={plane}
                    plane={plane}
                    active={plane === activePlane}
                    onActivate={setActivePlane}
                    mriVolume={state.mriVolume}
                    segVolume={segForPlanes}
                    contour={paintFor(plane)}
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
                      contour.mode === "editing" || measurementTool === "none"
                        ? undefined
                        : handleMeasurementPoint
                    }
                    onCapture={
                      captureUnavailableReason
                        ? undefined
                        : (canvas) =>
                            void handleCapture(canvas, {
                              plane,
                              modality: state.modality,
                              sliceIndex: state.slices[plane].index,
                              overlayDrawn:
                                Boolean(displayedSegVolume) && state.overlayVisible,
                            })
                    }
                    capturing={capturing === `${plane}:${state.modality}`}
                  />
                ))}
              </div>
              )}

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              {contour.mode === "editing" && (
                <p className="mb-3 text-xs leading-relaxed text-ink-500" data-testid="measurement-paused">
                  Measurements are paused while contour editing is on. Existing saved measurements are unchanged, and they are not measurements of the working correction.
                </p>
              )}
              {measurementAvailable ? (
                <MeasurementControls
                  tool={measurementTool}
                  onToolChange={handleMeasurementTool}
                  onClear={clearMeasurement}
                  hasMeasurement={measurementPoints.length > 0}
                  canSave={measurementTool !== "none" && measurementPoints.length === 2}
                  saving={savingMeasurement}
                  onSave={(label) => void handleSaveMeasurement(label)}
                />
              ) : (
                <p
                  className="text-xs leading-relaxed text-ink-500"
                  data-testid="measurement-unavailable"
                >
                  Measurement is available in the three-plane layout. A
                  measurement is of one sequence — its intensity statistics are
                  of the volume that was displayed — and four panes here share
                  one plane, so a mark placed in this layout could not say which
                  sequence it belongs to.
                </p>
              )}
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
                <SliceCaptures
                  captures={captures}
                  captureNote={captureNote}
                  storageNote={captureStorageNote}
                  unavailableReason={captureUnavailableReason}
                  error={captureError}
                  busyId={deletingCapture}
                  onDelete={(id) => void handleDeleteCapture(id)}
                  onDownload={(id) => void handleDownloadCapture(id)}
                  loadImage={captureResultId ? loadCaptureImage : undefined}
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
                disabled={contour.mode === "editing"}
                title={
                  contour.mode === "editing"
                    ? "The 3D view shows the model segmentation, not the working copy. Exit contour editing to open it."
                    : undefined
                }
                className="inline-flex items-center gap-2 rounded-lg border border-accent-700 bg-accent-700 px-6 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-accent-600 disabled:cursor-not-allowed disabled:opacity-50"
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