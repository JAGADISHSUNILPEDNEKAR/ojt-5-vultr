/**
 * Working-copy ownership for in-viewer contour editing.
 *
 * `modelVolume.data` is the original model mask. This hook keeps that
 * reference and never writes it. The working buffer is a copy of the
 * baseline: the saved correction when one has loaded, otherwise the model
 * mask. The persisted buffer is replaced only after the correction endpoint
 * accepts the upload.
 */

import { useCallback, useEffect, useRef, useState } from "react";

import { fetchCorrectedSegmentation, uploadCorrection } from "../lib/api";
import { correctionUploadFile } from "../lib/contourSave";
import {
  brushUnitFor,
  commitGesture,
  copySliceLabels,
  createSession,
  markSaved,
  redoSession,
  resetWorkingToModel,
  undoSession,
  type BrushUnit,
  type EditGesture,
  type EditableLabel,
  type MaskSession,
  type MaskTool,
} from "../lib/maskEdit";
import { parseNiftiBuffer } from "../lib/nifti";
import type { PlaneGeometry } from "../lib/sliceExtraction";
import { ApiError } from "../types/api";
import { BRATS_LABELS, type NiftiVolume } from "../types/viewer";

export type ContourMode = "model" | "saved" | "editing";
type CorrectionLoad = "idle" | "loading" | "ready" | "absent" | "error";

export interface ContourEditing {
  mode: ContourMode;
  /** Working voxels while editing. The overlay must display this buffer. */
  working: Float32Array | null;
  /** Saved correction voxels, for the read-only correction view. */
  persisted: Float32Array | null;
  /** Bumped when a displayed buffer changes so slices are re-read. */
  epoch: number;
  tool: MaskTool;
  label: EditableLabel;
  radius: number;
  dirty: boolean;
  saving: boolean;
  saveError: string | null;
  loadError: string | null;
  /** True while a stored correction is being fetched. Entering edit waits for it. */
  correctionLoading: boolean;
  savedDetail: string | null;
  baseSha: string | null;
  gradeRecomputed: boolean | null;
  canUndo: boolean;
  canRedo: boolean;
  historyTruncated: boolean;
  hasSaved: boolean;
  /** True when this editing session began from a saved correction, until reset to the model mask. */
  editingFromSaved: boolean;
  setTool: (tool: MaskTool) => void;
  setLabel: (label: EditableLabel) => void;
  setRadius: (radius: number) => void;
  showModel: () => void;
  showSaved: () => void;
  enter: () => void;
  exit: () => void;
  undo: () => void;
  redo: () => void;
  resetToModel: () => void;
  copyAdjacent: (
    direction: -1 | 1,
    geometry: PlaneGeometry,
    sliceIndex: number,
    depth: number,
  ) => void;
  commit: (gesture: EditGesture) => void;
  save: (note?: string) => Promise<void>;
}

function describe(err: unknown, fallback: string): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

export function useContourEditing(args: {
  resultId: string | null;
  modelVolume: NiftiVolume | null;
  correctionAvailable: boolean;
  /** SHA-256 of the model segmentation recorded on the result, when present. */
  modelSegmentationSha: string | null;
}): ContourEditing {
  const { resultId, modelVolume, correctionAvailable, modelSegmentationSha } = args;
  const sessionRef = useRef<MaskSession | null>(null);
  const persistedRef = useRef<Float32Array | null>(null);
  const shapeRef = useRef(modelVolume?.shape ?? null);
  shapeRef.current = modelVolume?.shape ?? null;

  const [mode, setMode] = useState<ContourMode>("model");
  const [epoch, setEpoch] = useState(0);
  const [tool, setTool] = useState<MaskTool>("brush");
  const [label, setLabel] = useState<EditableLabel>(BRATS_LABELS.ET);
  const [radius, setRadiusState] = useState(4);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loadState, setLoadState] = useState<CorrectionLoad>("idle");
  const [savedDetail, setSavedDetail] = useState<string | null>(null);
  const [baseSha, setBaseSha] = useState<string | null>(modelSegmentationSha);
  const [gradeRecomputed, setGradeRecomputed] = useState<boolean | null>(null);
  const [editingFromSaved, setEditingFromSaved] = useState(false);
  const bump = useCallback(() => setEpoch((value) => value + 1), []);

  const modelData = modelVolume?.data ?? null;

  useEffect(() => {
    sessionRef.current = null;
    persistedRef.current = null;
    setMode("model");
    setSaveError(null);
    setLoadError(null);
    setSavedDetail(null);
    setBaseSha(modelSegmentationSha);
    setGradeRecomputed(null);
    setEditingFromSaved(false);
    setLoadState(correctionAvailable ? "loading" : "absent");
    bump();
  }, [modelData, correctionAvailable, modelSegmentationSha, bump]);

  useEffect(() => {
    if (!resultId || !correctionAvailable || !modelData || !modelVolume) {
      return;
    }
    let cancelled = false;
    setLoadState("loading");
    void fetchCorrectedSegmentation(resultId)
      .then((buffer) => parseNiftiBuffer(buffer))
      .then((parsed) => {
        if (cancelled) return;
        const sameShape = parsed.shape.every((size, axis) => size === modelVolume.shape[axis]);
        if (!sameShape || parsed.data.length !== modelData.length) {
          persistedRef.current = null;
          setLoadState("error");
          setLoadError(
            "The saved correction does not match the model mask grid. It was not loaded, and the model mask was not replaced.",
          );
          return;
        }
        persistedRef.current = parsed.data.slice();
        setLoadError(null);
        setLoadState("ready");
        bump();
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        persistedRef.current = null;
        setLoadState("error");
        setLoadError(describe(err, "The saved correction could not be loaded. The model mask is unchanged."));
      });
    return () => {
      cancelled = true;
    };
  }, [resultId, correctionAvailable, modelData, modelVolume, bump]);

  useEffect(() => {
    const current = sessionRef.current;
    if (mode !== "editing" || !current || current.dirtyCount <= 0) return;
    const onLeave = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", onLeave);
    return () => window.removeEventListener("beforeunload", onLeave);
  }, [mode, epoch]);

  const session = sessionRef.current;
  const editing = mode === "editing" && session !== null;

  const setRadius = useCallback((value: number) => {
    if (!Number.isFinite(value)) return;
    setRadiusState(Math.min(40, Math.max(0.5, value)));
  }, []);

  const showModel = useCallback(() => {
    if (mode === "editing") return;
    setMode("model");
  }, [mode]);

  const showSaved = useCallback(() => {
    if (mode === "editing" || !persistedRef.current) return;
    setMode("saved");
    bump();
  }, [mode, bump]);

  const enter = useCallback(() => {
    if (!modelData || loadState === "loading") return;
    sessionRef.current = createSession(modelData, persistedRef.current);
    setEditingFromSaved(persistedRef.current !== null);
    setSaveError(null);
    setMode("editing");
    bump();
  }, [modelData, loadState, bump]);

  const exit = useCallback(() => {
    sessionRef.current = null;
    setEditingFromSaved(false);
    setMode("model");
    bump();
  }, [bump]);

  const undo = useCallback(() => {
    const current = sessionRef.current;
    if (!current || !undoSession(current)) return;
    bump();
  }, [bump]);

  const redo = useCallback(() => {
    const current = sessionRef.current;
    if (!current || !redoSession(current)) return;
    bump();
  }, [bump]);

  const resetToModel = useCallback(() => {
    const current = sessionRef.current;
    if (!current) return;
    resetWorkingToModel(current);
    setEditingFromSaved(false);
    bump();
  }, [bump]);

  const commit = useCallback((gesture: EditGesture) => {
    const current = sessionRef.current;
    if (!current || gesture.changes.length === 0) return;
    commitGesture(current, gesture);
    setSaveError(null);
    bump();
  }, [bump]);

  const copyAdjacent = useCallback((
    direction: -1 | 1,
    geometry: PlaneGeometry,
    sliceIndex: number,
    depth: number,
  ) => {
    const current = sessionRef.current;
    const shape = shapeRef.current;
    if (!current || !shape) return;
    const target = sliceIndex + direction;
    if (target < 0 || target >= depth) return;
    commit(copySliceLabels({
      working: current.working,
      shape,
      geometry,
      fromSlice: sliceIndex,
      toSlice: target,
    }));
  }, [commit]);

  const save = useCallback(async (note?: string) => {
    const current = sessionRef.current;
    if (!current || !modelVolume || !resultId || current.dirtyCount <= 0 || saving) return;
    setSaving(true);
    setSaveError(null);
    try {
      const info = await uploadCorrection(
        resultId,
        correctionUploadFile(modelVolume, current.working),
        note?.trim() || undefined,
      );
      markSaved(current);
      persistedRef.current = current.persisted;
      setSavedDetail(info.detail);
      setBaseSha(info.base_segmentation_sha256);
      setGradeRecomputed(info.grade_and_type_recomputed);
      setLoadState("ready");
      if (info.grade_and_type_recomputed !== false) {
        setSaveError(
          "The correction was stored, but the server reported that grade or tumour type was recomputed. That is outside this endpoint's contract.",
        );
      } else if (
        modelSegmentationSha &&
        info.base_segmentation_sha256 &&
        info.base_segmentation_sha256 !== modelSegmentationSha
      ) {
        setSaveError(
          "The correction was stored against a different base-mask hash than the segmentation loaded in this viewer.",
        );
      }
      bump();
    } catch (err) {
      setSaveError(describe(err, "The correction could not be stored. The working copy is unchanged."));
    } finally {
      setSaving(false);
    }
  }, [modelVolume, resultId, saving, modelSegmentationSha, bump]);

  return {
    mode,
    working: editing ? session.working : null,
    persisted: persistedRef.current,
    epoch,
    tool,
    label,
    radius,
    dirty: editing ? session.dirtyCount > 0 : false,
    saving,
    saveError,
    loadError,
    correctionLoading: loadState === "loading",
    savedDetail,
    baseSha,
    gradeRecomputed,
    canUndo: editing && session.history.undo.length > 0,
    canRedo: editing && session.history.redo.length > 0,
    historyTruncated: editing && session.history.truncated,
    hasSaved: persistedRef.current !== null,
    editingFromSaved,
    setTool,
    setLabel,
    setRadius,
    showModel,
    showSaved,
    enter,
    exit,
    undo,
    redo,
    resetToModel,
    copyAdjacent,
    commit,
    save,
  };
}

export function brushUnitForVolume(
  spacing: readonly [number, number, number] | undefined,
  geometry: { col: { axis: 0 | 1 | 2 }; row: { axis: 0 | 1 | 2 } } | null,
): BrushUnit {
  if (!spacing || !geometry) return "voxel";
  return brushUnitFor(spacing[geometry.col.axis]!, spacing[geometry.row.axis]!);
}
