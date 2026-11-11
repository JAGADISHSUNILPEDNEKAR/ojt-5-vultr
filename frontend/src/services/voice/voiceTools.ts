/**
 * The assistant's tools — the only way the model can read or change the app.
 *
 * Each tool validates its arguments, acts through the `ViewerController`
 * (never React state directly), and returns a small JSON result. Unknown tool
 * names, malformed JSON and invalid values are refused with a plain-language
 * error the model can relay. Results carry only structured metadata: no
 * voxels, no file names, no patient details.
 *
 * The tool names and argument schemas are declared to the model by the
 * backend (backend/app/services/voice/assistant_spec.py); keep them in step.
 */

import type { HealthResponse, JobStatusResponse, Measurements } from "../../types/api";
import type {
  AssistantInferenceStatus,
  AssistantModality,
  AssistantView,
  ToolResult,
  ViewerController,
  ViewerSnapshot,
} from "../../types/voice";
import type { PlaneId } from "../../types/viewer";
import { REGION_CONFIG } from "../../types/viewer";

export interface ToolDeps {
  controller: ViewerController;
  fetchJob: (jobId: string) => Promise<JobStatusResponse>;
  fetchHealth: () => Promise<HealthResponse>;
  /** How long an action may take to show up in the viewer. */
  timeoutMs?: number;
}

type Args = Record<string, unknown>;
type ToolHandler = (args: Args, deps: ToolDeps) => Promise<ToolResult> | ToolResult;

class ToolInputError extends Error {}

const MODALITIES: readonly AssistantModality[] = ["T1", "T1CE", "T2", "FLAIR"];
const PLANES: readonly PlaneId[] = ["axial", "coronal", "sagittal"];
const VIEWS: readonly AssistantView[] = [...PLANES, "3d"];
const POSITIONS = ["first", "middle", "last"] as const;
const DEFAULT_TIMEOUT_MS = 20_000;

function fail(error: string, extra: Record<string, unknown> = {}): ToolResult {
  return { ok: false, error, ...extra };
}

function allowOnly(args: Args, keys: string[]): void {
  const extra = Object.keys(args).filter((k) => !keys.includes(k));
  if (extra.length > 0) throw new ToolInputError(`Unexpected argument: ${extra.join(", ")}.`);
}

function oneOf<T extends string>(value: unknown, options: readonly T[], label: string): T {
  if (typeof value !== "string") throw new ToolInputError(`${label} is required.`);
  const match = options.find((o) => o.toLowerCase() === value.trim().toLowerCase());
  if (!match) throw new ToolInputError(`"${value}" is not a valid ${label}. Use one of: ${options.join(", ")}.`);
  return match;
}

/** Why a segmentation cannot be shown, in words the model can repeat. */
function segmentationUnavailableReason(snapshot: ViewerSnapshot): string {
  const { context, provenanceIssues } = snapshot;
  switch (context.inferenceSource) {
    case "none":
      return "No analysis result is open, so there is no segmentation. Open the viewer from a completed analysis.";
    case "loading":
      return "The analysis result is still loading and being verified.";
    case "unverified":
      return (
        "The application could not verify where this result came from, so its segmentation is withheld." +
        (provenanceIssues.length ? ` Reason: ${provenanceIssues[0]}` : "")
      );
    default:
      if (context.inferenceStatus === "failed") return "The analysis job failed, so there is no segmentation.";
      return "The segmentation is still loading.";
  }
}

function sourceNote(source: ViewerSnapshot["context"]["inferenceSource"]): string | undefined {
  if (source === "mock") {
    return "This result is synthetic output from the demonstration/mock pipeline, not a real model prediction.";
  }
  if (source === "real") return "This result is the trained model's actual inference output.";
  return undefined;
}

// ─── Handlers ───────────────────────────────────────────────────────────────

const getViewerState: ToolHandler = (args, { controller }) => {
  allowOnly(args, []);
  const { context } = controller.getSnapshot();
  const note = sourceNote(context.inferenceSource);
  return { ok: true, ...context, ...(note ? { note } : {}) };
};

const changeModality: ToolHandler = async (args, { controller, timeoutMs }) => {
  allowOnly(args, ["modality"]);
  const modality = oneOf(args.modality, MODALITIES, "modality");
  const before = controller.getSnapshot().context;
  if (before.modality === modality && before.mriStatus === "loaded") {
    return { ok: true, modality, message: `${modality} is already displayed.` };
  }
  controller.setModality(modality);
  let after: ViewerSnapshot;
  try {
    // Resolves only once the viewer shows this modality and its volume has
    // finished loading (or failed), so success is never reported early.
    after = await controller.waitFor(
      (s) => s.context.modality === modality && s.context.mriStatus !== "loading",
      timeoutMs ?? DEFAULT_TIMEOUT_MS,
    );
  } catch {
    return fail(`The ${modality} volume did not finish loading.`);
  }
  if (after.context.mriStatus === "error") return fail(`The ${modality} volume could not be loaded.`);
  return {
    ok: true,
    modality,
    activePlane: after.context.activePlane,
    currentSlice: after.context.currentSlice,
    totalSlices: after.context.totalSlices,
  };
};

const changeSlice: ToolHandler = async (args, { controller, timeoutMs }) => {
  allowOnly(args, ["slice", "position", "plane"]);
  const hasSlice = args.slice !== undefined && args.slice !== null;
  const hasPosition = args.position !== undefined && args.position !== null;
  if (hasSlice === hasPosition) throw new ToolInputError("Give either a slice number or a position, not both.");

  let snapshot = controller.getSnapshot();
  if (snapshot.context.mriStatus === "loading") {
    try {
      snapshot = await controller.waitFor(
        (s) => s.context.mriStatus !== "loading",
        timeoutMs ?? DEFAULT_TIMEOUT_MS,
      );
    } catch {
      return fail("The MRI volume is still loading. Try again in a moment.");
    }
  }
  const { context } = snapshot;
  if (context.mriStatus !== "loaded" || !context.slices) return fail("No MRI volume is loaded.");

  const plane = args.plane === undefined ? context.activePlane : oneOf(args.plane, PLANES, "plane");
  const total = context.slices[plane].total;

  let index: number;
  if (hasSlice) {
    const slice = args.slice;
    if (typeof slice !== "number" || !Number.isInteger(slice)) {
      throw new ToolInputError("The slice must be a whole number.");
    }
    if (slice < 1 || slice > total) {
      return fail(`Slice ${slice} is out of range. The ${plane} plane has slices 1 to ${total}.`, {
        plane,
        totalSlices: total,
      });
    }
    index = slice - 1;
  } else {
    const position = oneOf(args.position, POSITIONS, "position");
    index = position === "first" ? 0 : position === "last" ? total - 1 : Math.floor(total / 2);
  }

  controller.setSlice(plane, index);
  return { ok: true, plane, currentSlice: index + 1, totalSlices: total };
};

const changeView: ToolHandler = (args, { controller }) => {
  allowOnly(args, ["view"]);
  const view = oneOf(args.view, VIEWS, "view");
  const { context } = controller.getSnapshot();
  if (context.mriStatus !== "loaded") return fail("The viewer can change views once the MRI volume has loaded.");
  controller.setView(view);
  const result: ToolResult = { ok: true, view };
  if (view === "3d" && !context.segmentationAvailable) {
    result.note = `The 3D view is open but shows no tumor model: ${segmentationUnavailableReason(controller.getSnapshot())}`;
  }
  return result;
};

const toggleSegmentation: ToolHandler = (args, { controller }) => {
  allowOnly(args, ["enabled"]);
  if (typeof args.enabled !== "boolean") throw new ToolInputError("`enabled` must be true or false.");
  const snapshot = controller.getSnapshot();
  if (args.enabled && !snapshot.context.segmentationAvailable) {
    return fail(segmentationUnavailableReason(snapshot));
  }
  controller.setSegmentationVisible(args.enabled);
  const note = args.enabled ? sourceNote(snapshot.context.inferenceSource) : undefined;
  return { ok: true, segmentationVisible: args.enabled, ...(note ? { note } : {}) };
};

function summariseMeasurements(m: Measurements) {
  return {
    totalVolumeCm3: m.foreground_volume_cm3,
    totalVolumeMm3: m.foreground_volume_mm3,
    totalVoxelCount: m.foreground_voxels,
    voxelVolumeMm3: m.voxel_volume_mm3,
    voxelSpacingMm: m.voxel_spacing_mm,
    regions: (m.regions ?? []).map((r) => ({
      label: r.label,
      name: REGION_CONFIG[r.label]?.fullName ?? r.region,
      present: r.present,
      voxelCount: r.voxel_count,
      volumeCm3: r.volume_cm3,
      volumeMm3: r.volume_mm3,
      boundingBoxVoxels: r.bounding_box,
    })),
    // Nested regions, so the assistant can answer "how big is the tumour?"
    // with whole-tumour volume instead of summing disjoint labels itself.
    // Extents are passed through with the wording that bounds them; the
    // assistant may only repeat what a tool returned.
    nestedRegions: (m.composites ?? []).map((c) => ({
      key: c.key,
      name: c.region,
      labels: c.labels,
      present: c.present,
      voxelCount: c.voxel_count,
      volumeCm3: c.volume_cm3,
      volumeMm3: c.volume_mm3,
      maxExtentMm: c.extent?.max_3d_mm ?? null,
      majorAxisMm: c.extent?.major_axis_mm ?? null,
      minorAxisMm: c.extent?.minor_axis_mm ?? null,
    })),
    nestedRegionNote:
      "WT contains TC contains ET, so these volumes are not additive. " +
      "Extents are automated mask measurements between voxel centres, not " +
      "caliper readings, and no RANO response category is computed.",
    nonEnhancing: m.non_enhancing
      ? {
          key: m.non_enhancing.key,
          labels: m.non_enhancing.labels,
          source: m.non_enhancing.source,
          present: m.non_enhancing.present,
          volumeCm3: m.non_enhancing.volume_cm3,
          maxExtentMm: m.non_enhancing.extent?.max_3d_mm ?? null,
          bidimensionalProductMm2: m.non_enhancing.extent?.bidimensional_product_mm2 ?? null,
          caveat: m.non_enhancing.caveat,
        }
      : null,
    nonEnhancingNote:
      "Separate from WT, TC and ET. Not a tumour diagnosis. " +
      "T2/FLAIR signal is not specific to tumour. It may include treatment effect and gliosis.",
    derived: m.derived
      ? {
          enhancingTumorPresent: m.derived.enhancing_tumor_present,
          necroticFractionOfCore: m.derived.necrotic_fraction_of_core,
          edemaToCoreRatio: m.derived.edema_to_core_ratio,
        }
      : null,
  };
}

const getMeasurements: ToolHandler = (args, { controller }) => {
  allowOnly(args, []);
  const snapshot = controller.getSnapshot();
  const { inferenceSource } = snapshot.context;
  if (inferenceSource !== "real" && inferenceSource !== "mock") {
    return fail(`Measurements are unavailable. ${segmentationUnavailableReason(snapshot)}`);
  }
  if (!snapshot.measurements) return fail("This result does not include measurements.");
  return {
    ok: true,
    inferenceSource,
    note:
      sourceNote(inferenceSource) +
      " Values were computed by the application's measurement service by counting segmented voxels.",
    ...summariseMeasurements(snapshot.measurements),
  };
};

function jobStatusOf(status: string): AssistantInferenceStatus {
  switch (status) {
    case "QUEUED": return "queued";
    case "RUNNING": return "running";
    case "COMPLETED": return "completed";
    case "FAILED": return "failed";
    default: return "unknown";
  }
}

const getAnalysisStatus: ToolHandler = async (args, { controller, fetchJob, fetchHealth }) => {
  allowOnly(args, []);
  const { context } = controller.getSnapshot();
  const [job, health] = await Promise.allSettled([
    context.jobId ? fetchJob(context.jobId) : Promise.resolve(null),
    fetchHealth(),
  ]);

  const result: ToolResult = {
    ok: true,
    inferenceSource: context.inferenceSource,
    modelVersion: context.modelVersion,
  };
  const note = sourceNote(context.inferenceSource);
  if (note) result.note = note;

  if (!context.jobId) {
    result.status = "idle";
    result.message = "No analysis job is open in the viewer.";
  } else if (job.status === "fulfilled" && job.value) {
    result.status = jobStatusOf(job.value.status);
    result.progress = job.value.progress;
    if (job.value.error_code) result.errorCode = job.value.error_code;
  } else {
    result.status = "unknown";
    result.message = "The analysis status could not be fetched from the backend.";
  }

  if (health.status === "fulfilled") {
    result.modelLoaded = health.value.model_loaded;
    result.serverInferenceBackend = health.value.inference_source;
  } else {
    result.backendReachable = false;
  }
  return result;
};

export const VOICE_TOOLS: Readonly<Record<string, ToolHandler>> = Object.freeze({
  get_viewer_state: getViewerState,
  change_modality: changeModality,
  change_slice: changeSlice,
  change_view: changeView,
  toggle_segmentation: toggleSegmentation,
  get_measurements: getMeasurements,
  get_analysis_status: getAnalysisStatus,
});

export const VOICE_TOOL_NAMES = Object.keys(VOICE_TOOLS);

/** Parse, validate and run one tool call. Never throws. */
export async function executeTool(name: string, rawArguments: string, deps: ToolDeps): Promise<ToolResult> {
  if (!Object.prototype.hasOwnProperty.call(VOICE_TOOLS, name)) {
    return fail(`Unknown tool "${name}".`);
  }
  let args: unknown;
  try {
    args = rawArguments.trim() === "" ? {} : JSON.parse(rawArguments);
  } catch {
    return fail("The tool arguments were not valid JSON.");
  }
  if (typeof args !== "object" || args === null || Array.isArray(args)) {
    return fail("The tool arguments must be an object.");
  }
  const handler = VOICE_TOOLS[name]!;
  try {
    return await handler(args as Args, deps);
  } catch (err) {
    if (err instanceof ToolInputError) return fail(err.message);
    return fail("The action could not be completed.");
  }
}

/** Short past-tense label for the transcript, e.g. "Switched to FLAIR". */
export function describeToolAction(name: string, result: ToolResult): string | null {
  if (!result.ok) return null;
  switch (name) {
    case "change_modality": return `Switched to ${String(result.modality)}`;
    case "change_slice": return `${capitalise(String(result.plane))} slice ${result.currentSlice} / ${result.totalSlices}`;
    case "change_view": return result.view === "3d" ? "Opened 3D view" : `Focused ${String(result.view)} plane`;
    case "toggle_segmentation": return result.segmentationVisible ? "Segmentation shown" : "Segmentation hidden";
    default: return null;
  }
}

function capitalise(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}
