/**
 * Imaging assistant types.
 *
 * The assistant never owns medical data. It reads the viewer through a
 * `ViewerController` whose getters return the page's live state on every
 * call, and it changes the viewer only through the controller's validated
 * actions.
 */

import type { Measurements } from "./api";
import type { PlaneId } from "./viewer";

/** Modality names as the assistant speaks them (viewer keys are lowercase). */
export type AssistantModality = "T1" | "T1CE" | "T2" | "FLAIR";

export type AssistantView = PlaneId | "3d";

/**
 * Where the displayed segmentation came from, from the verified provenance:
 * "real" trained-model output, "mock" synthetic demo output, "unverified"
 * (withheld), "none" (no analysis open) or still "loading".
 */
export type AssistantInferenceSource = "real" | "mock" | "unverified" | "none" | "loading";

export type AssistantInferenceStatus =
  | "idle"
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "unknown";

/** Structured, PHI-free description of what the viewer shows. */
export interface ViewerContext {
  caseId: string;
  jobId: string | null;
  modality: AssistantModality;
  mriStatus: "loading" | "loaded" | "error";
  view: AssistantView;
  /** Plane that slice commands apply to. */
  activePlane: PlaneId;
  /** 1-based slice on the active plane, null until the MRI is loaded. */
  currentSlice: number | null;
  totalSlices: number | null;
  slices: Record<PlaneId, { current: number; total: number }> | null;
  segmentationAvailable: boolean;
  /** True only when the overlay is on AND a segmentation is actually drawn. */
  segmentationVisible: boolean;
  inferenceStatus: AssistantInferenceStatus;
  inferenceSource: AssistantInferenceSource;
  modelVersion: string | null;
}

/** Everything the tools may read. Returned fresh on every call. */
export interface ViewerSnapshot {
  context: ViewerContext;
  /** Measurements of the open result, null when there is no result. */
  measurements: Measurements | null;
  /** Reasons the result was withheld, when inferenceSource is "unverified". */
  provenanceIssues: string[];
}

export interface ViewerController {
  getSnapshot(): ViewerSnapshot;
  setModality(modality: AssistantModality): void;
  /** `index` is 0-based; callers validate the range first. */
  setSlice(plane: PlaneId, index: number): void;
  setView(view: AssistantView): void;
  setSegmentationVisible(visible: boolean): void;
  /**
   * Resolve once `predicate` holds for the live snapshot, or reject after
   * `timeoutMs`. Lets a tool report an outcome only after it happened.
   */
  waitFor(predicate: (snapshot: ViewerSnapshot) => boolean, timeoutMs: number): Promise<ViewerSnapshot>;
}

// ─── Assistant runtime ──────────────────────────────────────────────────────

export type AssistantStatus =
  | "idle"
  | "connecting"
  | "listening"
  | "thinking"
  | "speaking"
  | "error";

export interface TranscriptEntry {
  id: string;
  role: "user" | "assistant" | "action";
  text: string;
  final: boolean;
}

/** User-facing error. `message` is always safe to show verbatim. */
export interface AssistantError {
  code:
    | "unsupported"
    | "mic_denied"
    | "mic_unavailable"
    | "not_configured"
    | "rate_limited"
    | "service_unavailable"
    | "connection_failed"
    | "session_ended";
  message: string;
  /** False for problems that leave the typed assistant usable. */
  fatal: boolean;
}

export interface VoiceSessionCredentials {
  provider: string;
  clientSecret: string;
  expiresAt: number | null;
  connectUrl: string;
  model: string;
  toolNames: string[];
}

export interface ToolCall {
  callId: string;
  name: string;
  /** Raw JSON arguments exactly as the model produced them. */
  arguments: string;
}

export interface ToolResult {
  ok: boolean;
  [key: string]: unknown;
}
