import {
  ApiError,
  parseApiError,
  type AuthSessionResponse,
  type AuthUser,
  type CaseCreateResponse,
  type CaseListResponse,
  type CaseResponse,
  type CaseTimepointUpdate,
  type HealthResponse,
  type IngestProfileDocument,
  type JobStatusResponse,
  type ActivityListResponse,
  type CorrectionInfo,
  type KeyImageInput,
  type KeyImageListResponse,
  type KeyImageResponse,
  type SliceCaptureListResponse,
  type SliceCaptureResponse,
  type SliceCaptureView,
  type ReaderMeasurementInput,
  type ReaderMeasurementListResponse,
  type ReaderMeasurementResponse,
  type ClinicalContextInput,
  type ClinicalContextView,
  type PathologyInput,
  type PathologyReconciliationResponse,
  type PathologyResponse,
  type RanoAssessmentInput,
  type RanoAssessmentRecordResponse,
  type SubjectListResponse,
  type SubjectRanoResponse,
  type SubjectResectionResponse,
  type SubjectResponse,
  type SubjectTimelineResponse,
  type SubjectUpdate,
  type TreatmentEventInput,
  type TreatmentEventListResponse,
  type TreatmentEventResponse,
  type Measurements,
  type MessageResponse,
  type ModelInfoResponse,
  type ReportResponse,
  type TumorBoardPreview,
  type ResultResponse,
  type ReferenceType,
  type ReferenceVolumeView,
} from "../types/api";
import { getCsrfToken, notifyUnauthenticated, setCsrfToken } from "../auth/session";

export function apiBaseUrl(): string {
  // When running in the browser on Vercel, always use same-origin relative URLs ("").
  // This routes requests through Vercel's reverse proxy rewrite, completely bypassing
  // Hugging Face Spaces's edge router (which drops Access-Control-Allow-Credentials on preflights).
  if (typeof window !== "undefined" && window.location.hostname.endsWith(".vercel.app")) {
    return "";
  }
  const configured = import.meta.env.VITE_API_URL;
  if (configured === undefined || configured === "") {
    return "";
  }
  return configured.replace(/\/$/, "");
}

// ── Request plumbing ────────────────────────────────────────────────────────
//
// Every API call goes through apiFetch, which:
//   • sends the HttpOnly session cookie (credentials: "include"),
//   • adds X-CSRF-Token to state-changing requests,
//   • on 401, attempts ONE session refresh and retries once; if that fails the
//     UI is signed out (AuthContext redirects to /login),
//   • on 403 CSRF_FAILED (token rotated in another tab / server restart),
//     re-reads the CSRF token once and retries once.
// Retries are bounded per request and the refresh call itself never retries,
// so there is no refresh loop.

const UNSAFE_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const AUTH_REFRESH_PATH = "/api/v1/auth/refresh";
const AUTH_ME_PATH = "/api/v1/auth/me";

interface ApiFetchOptions {
  /** false for auth endpoints: their 401s are answers, not expired sessions. */
  recoverAuth?: boolean;
}

function isUnsafe(init: RequestInit): boolean {
  return UNSAFE_METHODS.has((init.method ?? "GET").toUpperCase());
}

function rawFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...(init.headers as Record<string, string> | undefined),
  };
  const csrf = getCsrfToken();
  if (csrf && isUnsafe(init)) {
    headers["X-CSRF-Token"] = csrf;
  }
  return fetch(`${apiBaseUrl()}${path}`, { ...init, headers, credentials: "include" });
}

let refreshInFlight: Promise<boolean> | null = null;

/** Single-flight: concurrent 401s share one refresh request. */
function refreshSessionOnce(): Promise<boolean> {
  if (!refreshInFlight) {
    refreshInFlight = (async () => {
      try {
        const response = await rawFetch(AUTH_REFRESH_PATH, { method: "POST" });
        if (!response.ok) {
          return false;
        }
        const body = (await response.json()) as AuthSessionResponse;
        setCsrfToken(body.csrf_token);
        return true;
      } catch {
        return false;
      } finally {
        refreshInFlight = null;
      }
    })();
  }
  return refreshInFlight;
}

async function reloadCsrfToken(): Promise<boolean> {
  try {
    const response = await rawFetch(AUTH_ME_PATH);
    if (!response.ok) {
      return false;
    }
    setCsrfToken(((await response.json()) as AuthSessionResponse).csrf_token);
    return true;
  } catch {
    return false;
  }
}

async function errorCode(response: Response): Promise<string | null> {
  try {
    const body = (await response.clone().json()) as { error?: unknown };
    return typeof body.error === "string" ? body.error : null;
  } catch {
    return null;
  }
}

export async function apiFetch(
  path: string,
  init: RequestInit = {},
  { recoverAuth = true }: ApiFetchOptions = {},
): Promise<Response> {
  let response = await rawFetch(path, init);
  if (!recoverAuth) {
    return response;
  }
  if (response.status === 401) {
    if (await refreshSessionOnce()) {
      response = await rawFetch(path, init);
    }
    if (response.status === 401) {
      notifyUnauthenticated();
    }
  } else if (
    response.status === 403 &&
    isUnsafe(init) &&
    (await errorCode(response)) === "CSRF_FAILED" &&
    (await reloadCsrfToken())
  ) {
    response = await rawFetch(path, init);
  }
  return response;
}

async function readError(response: Response): Promise<never> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  throw parseApiError(response.status, body);
}

async function getJson<T>(path: string): Promise<T> {
  const response = await apiFetch(path);
  if (!response.ok) {
    await readError(response);
  }
  return (await response.json()) as T;
}

async function sendJson<T>(path: string, init: RequestInit, options?: ApiFetchOptions): Promise<T> {
  const response = await apiFetch(path, init, options);
  if (!response.ok) {
    await readError(response);
  }
  return (await response.json()) as T;
}

function jsonBody(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

// ── Authentication ──────────────────────────────────────────────────────────

export interface SignupInput {
  full_name: string;
  email: string;
  password: string;
  confirm_password: string;
  acknowledged_research_use: boolean;
}

export interface LoginInput {
  email: string;
  password: string;
  remember_me: boolean;
}

async function withSession(promise: Promise<AuthSessionResponse>): Promise<AuthSessionResponse> {
  const body = await promise;
  setCsrfToken(body.csrf_token);
  return body;
}

export function authSignup(input: SignupInput): Promise<AuthSessionResponse> {
  return withSession(
    sendJson("/api/v1/auth/signup", jsonBody("POST", input), { recoverAuth: false }),
  );
}

export function authLogin(input: LoginInput): Promise<AuthSessionResponse> {
  return withSession(
    sendJson("/api/v1/auth/login", jsonBody("POST", input), { recoverAuth: false }),
  );
}

/** The current session, or null when signed out. Never triggers a redirect. */
export async function authMe(): Promise<AuthSessionResponse | null> {
  const response = await rawFetch(AUTH_ME_PATH);
  if (response.status === 401) {
    setCsrfToken(null);
    return null;
  }
  if (!response.ok) {
    await readError(response);
  }
  const body = (await response.json()) as AuthSessionResponse;
  setCsrfToken(body.csrf_token);
  return body;
}

/** Rotate the session token. Null when the session can no longer be refreshed. */
export async function authRefresh(): Promise<AuthSessionResponse | null> {
  const response = await rawFetch(AUTH_REFRESH_PATH, { method: "POST" });
  if (response.status === 401) {
    setCsrfToken(null);
    return null;
  }
  if (!response.ok) {
    await readError(response);
  }
  const body = (await response.json()) as AuthSessionResponse;
  setCsrfToken(body.csrf_token);
  return body;
}

export async function authLogout(): Promise<void> {
  try {
    const response = await apiFetch("/api/v1/auth/logout", { method: "POST" }, { recoverAuth: false });
    if (response.status === 403 && (await errorCode(response)) === "CSRF_FAILED" && (await reloadCsrfToken())) {
      await rawFetch("/api/v1/auth/logout", { method: "POST" });
    }
  } finally {
    setCsrfToken(null);
  }
}

export function requestPasswordReset(email: string): Promise<MessageResponse> {
  return sendJson("/api/v1/auth/forgot-password", jsonBody("POST", { email }), {
    recoverAuth: false,
  });
}

export function resetPassword(
  token: string,
  password: string,
  confirmPassword: string,
): Promise<MessageResponse> {
  return sendJson(
    "/api/v1/auth/reset-password",
    jsonBody("POST", { token, password, confirm_password: confirmPassword }),
    { recoverAuth: false },
  );
}

export function changePassword(
  currentPassword: string,
  newPassword: string,
  confirmPassword: string,
): Promise<AuthSessionResponse> {
  return withSession(
    sendJson(
      "/api/v1/auth/change-password",
      jsonBody("POST", {
        current_password: currentPassword,
        new_password: newPassword,
        confirm_password: confirmPassword,
      }),
    ),
  );
}

export function updateProfile(fullName: string): Promise<AuthUser> {
  return sendJson("/api/v1/auth/me", jsonBody("PATCH", { full_name: fullName }));
}

// ── Medical-analysis API (all require a signed-in owner) ────────────────────

export function fetchHealth(): Promise<HealthResponse> {
  return getJson<HealthResponse>("/api/v1/health");
}

export function fetchModelInfo(): Promise<ModelInfoResponse> {
  return getJson<ModelInfoResponse>("/api/v1/model/info");
}

export function createCase(): Promise<CaseCreateResponse> {
  return sendJson<CaseCreateResponse>("/api/v1/cases", { method: "POST" });
}

export function fetchCase(caseId: string): Promise<CaseResponse> {
  return getJson<CaseResponse>(`/api/v1/cases/${caseId}`);
}

export async function completeCase(
  caseId: string,
  uploadToken?: string | null,
  uploadBaseUrl?: string | null,
): Promise<CaseResponse> {
  const directBase = resolveDirectUploadBaseUrl(uploadBaseUrl);

  // If uploadToken and directBase are available, prioritize completing directly
  // against the backend. This eliminates Vercel's proxy rewrite timeout completely.
  if (uploadToken && directBase) {
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const response = await fetch(`${directBase}/api/v1/upload/${encodeURIComponent(caseId)}/complete`, {
          method: "POST",
          headers: {
            Accept: "application/json",
            Authorization: `Bearer ${uploadToken}`,
          },
        });
        if (response.ok) {
          return (await response.json()) as CaseResponse;
        }
        if (response.status >= 500 && attempt === 0) {
          await new Promise((resolve) => setTimeout(resolve, 1000));
          continue;
        }
        break;
      } catch {
        if (attempt === 0) {
          await new Promise((resolve) => setTimeout(resolve, 1000));
          continue;
        }
      }
    }
  }

  // Fallback / standard path: calls POST /api/v1/cases/${caseId}/complete with retry
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      return await sendJson<CaseResponse>(`/api/v1/cases/${caseId}/complete`, { method: "POST" });
    } catch (error) {
      if (
        attempt === 0 &&
        error instanceof ApiError &&
        (error.status === 502 || error.status === 503 || error.status === 504 || error.status === 0)
      ) {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        continue;
      }
      throw error;
    }
  }
  return sendJson<CaseResponse>(`/api/v1/cases/${caseId}/complete`, { method: "POST" });
}

export interface PredictAcceptedResponse {
  job_id: string;
  case_id: string;
  status: string;
  inference: string;
  message: string;
}

export function predictCase(caseId: string): Promise<PredictAcceptedResponse> {
  return sendJson<PredictAcceptedResponse>(`/api/v1/cases/${caseId}/predict`, { method: "POST" });
}

/** The signed-in user's most recent jobs, newest first. */
export function fetchCases(limit = 25, offset = 0): Promise<CaseListResponse> {
  return getJson<CaseListResponse>(`/api/v1/cases?limit=${limit}&offset=${offset}`);
}

/** Delete a case, its jobs, its results and its files. Irreversible. */
export async function deleteCase(caseId: string): Promise<void> {
  const response = await apiFetch(`/api/v1/cases/${encodeURIComponent(caseId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    await readError(response);
  }
}

/**
 * Download this result's measurements as CSV.
 *
 * The browser does the saving: the CSV is fetched through `apiFetch` so the
 * session cookie, CSRF header and 401-refresh all apply exactly as they do to
 * every other request, then handed to a temporary object URL. A plain anchor to
 * the API path would bypass that and fail on an expired session.
 */
export async function downloadMeasurementsCsv(resultId: string): Promise<void> {
  const path = `/api/v1/results/${encodeURIComponent(resultId)}/measurements.csv`;
  await downloadToDisk(path, `measurements_${resultId}.csv`);
}

/** Download this result's segmentation NIfTI. */
export async function downloadSegmentation(resultId: string): Promise<void> {
  const path = `/api/v1/results/${encodeURIComponent(
    resultId,
  )}/artifacts/segmentation?download=true`;
  await downloadToDisk(path, `segmentation_${resultId}.nii.gz`);
}

async function downloadToDisk(path: string, fallbackFilename: string): Promise<void> {
  const response = await apiFetch(path);
  if (!response.ok) {
    await readError(response);
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filenameFromDisposition(response, fallbackFilename);
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    // Revoking immediately after click() is safe: the navigation the click
    // starts has already captured the blob.
    URL.revokeObjectURL(url);
  }
}

/** Prefer the server's filename so a download is named by the result it came from. */
function filenameFromDisposition(response: Response, fallback: string): string {
  const disposition = response.headers.get("content-disposition");
  const match = disposition?.match(/filename="?([^";]+)"?/i);
  return match?.[1] ?? fallback;
}

export function fetchSubjects(): Promise<SubjectListResponse> {
  return getJson<SubjectListResponse>("/api/v1/subjects");
}

export function createSubject(label: string): Promise<SubjectResponse> {
  return sendJson<SubjectResponse>("/api/v1/subjects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label }),
  });
}

export function fetchSubjectTimeline(subjectId: string): Promise<SubjectTimelineResponse> {
  return getJson<SubjectTimelineResponse>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/timeline`,
  );
}

export async function deleteSubject(subjectId: string): Promise<void> {
  const response = await apiFetch(`/api/v1/subjects/${encodeURIComponent(subjectId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    await readError(response);
  }
}

/** Attach a case to a subject and place it in time. Touches no imaging or result. */
export function updateCaseTimepoint(
  caseId: string,
  update: CaseTimepointUpdate,
): Promise<CaseResponse> {
  return sendJson<CaseResponse>(`/api/v1/cases/${encodeURIComponent(caseId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(update),
  });
}

export function fetchSubjectRano(subjectId: string): Promise<SubjectRanoResponse> {
  return getJson<SubjectRanoResponse>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/rano`,
  );
}

export function updateSubject(
  subjectId: string,
  update: SubjectUpdate,
): Promise<SubjectResponse> {
  return sendJson<SubjectResponse>(`/api/v1/subjects/${encodeURIComponent(subjectId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(update),
  });
}

export function fetchCaseRano(
  caseId: string,
  criteriaVersion?: string,
): Promise<RanoAssessmentRecordResponse | null> {
  const query = criteriaVersion
    ? `?criteria_version=${encodeURIComponent(criteriaVersion)}`
    : "";
  return getJson<RanoAssessmentRecordResponse | null>(
    `/api/v1/cases/${encodeURIComponent(caseId)}/rano${query}`,
  );
}

/** Store the reader's RANO criteria. The category is derived on read, not here. */
export function saveCaseRano(
  caseId: string,
  input: RanoAssessmentInput,
): Promise<RanoAssessmentRecordResponse> {
  return sendJson<RanoAssessmentRecordResponse>(
    `/api/v1/cases/${encodeURIComponent(caseId)}/rano`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
  );
}

export function fetchTreatmentEvents(
  subjectId: string,
): Promise<TreatmentEventListResponse> {
  return getJson<TreatmentEventListResponse>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/treatment`,
  );
}

export function addTreatmentEvent(
  subjectId: string,
  input: TreatmentEventInput,
): Promise<TreatmentEventResponse> {
  return sendJson<TreatmentEventResponse>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/treatment`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
  );
}

export function updateTreatmentEvent(
  eventId: string,
  input: TreatmentEventInput,
): Promise<TreatmentEventResponse> {
  return sendJson<TreatmentEventResponse>(
    `/api/v1/subjects/treatment/${encodeURIComponent(eventId)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
  );
}

export async function deleteTreatmentEvent(eventId: string): Promise<void> {
  const response = await apiFetch(
    `/api/v1/subjects/treatment/${encodeURIComponent(eventId)}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    await readError(response);
  }
}

export function fetchPathology(
  subjectId: string,
): Promise<PathologyReconciliationResponse> {
  return getJson<PathologyReconciliationResponse>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/pathology`,
  );
}

/** Record the confirmed pathology. Entered, never predicted; alters no output. */
export function savePathology(
  subjectId: string,
  input: PathologyInput,
): Promise<PathologyResponse> {
  return sendJson<PathologyResponse>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/pathology`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
  );
}

export async function deletePathology(subjectId: string): Promise<void> {
  const response = await apiFetch(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/pathology`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    await readError(response);
  }
}

export function fetchClinicalContext(subjectId: string): Promise<ClinicalContextView> {
  return getJson<ClinicalContextView>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/clinical-context`,
  );
}

/** Record demographic and clinical context. Does not start inference. */
export function saveClinicalContext(
  subjectId: string,
  input: ClinicalContextInput,
): Promise<ClinicalContextView> {
  return sendJson<ClinicalContextView>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/clinical-context`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
  );
}

export async function deleteClinicalContext(subjectId: string): Promise<void> {
  const response = await apiFetch(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/clinical-context`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    await readError(response);
  }
}

export function fetchActivity(
  limit = 50,
  offset = 0,
  entityId?: string,
): Promise<ActivityListResponse> {
  const query = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (entityId) query.set("entity_id", entityId);
  return getJson<ActivityListResponse>(`/api/v1/activity?${query.toString()}`);
}

export function fetchResection(subjectId: string): Promise<SubjectResectionResponse> {
  return getJson<SubjectResectionResponse>(
    `/api/v1/subjects/${encodeURIComponent(subjectId)}/resection`,
  );
}

/** Upload a reader-corrected segmentation. The model's own mask is untouched. */
export async function uploadCorrection(
  resultId: string,
  file: File,
  note?: string,
): Promise<CorrectionInfo> {
  const body = new FormData();
  body.append("file", file);
  const query = note ? `?note=${encodeURIComponent(note)}` : "";
  const response = await apiFetch(
    `/api/v1/results/${encodeURIComponent(resultId)}/correction${query}`,
    { method: "PUT", body },
  );
  if (!response.ok) {
    await readError(response);
  }
  return (await response.json()) as CorrectionInfo;
}

export async function deleteCorrection(resultId: string): Promise<void> {
  const response = await apiFetch(
    `/api/v1/results/${encodeURIComponent(resultId)}/correction`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    await readError(response);
  }
}

export function downloadCorrectedSegmentation(resultId: string): Promise<void> {
  return downloadToDisk(
    `/api/v1/results/${encodeURIComponent(resultId)}/artifacts/segmentation-corrected?download=true`,
    `segmentation_corrected_${resultId}.nii.gz`,
  );
}

/** Bytes of the stored reader correction. The model segmentation is a different artifact. */
export async function fetchCorrectedSegmentation(resultId: string): Promise<ArrayBuffer> {
  const response = await apiFetch(
    `/api/v1/results/${encodeURIComponent(resultId)}/artifacts/segmentation-corrected`,
  );
  if (!response.ok) {
    await readError(response);
  }
  return response.arrayBuffer();
}

export function fetchMeasurementsForCase(
  caseId: string,
): Promise<ReaderMeasurementListResponse> {
  return getJson<ReaderMeasurementListResponse>(
    `/api/v1/cases/${encodeURIComponent(caseId)}/measurements`,
  );
}

export function saveMeasurement(
  caseId: string,
  input: ReaderMeasurementInput,
): Promise<ReaderMeasurementResponse> {
  return sendJson<ReaderMeasurementResponse>(
    `/api/v1/cases/${encodeURIComponent(caseId)}/measurements`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
  );
}

export async function deleteMeasurement(measurementId: string): Promise<void> {
  const response = await apiFetch(
    `/api/v1/cases/measurements/${encodeURIComponent(measurementId)}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    await readError(response);
  }
}

export function fetchKeyImages(caseId: string): Promise<KeyImageListResponse> {
  return getJson<KeyImageListResponse>(
    `/api/v1/cases/${encodeURIComponent(caseId)}/key-images`,
  );
}

export function saveKeyImage(
  caseId: string,
  input: KeyImageInput,
): Promise<KeyImageResponse> {
  return sendJson<KeyImageResponse>(
    `/api/v1/cases/${encodeURIComponent(caseId)}/key-images`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
  );
}

export async function deleteKeyImage(keyImageId: string): Promise<void> {
  const response = await apiFetch(
    `/api/v1/cases/key-images/${encodeURIComponent(keyImageId)}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    await readError(response);
  }
}

// ─── Captured slice images ──────────────────────────────────────────────────
//
// A capture is multipart on purpose: the PNG and its view reference travel in
// one request, so there is no window in which a stored image exists without the
// view it is a rendering of.

function captureFormData(blob: Blob, view: SliceCaptureView): FormData {
  const body = new FormData();
  body.append("file", blob, "slice.png");
  body.append("modality", view.modality);
  body.append("plane", view.plane);
  body.append("slice_index", String(view.slice_index));
  body.append("window_p_low", String(view.window_p_low));
  body.append("window_p_high", String(view.window_p_high));
  body.append("brightness", String(view.brightness));
  body.append("contrast", String(view.contrast));
  body.append("overlay_visible", String(view.overlay_visible));
  body.append("displayed_provenance_verdict", view.displayed_provenance_verdict);
  // Omitted rather than sent empty when no overlay was drawn: the server
  // refuses settings that describe an overlay which is not in the image.
  if (view.overlay_visible) {
    body.append("overlay_opacity", String(view.overlay_opacity ?? ""));
    body.append("view_mode", view.view_mode ?? "");
    for (const label of view.regions_visible) {
      body.append("regions_visible", String(label));
    }
  }
  if (view.caption) {
    body.append("caption", view.caption);
  }
  return body;
}

/** Store a captured slice PNG with the view it is a rendering of. */
export async function uploadSliceCapture(
  resultId: string,
  blob: Blob,
  view: SliceCaptureView,
): Promise<SliceCaptureResponse> {
  const response = await apiFetch(
    `/api/v1/results/${encodeURIComponent(resultId)}/captures`,
    { method: "POST", body: captureFormData(blob, view) },
  );
  if (!response.ok) {
    await readError(response);
  }
  return (await response.json()) as SliceCaptureResponse;
}

export function fetchSliceCaptures(resultId: string): Promise<SliceCaptureListResponse> {
  return getJson<SliceCaptureListResponse>(
    `/api/v1/results/${encodeURIComponent(resultId)}/captures`,
  );
}

/**
 * One capture's PNG bytes.
 *
 * Fetched through `apiFetch` rather than pointed at from an `<img src>`: the
 * endpoint is session-authenticated, and an image element would bypass the
 * cookie, CSRF and 401-refresh handling that every other request gets.
 */
export async function fetchSliceCaptureImage(
  resultId: string,
  captureId: string,
): Promise<Blob> {
  const response = await apiFetch(
    `/api/v1/results/${encodeURIComponent(resultId)}/captures/${encodeURIComponent(captureId)}`,
  );
  if (!response.ok) {
    await readError(response);
  }
  return await response.blob();
}

/** Download one capture as a file, named by the result and the view. */
export async function downloadSliceCapture(
  resultId: string,
  captureId: string,
): Promise<void> {
  const path =
    `/api/v1/results/${encodeURIComponent(resultId)}/captures/` +
    `${encodeURIComponent(captureId)}?download=true`;
  await downloadToDisk(path, `capture_${captureId}.png`);
}

export async function deleteSliceCapture(
  resultId: string,
  captureId: string,
): Promise<void> {
  const response = await apiFetch(
    `/api/v1/results/${encodeURIComponent(resultId)}/captures/${encodeURIComponent(captureId)}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    await readError(response);
  }
}

export function fetchJobs(limit = 20): Promise<JobStatusResponse[]> {
  return getJson<JobStatusResponse[]>(`/api/v1/jobs?limit=${limit}`);
}

export function fetchJob(jobId: string): Promise<JobStatusResponse> {
  return getJson<JobStatusResponse>(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
}

export function fetchResult(resultId: string): Promise<ResultResponse> {
  return getJson<ResultResponse>(`/api/v1/results/${encodeURIComponent(resultId)}`);
}

export function fetchMeasurements(resultId: string): Promise<Measurements> {
  return getJson<Measurements>(`/api/v1/results/${encodeURIComponent(resultId)}/measurements`);
}

export function fetchReport(resultId: string): Promise<ReportResponse> {
  return getJson<ReportResponse>(`/api/v1/results/${encodeURIComponent(resultId)}/report`);
}

/**
 * Ask the server to assemble a PDF of this result and the captures named here.
 *
 * The browser already rendered those slices and stored the PNGs. This request
 * sends their identifiers only — not a verdict, a model version, or image bytes.
 * The response is the PDF, fetched through `apiFetch` so the session applies.
 */
export async function requestReportPdf(
  resultId: string,
  captureIds: string[],
): Promise<{ blob: Blob; filename: string }> {
  const response = await apiFetch(
    `/api/v1/results/${encodeURIComponent(resultId)}/report.pdf`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ capture_ids: captureIds }),
    },
  );
  if (!response.ok) {
    await readError(response);
  }
  return {
    blob: await response.blob(),
    filename: filenameFromDisposition(response, `report_${resultId}.pdf`),
  };
}

export function fetchIngestProfile(): Promise<IngestProfileDocument> {
  return getJson<IngestProfileDocument>("/api/v1/deidentification/profiles/ingest-nifti-v1");
}

export function fetchTumorBoardPreview(caseId: string): Promise<TumorBoardPreview> {
  return getJson<TumorBoardPreview>(
    `/api/v1/cases/${encodeURIComponent(caseId)}/tumor-board-packet`,
  );
}

/**
 * Assemble the tumor board packet.
 *
 * Capture ids only. There is no flag to turn de-identification off; the server
 * rejects one. The PDF is fetched through `apiFetch` so the session applies.
 */
export async function requestTumorBoardPacket(
  caseId: string,
  captureIds: string[],
): Promise<{ blob: Blob; filename: string }> {
  const response = await apiFetch(
    `/api/v1/cases/${encodeURIComponent(caseId)}/tumor-board-packet.pdf`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ capture_ids: captureIds }),
    },
  );
  if (!response.ok) {
    await readError(response);
  }
  return {
    blob: await response.blob(),
    filename: filenameFromDisposition(response, `tumor_board_${caseId}.pdf`),
  };
}

export function resolveDirectUploadBaseUrl(serverUrl?: string | null): string | null {
  // If the backend returned an explicit external URL (e.g. HF Space), use it.
  if (serverUrl && !serverUrl.includes(".vercel.app") && !serverUrl.includes("0.0.0.0")) {
    return serverUrl.replace(/\/$/, "");
  }
  // When running on Vercel, resolve directly to the Hugging Face backend Space
  // to avoid Vercel's 4.5 MB request body limit on proxy rewrites.
  if (typeof window !== "undefined" && window.location.hostname.endsWith(".vercel.app")) {
    const configuredDirect = import.meta.env.VITE_DIRECT_API_URL || import.meta.env.VITE_API_URL;
    if (configuredDirect && !configuredDirect.includes(".vercel.app")) {
      return configuredDirect.replace(/\/$/, "");
    }
    return "https://jagadish16-ojt-5-backend.hf.space";
  }
  // Local development:
  if (serverUrl && !serverUrl.includes("0.0.0.0")) {
    return serverUrl.replace(/\/$/, "");
  }
  const base = apiBaseUrl();
  return base || null;
}

export async function uploadCaseFile(
  caseId: string,
  modality: string,
  file: File,
  onProgress: (percent: number) => void,
  /** When provided, the file is streamed directly to the backend (bypassing
   *  the Vercel proxy's 4.5 MB body limit) using the scoped upload token. */
  uploadToken?: string | null,
  /** Absolute URL of the backend for direct uploads. */
  uploadBaseUrl?: string | null,
): Promise<CaseResponse> {
  // Direct upload path: stream to the backend using the scoped upload token.
  // No cookies, no CSRF header — the upload token IS the credential.
  const directBase = resolveDirectUploadBaseUrl(uploadBaseUrl);
  if (uploadToken && directBase) {
    try {
      return await directUploadOnce(directBase, caseId, modality, file, onProgress, uploadToken);
    } catch (error) {
      // If a transient 502, 503, 504, or network drop occurs during direct streaming,
      // wait 1.5 seconds and retry once before failing.
      if (error instanceof ApiError && (error.status === 502 || error.status === 503 || error.status === 504 || error.status === 0)) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        return directUploadOnce(directBase, caseId, modality, file, onProgress, uploadToken);
      }
      throw error;
    }
  }

  // Fallback: same-origin upload through Vercel proxy (local dev / small files).
  try {
    return await proxiedUploadOnce(caseId, modality, file, onProgress);
  } catch (error) {
    // Same bounded recovery as apiFetch, for the XHR path (needed for progress).
    if (error instanceof ApiError && error.status === 401 && (await refreshSessionOnce())) {
      return proxiedUploadOnce(caseId, modality, file, onProgress).catch((retryError: unknown) => {
        if (retryError instanceof ApiError && retryError.status === 401) notifyUnauthenticated();
        throw retryError;
      });
    }
    if (error instanceof ApiError && error.status === 401) {
      notifyUnauthenticated();
    }
    if (error instanceof ApiError && error.code === "CSRF_FAILED" && (await reloadCsrfToken())) {
      return proxiedUploadOnce(caseId, modality, file, onProgress);
    }
    throw error;
  }
}

/** Stream a file directly to the backend using a scoped upload token.
 *  This bypasses Vercel's 4.5 MB proxy rewrite limit entirely. */
function directUploadOnce(
  baseUrl: string,
  caseId: string,
  modality: string,
  file: File,
  onProgress: (percent: number) => void,
  uploadToken: string,
): Promise<CaseResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file, file.name);

    xhr.open("POST", `${baseUrl}/api/v1/upload/${caseId}/files/${modality}`);
    xhr.responseType = "json";
    // No cookies needed — the upload token is the sole credential.
    xhr.withCredentials = false;
    xhr.setRequestHeader("Accept", "application/json");
    xhr.setRequestHeader("Authorization", `Bearer ${uploadToken}`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response as CaseResponse);
        return;
      }
      reject(parseApiError(xhr.status, xhr.response));
    };
    xhr.onerror = () => {
      reject(parseApiError(0, { detail: "Network request failed.", error: "NETWORK_ERROR" }));
    };
    xhr.send(form);
  });
}

/** Upload through the Vercel proxy (cookie-authenticated, same-origin). */
function proxiedUploadOnce(
  caseId: string,
  modality: string,
  file: File,
  onProgress: (percent: number) => void,
): Promise<CaseResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file, file.name);

    xhr.open("POST", `${apiBaseUrl()}/api/v1/cases/${caseId}/files/${modality}`);
    xhr.responseType = "json";
    xhr.withCredentials = true;
    xhr.setRequestHeader("Accept", "application/json");
    const csrf = getCsrfToken();
    if (csrf) {
      xhr.setRequestHeader("X-CSRF-Token", csrf);
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response as CaseResponse);
        return;
      }
      reject(parseApiError(xhr.status, xhr.response));
    };
    xhr.onerror = () => {
      reject(parseApiError(0, { detail: "Network request failed.", error: "NETWORK_ERROR" }));
    };
    xhr.send(form);
  });
}

/**
 * Fetch a case-level NIfTI artifact as an ArrayBuffer.
 *
 * The medical viewer uses this for the four input modalities only. A
 * segmentation must be fetched per result via {@link fetchResultSegmentation}.
 *
 * @param caseId   - UUID of the case
 * @param artifact - Allowlisted artifact name (t1, t1ce, t2, flair, segmentation)
 * @returns Raw ArrayBuffer containing the NIfTI file bytes
 */
export async function fetchArtifact(
  caseId: string,
  artifact: string,
): Promise<ArrayBuffer> {
  const response = await apiFetch(
    `/api/v1/cases/${encodeURIComponent(caseId)}/artifacts/${encodeURIComponent(artifact)}`,
  );
  if (!response.ok) {
    await readError(response);
  }
  return response.arrayBuffer();
}

/**
 * The study's optional reference volume, or `present: false` when it has none.
 *
 * This is not an artifact of the four-modality contract. The file bytes, when
 * present, come from {@link fetchReferenceVolumeFile}.
 */
export function fetchReferenceVolume(caseId: string): Promise<ReferenceVolumeView> {
  return getJson<ReferenceVolumeView>(
    `/api/v1/cases/${encodeURIComponent(caseId)}/reference-volume`,
  );
}

/** Store or replace the study's reference volume. Does not start inference. */
export async function uploadReferenceVolume(
  caseId: string,
  file: File,
  referenceType: ReferenceType,
): Promise<ReferenceVolumeView> {
  const body = new FormData();
  body.append("file", file);
  body.append("reference_type", referenceType);
  const response = await apiFetch(
    `/api/v1/cases/${encodeURIComponent(caseId)}/reference-volume`,
    { method: "POST", body },
  );
  if (!response.ok) {
    await readError(response);
  }
  return (await response.json()) as ReferenceVolumeView;
}

/** Remove the reference volume only. Primary MRI and results stay. */
export async function deleteReferenceVolume(caseId: string): Promise<void> {
  const response = await apiFetch(
    `/api/v1/cases/${encodeURIComponent(caseId)}/reference-volume`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    await readError(response);
  }
}

/** The stored reference NIfTI. The download name is not a filesystem path. */
export async function fetchReferenceVolumeFile(caseId: string): Promise<ArrayBuffer> {
  const response = await apiFetch(
    `/api/v1/cases/${encodeURIComponent(caseId)}/reference-volume/file`,
  );
  if (!response.ok) {
    await readError(response);
  }
  return response.arrayBuffer();
}


/**
 * Fetch the segmentation produced by one specific result.
 *
 * The backend serves the file from that result's own job directory and
 * verifies it against the SHA-256 recorded when the job ran, so a viewer
 * opened for an older job can never receive a newer job's segmentation.
 */
export async function fetchResultSegmentation(resultId: string): Promise<ArrayBuffer> {
  const response = await apiFetch(
    `/api/v1/results/${encodeURIComponent(resultId)}/artifacts/segmentation`,
  );
  if (!response.ok) {
    await readError(response);
  }
  return response.arrayBuffer();
}

export interface VoiceSessionResponse {
  provider: string;
  client_secret: string;
  expires_at: number | null;
  connect_url: string;
  model: string;
  tool_names: string[];
}

/** Mint a short-lived realtime voice session. The provider key stays server-side. */
export function createVoiceSession(): Promise<VoiceSessionResponse> {
  return sendJson<VoiceSessionResponse>("/api/v1/voice/session", { method: "POST", cache: "no-store" });
}

export interface DicomStageView {
  name: string;
  status: string;
  detail?: string | null;
}

export interface DicomSeriesView {
  series_instance_uid: string;
  series_description: string | null;
  suggested_modality: string | null;
  assigned_modality: string | null;
  decision: string;
  evidence: string[];
  excluded_reason: string | null;
  echo_time: number | null;
  repetition_time: number | null;
  inversion_time: number | null;
  contrast_agent: string | null;
}

export interface DicomStudyView {
  study_row_id: string;
  case_id: string;
  transport: string;
  status: string;
  inference_eligible: boolean;
  error_code: string | null;
  error_detail: string | null;
  reader_intervention_possible: boolean;
  retry_possible: boolean;
  disclaimer: string;
  display_calibration_note: string;
  profile: string;
  profile_version: number;
  deidentification_profile: string;
  stages: DicomStageView[];
  series: DicomSeriesView[];
  similarity: { status: string; treated_as_pass?: boolean; source?: string | null };
  job_id: string | null;
  runs: { run_id: string; status: string; attempt: number; inference_eligible: boolean }[];
  /** ED-15 research-demonstration handoff; null unless the server attempted it. */
  handoff?: DicomHandoffView | null;
  /** The ordinary PREDICT job queued by the handoff; null when none was queued. */
  prediction?: { job_id: string; status: string | null; error_code: string | null } | null;
}

export interface DicomHandoffView {
  ok: boolean;
  mode: string;
  label: string;
  note: string;
  channel_order: string[];
  inputs_sha256: Record<string, string>;
  inference_source: string | null;
  model_version: string | null;
  display_space: string;
  recorded_at: string;
  problems: string[];
}

export interface DicomProfile {
  profile: string;
  enhanced_mr: string;
  clinical_validation: boolean;
  sri24_registration: string;
  skull_stripping: string;
  display_calibration_note: string;
}

export function fetchDicomProfile(): Promise<DicomProfile> {
  return getJson<DicomProfile>("/api/v1/dicom/profile");
}

export function fetchDicomStudy(studyRowId: string): Promise<DicomStudyView> {
  return getJson<DicomStudyView>(`/api/v1/dicom/studies/${encodeURIComponent(studyRowId)}`);
}

export async function uploadDicomStudy(files: File[]): Promise<DicomStudyView> {
  const body = new FormData();
  for (const file of files) {
    body.append("files", file);
  }
  const response = await apiFetch("/api/v1/dicom/studies", { method: "POST", body });
  if (!response.ok) {
    await readError(response);
  }
  return (await response.json()) as DicomStudyView;
}

export function confirmDicomModalities(
  studyRowId: string,
  assignments: { series_instance_uid: string; modality: string; reason?: string }[],
): Promise<DicomStudyView> {
  return sendJson<DicomStudyView>(
    `/api/v1/dicom/studies/${encodeURIComponent(studyRowId)}/modality-confirmation`,
    jsonBody("POST", { assignments }),
  );
}
