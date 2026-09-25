import {
  parseApiError,
  type CaseCreateResponse,
  type CaseResponse,
  type HealthResponse,
  type JobStatusResponse,
  type Measurements,
  type ModelInfoResponse,
  type ReportResponse,
  type ResultResponse,
} from "../types/api";

export function apiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_URL;
  if (configured === undefined || configured === "") {
    return "";
  }
  return configured.replace(/\/$/, "");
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
  const response = await fetch(`${apiBaseUrl()}${path}`, {
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    await readError(response);
  }
  return (await response.json()) as T;
}

async function sendJson<T>(path: string, init: RequestInit): Promise<T> {
  const response = await fetch(`${apiBaseUrl()}${path}`, {
    ...init,
    headers: { Accept: "application/json", ...init.headers },
  });
  if (!response.ok) {
    await readError(response);
  }
  return (await response.json()) as T;
}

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

export function completeCase(caseId: string): Promise<CaseResponse> {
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

export function uploadCaseFile(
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
  const response = await fetch(
    `${apiBaseUrl()}/api/v1/cases/${encodeURIComponent(caseId)}/artifacts/${encodeURIComponent(artifact)}`,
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
  const response = await fetch(
    `${apiBaseUrl()}/api/v1/results/${encodeURIComponent(resultId)}/artifacts/segmentation`,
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
