import { vi } from "vitest";

import type { AuthUser } from "../types/api";

export const TEST_USER: AuthUser = {
  id: "user-1",
  full_name: "Ada Lovelace",
  email: "ada@example.com",
  role: "researcher",
  created_at: "2026-09-01T10:00:00Z",
  last_login_at: "2026-09-25T09:00:00Z",
};

export interface RecordedCall {
  method: string;
  path: string;
  headers: Record<string, string>;
  credentials: RequestCredentials | undefined;
  body: unknown;
}

type Handler = (call: RecordedCall) => Response | Promise<Response>;

export function json(status: number, body: unknown): Response {
  return new Response(body === undefined ? null : JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

export function sessionBody(user: AuthUser = TEST_USER, csrf = "csrf-1") {
  return { user, csrf_token: csrf, session_expires_at: "2026-09-26T09:00:00Z" };
}

/**
 * A fake API behind `fetch`. `signedIn` models the HttpOnly cookie: the page
 * cannot see it, only the fake server's answers change.
 */
export function mockBackend(options: { signedIn?: boolean; routes?: Record<string, Handler> } = {}) {
  const state = { signedIn: options.signedIn ?? false };
  const calls: RecordedCall[] = [];

  const defaults: Record<string, Handler> = {
    "GET /api/v1/auth/me": () =>
      state.signedIn ? json(200, sessionBody()) : json(401, { error: "AUTH_REQUIRED", detail: "Sign in to continue." }),
    "POST /api/v1/auth/refresh": () =>
      state.signedIn ? json(200, sessionBody(TEST_USER, "csrf-2")) : json(401, { error: "AUTH_REQUIRED", detail: "Sign in to continue." }),
    "POST /api/v1/auth/logout": () => {
      state.signedIn = false;
      return new Response(null, { status: 204 });
    },
    "GET /api/v1/health": () => json(200, { status: "ok", model_loaded: true, inference_source: "mock" }),
    "GET /api/v1/model/info": () =>
      json(200, {
        checkpoint_id: null,
        dataset_version: null,
        trained_on_split: null,
        headline_metrics: null,
        num_classes: 4,
        input_modalities: ["T1", "T1CE", "T2", "FLAIR"],
        model_loaded: true,
        inference_source: "mock",
        message: "Mock backend",
      }),
    "GET /api/v1/jobs": () => (state.signedIn ? json(200, []) : json(401, { error: "AUTH_REQUIRED", detail: "x" })),
  };
  const routes = { ...defaults, ...options.routes };

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), "http://localhost");
    const method = (init.method ?? "GET").toUpperCase();
    const call: RecordedCall = {
      method,
      path: url.pathname,
      headers: { ...(init.headers as Record<string, string> | undefined) },
      credentials: init.credentials,
      body: typeof init.body === "string" ? JSON.parse(init.body) : init.body ?? null,
    };
    calls.push(call);
    const handler = routes[`${method} ${url.pathname}`];
    if (!handler) {
      return json(404, { error: "NOT_MOCKED", detail: `${method} ${url.pathname}` });
    }
    return handler(call);
  });
  vi.stubGlobal("fetch", fetchMock);

  return {
    state,
    calls,
    fetchMock,
    callsTo: (method: string, path: string) => calls.filter((c) => c.method === method && c.path === path),
  };
}
