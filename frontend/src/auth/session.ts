/**
 * In-memory session bookkeeping shared by the API client and AuthContext.
 *
 * The session credential itself is an HttpOnly cookie the page can never
 * read. The only value held here is the per-session CSRF token, which lives
 * in memory (never localStorage) and is re-fetched from /auth/me on reload.
 */

let csrfToken: string | null = null;
let unauthenticatedHandler: (() => void) | null = null;

export function getCsrfToken(): string | null {
  return csrfToken;
}

export function setCsrfToken(token: string | null): void {
  csrfToken = token;
}

/** AuthContext registers this so any request that finds the session gone signs the UI out. */
export function onUnauthenticated(handler: (() => void) | null): void {
  unauthenticatedHandler = handler;
}

export function notifyUnauthenticated(): void {
  csrfToken = null;
  unauthenticatedHandler?.();
}
