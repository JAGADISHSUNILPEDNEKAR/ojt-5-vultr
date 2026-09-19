/**
 * Internal routing for the merged application.
 * The landing page lives at `/` and the workbench lives at `/app/*`.
 * All links are internal React Router routes — no external URL needed.
 */

export const ROUTES = {
  home: '/app',
  upload: '/app/upload',
  analysis: '/app/cases/:id/analysis',
  results: '/app/cases/:id/results',
} as const

/** Always returns the internal `/app`-prefixed route. */
export function appHref(route: string) {
  return route
}

/** The app is always available since we're in the same SPA. */
export const hasApp = true
