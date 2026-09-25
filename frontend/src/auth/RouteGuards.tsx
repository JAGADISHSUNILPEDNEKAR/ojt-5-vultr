import { Navigate, Outlet, useLocation, useSearchParams } from "react-router-dom";

import { useAuth } from "./AuthContext";
import { safeNextPath } from "./validation";

export function SessionCheckScreen() {
  return (
    <div
      className="flex min-h-screen items-center justify-center bg-paper-50"
      role="status"
      aria-live="polite"
    >
      <div className="flex items-center gap-3 text-sm text-ink-500">
        <span
          aria-hidden="true"
          className="h-4 w-4 animate-spin rounded-full border-2 border-accent-600/30 border-t-accent-700"
        />
        Checking your session…
      </div>
    </div>
  );
}

/**
 * Renders protected routes only once the session is known to be valid.
 * Nothing protected mounts (and no medical data is requested) before then.
 */
export function RequireAuth() {
  const { isAuthenticated, isLoading, signOutReason } = useAuth();
  const location = useLocation();

  if (isLoading) {
    return <SessionCheckScreen />;
  }
  if (!isAuthenticated) {
    if (signOutReason === "user") {
      return <Navigate to="/login" replace state={{ notice: "You have been signed out." }} />;
    }
    // Remember where the user was going so sign-in can take them back there.
    const next = `${location.pathname}${location.search}${location.hash}`;
    const state =
      signOutReason === "expired"
        ? { notice: "Your session has expired. Sign in again to continue.", noticeTone: "info" }
        : undefined;
    return <Navigate to={`/login?next=${encodeURIComponent(next)}`} replace state={state} />;
  }
  return <Outlet />;
}

/** Login/signup/password pages: signed-in users are sent on to the app. */
export function PublicOnly() {
  const { isAuthenticated, isLoading } = useAuth();
  const [params] = useSearchParams();

  if (isLoading) {
    return <SessionCheckScreen />;
  }
  if (isAuthenticated) {
    return <Navigate to={safeNextPath(params.get("next"))} replace />;
  }
  return <Outlet />;
}
