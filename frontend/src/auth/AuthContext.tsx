import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import {
  authLogin,
  authLogout,
  authMe,
  authRefresh,
  authSignup,
  type LoginInput,
  type SignupInput,
} from "../lib/api";
import type { AuthUser } from "../types/api";
import { onUnauthenticated } from "./session";

export interface AuthContextValue {
  user: AuthUser | null;
  isAuthenticated: boolean;
  /** True until the startup session check has answered. */
  isLoading: boolean;
  login: (input: LoginInput) => Promise<AuthUser>;
  signup: (input: SignupInput) => Promise<AuthUser>;
  logout: () => Promise<void>;
  /** Rotate the session and re-read the user; signs the UI out if it has expired. */
  refreshSession: () => Promise<AuthUser | null>;
  /** Replace the cached user after a profile edit. */
  setUser: (user: AuthUser) => void;
  /** Why the user is signed out: they chose to, or their session ended. */
  signOutReason: SignOutReason;
  /** One-time confirmation shown by the app shell (e.g. after sign-up). */
  flash: string | null;
  dismissFlash: () => void;
}

export type SignOutReason = "user" | "expired" | null;

const AuthContext = createContext<AuthContextValue | null>(null);

// Re-validate after the tab has been in the background this long, so a
// session ended elsewhere (logout, password change) is noticed on return.
const REVALIDATE_AFTER_MS = 5 * 60 * 1000;

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUserState] = useState<AuthUser | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [flash, setFlash] = useState<string | null>(null);
  const [signOutReason, setSignOutReason] = useState<SignOutReason>(null);
  const lastCheck = useRef(0);
  const userRef = useRef<AuthUser | null>(null);
  userRef.current = user;

  useEffect(() => {
    let cancelled = false;
    authMe()
      .then((session) => {
        if (!cancelled) setUserState(session?.user ?? null);
      })
      .catch(() => {
        // Backend unreachable: treat as signed out; login will surface the error.
        if (!cancelled) setUserState(null);
      })
      .finally(() => {
        lastCheck.current = Date.now();
        if (!cancelled) setIsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Any API call that finds the session gone signs the UI out; the route
  // guard then redirects to /login with the current location preserved.
  useEffect(() => {
    onUnauthenticated(() => {
      if (userRef.current) setSignOutReason("expired");
      setUserState(null);
    });
    return () => onUnauthenticated(null);
  }, []);

  const refreshSession = useCallback(async () => {
    lastCheck.current = Date.now();
    try {
      const session = await authRefresh();
      if (!session) setSignOutReason("expired");
      setUserState(session?.user ?? null);
      return session?.user ?? null;
    } catch {
      return null; // transient failure: keep the current state
    }
  }, []);

  useEffect(() => {
    if (!user) return;
    const onVisible = () => {
      if (document.visibilityState === "visible" && Date.now() - lastCheck.current > REVALIDATE_AFTER_MS) {
        void refreshSession();
      }
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => document.removeEventListener("visibilitychange", onVisible);
  }, [user, refreshSession]);

  const login = useCallback(async (input: LoginInput) => {
    const session = await authLogin(input);
    setSignOutReason(null);
    setUserState(session.user);
    return session.user;
  }, []);

  const signup = useCallback(async (input: SignupInput) => {
    const session = await authSignup(input);
    setFlash(`Account created. Welcome, ${session.user.full_name}.`);
    setSignOutReason(null);
    setUserState(session.user);
    return session.user;
  }, []);

  const logout = useCallback(async () => {
    try {
      await authLogout();
    } finally {
      // Signed out locally even if the network call failed.
      setFlash(null);
      setSignOutReason("user");
      setUserState(null);
    }
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      isAuthenticated: user !== null,
      isLoading,
      login,
      signup,
      logout,
      refreshSession,
      setUser: setUserState,
      signOutReason,
      flash,
      dismissFlash: () => setFlash(null),
    }),
    [user, isLoading, login, signup, logout, refreshSession, signOutReason, flash],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used inside <AuthProvider>.");
  }
  return context;
}
