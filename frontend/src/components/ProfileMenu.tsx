import { useEffect, useId, useRef, useState } from "react";
import { Link } from "react-router-dom";

import { useAuth } from "../auth/AuthContext";

export function initialsOf(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  const letters = parts.length > 1 ? [parts[0]![0], parts[parts.length - 1]![0]] : [parts[0]?.[0]];
  return letters.filter(Boolean).join("").toUpperCase() || "?";
}

/** Signed-in identity and account actions in the workbench header. */
export function ProfileMenu() {
  const { user, logout } = useAuth();
  const [open, setOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const panelId = useId();
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointer = (event: MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        buttonRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  if (!user) return null;

  async function onSignOut() {
    setSigningOut(true);
    // The route guard sends the user to /login once state clears.
    await logout();
  }

  const itemClass = "block w-full px-4 py-2 text-left text-sm text-ink-900 hover:bg-paper-100";

  return (
    <div ref={rootRef} className="relative">
      <button
        ref={buttonRef}
        type="button"
        aria-expanded={open}
        aria-controls={panelId}
        aria-label={`Account menu for ${user.full_name}`}
        onClick={() => setOpen((value) => !value)}
        className="flex items-center gap-2 border border-transparent px-1 py-1 hover:border-ink-900/10"
      >
        <span
          aria-hidden="true"
          className="flex h-8 w-8 items-center justify-center bg-accent-700 text-xs font-semibold text-white"
        >
          {initialsOf(user.full_name)}
        </span>
        <span className="hidden max-w-[10rem] truncate text-sm font-medium text-ink-950 sm:block">
          {user.full_name}
        </span>
        <span aria-hidden="true" className="text-xs text-ink-500">
          ▾
        </span>
      </button>

      {open ? (
        <div
          id={panelId}
          className="absolute right-0 z-40 mt-2 w-64 border border-ink-900/10 bg-white shadow-lg"
        >
          <div className="border-b border-ink-900/10 px-4 py-3">
            <p className="truncate text-sm font-semibold text-ink-950">{user.full_name}</p>
            <p className="truncate text-sm text-ink-500">{user.email}</p>
          </div>
          <nav aria-label="Account" className="py-1">
            <Link to="/app/account" className={itemClass} onClick={() => setOpen(false)}>
              Profile
            </Link>
            <Link to="/app/account#security" className={itemClass} onClick={() => setOpen(false)}>
              Settings
            </Link>
          </nav>
          <div className="border-t border-ink-900/10 py-1">
            <button type="button" className={itemClass} onClick={onSignOut} disabled={signingOut}>
              {signingOut ? "Signing out…" : "Sign out"}
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
