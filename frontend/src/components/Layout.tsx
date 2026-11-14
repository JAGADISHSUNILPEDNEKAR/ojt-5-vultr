import { NavLink, Outlet, Link } from "react-router-dom";
import type { ReactNode } from "react";

import { useAuth } from "../auth/AuthContext";
import { DisclaimerBanner } from "./DisclaimerBanner";
import { ProfileMenu } from "./ProfileMenu";

interface LayoutProps {
  children?: ReactNode;
}

export function Layout({ children }: LayoutProps) {
  const { flash, dismissFlash } = useAuth();
  return (
    <div className="flex min-h-screen flex-col">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:bg-white focus:px-3 focus:py-2"
      >
        Skip to main content
      </a>
      <DisclaimerBanner />
      <header className="border-b border-ink-900/10 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-accent-700">
              Multimodal MRI research
            </p>
            <p className="font-display text-xl text-ink-950">
              Tumor Segmentation Workbench
            </p>
          </div>
          <nav aria-label="Primary" className="flex items-center gap-4 text-sm">
            <Link
              to="/"
              className="text-ink-500 hover:text-ink-950 transition-colors"
            >
              ← Landing
            </Link>
            <NavLink
              to="/app"
              end
              className={({ isActive }) =>
                isActive ? "font-semibold text-ink-950" : "text-ink-500 hover:text-ink-950"
              }
            >
              Home
            </NavLink>
            <NavLink
              to="/app/cases"
              className={({ isActive }) =>
                isActive ? "font-semibold text-ink-950" : "text-ink-500 hover:text-ink-950"
              }
            >
              Cases
            </NavLink>
            <NavLink
              to="/app/subjects"
              className={({ isActive }) =>
                isActive ? "font-semibold text-ink-950" : "text-ink-500 hover:text-ink-950"
              }
            >
              Subjects
            </NavLink>
            <NavLink
              to="/app/upload"
              className={({ isActive }) =>
                isActive ? "font-semibold text-ink-950" : "text-ink-500 hover:text-ink-950"
              }
            >
              Upload MRI
            </NavLink>
            <NavLink
              to="/app/dicom"
              className={({ isActive }) =>
                isActive ? "font-semibold text-ink-950" : "text-ink-500 hover:text-ink-950"
              }
            >
              DICOM
            </NavLink>
            <NavLink
              to="/app/activity"
              className={({ isActive }) =>
                isActive ? "font-semibold text-ink-950" : "text-ink-500 hover:text-ink-950"
              }
            >
              Audit Trail
            </NavLink>
            <ProfileMenu />
          </nav>
        </div>
      </header>
      {flash ? (
        <div role="status" className="border-b border-accent-700/20 bg-accent-600/10">
          <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-2 text-sm text-accent-700">
            <p>{flash}</p>
            <button
              type="button"
              onClick={dismissFlash}
              className="font-semibold underline-offset-2 hover:underline"
            >
              Dismiss
            </button>
          </div>
        </div>
      ) : null}
      <main id="main-content" className="flex-1">
        {children ?? <Outlet />}
      </main>
      <footer className="border-t border-ink-900/10 bg-white px-4 py-4 text-sm text-ink-500">
        <p className="mx-auto max-w-6xl">
          BraTS-format T1, T1ce, T2, and FLAIR research workflow. Public
          de-identified research data only. Not a diagnostic device.
        </p>
      </footer>
    </div>
  );
}
