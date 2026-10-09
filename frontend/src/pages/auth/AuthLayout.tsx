import { useId, useState, type InputHTMLAttributes, type ReactNode } from "react";
import { Link } from "react-router-dom";

import "./auth.css";

/**
 * Split layout shared by the sign-in, sign-up and password pages: the
 * workbench's identity on the left, the form on the right. The surface is
 * deliberately the landing page's — dark, hairlined, DM Mono kickers — so
 * signing in continues the story the landing started instead of dropping
 * into a bare white box. See auth.css for the tokens.
 */
export function AuthLayout({
  title,
  subtitle,
  kicker = "Secure access",
  children,
  footer,
}: {
  title: string;
  subtitle?: ReactNode;
  kicker?: string;
  children: ReactNode;
  footer?: ReactNode;
}) {
  return (
    <div className="auth-root">
      <div className="auth-grain" aria-hidden="true" />
      <BrandPanel />
      <main id="main-content" className="auth-main">
        <div className="auth-column">
          <div className="auth-card">
            <p className="auth-eyebrow">
              <span className="auth-dot" aria-hidden="true" />
              {kicker}
            </p>
            <h1 className="auth-title">{title}</h1>
            {subtitle ? <p className="auth-subtitle">{subtitle}</p> : null}
            <div className="auth-content">{children}</div>
          </div>
          {footer ? <div className="auth-switch">{footer}</div> : null}
          <p className="auth-legal">
            <span>Research prototype · Not a medical device</span>
            <span>Not for diagnosis or treatment decisions</span>
            <span>Upload de-identified research data only</span>
          </p>
        </div>
      </main>
    </div>
  );
}

function BrandPanel() {
  return (
    <aside className="auth-aside" aria-label="About the Tumor Segmentation Workbench">
      <Link to="/" className="auth-brand">
        <BrandMark />
        <span>
          <span className="auth-brand-text">Multimodal MRI research</span>
          <span className="auth-brand-name">Tumor Segmentation Workbench</span>
        </span>
      </Link>

      {/* Narrow screens drop the narrative below; this keeps one line of it. */}
      <p className="auth-aside-tagline">
        Brain tumor sub-region segmentation you can inspect, measure and trace.
      </p>

      <div className="auth-narrative">
        <SliceIllustration />
        <h2 className="auth-headline">
          Brain tumor sub-regions you can <em>inspect</em>, measure and trace.
        </h2>
        <p className="auth-lede">
          Upload a four-modality BraTS case (T1, T1ce, T2, FLAIR). A 3D U-Net
          segments necrotic core, edema and enhancing tumor; every result keeps
          its measurements and provenance.
        </p>
        <ul className="auth-points">
          <BrandPoint index="01">Your cases, scans and results are visible only to your account.</BrandPoint>
          <BrandPoint index="02">Imaging data stays inside this service's own processing pipeline.</BrandPoint>
          <BrandPoint index="03">Research and decision-support use only — never a clinical diagnosis.</BrandPoint>
        </ul>
      </div>

      <p className="auth-aside-foot">
        <span>3D U-Net</span>
        <span>·</span>
        <span>BraTS multimodal</span>
        <span>·</span>
        <span>Not clinically validated</span>
      </p>
    </aside>
  );
}

function BrandPoint({ index, children }: { index: string; children: ReactNode }) {
  return (
    <li>
      <span aria-hidden="true">{index}</span>
      <span>{children}</span>
    </li>
  );
}

function BrandMark() {
  // The favicon's stacked-slice mark, built from elements so it can inherit
  // the sheet's colours.
  return (
    <span className="auth-brand-mark" aria-hidden="true">
      <i />
      <i />
      <i />
    </span>
  );
}

/** Schematic axial slice with nested sub-region contours (edema ⊃ core ⊃ enhancing). */
function SliceIllustration() {
  return (
    <figure className="auth-figure">
      <svg
        viewBox="0 0 320 200"
        role="img"
        aria-label="Schematic axial MRI slice with segmented tumor sub-regions"
      >
        <defs>
          <pattern id="auth-grid" width="16" height="16" patternUnits="userSpaceOnUse">
            <path d="M16 0H0V16" fill="none" stroke="rgba(148,163,184,0.08)" strokeWidth="1" />
          </pattern>
          <linearGradient id="auth-sweep-fade" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0" stopColor="#92c3c3" stopOpacity="0" />
            <stop offset="0.5" stopColor="#92c3c3" stopOpacity="0.55" />
            <stop offset="1" stopColor="#92c3c3" stopOpacity="0" />
          </linearGradient>
        </defs>
        <rect width="320" height="200" fill="url(#auth-grid)" />

        {/* corner ticks — the viewport framing used throughout the workbench */}
        <g stroke="rgba(146,195,195,0.3)" strokeWidth="1" fill="none">
          <path d="M6 18V6h12M302 6h12v12M314 182v12h-12M18 194H6v-12" />
        </g>

        {/* skull + brain outline */}
        <ellipse cx="160" cy="100" rx="92" ry="80" fill="none" stroke="rgba(239,236,230,0.22)" strokeWidth="3" />
        <path
          d="M160 26c-44 0-80 32-80 74s36 74 80 74 80-32 80-74-36-74-80-74z"
          fill="rgba(239,236,230,0.06)"
          stroke="rgba(239,236,230,0.35)"
          strokeWidth="1.2"
        />
        <path d="M160 30v140" stroke="rgba(239,236,230,0.14)" strokeWidth="1" />
        <path d="M120 70c10 8 10 22 0 30M200 70c-10 8-10 22 0 30" fill="none" stroke="rgba(239,236,230,0.16)" strokeWidth="1.2" />

        {/* acquisition sweep */}
        <rect className="auth-sweep" x="68" y="26" width="184" height="2" fill="url(#auth-sweep-fade)" />

        {/* edema */}
        <path
          className="auth-contour"
          d="M186 60c22-4 40 12 38 34s-16 38-38 36-34-14-34-34 12-34 34-36z"
          fill="rgba(146,195,195,0.16)"
          stroke="#92c3c3"
          strokeWidth="1.4"
          strokeDasharray="4 3"
        />
        {/* necrotic core */}
        <path d="M190 76c12 0 20 8 20 19s-9 19-20 19-19-8-19-19 7-19 19-19z" fill="rgba(213,171,114,0.22)" stroke="#d5ab72" strokeWidth="1.4" />
        {/* enhancing rim */}
        <circle cx="191" cy="95" r="8" fill="rgba(229,115,115,0.35)" stroke="#e57373" strokeWidth="1.4" />
        {/* crosshair */}
        <path d="M191 40v12M191 138v12M136 95h12M234 95h12" stroke="rgba(239,236,230,0.4)" strokeWidth="1" />
      </svg>
      <figcaption>
        <span><b style={{ background: "#92c3c3" }} />ED edema</span>
        <span><b style={{ background: "#d5ab72" }} />NCR core</span>
        <span><b style={{ background: "#e57373" }} />ET enhancing</span>
      </figcaption>
    </figure>
  );
}

// ── Form primitives ─────────────────────────────────────────────────────────

type InputProps = Omit<InputHTMLAttributes<HTMLInputElement>, "id">;

export function TextField({
  label,
  error,
  hint,
  ...input
}: InputProps & { label: string; error?: string | null; hint?: ReactNode }) {
  const id = useId();
  const describedBy = [error ? `${id}-error` : null, hint ? `${id}-hint` : null]
    .filter(Boolean)
    .join(" ");
  return (
    <div>
      <label htmlFor={id} className="auth-label">
        {label}
      </label>
      <input
        id={id}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy || undefined}
        className="auth-input"
        {...input}
      />
      {hint ? (
        <div id={`${id}-hint`} className="auth-hint">
          {hint}
        </div>
      ) : null}
      {error ? (
        <p id={`${id}-error`} className="auth-error">
          {error}
        </p>
      ) : null}
    </div>
  );
}

export function PasswordField({
  label,
  error,
  children,
  ...input
}: InputProps & { label: string; error?: string | null; children?: ReactNode }) {
  const id = useId();
  const [visible, setVisible] = useState(false);
  return (
    <div>
      <label htmlFor={id} className="auth-label">
        {label}
      </label>
      <div className="auth-input-wrap">
        <input
          id={id}
          type={visible ? "text" : "password"}
          aria-invalid={error ? true : undefined}
          aria-describedby={error ? `${id}-error` : undefined}
          className="auth-input"
          {...input}
        />
        <button
          type="button"
          onClick={() => setVisible((value) => !value)}
          aria-label={visible ? `Hide ${label.toLowerCase()}` : `Show ${label.toLowerCase()}`}
          aria-pressed={visible}
          className="auth-reveal"
        >
          {visible ? "Hide" : "Show"}
        </button>
      </div>
      {children}
      {error ? (
        <p id={`${id}-error`} className="auth-error">
          {error}
        </p>
      ) : null}
    </div>
  );
}

export function FormAlert({
  tone = "error",
  children,
}: {
  tone?: "error" | "success" | "info";
  children: ReactNode;
}) {
  return (
    <div
      role={tone === "error" ? "alert" : "status"}
      className={`auth-alert auth-alert-${tone}`}
    >
      <span>{children}</span>
    </div>
  );
}

export function SubmitButton({
  pending,
  pendingLabel,
  children,
}: {
  pending: boolean;
  pendingLabel: string;
  children: ReactNode;
}) {
  return (
    <button type="submit" disabled={pending} aria-busy={pending || undefined} className="auth-submit">
      {pending ? (
        <>
          <span aria-hidden="true" className="auth-spinner" />
          {pendingLabel}
        </>
      ) : (
        <>
          {children}
          <span aria-hidden="true" className="auth-arrow">
            →
          </span>
        </>
      )}
    </button>
  );
}

export const linkClass = "auth-link";
