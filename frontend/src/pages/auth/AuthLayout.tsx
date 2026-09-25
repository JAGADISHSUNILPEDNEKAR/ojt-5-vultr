import { useId, useState, type InputHTMLAttributes, type ReactNode } from "react";
import { Link } from "react-router-dom";

/**
 * Split layout shared by the sign-in, sign-up and password pages: the
 * workbench's identity on the left, the form on the right. Uses the same
 * tokens as the workbench (paper/ink/accent, square bordered cards).
 */
export function AuthLayout({
  title,
  subtitle,
  children,
  footer,
}: {
  title: string;
  subtitle?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
}) {
  return (
    <div className="flex min-h-screen flex-col bg-paper-50 lg:flex-row">
      <BrandPanel />
      <main
        id="main-content"
        className="flex flex-1 items-start justify-center px-4 py-10 sm:py-16 lg:items-center"
      >
        <div className="w-full max-w-md">
          <div className="border border-ink-900/10 bg-white p-6 sm:p-8">
            <h1 className="font-display text-3xl leading-tight text-ink-950">{title}</h1>
            {subtitle ? <p className="mt-2 text-ink-700">{subtitle}</p> : null}
            <div className="mt-6">{children}</div>
          </div>
          {footer ? <div className="mt-5 text-center text-sm text-ink-700">{footer}</div> : null}
          <p className="mt-8 text-center text-xs leading-relaxed text-ink-500">
            Research prototype. Not a medical device and not for diagnosis or
            treatment decisions. Upload de-identified research data only.
          </p>
        </div>
      </main>
    </div>
  );
}

function BrandPanel() {
  return (
    <aside
      className="relative overflow-hidden bg-ink-950 px-6 py-8 text-paper-50 lg:flex lg:w-[44%] lg:flex-col lg:justify-between lg:px-12 lg:py-12"
      aria-label="About the Tumor Segmentation Workbench"
    >
      <div className="relative z-10">
        <Link to="/" className="inline-flex items-center gap-3 focus-visible:outline-white">
          <BrandMark />
          <span>
            <span className="block text-xs font-semibold uppercase tracking-[0.14em] text-[#92c3c3]">
              Multimodal MRI research
            </span>
            <span className="block font-display text-xl">Tumor Segmentation Workbench</span>
          </span>
        </Link>
      </div>

      <div className="relative z-10 mt-8 hidden max-w-md lg:block">
        <SliceIllustration />
        <p className="mt-8 font-display text-3xl leading-snug">
          Brain tumor sub-region segmentation you can inspect, measure and trace.
        </p>
        <p className="mt-4 leading-relaxed text-paper-100/75">
          Upload a four-modality BraTS case (T1, T1ce, T2, FLAIR). A 3D U-Net
          segments necrotic core, edema and enhancing tumor; every result keeps
          its measurements and provenance.
        </p>
        <ul className="mt-8 space-y-3 text-sm text-paper-100/85">
          <BrandPoint>Your cases, scans and results are visible only to your account.</BrandPoint>
          <BrandPoint>Imaging data stays in this service's own processing pipeline.</BrandPoint>
          <BrandPoint>Research and decision-support use only.</BrandPoint>
        </ul>
      </div>

      <p className="relative z-10 mt-10 hidden text-xs text-paper-100/50 lg:block">
        Not clinically validated. AI-generated analysis is not a clinical diagnosis.
      </p>
    </aside>
  );
}

function BrandPoint({ children }: { children: ReactNode }) {
  return (
    <li className="flex gap-3">
      <span aria-hidden="true" className="mt-2 h-1.5 w-1.5 shrink-0 bg-[#d5ab72]" />
      <span>{children}</span>
    </li>
  );
}

function BrandMark() {
  // The favicon's stacked-slice mark.
  return (
    <svg viewBox="0 0 32 32" className="h-10 w-10 shrink-0" aria-hidden="true">
      <rect width="32" height="32" fill="#141e25" />
      <g transform="skewY(-26) translate(0 12)">
        <rect x="8" y="7" width="4" height="17" fill="#92c3c3" />
        <rect x="14" y="10" width="4" height="11" fill="#92c3c3" opacity=".8" />
        <rect x="20" y="15" width="4" height="6" fill="#d5ab72" />
      </g>
    </svg>
  );
}

/** Schematic axial slice with nested sub-region contours (edema ⊃ core ⊃ enhancing). */
function SliceIllustration() {
  return (
    <figure className="border border-white/10 bg-[#10171d] p-4">
      <svg viewBox="0 0 320 200" className="w-full" role="img" aria-label="Schematic axial MRI slice with segmented tumor sub-regions">
        <defs>
          <pattern id="auth-grid" width="16" height="16" patternUnits="userSpaceOnUse">
            <path d="M16 0H0V16" fill="none" stroke="rgba(148,163,184,0.08)" strokeWidth="1" />
          </pattern>
        </defs>
        <rect width="320" height="200" fill="url(#auth-grid)" />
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
        {/* edema */}
        <path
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
      <figcaption className="mt-3 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] uppercase tracking-wider text-paper-100/60">
        <span><span className="text-[#92c3c3]">▬</span> ED edema</span>
        <span><span className="text-[#d5ab72]">▬</span> NCR core</span>
        <span><span className="text-[#e57373]">▬</span> ET enhancing</span>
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
      <label htmlFor={id} className="block text-sm font-medium text-ink-900">
        {label}
      </label>
      <input
        id={id}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy || undefined}
        className={fieldClass(Boolean(error))}
        {...input}
      />
      {hint ? (
        <div id={`${id}-hint`} className="mt-1 text-xs text-ink-500">
          {hint}
        </div>
      ) : null}
      {error ? (
        <p id={`${id}-error`} className="mt-1 text-sm text-red-700">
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
      <label htmlFor={id} className="block text-sm font-medium text-ink-900">
        {label}
      </label>
      <div className="relative">
        <input
          id={id}
          type={visible ? "text" : "password"}
          aria-invalid={error ? true : undefined}
          aria-describedby={error ? `${id}-error` : undefined}
          className={`${fieldClass(Boolean(error))} pr-16`}
          {...input}
        />
        <button
          type="button"
          onClick={() => setVisible((value) => !value)}
          aria-label={visible ? `Hide ${label.toLowerCase()}` : `Show ${label.toLowerCase()}`}
          aria-pressed={visible}
          className="absolute inset-y-0 right-0 mt-1 px-3 text-xs font-semibold uppercase tracking-wider text-accent-700 hover:text-accent-600"
        >
          {visible ? "Hide" : "Show"}
        </button>
      </div>
      {children}
      {error ? (
        <p id={`${id}-error`} className="mt-1 text-sm text-red-700">
          {error}
        </p>
      ) : null}
    </div>
  );
}

function fieldClass(invalid: boolean): string {
  return [
    "mt-1 block w-full border bg-white px-3 py-2 text-ink-950 placeholder:text-ink-500/70",
    "focus:border-accent-700 focus:outline-none focus:ring-1 focus:ring-accent-700",
    invalid ? "border-red-700" : "border-ink-900/20",
  ].join(" ");
}

export function FormAlert({
  tone = "error",
  children,
}: {
  tone?: "error" | "success" | "info";
  children: ReactNode;
}) {
  const styles = {
    error: "border-red-700/30 bg-red-50 text-red-800",
    success: "border-accent-700/30 bg-accent-600/10 text-accent-700",
    info: "border-ink-900/10 bg-paper-100 text-ink-700",
  }[tone];
  return (
    <div role={tone === "error" ? "alert" : "status"} className={`border px-3 py-2 text-sm ${styles}`}>
      {children}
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
    <button
      type="submit"
      disabled={pending}
      aria-busy={pending || undefined}
      className="inline-flex w-full items-center justify-center gap-2 border border-accent-700 bg-accent-700 px-4 py-2.5 font-medium text-white hover:bg-accent-600 disabled:cursor-wait disabled:opacity-70"
    >
      {pending ? (
        <>
          <span aria-hidden="true" className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />
          {pendingLabel}
        </>
      ) : (
        children
      )}
    </button>
  );
}

export const linkClass = "font-medium text-accent-700 underline-offset-2 hover:underline";
