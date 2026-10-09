import { useId, useState, type InputHTMLAttributes, type ReactNode } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  Box,
  Brain,
  Database,
  Eye,
  EyeOff,
  FileText,
  Layers,
  Ruler,
  ScanLine,
  ShieldCheck,
  Upload,
  type LucideIcon,
} from "lucide-react";

import SectionViewer, { useSections, type Plane } from "../../landing/components/SectionViewer";
import { LAYERS, LAYER_ORDER, MODALITIES } from "../../landing/lib/scene";
import "../../landing/landing.css";
import "./auth.css";

/**
 * The shell behind sign-in, sign-up and the password pages.
 *
 * The landing page at "/" is dark and cinematic and the workbench behind the
 * login is light; these screens are the hinge, so they keep the landing's
 * vocabulary — hairlines, DM Mono kickers, the real section geometry from
 * `/models/sections.json` — around a plain, legible form. Everything stated
 * here is something the product actually does: no metrics, no partner logos,
 * no identity providers the backend does not implement.
 */
export function AuthLayout({
  title,
  subtitle,
  kicker = "Secure access",
  tab,
  next,
  children,
  footer,
}: {
  title: string;
  subtitle?: ReactNode;
  kicker?: string;
  /** Shows the sign-in / create-account switch, with this side selected. */
  tab?: "login" | "signup";
  next?: string | null;
  children: ReactNode;
  footer?: ReactNode;
}) {
  const planes = useSections();
  const suffix = next ? `?next=${encodeURIComponent(next)}` : "";

  return (
    <div className="auth-root">
      <div className="auth-grain" aria-hidden="true" />
      <AuthHeader />

      <div className="auth-stage">
        <div className="auth-left">
          <section className="auth-lead" aria-label="About the Tumor Segmentation Workbench">
            <AuthHero />
            <AuthVisual planes={planes} />
          </section>

          <AuthPipeline />
          <AuthFacts />
        </div>

        <main id="main-content" className="auth-panel">
          <div className="auth-card">
            <p className="auth-eyebrow">
              <span className="auth-dot" aria-hidden="true" />
              {kicker}
            </p>
            <h1 className="auth-title">{title}</h1>
            {subtitle ? <p className="auth-subtitle">{subtitle}</p> : null}

            {tab ? (
              <nav className="auth-tabs" aria-label="Account">
                <Link
                  to={`/login${suffix}`}
                  className="auth-tab"
                  aria-current={tab === "login" ? "page" : undefined}
                >
                  Sign in
                </Link>
                <Link
                  to={`/signup${suffix}`}
                  className="auth-tab"
                  aria-current={tab === "signup" ? "page" : undefined}
                >
                  Create an account
                </Link>
              </nav>
            ) : null}

            <div className="auth-content">{children}</div>
          </div>

          {footer ? <div className="auth-switch">{footer}</div> : null}

          <p className="auth-legal">
            <span>Research prototype · Not a medical device</span>
            <span>Not for diagnosis or treatment decisions</span>
            <span>Upload de-identified research data only</span>
          </p>
        </main>
      </div>

      <AuthSiteFooter />
    </div>
  );
}

// ── Shell ───────────────────────────────────────────────────────────────────

/** The landing's own sections — the only pages there are to link to. */
const SECTIONS = [
  { href: "/#pipeline", label: "Pipeline" },
  { href: "/#explorer", label: "3D Explorer" },
  { href: "/#evaluation", label: "Evaluation" },
  { href: "/#architecture", label: "Architecture" },
];

function AuthHeader() {
  return (
    <header className="auth-nav">
      <Link to="/" className="auth-brand">
        <BrandMark />
        <span>
          <span className="auth-brand-text">Multimodal MRI research</span>
          <span className="auth-brand-name">Tumor Segmentation Workbench</span>
        </span>
      </Link>

      <nav className="auth-nav-links" aria-label="About this project">
        {SECTIONS.map((item) => (
          <Link key={item.href} to={item.href}>
            {item.label}
          </Link>
        ))}
      </nav>

      <Link to="/" className="auth-pill">
        <span className="auth-dot" aria-hidden="true" />
        Research prototype
        <ArrowRight size={13} aria-hidden="true" />
      </Link>
    </header>
  );
}

const FEATURES: { icon: LucideIcon; title: string; note: string }[] = [
  { icon: Layers, title: "4 MRI modalities", note: "T1, T1ce, T2, FLAIR" },
  { icon: Brain, title: "3D U-Net", note: "Sliding-window inference" },
  { icon: Box, title: "Interactive 3D", note: "Slices, mesh, overlays" },
  { icon: ShieldCheck, title: "Private by account", note: "Only you see your cases" },
];

function AuthHero() {
  return (
    <div className="auth-hero">
      <p className="auth-hero-pill">
        <span className="auth-dot" aria-hidden="true" />
        AI for neuro-oncology research
      </p>
      <h2 className="auth-headline">
        Brain tumor sub-regions you can <em>inspect</em>, measure and trace.
      </h2>
      <p className="auth-lede">
        Upload a four-modality BraTS case (T1, T1ce, T2, FLAIR). A 3D U-Net segments
        necrotic core, edema and enhancing tumor; every result keeps its measurements
        and provenance.
      </p>
      <ul className="auth-features">
        {FEATURES.map(({ icon: Icon, title, note }) => (
          <li key={title}>
            <span className="auth-feature-icon" aria-hidden="true">
              <Icon size={18} strokeWidth={1.6} />
            </span>
            <b>{title}</b>
            <span>{note}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Real section geometry, cut through the demo case the landing page renders. */
function AuthVisual({ planes }: { planes: Plane[] | null }) {
  return (
    <figure className="auth-figure">
      <div className="auth-figure-strip">
        {MODALITIES.map((modality) => (
          <div key={modality.id} className="auth-modality">
            <SectionViewer
              plane="AXIAL"
              overlay={false}
              planes={planes}
              variant="mark"
              contrast={modality.id}
            />
            <span>{modality.id}</span>
          </div>
        ))}
      </div>

      <div className="auth-figure-main">
        <SectionViewer plane="AXIAL" overlay planes={planes} />
        <ul className="auth-legend">
          {LAYER_ORDER.map((layer) => (
            <li key={layer}>
              <i aria-hidden="true" style={{ background: LAYERS[layer].hex }} />
              <span>
                <b>{LAYERS[layer].label}</b>
                {LAYERS[layer].note}
              </span>
            </li>
          ))}
        </ul>
      </div>

      <figcaption>
        Demo case · contours cut from the MNI152 template surface at the lesion centroid
      </figcaption>
    </figure>
  );
}

const PIPELINE: { icon: LucideIcon; step: string; title: string; note: string }[] = [
  { icon: Upload, step: "1", title: "Upload", note: "T1, T1ce, T2, FLAIR" },
  { icon: Brain, step: "2", title: "Segment", note: "3D U-Net inference" },
  { icon: ScanLine, step: "3", title: "Inspect", note: "2D slices & 3D view" },
  { icon: Ruler, step: "4", title: "Measure", note: "Volumes, distances" },
  { icon: FileText, step: "5", title: "Report", note: "Results & provenance" },
];

function AuthPipeline() {
  return (
    <section className="auth-flow" aria-label="From MRI to insight">
      <h3 className="auth-flow-title">From MRI to insight</h3>
      <ol className="auth-flow-steps">
        {PIPELINE.map(({ icon: Icon, step, title, note }) => (
          <li key={step}>
            <span className="auth-flow-icon" aria-hidden="true">
              <Icon size={16} strokeWidth={1.6} />
            </span>
            <b>
              {step}. {title}
            </b>
            <span>{note}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

const FACTS: { icon: LucideIcon; label: string; value: string; note: string }[] = [
  { icon: Database, label: "Per case", value: "4 volumes", note: "T1, T1ce, T2, FLAIR" },
  { icon: Layers, label: "Predicted", value: "3 sub-regions", note: "Core, edema, enhancing" },
  { icon: Box, label: "Review", value: "3 planes + 3D", note: "Axial, coronal, sagittal" },
  { icon: ShieldCheck, label: "Scope", value: "Research only", note: "Not for diagnosis" },
];

function AuthFacts() {
  return (
    <ul className="auth-facts" aria-label="What this workbench handles">
      {FACTS.map(({ icon: Icon, label, value, note }) => (
        <li key={label}>
          <span className="auth-fact-icon" aria-hidden="true">
            <Icon size={17} strokeWidth={1.6} />
          </span>
          <span>
            <small>{label}</small>
            <b>{value}</b>
            <em>{note}</em>
          </span>
        </li>
      ))}
    </ul>
  );
}

function AuthSiteFooter() {
  return (
    <footer className="auth-foot">
      <span>Tumor Segmentation Workbench · Multimodal MRI research</span>
      <nav aria-label="About this project, footer">
        {SECTIONS.map((item) => (
          <Link key={item.href} to={item.href}>
            {item.label}
          </Link>
        ))}
      </nav>
    </footer>
  );
}

function BrandMark() {
  // The favicon's stacked-slice mark, built from elements so it inherits colour.
  return (
    <span className="auth-brand-mark" aria-hidden="true">
      <i />
      <i />
      <i />
    </span>
  );
}

// ── Form primitives ─────────────────────────────────────────────────────────

type InputProps = Omit<InputHTMLAttributes<HTMLInputElement>, "id">;

export function TextField({
  label,
  error,
  hint,
  icon: Icon,
  ...input
}: InputProps & {
  label: string;
  error?: string | null;
  hint?: ReactNode;
  /** Auth screens only; the workbench's Account page keeps plain fields. */
  icon?: LucideIcon;
}) {
  const id = useId();
  const describedBy = [error ? `${id}-error` : null, hint ? `${id}-hint` : null]
    .filter(Boolean)
    .join(" ");
  return (
    <div>
      <label htmlFor={id} className="auth-label">
        {label}
      </label>
      <div className={Icon ? "auth-input-wrap has-icon" : undefined}>
        {Icon ? (
          <span className="auth-input-icon" aria-hidden="true">
            <Icon size={16} strokeWidth={1.6} />
          </span>
        ) : null}
        <input
          id={id}
          aria-invalid={error ? true : undefined}
          aria-describedby={describedBy || undefined}
          className="auth-input"
          {...input}
        />
      </div>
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
  icon: Icon,
  ...input
}: InputProps & {
  label: string;
  error?: string | null;
  children?: ReactNode;
  icon?: LucideIcon;
}) {
  const id = useId();
  const [visible, setVisible] = useState(false);
  return (
    <div>
      <label htmlFor={id} className="auth-label">
        {label}
      </label>
      <div className={`auth-input-wrap${Icon ? " has-icon" : ""}`}>
        {Icon ? (
          <span className="auth-input-icon" aria-hidden="true">
            <Icon size={16} strokeWidth={1.6} />
          </span>
        ) : null}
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
          className={`auth-reveal${Icon ? " is-icon" : ""}`}
        >
          {Icon ? (
            visible ? (
              <EyeOff size={16} strokeWidth={1.6} aria-hidden="true" />
            ) : (
              <Eye size={16} strokeWidth={1.6} aria-hidden="true" />
            )
          ) : visible ? (
            "Hide"
          ) : (
            "Show"
          )}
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
    <div role={tone === "error" ? "alert" : "status"} className={`auth-alert auth-alert-${tone}`}>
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
          <ArrowRight size={16} strokeWidth={2} aria-hidden="true" className="auth-arrow" />
        </>
      )}
    </button>
  );
}

export const linkClass = "auth-link";
