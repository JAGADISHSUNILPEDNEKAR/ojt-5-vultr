import { ArrowLeft } from "lucide-react";
import { Link } from "react-router-dom";

import type { ProvenanceKind } from "../../lib/provenance";

interface ViewerToolbarProps {
  caseId: string;
  jobId?: string | null;
  /** Verified provenance of the displayed result; drives the badge. */
  provenanceKind: ProvenanceKind;
  /** Called on the back link. Prevent default to stay on the page. */
  onLeave?: (event: { preventDefault: () => void }) => void;
}

const BADGE: Record<ProvenanceKind, { label: string; className: string }> = {
  loading: { label: "Verifying…", className: "border-slate-200 bg-white text-ink-500" },
  none: { label: "MRI only", className: "border-slate-200 bg-white text-ink-500" },
  real: { label: "Trained model", className: "border-accent-700/30 bg-accent-700/5 text-accent-700" },
  synthetic: { label: "Synthetic demo", className: "border-amber-400/40 bg-amber-50 text-amber-700" },
  invalid: { label: "Unverified result", className: "border-red-300 bg-red-50 text-red-700" },
};

export function ViewerToolbar({ caseId, jobId, provenanceKind, onLeave }: ViewerToolbarProps) {
  const badge = BADGE[provenanceKind];
  return (
    <div className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
      <div className="flex items-center gap-3">
        {jobId ? (
          <Link
            to={`/app/cases/${caseId}/jobs/${jobId}`}
            onClick={onLeave}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-ink-700 shadow-sm transition-colors hover:bg-slate-50 hover:text-ink-950"
            aria-label="Back to results"
            title="Back to inference results"
          >
            <ArrowLeft className="h-3.5 w-3.5 text-ink-500" />
            <span className="hidden sm:inline">Back to results</span>
            <span className="sm:hidden">Back</span>
          </Link>
        ) : (
          <Link
            to="/app"
            onClick={onLeave}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-ink-700 shadow-sm transition-colors hover:bg-slate-50 hover:text-ink-950"
            aria-label="Back to home"
            title="Back to home"
          >
            <ArrowLeft className="h-3.5 w-3.5 text-ink-500" />
            <span>Back</span>
          </Link>
        )}
        <div className="h-4 w-px bg-slate-200" aria-hidden="true" />
        <h1 className="font-display text-lg text-ink-950">Medical Image Viewer</h1>
        <span className="rounded bg-ink-950/5 px-2 py-0.5 font-mono text-xs text-ink-500">
          {caseId.slice(0, 8)}…
        </span>
      </div>
      <span
        className={`rounded-full border px-3 py-1.5 text-xs font-semibold uppercase tracking-wider ${badge.className}`}
        data-testid="provenance-badge"
      >
        {badge.label}
      </span>
    </div>
  );
}
