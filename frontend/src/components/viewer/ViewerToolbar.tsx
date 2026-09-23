import { ArrowLeft, TestTube2 } from "lucide-react";
import { Link } from "react-router-dom";

interface ViewerToolbarProps {
  caseId: string;
  jobId?: string | null;
}

export function ViewerToolbar({ caseId, jobId }: ViewerToolbarProps) {
  return (
    <div className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
      <div className="flex items-center gap-3">
        {jobId ? (
          <Link
            to={`/app/cases/${caseId}/jobs/${jobId}`}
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
      <div className="flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-50 px-3 py-1.5">
        <TestTube2 className="h-4 w-4 text-amber-600" />
        <span className="text-xs font-semibold uppercase tracking-wider text-amber-700">
          Synthetic Demo
        </span>
      </div>
    </div>
  );
}
