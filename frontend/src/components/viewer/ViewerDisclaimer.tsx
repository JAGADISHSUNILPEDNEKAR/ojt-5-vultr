import { BrainCircuit, Loader2, ScanLine, ShieldAlert, TestTube2 } from "lucide-react";

import { DISPLAY_CALIBRATION_NOTE } from "../../lib/dicomCopy";
import type { ProvenanceAssessment } from "../../lib/provenance";

interface ViewerDisclaimerProps {
  provenance: ProvenanceAssessment;
}

/**
 * States what the displayed segmentation actually is, from the result's
 * verified provenance — never from a hardcoded assumption.
 */
export function ViewerDisclaimer({ provenance }: ViewerDisclaimerProps) {
  return (
    <div className="space-y-3">
      <ProvenanceBanner provenance={provenance} />
      <p className="text-xs leading-relaxed text-ink-600" data-testid="display-calibration-note">
        {DISPLAY_CALIBRATION_NOTE}
      </p>
    </div>
  );
}

function ProvenanceBanner({ provenance }: ViewerDisclaimerProps) {
  switch (provenance.kind) {
    case "loading":
      return (
        <Banner tone="neutral" icon={<Loader2 className="h-5 w-5 animate-spin text-ink-500" />}
          title="Verifying result provenance…">
          The segmentation is shown only after its origin has been confirmed.
        </Banner>
      );
    case "none":
      return (
        <Banner tone="neutral" icon={<ScanLine className="h-5 w-5 text-ink-500" />}
          title="MRI only — no inference result selected">
          These are the case&apos;s uploaded MRI volumes. Open the viewer from an
          inference result to display that result&apos;s segmentation.
        </Banner>
      );
    case "real":
      return (
        <Banner tone="real" icon={<BrainCircuit className="h-5 w-5 text-accent-700" />}
          title="Trained 3D U-Net segmentation">
          Produced by the trained model (version{" "}
          <span className="font-mono">{provenance.modelVersion}</span>, checkpoint{" "}
          <span className="font-mono">{provenance.checkpointId}</span>) from this
          case&apos;s T1, T1ce, T2 and FLAIR volumes. Research prototype output — not a
          diagnosis and not clinically validated.
        </Banner>
      );
    case "synthetic":
      return (
        <Banner tone="synthetic" icon={<TestTube2 className="h-5 w-5 text-amber-600" />}
          title="Synthetic demo segmentation">
          This result was produced by mock inference (explicitly enabled on the
          server). The tumor is a generated geometric shape, not a model
          prediction, and must not be interpreted medically.
        </Banner>
      );
    case "invalid":
      return (
        <Banner tone="invalid" icon={<ShieldAlert className="h-5 w-5 text-red-600" />}
          title="Result provenance could not be verified — segmentation withheld">
          <span>The MRI volumes are shown, but this result&apos;s segmentation is not displayed:</span>
          <ul className="mt-1 list-disc pl-5">
            {provenance.issues.map((issue) => (
              <li key={issue}>{issue}</li>
            ))}
          </ul>
        </Banner>
      );
  }
}

const TONES = {
  neutral: "border-slate-200 bg-white text-ink-700",
  real: "border-accent-700/30 bg-accent-700/5 text-ink-800",
  synthetic: "border-amber-400/40 bg-amber-50 text-amber-800",
  invalid: "border-red-300 bg-red-50 text-red-800",
} as const;

function Banner({
  tone,
  icon,
  title,
  children,
}: {
  tone: keyof typeof TONES;
  icon: React.ReactNode;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div
      className={`rounded-lg border p-4 ${TONES[tone]}`}
      role={tone === "invalid" ? "alert" : "status"}
      data-provenance={tone}
    >
      <div className="flex gap-3">
        <div className="flex-shrink-0">{icon}</div>
        <div className="space-y-1">
          <h3 className="text-sm font-semibold">{title}</h3>
          <div className="text-xs leading-relaxed">{children}</div>
        </div>
      </div>
    </div>
  );
}
