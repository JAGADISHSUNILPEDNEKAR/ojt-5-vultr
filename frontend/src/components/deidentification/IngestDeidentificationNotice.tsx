import { Link } from "react-router-dom";

import type { IngestDeidentification } from "../../types/api";

export const INVENTORY_PATH = "/app/deidentification/ingest-nifti-v1";

const NOT_RECORDED = "No ingest profile recorded.";

interface IngestDeidentificationNoticeProps {
  record?: IngestDeidentification | null;
  /** `compact` fits the case panel. `full` is the upload result and the packet page. */
  density?: "compact" | "full";
}

/**
 * Shows the ingest profile that was recorded, or states that none was.
 * Does not invent a profile for a case that has no record.
 */
export function IngestDeidentificationNotice({
  record,
  density = "full",
}: IngestDeidentificationNoticeProps) {
  const applied = record?.status === "applied" && record.recorded && record.profile_id;
  return (
    <section
      aria-label="Ingest de-identification"
      data-testid="ingest-deidentification-notice"
      className={
        density === "compact"
          ? "mt-4 border-t border-slate-200 pt-3 text-sm leading-relaxed text-ink-800"
          : "rounded-lg border border-slate-300 bg-slate-50 p-4 text-sm leading-relaxed text-ink-800"
      }
    >
      <p className="font-semibold text-ink-950">
        {applied ? "De-identification applied" : NOT_RECORDED}
      </p>
      {applied ? (
        <>
          <p className="mt-1">Profile: {record.profile_id}</p>
          <p>Profile version: {record.profile_version}</p>
          {record.passed === true ? <p>Passed the profile checks.</p> : null}
          {record.categories_removed.length > 0 ? (
            <p className="mt-2">
              Categories sanitized: {record.categories_removed.join(", ")}.
            </p>
          ) : null}
          {record.unsupported_fields.length > 0 ? (
            <p>Metadata requires review: {record.unsupported_fields.join(", ")}.</p>
          ) : (
            <p>No unsupported metadata fields remained on the stored volumes.</p>
          )}
          {record.disclaimer ? (
            <p className="mt-2">
              <DisclaimerText text={record.disclaimer} />
            </p>
          ) : null}
        </>
      ) : (
        <p className="mt-1">{record?.packet_note ?? NOT_RECORDED}</p>
      )}
      {density === "full" && record?.packet_note && applied ? (
        <p className="mt-2 text-xs text-ink-600">{record.packet_note}</p>
      ) : null}
    </section>
  );
}

export function DisclaimerText({ text }: { text: string }) {
  const index = text.indexOf(INVENTORY_PATH);
  if (index < 0) {
    return <>{text}</>;
  }
  return (
    <>
      {text.slice(0, index)}
      <Link to={INVENTORY_PATH} className="font-medium text-accent-700 underline">
        {INVENTORY_PATH}
      </Link>
      {text.slice(index + INVENTORY_PATH.length)}
    </>
  );
}
