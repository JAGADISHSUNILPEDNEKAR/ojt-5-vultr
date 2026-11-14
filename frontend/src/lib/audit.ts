/**
 * Display names for the five roles, matching the backend's stored values.
 * `unrecorded` is a historical marker on events created before roles existed,
 * not a role anyone can be assigned.
 */
export const ROLE_LABEL: Record<string, string> = {
  attending_radiologist: "Attending radiologist",
  resident: "Resident",
  oncologist: "Oncologist",
  researcher: "Researcher",
  auditor: "Auditor",
  unrecorded: "Not recorded",
  retention_sweep: "Retention sweep",
  job_recovery: "Job recovery",
};

export function roleLabel(role: string | null | undefined): string {
  if (!role) return "Not recorded";
  return ROLE_LABEL[role] ?? role;
}

/**
 * §7.12, verbatim. The page also renders the API `scope_note`, which is this
 * same sentence. Kept here so a screen that cannot reach the API still cannot
 * invent a softer wording.
 */
export const AUDIT_TRAIL_DISCLAIMER =
  "Access and modification events are recorded and hash-chained. This record is for operational traceability in a research prototype. It has not been assessed against 21 CFR Part 11, HIPAA technical safeguards, or any other regulatory audit standard.";
