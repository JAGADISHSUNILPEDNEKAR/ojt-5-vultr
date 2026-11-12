/**
 * The saved demographic and clinical context, placed beside the model output.
 *
 * Loading it reads the subject record. It does not call predict, and a missing
 * record does not block the grade or the tumour type.
 */

import { useCallback, useEffect, useState } from "react";

import { ClinicalContextDialog } from "../longitudinal/ClinicalContextDialog";
import { ClinicalContextPanel } from "../longitudinal/ClinicalContextPanel";
import { deleteClinicalContext, fetchCase, fetchClinicalContext } from "../../lib/api";
import { ApiError, type ClinicalContextView } from "../../types/api";

interface ClinicalContextBesideResultProps {
  caseId: string;
}

export function ClinicalContextBesideResult({ caseId }: ClinicalContextBesideResultProps) {
  const [subjectId, setSubjectId] = useState<string | null>(null);
  const [unlinked, setUnlinked] = useState(false);
  const [view, setView] = useState<ClinicalContextView | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const caseBody = await fetchCase(caseId);
      const linked = caseBody.subject_id ?? null;
      setSubjectId(linked);
      if (!linked) {
        setUnlinked(true);
        setView(null);
        return;
      }
      setUnlinked(false);
      setView(await fetchClinicalContext(linked));
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "Could not load the demographic and clinical context.",
      );
    } finally {
      setLoading(false);
    }
  }, [caseId]);

  useEffect(() => {
    void load();
  }, [load]);

  async function handleDelete() {
    if (!subjectId) return;
    setError(null);
    try {
      await deleteClinicalContext(subjectId);
      setSavedNotice(false);
      await load();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Could not remove the demographic and clinical context.",
      );
    }
  }

  return (
    <div data-testid="clinical-context-beside-result">
      <ClinicalContextPanel
        view={view}
        loading={loading}
        error={error}
        unlinked={unlinked}
        savedNotice={savedNotice}
        onEdit={subjectId ? () => setEditing(true) : undefined}
        onDelete={subjectId && view?.has_record ? () => void handleDelete() : undefined}
        onRetry={() => void load()}
      />
      {editing && subjectId && (
        <ClinicalContextDialog
          subjectId={subjectId}
          existing={view?.context ?? null}
          onCancel={() => setEditing(false)}
          onSaved={() => {
            setEditing(false);
            setSavedNotice(true);
            void load();
          }}
        />
      )}
    </div>
  );
}
