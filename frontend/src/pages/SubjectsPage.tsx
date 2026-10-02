/**
 * Subjects: the grouping that makes "did it change?" answerable.
 *
 * A subject label is a **pseudonymous study identifier**, never a patient
 * identifier. This application has no PHI handling — no de-identification on
 * ingest, no audit log, no roles — so the form says so where the label is typed
 * rather than leaving a free-text box to be filled with a name.
 */

import { AlertTriangle, ChevronLeft, Loader2, Plus, Trash2, Users } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";

import {
  createSubject,
  deleteSubject,
  fetchSubjectRano,
  fetchSubjectTimeline,
  fetchSubjects,
  updateSubject,
} from "../lib/api";
import {
  ApiError,
  type SubjectRanoResponse,
  type SubjectResponse,
  type SubjectTimelineResponse,
} from "../types/api";
import { TimelinePanel } from "../components/longitudinal/TimelinePanel";
import { RanoPanel } from "../components/longitudinal/RanoPanel";
import { RanoDialog } from "../components/longitudinal/RanoDialog";

export function SubjectsPage() {
  const { subjectId } = useParams<{ subjectId: string }>();
  return subjectId ? <SubjectDetail subjectId={subjectId} /> : <SubjectList />;
}

function SubjectList() {
  const [subjects, setSubjects] = useState<SubjectResponse[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [label, setLabel] = useState("");
  const [creating, setCreating] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const body = await fetchSubjects();
      setSubjects(body.subjects);
      setError(null);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "Could not load your subjects. Check that the backend is running, then reload.",
      );
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function handleCreate(event: React.FormEvent) {
    event.preventDefault();
    const trimmed = label.trim();
    if (!trimmed) {
      setFormError("Enter a study identifier.");
      return;
    }
    setCreating(true);
    setFormError(null);
    try {
      await createSubject(trimmed);
      setLabel("");
      await load();
    } catch (err) {
      setFormError(
        err instanceof ApiError ? err.message : "Could not create the subject.",
      );
    } finally {
      setCreating(false);
    }
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-10">
      <header>
        <h1 className="font-display text-3xl text-ink-950">Subjects</h1>
        <p className="mt-1 max-w-2xl text-sm text-ink-500">
          Group several studies of the same subject to compare their volumes over
          time. Only subjects created by your account are listed.
        </p>
      </header>

      <form
        onSubmit={handleCreate}
        className="space-y-3 rounded-lg border border-slate-200 bg-white p-5"
      >
        <div>
          <label htmlFor="subject-label" className="block text-sm font-medium text-ink-900">
            New subject
          </label>
          <p className="mt-1 text-xs leading-relaxed text-ink-500">
            Use a pseudonymous study identifier such as{" "}
            <span className="font-mono">SUBJ-001</span>.{" "}
            <strong className="font-semibold text-ink-700">
              Do not enter a patient name, a medical record number, or any other
              identifying information
            </strong>{" "}
            — this is a research prototype with no PHI handling, no
            de-identification and no audit trail.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <input
            id="subject-label"
            type="text"
            value={label}
            maxLength={64}
            onChange={(event) => setLabel(event.target.value)}
            placeholder="SUBJ-001"
            className="min-w-48 flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 placeholder:text-ink-500/60 focus:border-accent-700 focus:outline-none"
          />
          <button
            type="submit"
            disabled={creating}
            className="inline-flex items-center gap-2 rounded-lg bg-accent-700 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-accent-600 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {creating ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
            ) : (
              <Plus className="h-4 w-4" aria-hidden />
            )}
            Add subject
          </button>
        </div>
        {formError && (
          <p role="alert" className="text-xs font-medium text-red-700">
            {formError}
          </p>
        )}
      </form>

      {error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          {error}
        </div>
      )}

      {subjects === null && !error ? (
        <div className="flex items-center justify-center gap-3 rounded-lg border border-slate-200 bg-white p-10">
          <Loader2 className="h-5 w-5 animate-spin text-accent-700" aria-hidden />
          <p className="text-sm text-ink-500">Loading subjects…</p>
        </div>
      ) : subjects !== null && subjects.length === 0 ? (
        <div className="rounded-lg border border-slate-200 bg-white p-10 text-center">
          <Users className="mx-auto h-8 w-8 text-ink-500/50" aria-hidden />
          <h2 className="mt-3 font-display text-lg text-ink-950">No subjects yet</h2>
          <p className="mx-auto mt-2 max-w-md text-sm text-ink-500">
            Create one above, then assign cases to it from your case list.
          </p>
        </div>
      ) : (
        subjects !== null && (
          <ul className="space-y-2">
            {subjects.map((subject) => (
              <li
                key={subject.subject_id}
                data-testid={`subject-${subject.subject_id}`}
                className="flex items-center justify-between gap-4 rounded-lg border border-slate-200 bg-white p-4"
              >
                <div>
                  <Link
                    to={`/app/subjects/${subject.subject_id}`}
                    className="font-medium text-accent-700 hover:underline"
                  >
                    {subject.label}
                  </Link>
                  <p className="mt-0.5 text-xs text-ink-500">
                    {subject.case_count === 1 ? "1 study" : `${subject.case_count} studies`}
                    {subject.case_count > 0 && (
                      <>
                        {" · "}
                        {subject.dated_case_count} dated
                        {subject.dated_case_count < 2 && (
                          <span className="ml-1 text-caution-800">
                            (two dated studies are needed to state a change)
                          </span>
                        )}
                      </>
                    )}
                  </p>
                </div>
                <Link
                  to={`/app/subjects/${subject.subject_id}`}
                  className="rounded border border-slate-200 px-3 py-1.5 text-xs font-semibold text-ink-700 transition-colors hover:bg-slate-50"
                >
                  Open timeline
                </Link>
              </li>
            ))}
          </ul>
        )
      )}
    </div>
  );
}

function SubjectDetail({ subjectId }: { subjectId: string }) {
  const navigate = useNavigate();
  const [timeline, setTimeline] = useState<SubjectTimelineResponse | null>(null);
  const [rano, setRano] = useState<SubjectRanoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [editingCaseId, setEditingCaseId] = useState<string | null>(null);
  const [savingRtDate, setSavingRtDate] = useState(false);

  const load = useCallback(async () => {
    try {
      const [timelineBody, ranoBody] = await Promise.all([
        fetchSubjectTimeline(subjectId),
        fetchSubjectRano(subjectId),
      ]);
      setTimeline(timelineBody);
      setRano(ranoBody);
      setError(null);
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Could not load this subject's timeline.",
      );
    }
  }, [subjectId]);

  useEffect(() => {
    void load();
  }, [load]);

  async function handleRadiotherapyDate(value: string) {
    setSavingRtDate(true);
    try {
      await updateSubject(subjectId, {
        ...(value === ""
          ? { clear_radiotherapy_end_date: true }
          : { radiotherapy_end_date: value }),
      });
      await load();
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Could not save the radiotherapy end date.",
      );
    } finally {
      setSavingRtDate(false);
    }
  }

  async function handleDelete() {
    setDeleting(true);
    setDeleteError(null);
    try {
      await deleteSubject(subjectId);
      navigate("/app/subjects");
    } catch (err) {
      // A subject with studies attached is refused; deleting a grouping must
      // never delete imaging, and the backend says so.
      setDeleteError(
        err instanceof ApiError ? err.message : "Could not delete this subject.",
      );
    } finally {
      setDeleting(false);
    }
  }

  if (error) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-16 text-center">
        <h1 className="font-display text-2xl text-red-700">Could not load subject</h1>
        <p className="mt-2 text-sm text-ink-500">{error}</p>
        <Link to="/app/subjects" className="mt-6 inline-flex text-accent-700 hover:underline">
          Back to subjects
        </Link>
      </div>
    );
  }

  if (!timeline) {
    return (
      <div className="flex items-center justify-center gap-3 p-12">
        <Loader2 className="h-5 w-5 animate-spin text-accent-700" aria-hidden />
        <p className="text-sm text-ink-500">Loading timeline…</p>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-4 py-10">
      <Link
        to="/app/subjects"
        className="inline-flex items-center gap-1.5 text-sm font-medium text-ink-500 transition-colors hover:text-ink-950"
      >
        <ChevronLeft className="h-4 w-4" aria-hidden />
        All subjects
      </Link>

      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-3xl text-ink-950">{timeline.subject.label}</h1>
          <p className="mt-1 text-sm text-ink-500">
            {timeline.subject.case_count === 1
              ? "1 study"
              : `${timeline.subject.case_count} studies`}
            {" · "}
            {timeline.subject.dated_case_count} with an acquisition date
          </p>
        </div>
        <button
          type="button"
          onClick={() => void handleDelete()}
          disabled={deleting}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm font-semibold text-red-700 transition-colors hover:bg-red-50 disabled:opacity-60"
        >
          {deleting ? (
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
          ) : (
            <Trash2 className="h-4 w-4" aria-hidden />
          )}
          Delete subject
        </button>
      </header>

      {deleteError && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-lg border border-amber-400/40 bg-caution-50 p-4"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-700" aria-hidden />
          <p className="text-sm text-caution-800">{deleteError}</p>
        </div>
      )}

      <div className="space-y-2 rounded-lg border border-slate-200 bg-white p-4">
        <label
          htmlFor="radiotherapy-end"
          className="block text-sm font-medium text-ink-900"
        >
          End of radiotherapy
        </label>
        <div className="flex flex-wrap items-center gap-2">
          <input
            id="radiotherapy-end"
            type="date"
            value={timeline.subject.radiotherapy_end_date ?? ""}
            disabled={savingRtDate}
            onChange={(event) => void handleRadiotherapyDate(event.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none disabled:opacity-60"
          />
          {savingRtDate && <Loader2 className="h-4 w-4 animate-spin text-accent-700" aria-hidden />}
        </div>
        <p className="text-xs leading-relaxed text-ink-500">
          Opens the 12-week window in which RANO will not call progression from
          imaging alone, because pseudoprogression is common there. Recording it
          changes what a response assessment is allowed to assert. One course only
          — re-irradiation is not modelled.
        </p>
      </div>

      <TimelinePanel timeline={timeline} />

      {rano && <RanoPanel rano={rano} onEdit={setEditingCaseId} />}

      {editingCaseId && (
        <RanoDialog
          caseId={editingCaseId}
          automatedProductMm2={null}
          onCancel={() => setEditingCaseId(null)}
          onSaved={() => {
            setEditingCaseId(null);
            void load();
          }}
        />
      )}
    </div>
  );
}
