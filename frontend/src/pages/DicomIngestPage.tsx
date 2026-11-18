import { useEffect, useState, type FormEvent } from "react";
import { useNavigate, useParams } from "react-router-dom";

import { DicomStudyPanel } from "../components/dicom/DicomStudyPanel";
import {
  confirmDicomModalities,
  fetchDicomProfile,
  fetchDicomStudy,
  uploadDicomStudy,
  type DicomProfile,
  type DicomStudyView,
} from "../lib/api";
import { ApiError } from "../types/api";

const SLOTS = ["t1", "t1ce", "t2", "flair"] as const;

export function DicomIngestPage() {
  const { studyRowId } = useParams();
  const navigate = useNavigate();
  const [profile, setProfile] = useState<DicomProfile | null>(null);
  const [study, setStudy] = useState<DicomStudyView | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [assignments, setAssignments] = useState<Record<string, string>>({});

  useEffect(() => {
    let cancelled = false;
    fetchDicomProfile()
      .then((body) => {
        if (!cancelled) setProfile(body);
      })
      .catch(() => {
        if (!cancelled) setProfile(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!studyRowId) {
      setStudy(null);
      return;
    }
    let cancelled = false;
    let timer: number | undefined;
    const load = () => {
      fetchDicomStudy(studyRowId)
        .then((body) => {
          if (cancelled) return;
          setStudy(body);
          const predicting = body.prediction?.status === "QUEUED" || body.prediction?.status === "RUNNING";
          if (body.status === "queued" || body.status === "preprocessing" || predicting) {
            timer = window.setTimeout(load, body.status === "preprocessing" || predicting ? 2000 : 1000);
          }
        })
        .catch((caught: unknown) => {
          if (cancelled) return;
          setError(caught instanceof ApiError ? caught.message : "The DICOM study could not be loaded.");
        });
    };
    load();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [studyRowId]);

  async function onUpload(event: FormEvent) {
    event.preventDefault();
    if (files.length === 0) {
      setError("Choose one or more .dcm files, or a .zip of one study.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const body = await uploadDicomStudy(files);
      navigate(`/app/dicom/${body.study_row_id}`);
    } catch (caught: unknown) {
      setError(caught instanceof ApiError ? caught.message : "The DICOM upload was not accepted.");
    } finally {
      setBusy(false);
    }
  }

  async function onConfirm(event: FormEvent) {
    event.preventDefault();
    if (!study) return;
    const chosen = Object.entries(assignments).filter(([, modality]) => modality);
    const modalities = chosen.map(([, modality]) => modality);
    if (new Set(modalities).size !== SLOTS.length || SLOTS.some((slot) => !modalities.includes(slot))) {
      setError("Assign each of T1, T1ce, T2, and FLAIR to a different series.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const body = await confirmDicomModalities(
        study.study_row_id,
        chosen.map(([series_instance_uid, modality]) => ({ series_instance_uid, modality })),
      );
      setStudy(body);
      navigate(`/app/dicom/${body.study_row_id}`);
    } catch (caught: unknown) {
      setError(caught instanceof ApiError ? caught.message : "The modality assignment was not accepted.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-8 px-4 py-10">
      <header className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-[0.14em] text-accent-700">
          Research prototype
        </p>
        <h1 className="font-display text-3xl text-ink-950">DICOM study</h1>
        <p className="text-sm leading-relaxed text-ink-700">
          Upload one classic MR study, or retrieve it when a DICOMweb server is configured.
          The model needs four volumes that are 1 mm, LPS, skull-stripped, and co-registered
          to SRI24. This service records every step it runs and refuses the study when that
          contract cannot be met. Segmentation starts only when the server's experimental
          research-demonstration switch is on and the study passes the full contract; the
          result is then labelled as not clinically validated.
        </p>
        {profile ? (
          <p className="text-sm text-ink-700">
            Profile {profile.profile}. Enhanced MR is {profile.enhanced_mr}. Clinical validation:{" "}
            {profile.clinical_validation ? "claimed" : "not claimed"}.
          </p>
        ) : null}
      </header>

      {error ? (
        <p role="alert" className="text-sm text-red-800">
          {error}
        </p>
      ) : null}

      <form className="space-y-3" onSubmit={onUpload}>
        <label className="block text-sm font-medium text-ink-950" htmlFor="dicom-files">
          DICOM files or one zip archive
        </label>
        <input
          id="dicom-files"
          type="file"
          multiple
          accept=".dcm,.zip,application/dicom,application/zip"
          onChange={(event) => setFiles(Array.from(event.target.files ?? []))}
        />
        <button
          type="submit"
          disabled={busy}
          className="rounded-md bg-ink-950 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
        >
          {busy ? "Uploading" : "Upload study"}
        </button>
      </form>

      {study ? <DicomStudyPanel study={study} /> : null}

      {study?.reader_intervention_possible ? (
        <form className="space-y-3" onSubmit={onConfirm}>
          <h2 className="text-sm font-semibold text-ink-950">Assign the four model inputs</h2>
          {study.series
            .filter((series) => series.excluded_reason == null)
            .map((series) => (
              <label key={series.series_instance_uid} className="block text-sm text-ink-800">
                {series.series_description || series.series_instance_uid}
                <select
                  className="mt-1 block w-full rounded border border-ink-900/20 bg-white px-2 py-1"
                  value={assignments[series.series_instance_uid] ?? ""}
                  onChange={(event) =>
                    setAssignments((current) => ({
                      ...current,
                      [series.series_instance_uid]: event.target.value,
                    }))
                  }
                >
                  <option value="">Unassigned</option>
                  {SLOTS.map((slot) => (
                    <option key={slot} value={slot}>
                      {slot}
                    </option>
                  ))}
                </select>
              </label>
            ))}
          <button
            type="submit"
            disabled={busy}
            className="rounded-md bg-ink-950 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
          >
            Record assignment
          </button>
        </form>
      ) : null}
    </div>
  );
}
