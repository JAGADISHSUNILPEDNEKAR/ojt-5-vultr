/**
 * Enter the RANO criteria for one study.
 *
 * The measurement field is the reader's own: RANO requires a slice they chose
 * and perpendicular diameters they drew, so the form asks for that rather than
 * filling it from the segmentation. Where an automated extent is available it is
 * offered as a starting point, and choosing it sets `measurement_source` so the
 * computed assessment can disclaim being a RANO assessment. The provenance
 * travels with the number instead of being lost at the point of entry.
 */

import { Loader2 } from "lucide-react";
import { useEffect, useState } from "react";

import { fetchCaseRano, saveCaseRano } from "../../lib/api";
import { ApiError, type ClinicalStatus, type MeasurementSource } from "../../types/api";

interface RanoDialogProps {
  caseId: string;
  /** Automated bidimensional product for this study, when one exists, in mm². */
  automatedProductMm2?: number | null;
  onCancel: () => void;
  onSaved: () => void;
}

export function RanoDialog({
  caseId,
  automatedProductMm2,
  onCancel,
  onSaved,
}: RanoDialogProps) {
  const [loaded, setLoaded] = useState(false);
  const [spd, setSpd] = useState("");
  const [source, setSource] = useState<MeasurementSource>("reader_entered");
  const [measurable, setMeasurable] = useState(true);
  const [newLesion, setNewLesion] = useState(false);
  const [nonEnhancing, setNonEnhancing] = useState(false);
  const [steroid, setSteroid] = useState("");
  const [clinical, setClinical] = useState<ClinicalStatus>("stable");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchCaseRano(caseId)
      .then((record) => {
        if (cancelled || !record) {
          if (!cancelled) setLoaded(true);
          return;
        }
        setSpd(record.spd_mm2 == null ? "" : String(record.spd_mm2));
        setSource(record.measurement_source);
        setMeasurable(record.measurable_disease);
        setNewLesion(record.new_lesion);
        setNonEnhancing(record.non_enhancing_progression);
        setSteroid(record.steroid_dose_mg == null ? "" : String(record.steroid_dose_mg));
        setClinical(record.clinical_status);
        setLoaded(true);
      })
      .catch(() => {
        if (!cancelled) setLoaded(true);
      });
    return () => {
      cancelled = true;
    };
  }, [caseId]);

  async function handleSave(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await saveCaseRano(caseId, {
        spd_mm2: spd === "" ? null : Number(spd),
        measurement_source: source,
        measurable_disease: measurable,
        new_lesion: newLesion,
        non_enhancing_progression: nonEnhancing,
        steroid_dose_mg: steroid === "" ? null : Number(steroid),
        clinical_status: clinical,
      });
      onSaved();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not save these criteria.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center overflow-y-auto bg-ink-950/40 p-4">
      <form
        onSubmit={handleSave}
        role="dialog"
        aria-modal="true"
        aria-labelledby="rano-dialog-title"
        data-testid="rano-dialog"
        className="my-8 w-full max-w-lg space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow-xl"
      >
        <div>
          <h2 id="rano-dialog-title" className="text-base font-semibold text-ink-950">
            RANO criteria for this study
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-ink-500">
            These are the reader&apos;s own findings. The response category is
            computed from them and is never stored, so correcting a value here
            re-derives every category that depended on it.
          </p>
        </div>

        {!loaded ? (
          <div className="flex items-center gap-2 py-6 text-sm text-ink-500">
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
            Loading any existing criteria…
          </div>
        ) : (
          <>
            <div className="space-y-1">
              <label htmlFor="rano-spd" className="block text-sm font-medium text-ink-900">
                Sum of products of perpendicular diameters (mm²)
              </label>
              <input
                id="rano-spd"
                type="number"
                min={0}
                step="any"
                value={spd}
                onChange={(event) => {
                  setSpd(event.target.value);
                  // Typing over a prefilled automated value makes it the
                  // reader's measurement again.
                  setSource("reader_entered");
                }}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
              />
              <p className="text-xs leading-relaxed text-ink-500">
                Measured by the reader on a slice they chose, with perpendicular
                diameters they drew. Each lesion must be at least 10 mm in both
                diameters to be measurable.
              </p>
              {automatedProductMm2 != null && (
                <button
                  type="button"
                  data-testid="use-automated-extent"
                  onClick={() => {
                    setSpd(String(Math.round(automatedProductMm2)));
                    setSource("automated_extent");
                  }}
                  className="text-xs font-semibold text-accent-700 hover:underline"
                >
                  Start from this application&apos;s automated extent (
                  {Math.round(automatedProductMm2)} mm²)
                </button>
              )}
              {source === "automated_extent" && (
                <p
                  data-testid="automated-source-warning"
                  className="rounded border border-amber-400/40 bg-caution-50 p-2 text-xs leading-relaxed text-caution-800"
                >
                  This value is this application&apos;s automated mask extent, not a
                  reader-drawn RANO measurement. The computed category will say so
                  and will not be a RANO assessment.
                </p>
              )}
            </div>

            <div className="space-y-1">
              <label htmlFor="rano-steroid" className="block text-sm font-medium text-ink-900">
                Corticosteroid dose (mg/day, dexamethasone equivalent)
              </label>
              <input
                id="rano-steroid"
                type="number"
                min={0}
                step="any"
                value={steroid}
                onChange={(event) => setSteroid(event.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
              />
              <p className="text-xs leading-relaxed text-ink-500">
                RANO requires a measured increase to occur on a stable or increasing
                dose, and a complete response requires the patient to be off
                corticosteroids. Leaving this blank leaves those conditions
                unverified.
              </p>
            </div>

            <div className="space-y-1">
              <label htmlFor="rano-clinical" className="block text-sm font-medium text-ink-900">
                Clinical status
              </label>
              <select
                id="rano-clinical"
                value={clinical}
                onChange={(event) => setClinical(event.target.value as ClinicalStatus)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
              >
                <option value="improved">Improved</option>
                <option value="stable">Stable</option>
                <option value="worse">Worse</option>
              </select>
            </div>

            <fieldset className="space-y-2">
              <legend className="text-sm font-medium text-ink-900">Findings</legend>
              <label className="flex items-start gap-2 text-sm text-ink-700">
                <input
                  type="checkbox"
                  checked={measurable}
                  onChange={(event) => setMeasurable(event.target.checked)}
                  className="mt-0.5"
                />
                <span>
                  Measurable enhancing disease (both perpendicular diameters ≥ 10 mm,
                  on ≥ 2 slices)
                </span>
              </label>
              <label className="flex items-start gap-2 text-sm text-ink-700">
                <input
                  type="checkbox"
                  checked={newLesion}
                  onChange={(event) => setNewLesion(event.target.checked)}
                  className="mt-0.5"
                />
                <span>A new lesion is present</span>
              </label>
              <label className="flex items-start gap-2 text-sm text-ink-700">
                <input
                  type="checkbox"
                  checked={nonEnhancing}
                  onChange={(event) => setNonEnhancing(event.target.checked)}
                  className="mt-0.5"
                />
                <span>Unequivocal progression of non-enhancing (T2/FLAIR) disease</span>
              </label>
            </fieldset>

            {error && (
              <p role="alert" className="text-xs font-medium text-red-700">
                {error}
              </p>
            )}

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={onCancel}
                disabled={busy}
                className="rounded-lg border border-slate-200 px-4 py-2 text-sm font-semibold text-ink-700 transition-colors hover:bg-slate-50 disabled:opacity-60"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={busy}
                className="inline-flex items-center gap-2 rounded-lg bg-accent-700 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-accent-600 disabled:opacity-60"
              >
                {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />}
                Save criteria
              </button>
            </div>
          </>
        )}
      </form>
    </div>
  );
}
