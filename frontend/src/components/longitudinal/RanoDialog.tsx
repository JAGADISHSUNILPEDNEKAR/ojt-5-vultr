/**
 * Enter the RANO criteria for one study.
 *
 * The measurement field is the reader's own: RANO requires a slice they chose
 * and perpendicular diameters they drew, so the form asks for that rather than
 * filling it from the segmentation. Where an automated extent is available it is
 * offered as a starting point, and choosing it sets `measurement_source` so the
 * computed assessment can disclaim being a RANO assessment. The provenance
 * travels with the number instead of being lost at the point of entry.
 *
 * The criteria version is a separate choice. Switching it loads that version's
 * stored criteria, or an empty form. It does not reinterpret values typed for
 * the other version, and the model's WHO grade does not make the choice.
 */

import { Loader2 } from "lucide-react";
import { useEffect, useState } from "react";

import { fetchCaseRano, saveCaseRano } from "../../lib/api";
import { ranoDisclaimer } from "../../lib/ranoDisclaimer";
import { T2_FLAIR_CAVEAT } from "../../lib/structuredFindings";
import {
  ApiError,
  RANO_2010_VERSION,
  RANO_2_VERSION,
  RANO_LGG_VERSION,
  type ClinicalStatus,
  type CriteriaVersion,
  type MeasurementSource,
  type RanoAssessmentInput,
  type RanoAssessmentRecordResponse,
  type RanoClinicalSetting,
} from "../../types/api";

interface RanoDialogProps {
  caseId: string;
  /** Automated bidimensional product for this study, when one exists, in mm². */
  automatedProductMm2?: number | null;
  /** Version to open, when the reader started from one stored assessment. */
  initialCriteriaVersion?: CriteriaVersion | null;
  onCancel: () => void;
  onSaved: () => void;
}

const VERSIONS: { value: CriteriaVersion; label: string }[] = [
  { value: RANO_2010_VERSION, label: "RANO 2010 (high-grade glioma)" },
  { value: RANO_2_VERSION, label: "RANO 2.0 (2023)" },
  { value: RANO_LGG_VERSION, label: "RANO-LGG (2011) — low-grade glioma" },
];

export function RanoDialog({
  caseId,
  automatedProductMm2,
  initialCriteriaVersion = null,
  onCancel,
  onSaved,
}: RanoDialogProps) {
  const [version, setVersion] = useState<CriteriaVersion | "">(initialCriteriaVersion ?? "");
  const [loaded, setLoaded] = useState(false);
  const [spd, setSpd] = useState("");
  const [source, setSource] = useState<MeasurementSource>("reader_entered");
  const [measurable, setMeasurable] = useState(true);
  const [newLesion, setNewLesion] = useState(false);
  const [nonEnhancing, setNonEnhancing] = useState(false);
  const [steroid, setSteroid] = useState("");
  const [clinical, setClinical] = useState<ClinicalStatus>("stable");
  const [setting, setSetting] = useState<RanoClinicalSetting | "">("");
  const [antiangiogenic, setAntiangiogenic] = useState(false);
  const [increasedEnhancement, setIncreasedEnhancement] = useState(false);
  const [nonmeasurableProgression, setNonmeasurableProgression] = useState(false);
  const [residualEnhancement, setResidualEnhancement] = useState<"" | "yes" | "no">("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!version) {
      applyRecord(null);
      setLoaded(true);
      return;
    }
    let cancelled = false;
    setLoaded(false);
    fetchCaseRano(caseId, version)
      .then((record) => {
        if (cancelled) return;
        applyRecord(record);
        setLoaded(true);
      })
      .catch(() => {
        if (!cancelled) {
          applyRecord(null);
          setLoaded(true);
        }
      });
    return () => {
      cancelled = true;
    };

    function applyRecord(record: RanoAssessmentRecordResponse | null) {
      setSpd(record?.spd_mm2 == null ? "" : String(record.spd_mm2));
      setSource(record?.measurement_source ?? "reader_entered");
      setMeasurable(record?.measurable_disease ?? true);
      setNewLesion(record?.new_lesion ?? false);
      setNonEnhancing(record?.non_enhancing_progression ?? false);
      setSteroid(record?.steroid_dose_mg == null ? "" : String(record.steroid_dose_mg));
      setClinical(record?.clinical_status ?? "stable");
      setSetting(record?.clinical_setting ?? "");
      setAntiangiogenic(record?.antiangiogenic_assessment ?? false);
      setIncreasedEnhancement(record?.new_or_increased_enhancement ?? false);
      setNonmeasurableProgression(record?.unequivocal_nonmeasurable_progression ?? false);
      setResidualEnhancement(
        record?.residual_enhancement == null ? "" : record.residual_enhancement ? "yes" : "no",
      );
      if (version === RANO_LGG_VERSION) {
        setSpd(record?.t2_flair_spd_mm2 == null ? "" : String(record.t2_flair_spd_mm2));
        setSource("reader_entered");
      }
    }
  }, [caseId, version]);

  const needsSetting = version === RANO_2_VERSION && setting === "";
  const canSave = version !== "" && !needsSetting && !busy;

  async function handleSave(event: React.FormEvent) {
    event.preventDefault();
    if (!version || needsSetting) {
      setError("Choose a criteria version before saving. The model grade does not choose it.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const product = spd === "" ? null : Number(spd);
      const dose = steroid === "" ? null : Number(steroid);
      const body: RanoAssessmentInput =
        version === RANO_LGG_VERSION
          ? {
              spd_mm2: null,
              measurement_source: "reader_entered",
              measurable_disease: measurable,
              new_lesion: newLesion,
              non_enhancing_progression: false,
              steroid_dose_mg: dose,
              clinical_status: clinical,
              criteria_version: version,
              clinical_setting: null,
              antiangiogenic_assessment: false,
              t2_flair_spd_mm2: product,
              new_or_increased_enhancement: increasedEnhancement,
              unequivocal_nonmeasurable_progression: nonmeasurableProgression,
              residual_enhancement:
                residualEnhancement === "" ? null : residualEnhancement === "yes",
            }
          : {
              spd_mm2: product,
              measurement_source: source,
              measurable_disease: measurable,
              new_lesion: newLesion,
              non_enhancing_progression: nonEnhancing,
              steroid_dose_mg: dose,
              clinical_status: clinical,
              criteria_version: version,
              clinical_setting: version === RANO_2_VERSION ? setting || null : null,
              antiangiogenic_assessment: version === RANO_2_VERSION ? antiangiogenic : false,
            };
      await saveCaseRano(caseId, body);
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
            re-derives every category that depended on it. The criteria version
            is your selection. The model&apos;s WHO grade does not choose it.
          </p>
        </div>

        <div className="space-y-1">
          <label htmlFor="rano-version" className="block text-sm font-medium text-ink-900">
            Criteria version
          </label>
          <select
            id="rano-version"
            data-testid="criteria-version-select"
            value={version}
            onChange={(event) => setVersion(event.target.value as CriteriaVersion | "")}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
          >
            <option value="">Select a criteria version</option>
            {VERSIONS.map((item) => (
              <option key={item.value} value={item.value}>
                {item.label}
              </option>
            ))}
          </select>
          <p className="text-xs leading-relaxed text-ink-500">
            Each criteria version stores its own criteria. Choosing another
            version loads that version&apos;s saved criteria, or an empty form.
            It does not reinterpret what was entered for the version you left.
            The model&apos;s WHO grade does not make this choice.
          </p>
          {version !== "" && (
            <p
              data-testid="rano-dialog-disclaimer"
              className="text-xs leading-relaxed text-ink-600"
            >
              {ranoDisclaimer(version)}
            </p>
          )}
        </div>

        {!loaded ? (
          <div className="flex items-center gap-2 py-6 text-sm text-ink-500">
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
            Loading any existing criteria…
          </div>
        ) : (
          <>
            {version === RANO_2_VERSION && (
              <fieldset className="space-y-2" data-testid="rano-2-setting">
                <legend className="text-sm font-medium text-ink-900">Clinical setting</legend>
                <label className="flex items-start gap-2 text-sm text-ink-700">
                  <input
                    type="radio"
                    name="clinical-setting"
                    value="newly_diagnosed_radiotherapy"
                    checked={setting === "newly_diagnosed_radiotherapy"}
                    onChange={() => setSetting("newly_diagnosed_radiotherapy")}
                    className="mt-0.5"
                  />
                  <span>
                    Newly diagnosed, treated with radiotherapy. The baseline is the
                    first MRI on or after the recorded end of radiotherapy, not the
                    pre-radiotherapy scan.
                  </span>
                </label>
                <label className="flex items-start gap-2 text-sm text-ink-700">
                  <input
                    type="radio"
                    name="clinical-setting"
                    value="pretreatment"
                    checked={setting === "pretreatment"}
                    onChange={() => setSetting("pretreatment")}
                    className="mt-0.5"
                  />
                  <span>
                    Pretreatment baseline. Newly diagnosed without radiotherapy, or
                    recurrent disease. The first measured study is the baseline.
                  </span>
                </label>
                <p className="text-xs leading-relaxed text-ink-500" data-testid="ne-caveat">
                  {T2_FLAIR_CAVEAT} The stored NE measurement is not a RANO
                  target-lesion product and is not used.
                </p>
                <label className="flex items-start gap-2 text-sm text-ink-700">
                  <input
                    type="checkbox"
                    checked={antiangiogenic}
                    onChange={(event) => setAntiangiogenic(event.target.checked)}
                    className="mt-0.5"
                  />
                  <span>
                    Assessing an antiangiogenic agent. Only then does a recorded
                    unequivocal non-enhancing progression count. It is your
                    judgement, not the NE measurement.
                  </span>
                </label>
              </fieldset>
            )}

            {version === RANO_LGG_VERSION ? (
              <div className="space-y-1" data-testid="rano-lgg-measurement">
                <label htmlFor="rano-lgg-spd" className="block text-sm font-medium text-ink-900">
                  Reader-entered T2/FLAIR product of perpendicular diameters (mm²)
                </label>
                <input
                  id="rano-lgg-spd"
                  type="number"
                  min={0}
                  step="any"
                  value={spd}
                  onChange={(event) => {
                    setSpd(event.target.value);
                    setSource("reader_entered");
                  }}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900 focus:border-accent-700 focus:outline-none"
                />
                <p className="text-xs leading-relaxed text-ink-500" data-testid="lgg-measurement-note">
                  RANO-LGG is the low-grade glioma criteria set. Enter the product
                  of perpendicular diameters of the T2/FLAIR target lesion you
                  selected. {T2_FLAIR_CAVEAT} This is not the automated NE
                  measurement, and that measurement is not filled in here. The
                  model&apos;s WHO grade did not select this criteria set.
                </p>
              </div>
            ) : (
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
            )}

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

            {version === RANO_LGG_VERSION ? (
              <fieldset className="space-y-2" data-testid="rano-lgg-findings">
                <legend className="text-sm font-medium text-ink-900">RANO-LGG findings</legend>
                <label className="flex items-start gap-2 text-sm text-ink-700">
                  <input
                    type="checkbox"
                    checked={measurable}
                    onChange={(event) => setMeasurable(event.target.checked)}
                    className="mt-0.5"
                  />
                  <span>
                    The T2/FLAIR target lesion is measurable. Uncheck this when you
                    cannot define a bidimensional product. This calculator does not
                    apply a diameter cutoff of its own.
                  </span>
                </label>
                <label className="flex items-start gap-2 text-sm text-ink-700">
                  <input
                    type="checkbox"
                    checked={newLesion}
                    onChange={(event) => setNewLesion(event.target.checked)}
                    className="mt-0.5"
                  />
                  <span>
                    A new lesion is present, and you do not attribute it to radiation
                    effect. The radiation field is not known here.
                  </span>
                </label>
                <label className="flex items-start gap-2 text-sm text-ink-700">
                  <input
                    type="checkbox"
                    checked={increasedEnhancement}
                    onChange={(event) => setIncreasedEnhancement(event.target.checked)}
                    className="mt-0.5"
                  />
                  <span>New or increased contrast enhancement</span>
                </label>
                <label className="flex items-start gap-2 text-sm text-ink-700">
                  <input
                    type="checkbox"
                    checked={nonmeasurableProgression}
                    onChange={(event) => setNonmeasurableProgression(event.target.checked)}
                    className="mt-0.5"
                  />
                  <span>Unequivocal progression of non-measurable disease</span>
                </label>
                <label className="block text-sm text-ink-700" htmlFor="rano-lgg-residual">
                  Residual enhancement
                  <select
                    id="rano-lgg-residual"
                    value={residualEnhancement}
                    onChange={(event) =>
                      setResidualEnhancement(event.target.value as "" | "yes" | "no")
                    }
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-ink-900"
                  >
                    <option value="">Not recorded</option>
                    <option value="no">No residual enhancement</option>
                    <option value="yes">Residual enhancement remains</option>
                  </select>
                </label>
                <p className="text-xs leading-relaxed text-ink-500">
                  Complete response is not called while residual enhancement is
                  not recorded as absent. A corticosteroid dose left blank is
                  missing, not zero. A physiologic replacement dose above zero is
                  not distinguished.
                </p>
              </fieldset>
            ) : (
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
            )}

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
                disabled={!canSave}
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
