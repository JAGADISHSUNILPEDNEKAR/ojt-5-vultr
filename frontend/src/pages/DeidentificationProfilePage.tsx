import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { DisclaimerText } from "../components/deidentification/IngestDeidentificationNotice";
import { fetchIngestProfile } from "../lib/api";
import { ApiError, type IngestProfileDocument } from "../types/api";

/**
 * Identifier-field inventory for ingest-nifti-v1.
 * The §7.13 sentence links here. The page renders the API document; it does
 * not invent a field list.
 */
export function DeidentificationProfilePage() {
  const [profile, setProfile] = useState<IngestProfileDocument | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchIngestProfile()
      .then((body) => {
        if (!cancelled) setProfile(body);
      })
      .catch((caught: unknown) => {
        if (cancelled) return;
        setError(caught instanceof ApiError ? caught.message : "The profile inventory could not be loaded.");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="mx-auto max-w-3xl space-y-6 px-4 py-10">
      <Link to="/app/cases" className="text-sm font-medium text-ink-500 hover:text-ink-900">
        Back to cases
      </Link>
      <header className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-[0.14em] text-accent-700">
          Research prototype
        </p>
        <h1 className="font-display text-3xl text-ink-950">De-identification profile</h1>
      </header>
      {error ? (
        <p role="alert" className="text-sm text-caution-800">
          {error}
        </p>
      ) : null}
      {profile ? <Inventory profile={profile} /> : null}
    </div>
  );
}

function Inventory({ profile }: { profile: IngestProfileDocument }) {
  return (
    <div className="space-y-6 text-sm leading-relaxed text-ink-800" data-testid="ingest-profile-inventory">
      <section className="rounded-lg border border-slate-300 bg-slate-50 p-4">
        <p className="font-semibold text-ink-950">De-identification applied</p>
        <p className="mt-1">Profile: {profile.profile_id}</p>
        <p>Profile version: {profile.profile_version}</p>
        <p className="mt-2">{profile.description}</p>
        <p className="mt-2">
          <DisclaimerText text={profile.disclaimer} />
        </p>
      </section>
      <section>
        <h2 className="font-display text-xl text-ink-950">Fields cleared</h2>
        <ul className="mt-2 space-y-2">
          {profile.removed.map((field) => (
            <li key={field.field}>
              <span className="font-semibold">{field.field}</span> — {field.where}. {field.action}
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h2 className="font-display text-xl text-ink-950">Fields retained</h2>
        <ul className="mt-2 space-y-2">
          {profile.retained.map((field) => (
            <li key={field.field}>
              <span className="font-semibold">{field.field}</span> — {field.action}
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h2 className="font-display text-xl text-ink-950">Metadata that is rejected</h2>
        <ul className="mt-2 space-y-2">
          {profile.rejected.map((item) => (
            <li key={item.condition}>
              <span className="font-semibold">Metadata requires review</span> ({item.condition}). {item.behavior}
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h2 className="font-display text-xl text-ink-950">Limitations</h2>
        <ul className="mt-2 list-disc space-y-1 pl-5">
          {profile.residual_limitations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
        <p className="mt-3">{profile.historical_cases}</p>
        <p className="mt-2">{profile.filename_handling}</p>
        <p className="mt-2">{profile.reference_volumes}</p>
        <p className="mt-2">{profile.packet_distinction}</p>
      </section>
      <section>
        <h2 className="font-display text-xl text-ink-950">Not in this profile</h2>
        <ul className="mt-2 list-disc space-y-1 pl-5">
          {profile.out_of_scope.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
