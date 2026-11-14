import { Link } from "react-router-dom";
import { useEffect, useState } from "react";

import { useAuth } from "../auth/AuthContext";
import { fetchHealth, fetchJobs, fetchModelInfo } from "../lib/api";
import {
  ApiError,
  type HealthResponse,
  type JobStatusResponse,
  type ModelInfoResponse,
} from "../types/api";

type LoadState<T> =
  | { status: "loading" }
  | { status: "ready"; data: T }
  | { status: "error"; message: string };

export function HomePage() {
  const [health, setHealth] = useState<LoadState<HealthResponse>>({ status: "loading" });
  const [model, setModel] = useState<LoadState<ModelInfoResponse>>({ status: "loading" });
  const [jobs, setJobs] = useState<LoadState<JobStatusResponse[]>>({ status: "loading" });
  const { user } = useAuth();

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        const data = await fetchHealth();
        if (!cancelled) {
          setHealth({ status: "ready", data });
        }
      } catch (error) {
        if (!cancelled) {
          setHealth({
            status: "error",
            message: describeFetchError(error),
          });
        }
      }

      try {
        const data = await fetchJobs(10);
        if (!cancelled) {
          setJobs({ status: "ready", data });
        }
      } catch (error) {
        if (!cancelled) {
          setJobs({ status: "error", message: describeFetchError(error) });
        }
      }

      try {
        const data = await fetchModelInfo();
        if (!cancelled) {
          setModel({ status: "ready", data });
        }
      } catch (error) {
        if (!cancelled) {
          setModel({
            status: "error",
            message: describeFetchError(error),
          });
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="mx-auto max-w-6xl px-4 py-10">
      <section className="max-w-3xl">
        {user ? (
          <p className="mb-2 text-sm font-semibold uppercase tracking-[0.12em] text-accent-700">
            Signed in as {user.full_name}
          </p>
        ) : null}
        <h1 className="font-display text-4xl leading-tight text-ink-950">
          Inspectable brain tumor sub-region segmentation for research review
        </h1>
        <p className="mt-4 text-lg leading-relaxed text-ink-700">
          Upload a four-modality BraTS MRI case, then inspect validation before
          any future inference step. The trained model is developed separately
          and is not loaded.
        </p>
      </section>

      <section className="mt-10 grid gap-6 lg:grid-cols-2" aria-label="System status">
        <article className="border border-ink-900/10 bg-white p-6">
          <h2 className="text-sm font-semibold uppercase tracking-[0.12em] text-ink-500">
            Backend health
          </h2>
          <HealthPanel state={health} />
        </article>

        <article className="border border-ink-900/10 bg-white p-6">
          <h2 className="text-sm font-semibold uppercase tracking-[0.12em] text-ink-500">
            Model registry
          </h2>
          <ModelPanel state={model} />
        </article>
      </section>

      <section className="mt-10 border border-ink-900/10 bg-white p-6" aria-labelledby="your-analyses">
        <h2 id="your-analyses" className="font-display text-2xl text-ink-950">Your analyses</h2>
        <p className="mt-1 text-sm text-ink-500">Only jobs created by your account are listed.</p>
        <JobsPanel state={jobs} />
      </section>

      <section className="mt-10 border border-ink-900/10 bg-white p-6">
        <h2 className="font-display text-2xl text-ink-950">Case upload</h2>
        <p className="mt-2 max-w-2xl text-ink-700">
          Assign T1, T1ce, T2, and FLAIR NIfTI volumes to explicit modality
          slots. Optional ground-truth <code>seg</code> is stored for later
          evaluation and is not scored in this phase.
        </p>
        <Link
          to="/app/upload"
          className="mt-5 inline-block border border-accent-700 bg-accent-700 px-4 py-2 text-sm font-medium text-white hover:bg-accent-600"
        >
          Upload a case
        </Link>
        <p className="mt-2 text-sm text-ink-500">
          Next action: validate four modalities. Inference remains unavailable.
        </p>
      </section>
    </div>
  );
}

function JobsPanel({ state }: { state: LoadState<JobStatusResponse[]> }) {
  if (state.status === "loading") {
    return (
      <p className="mt-4 text-sm text-ink-700" aria-live="polite">
        Loading your analyses…
      </p>
    );
  }
  if (state.status === "error") {
    return (
      <p className="mt-4 text-sm text-ink-700" role="alert">
        Your analyses could not be loaded. {state.message}
      </p>
    );
  }
  if (state.data.length === 0) {
    return (
      <p className="mt-4 text-sm text-ink-700">
        No analyses yet.{" "}
        <Link to="/app/upload" className="font-medium text-accent-700 hover:underline">
          Upload a case
        </Link>{" "}
        to start one.
      </p>
    );
  }
  return (
    <ul className="mt-4 divide-y divide-ink-900/5 text-sm">
      {state.data.map((job) => (
        <li key={job.job_id} className="flex flex-wrap items-center justify-between gap-2 py-2">
          <Link
            to={`/app/cases/${job.case_id}/jobs/${job.job_id}`}
            className="font-mono text-accent-700 hover:underline"
          >
            {job.job_type.toLowerCase()} · {job.job_id.slice(0, 8)}
          </Link>
          <span className="text-ink-500">
            {new Date(job.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}
          </span>
          <span className="font-medium text-ink-950">{job.status}</span>
        </li>
      ))}
    </ul>
  );
}

function HealthPanel({ state }: { state: LoadState<HealthResponse> }) {
  if (state.status === "loading") {
    return (
      <p className="mt-3 text-ink-700" aria-live="polite">
        Checking API…
      </p>
    );
  }

  if (state.status === "error") {
    return (
      <p className="mt-3 text-ink-700" role="alert">
        Cannot reach the API. {state.message} Start the backend on port 8000,
        then reload this page.
      </p>
    );
  }

  const { data } = state;
  return (
    <dl className="mt-4 space-y-2 text-sm" aria-live="polite">
      <StatusRow label="API status" value={data.status} />
      <StatusRow label="Model loaded" value={data.model_loaded ? "yes" : "no"} />
      <StatusRow label="Inference source" value={String(data.inference_source)} />
      {data.database ? <StatusRow label="Database" value={data.database} /> : null}
      {data.broker ? <StatusRow label="Queue" value={data.broker} /> : null}
      {data.worker ? <StatusRow label="Worker" value={data.worker} /> : null}
    </dl>
  );
}

function ModelPanel({ state }: { state: LoadState<ModelInfoResponse> }) {
  if (state.status === "loading") {
    return (
      <p className="mt-3 text-ink-700" aria-live="polite">
        Loading model information…
      </p>
    );
  }

  if (state.status === "error") {
    return (
      <p className="mt-3 text-ink-700" role="alert">
        Model information is unavailable. {state.message}
      </p>
    );
  }

  const { data } = state;
  return (
    <div className="mt-4 space-y-3 text-sm" aria-live="polite">
      <p className="text-ink-700">{data.message}</p>
      <dl className="space-y-2">
        <StatusRow label="Checkpoint" value={data.checkpoint_id ?? "none registered"} />
        <StatusRow label="Headline metrics" value="not available" />
        <StatusRow label="Expected modalities" value={data.input_modalities.join(", ")} />
      </dl>
    </div>
  );
}

function StatusRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-4 border-b border-ink-900/5 py-1">
      <dt className="text-ink-500">{label}</dt>
      <dd className="font-medium text-ink-950">{value}</dd>
    </div>
  );
}

function describeFetchError(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "Network request failed.";
}
