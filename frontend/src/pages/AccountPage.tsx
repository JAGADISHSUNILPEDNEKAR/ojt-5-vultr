import { useEffect, useState, type FormEvent } from "react";
import { useLocation } from "react-router-dom";

import { useAuth } from "../auth/AuthContext";
import { confirmError, passwordError, passwordStrength } from "../auth/validation";
import { changePassword, updateProfile } from "../lib/api";
import { roleLabel } from "../lib/audit";
import { ApiError } from "../types/api";
import { FormAlert, PasswordField, TextField } from "./auth/AuthLayout";
import { StrengthMeter } from "./auth/SignupPage";

function formatDate(value: string | null): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "—"
    : date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

/** Profile (name, email) and security settings (password) for the signed-in account. */
export function AccountPage() {
  const { user } = useAuth();
  const location = useLocation();

  useEffect(() => {
    if (location.hash === "#security") {
      document.getElementById("security")?.scrollIntoView?.({ block: "start" });
    }
  }, [location.hash]);

  if (!user) return null;

  return (
    <div className="mx-auto max-w-3xl px-4 py-10">
      <h1 className="font-display text-4xl leading-tight text-ink-950">Your account</h1>
      <p className="mt-2 text-ink-700">
        Cases, scans and results you create are visible only to this account.
      </p>
      <ProfileSection />
      <SecuritySection />
    </div>
  );
}

function ProfileSection() {
  const { user, setUser } = useAuth();
  const [fullName, setFullName] = useState(user?.full_name ?? "");
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<"idle" | "saving" | "saved">("idle");

  if (!user) return null;

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!fullName.trim()) {
      setError("Full name is required.");
      return;
    }
    setError(null);
    setStatus("saving");
    try {
      setUser(await updateProfile(fullName.trim()));
      setStatus("saved");
    } catch (caught) {
      setStatus("idle");
      setError(caught instanceof ApiError ? caught.fields.full_name ?? caught.message : "Could not save.");
    }
  }

  return (
    <section id="profile" aria-labelledby="profile-heading" className="mt-8 border border-ink-900/10 bg-white p-6">
      <h2 id="profile-heading" className="text-sm font-semibold uppercase tracking-[0.12em] text-ink-500">
        Profile
      </h2>
      <dl className="mt-4 space-y-2 text-sm">
        <Row label="Email" value={user.email} />
        <Row label="Role" value={roleLabel(user.role)} />
        <Row label="Member since" value={formatDate(user.created_at)} />
        <Row label="Last sign-in" value={formatDate(user.last_login_at)} />
      </dl>
      <form noValidate onSubmit={onSubmit} className="mt-6 flex flex-col gap-3 sm:flex-row sm:items-end">
        <div className="flex-1">
          <TextField
            label="Full name"
            name="full_name"
            autoComplete="name"
            maxLength={120}
            value={fullName}
            onChange={(event) => {
              setFullName(event.target.value);
              setStatus("idle");
            }}
            error={error}
          />
        </div>
        <button
          type="submit"
          disabled={status === "saving" || fullName.trim() === user.full_name}
          className="border border-accent-700 bg-accent-700 px-4 py-2 text-sm font-medium text-white hover:bg-accent-600 disabled:opacity-50"
        >
          {status === "saving" ? "Saving…" : "Save name"}
        </button>
      </form>
      {status === "saved" ? (
        <p role="status" className="mt-2 text-sm text-accent-700">
          Name updated.
        </p>
      ) : null}
    </section>
  );
}

function SecuritySection() {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [confirm, setConfirm] = useState("");
  const [errors, setErrors] = useState<{ current?: string | null; next?: string | null; confirm?: string | null }>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  const [pending, setPending] = useState(false);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    const nextErrors = {
      current: current ? null : "Enter your current password.",
      next: passwordError(next),
      confirm: confirmError(next, confirm),
    };
    setErrors(nextErrors);
    setFormError(null);
    setDone(false);
    if (nextErrors.current || nextErrors.next || nextErrors.confirm) return;
    setPending(true);
    try {
      await changePassword(current, next, confirm);
      setCurrent("");
      setNext("");
      setConfirm("");
      setDone(true);
    } catch (caught) {
      if (caught instanceof ApiError && caught.code === "INVALID_CREDENTIALS") {
        setErrors({ current: "Current password is incorrect." });
      } else if (caught instanceof ApiError && caught.fields.new_password) {
        setErrors({ next: caught.fields.new_password });
      } else {
        setFormError(caught instanceof ApiError ? caught.message : "Could not change password.");
      }
    } finally {
      setPending(false);
    }
  }

  const strength = passwordStrength(next);
  return (
    <section id="security" aria-labelledby="security-heading" className="mt-6 scroll-mt-6 border border-ink-900/10 bg-white p-6">
      <h2 id="security-heading" className="text-sm font-semibold uppercase tracking-[0.12em] text-ink-500">
        Security
      </h2>
      <p className="mt-2 text-sm text-ink-700">
        Changing your password signs out every other browser signed in to this account.
      </p>
      <form noValidate onSubmit={onSubmit} className="mt-5 max-w-md space-y-4" aria-label="Change password">
        {formError ? <FormAlert>{formError}</FormAlert> : null}
        {done ? <FormAlert tone="success">Password changed. Other sessions were signed out.</FormAlert> : null}
        <PasswordField
          label="Current password"
          name="current_password"
          autoComplete="current-password"
          value={current}
          onChange={(event) => setCurrent(event.target.value)}
          error={errors.current}
        />
        <PasswordField
          label="New password"
          name="new_password"
          autoComplete="new-password"
          maxLength={128}
          value={next}
          onChange={(event) => setNext(event.target.value)}
          error={errors.next}
        >
          <StrengthMeter password={next} level={strength.level} label={strength.label} />
        </PasswordField>
        <PasswordField
          label="Confirm new password"
          name="confirm_password"
          autoComplete="new-password"
          maxLength={128}
          value={confirm}
          onChange={(event) => setConfirm(event.target.value)}
          error={errors.confirm}
        />
        <button
          type="submit"
          disabled={pending}
          className="border border-accent-700 bg-accent-700 px-4 py-2 text-sm font-medium text-white hover:bg-accent-600 disabled:opacity-60"
        >
          {pending ? "Updating…" : "Change password"}
        </button>
      </form>
    </section>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-4 border-b border-ink-900/5 py-1">
      <dt className="text-ink-500">{label}</dt>
      <dd className="font-medium text-ink-950">{value}</dd>
    </div>
  );
}
