import { useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

import { useAuth } from "../../auth/AuthContext";
import {
  confirmError,
  emailError,
  passwordChecks,
  passwordError,
  passwordStrength,
  safeNextPath,
} from "../../auth/validation";
import { ApiError } from "../../types/api";
import { AuthLayout, FormAlert, PasswordField, SubmitButton, TextField, linkClass } from "./AuthLayout";

type Field = "full_name" | "email" | "password" | "confirm_password" | "acknowledged_research_use";
type Errors = Partial<Record<Field, string | null>>;

export function SignupPage() {
  const { signup } = useAuth();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const next = params.get("next");

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [acknowledged, setAcknowledged] = useState(false);
  const [errors, setErrors] = useState<Errors>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  function validate(): Errors {
    return {
      full_name: fullName.trim() ? null : "Full name is required.",
      email: emailError(email),
      password: passwordError(password),
      confirm_password: confirmError(password, confirm),
      acknowledged_research_use: acknowledged ? null : "Please confirm to continue.",
    };
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    const nextErrors = validate();
    setErrors(nextErrors);
    setFormError(null);
    if (Object.values(nextErrors).some(Boolean)) return;

    setPending(true);
    try {
      // Signed in on success; the workbench shows the "account created" notice.
      await signup({
        full_name: fullName.trim(),
        email: email.trim(),
        password,
        confirm_password: confirm,
        acknowledged_research_use: acknowledged,
      });
      navigate(safeNextPath(next), { replace: true });
    } catch (error) {
      setPending(false);
      if (error instanceof ApiError) {
        if (error.code === "EMAIL_TAKEN") {
          setErrors((current) => ({
            ...current,
            email: "An account with this email already exists. Sign in instead.",
          }));
          return;
        }
        if (Object.keys(error.fields).length > 0) {
          setErrors((current) => ({ ...current, ...(error.fields as Errors) }));
          return;
        }
        setFormError(error.status >= 500 || error.status === 0 ? "The server could not be reached. Please try again shortly." : error.message);
        return;
      }
      setFormError("The server could not be reached. Please try again shortly.");
    }
  }

  const strength = passwordStrength(password);

  return (
    <AuthLayout
      title="Create your account"
      subtitle="Cases and results you create are private to your account."
      footer={
        <>
          Already have an account?{" "}
          <Link to={next ? `/login?next=${encodeURIComponent(next)}` : "/login"} className={linkClass}>
            Sign in
          </Link>
        </>
      }
    >
      <form noValidate onSubmit={onSubmit} className="space-y-5" aria-label="Create account">
        {formError ? <FormAlert>{formError}</FormAlert> : null}
        <TextField
          label="Full name"
          name="full_name"
          autoComplete="name"
          autoFocus
          maxLength={120}
          value={fullName}
          onChange={(event) => setFullName(event.target.value)}
          error={errors.full_name}
        />
        <TextField
          label="Email"
          type="email"
          name="email"
          autoComplete="email"
          inputMode="email"
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          onBlur={() => email && setErrors((current) => ({ ...current, email: emailError(email) }))}
          error={errors.email}
        />
        <PasswordField
          label="Password"
          name="password"
          autoComplete="new-password"
          maxLength={128}
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          error={errors.password}
        >
          <StrengthMeter password={password} level={strength.level} label={strength.label} />
        </PasswordField>
        <PasswordField
          label="Confirm password"
          name="confirm_password"
          autoComplete="new-password"
          maxLength={128}
          value={confirm}
          onChange={(event) => setConfirm(event.target.value)}
          onBlur={() => confirm && setErrors((current) => ({ ...current, confirm_password: confirmError(password, confirm) }))}
          error={errors.confirm_password}
        />
        <div>
          <label className="flex items-start gap-3 text-sm text-ink-700">
            <input
              type="checkbox"
              name="acknowledged_research_use"
              checked={acknowledged}
              onChange={(event) => setAcknowledged(event.target.checked)}
              aria-invalid={errors.acknowledged_research_use ? true : undefined}
              className="mt-0.5 h-4 w-4 accent-accent-700"
            />
            <span>
              I understand this is a research prototype, not a medical device, and
              I will upload only de-identified research data.
            </span>
          </label>
          {errors.acknowledged_research_use ? (
            <p className="mt-1 text-sm text-red-700">{errors.acknowledged_research_use}</p>
          ) : null}
        </div>
        <SubmitButton pending={pending} pendingLabel="Creating account…">
          Create account
        </SubmitButton>
      </form>
    </AuthLayout>
  );
}

const STRENGTH_COLORS = ["bg-red-700", "bg-red-700", "bg-caution-800", "bg-accent-600", "bg-accent-700"];

export function StrengthMeter({ password, level, label }: { password: string; level: number; label: string }) {
  if (!password) {
    return (
      <p className="mt-1 text-xs text-ink-500">
        8+ characters with at least three of: lowercase, uppercase, numbers, symbols.
      </p>
    );
  }
  return (
    <div className="mt-2" aria-live="polite">
      <div className="flex gap-1" aria-hidden="true">
        {[1, 2, 3, 4].map((step) => (
          <span
            key={step}
            className={`h-1 flex-1 ${step <= Math.max(level, 1) ? STRENGTH_COLORS[level] : "bg-ink-900/10"}`}
          />
        ))}
      </div>
      <p className="mt-1 text-xs text-ink-700">
        Password strength: <span className="font-semibold">{label}</span>
      </p>
      <ul className="mt-1 grid grid-cols-2 gap-x-3 text-xs">
        {passwordChecks(password).map((check) => (
          <li key={check.label} className={check.met ? "text-accent-700" : "text-ink-500"}>
            <span aria-hidden="true">{check.met ? "✓" : "○"}</span> {check.label}
            <span className="sr-only">{check.met ? " (met)" : " (not met)"}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
