import { useState, type FormEvent } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Lock, Mail, User } from "lucide-react";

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
import { AuthLayout, FormAlert, PasswordField, SubmitButton, TextField } from "./AuthLayout";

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
      kicker="New account"
      subtitle="Cases and results you create are private to your account."
      tab="signup"
      next={next}
    >
      <form noValidate onSubmit={onSubmit} className="auth-form" aria-label="Create account">
        {formError ? <FormAlert>{formError}</FormAlert> : null}
        <TextField
          label="Full name"
          name="full_name"
          icon={User}
          placeholder="Ada Lovelace"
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
          icon={Mail}
          placeholder="you@example.com"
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
          icon={Lock}
          placeholder="Choose a password"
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
          icon={Lock}
          placeholder="Repeat your password"
          autoComplete="new-password"
          maxLength={128}
          value={confirm}
          onChange={(event) => setConfirm(event.target.value)}
          onBlur={() => confirm && setErrors((current) => ({ ...current, confirm_password: confirmError(password, confirm) }))}
          error={errors.confirm_password}
        />
        <div>
          <label className="auth-check">
            <input
              type="checkbox"
              name="acknowledged_research_use"
              checked={acknowledged}
              onChange={(event) => setAcknowledged(event.target.checked)}
              aria-invalid={errors.acknowledged_research_use ? true : undefined}
            />
            <span>
              I understand this is a research prototype, not a medical device, and
              I will upload only de-identified research data.
            </span>
          </label>
          {errors.acknowledged_research_use ? (
            <p className="auth-error">{errors.acknowledged_research_use}</p>
          ) : null}
        </div>
        <SubmitButton pending={pending} pendingLabel="Creating account…">
          Create account
        </SubmitButton>
      </form>
    </AuthLayout>
  );
}

export function StrengthMeter({ password, level, label }: { password: string; level: number; label: string }) {
  if (!password) {
    return (
      <p className="auth-hint">
        8+ characters with at least three of: lowercase, uppercase, numbers, symbols.
      </p>
    );
  }
  return (
    <div aria-live="polite">
      <div className="auth-meter-track" data-level={level} aria-hidden="true">
        {[1, 2, 3, 4].map((step) => (
          <i key={step} className={step <= Math.max(level, 1) ? "on" : undefined} />
        ))}
      </div>
      <p className="auth-meter-label">
        Password strength: <b>{label}</b>
      </p>
      <ul className="auth-meter-checks">
        {passwordChecks(password).map((check) => (
          <li key={check.label} className={check.met ? "met" : undefined}>
            <i aria-hidden="true">{check.met ? "\u2713" : "\u25cb"}</i>
            {check.label}
            <span className="sr-only">{check.met ? " (met)" : " (not met)"}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
