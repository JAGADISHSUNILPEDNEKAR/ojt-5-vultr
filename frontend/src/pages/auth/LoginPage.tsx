import { useState, type FormEvent } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";

import { useAuth } from "../../auth/AuthContext";
import { emailError, safeNextPath } from "../../auth/validation";
import { ApiError } from "../../types/api";
import { AuthLayout, FormAlert, PasswordField, SubmitButton, TextField, linkClass } from "./AuthLayout";

export interface LoginLocationState {
  notice?: string;
  noticeTone?: "success" | "info";
  email?: string;
}

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const location = useLocation();
  const incoming = (location.state ?? {}) as LoginLocationState;

  const [email, setEmail] = useState(incoming.email ?? "");
  const [password, setPassword] = useState("");
  const [rememberMe, setRememberMe] = useState(false);
  const [errors, setErrors] = useState<{ email?: string | null; password?: string | null }>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  const next = params.get("next");
  const signupHref = next ? `/signup?next=${encodeURIComponent(next)}` : "/signup";

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    const nextErrors = {
      email: emailError(email),
      password: password ? null : "Password is required.",
    };
    setErrors(nextErrors);
    setFormError(null);
    if (nextErrors.email || nextErrors.password) return;

    setPending(true);
    try {
      await login({ email: email.trim(), password, remember_me: rememberMe });
      navigate(safeNextPath(next), { replace: true });
    } catch (error) {
      setPassword("");
      setFormError(describeLoginError(error));
      setPending(false);
    }
  }

  return (
    <AuthLayout
      title="Sign in"
      subtitle="Access your cases, segmentation results and reports."
      footer={
        <>
          New to the workbench?{" "}
          <Link to={signupHref} className={linkClass}>
            Create an account
          </Link>
        </>
      }
    >
      <form noValidate onSubmit={onSubmit} className="space-y-5" aria-label="Sign in">
        {incoming.notice ? (
          <FormAlert tone={incoming.noticeTone ?? "success"}>{incoming.notice}</FormAlert>
        ) : null}
        {next && !incoming.notice ? (
          <FormAlert tone="info">Sign in to continue to the page you requested.</FormAlert>
        ) : null}
        {formError ? <FormAlert>{formError}</FormAlert> : null}

        <TextField
          label="Email"
          type="email"
          name="email"
          autoComplete="email"
          inputMode="email"
          autoFocus
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          error={errors.email}
        />
        <div>
          <PasswordField
            label="Password"
            name="password"
            autoComplete="current-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            error={errors.password}
          />
          <div className="mt-2 text-right text-sm">
            <Link to="/forgot-password" state={{ email }} className={linkClass}>
              Forgot password?
            </Link>
          </div>
        </div>

        <label className="flex items-start gap-3 text-sm text-ink-700">
          <input
            type="checkbox"
            name="remember_me"
            checked={rememberMe}
            onChange={(event) => setRememberMe(event.target.checked)}
            className="mt-0.5 h-4 w-4 accent-accent-700"
          />
          <span>
            Keep me signed in on this device
            <span className="block text-xs text-ink-500">
              For 14 days. Leave unchecked on shared computers.
            </span>
          </span>
        </label>

        <SubmitButton pending={pending} pendingLabel="Signing in…">
          Sign in
        </SubmitButton>
      </form>
    </AuthLayout>
  );
}

function describeLoginError(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.code === "INVALID_CREDENTIALS") return "Invalid email or password.";
    if (error.status === 429) return error.message;
    if (error.status === 0 || error.status >= 500) {
      return "The server could not be reached. Please try again shortly.";
    }
    return error.message;
  }
  return "The server could not be reached. Please try again shortly.";
}
