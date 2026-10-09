import { useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Lock } from "lucide-react";

import { confirmError, passwordError, passwordStrength } from "../../auth/validation";
import { resetPassword } from "../../lib/api";
import { ApiError } from "../../types/api";
import { AuthLayout, FormAlert, PasswordField, SubmitButton, linkClass } from "./AuthLayout";
import { StrengthMeter } from "./SignupPage";

export function ResetPasswordPage() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  // Read once, then strip from the address bar so the token does not linger
  // in history or leak through a Referer header.
  const [token] = useState(() => params.get("token") ?? "");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [errors, setErrors] = useState<{ password?: string | null; confirm?: string | null }>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  useEffect(() => {
    if (params.has("token")) {
      window.history.replaceState(window.history.state, "", window.location.pathname);
    }
  }, [params]);

  if (!token) {
    return (
      <AuthLayout title="Reset link missing" kicker="Account recovery">
        <div className="auth-stack">
          <FormAlert>This page needs the link from your password reset email.</FormAlert>
          <Link to="/forgot-password" className={linkClass}>
            Request a new reset link
          </Link>
        </div>
      </AuthLayout>
    );
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    const nextErrors = { password: passwordError(password), confirm: confirmError(password, confirm) };
    setErrors(nextErrors);
    setFormError(null);
    if (nextErrors.password || nextErrors.confirm) return;
    setPending(true);
    try {
      await resetPassword(token, password, confirm);
      navigate("/login", {
        replace: true,
        state: { notice: "Your password has been reset. Sign in with your new password." },
      });
    } catch (error) {
      setPending(false);
      if (error instanceof ApiError && error.code === "RESET_TOKEN_INVALID") {
        setFormError(error.message);
      } else if (error instanceof ApiError && error.fields.password) {
        setErrors({ password: error.fields.password });
      } else if (error instanceof ApiError && error.status === 429) {
        setFormError(error.message);
      } else {
        setFormError("The password could not be reset. Please try again shortly.");
      }
    }
  }

  const strength = passwordStrength(password);
  return (
    <AuthLayout
      title="Choose a new password"
      kicker="Account recovery"
      subtitle="Signing in again will be required on every device."
      footer={
        <Link to="/login" className={linkClass}>
          Back to sign in
        </Link>
      }
    >
      <form noValidate onSubmit={onSubmit} className="auth-form" aria-label="Choose a new password">
        {formError ? (
          <FormAlert>
            {formError}{" "}
            <Link to="/forgot-password" className={linkClass}>
              Request a new link
            </Link>
          </FormAlert>
        ) : null}
        <PasswordField
          label="New password"
          name="password"
          icon={Lock}
          autoComplete="new-password"
          autoFocus
          maxLength={128}
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          error={errors.password}
        >
          <StrengthMeter password={password} level={strength.level} label={strength.label} />
        </PasswordField>
        <PasswordField
          label="Confirm new password"
          name="confirm_password"
          icon={Lock}
          autoComplete="new-password"
          maxLength={128}
          value={confirm}
          onChange={(event) => setConfirm(event.target.value)}
          error={errors.confirm}
        />
        <SubmitButton pending={pending} pendingLabel="Saving…">
          Set new password
        </SubmitButton>
      </form>
    </AuthLayout>
  );
}
