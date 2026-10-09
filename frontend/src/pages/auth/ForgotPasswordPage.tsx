import { useState, type FormEvent } from "react";
import { Link, useLocation } from "react-router-dom";
import { Mail } from "lucide-react";

import { emailError } from "../../auth/validation";
import { requestPasswordReset } from "../../lib/api";
import { ApiError } from "../../types/api";
import { AuthLayout, FormAlert, SubmitButton, TextField, linkClass } from "./AuthLayout";

export function ForgotPasswordPage() {
  const location = useLocation();
  const initialEmail = ((location.state ?? {}) as { email?: string }).email ?? "";
  const [email, setEmail] = useState(initialEmail);
  const [error, setError] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [sentMessage, setSentMessage] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    const problem = emailError(email);
    setError(problem);
    setFormError(null);
    if (problem) return;
    setPending(true);
    try {
      const response = await requestPasswordReset(email.trim());
      setSentMessage(response.message);
    } catch (caught) {
      setFormError(
        caught instanceof ApiError && caught.status === 429
          ? caught.message
          : "The request could not be sent. Please try again shortly.",
      );
    } finally {
      setPending(false);
    }
  }

  return (
    <AuthLayout
      title="Reset your password"
      kicker="Account recovery"
      subtitle="Enter the email you signed up with and we'll send a reset link."
      footer={
        <Link to="/login" className={linkClass}>
          Back to sign in
        </Link>
      }
    >
      {sentMessage ? (
        <div className="auth-stack">
          <FormAlert tone="success">{sentMessage}</FormAlert>
          <p className="auth-body">
            The link expires after a short time and works once. Check your spam
            folder if nothing arrives.
          </p>
          {import.meta.env.DEV ? (
            <p className="auth-note">
              Development: with <code>EMAIL_PROVIDER=console</code> the message is
              written to <code>backend/data/dev_outbox/</code> as an <code>.eml</code> file.
            </p>
          ) : null}
        </div>
      ) : (
        <form noValidate onSubmit={onSubmit} className="auth-form" aria-label="Request password reset">
          {formError ? <FormAlert>{formError}</FormAlert> : null}
          <TextField
            label="Email"
            type="email"
            name="email"
            icon={Mail}
            placeholder="you@example.com"
            autoComplete="email"
            inputMode="email"
            autoFocus
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            error={error}
          />
          <SubmitButton pending={pending} pendingLabel="Sending…">
            Send reset link
          </SubmitButton>
        </form>
      )}
    </AuthLayout>
  );
}
