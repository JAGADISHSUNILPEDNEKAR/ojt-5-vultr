/**
 * Client-side mirrors of the server's rules, for immediate inline feedback.
 * The server re-validates everything; these never replace that.
 */

export const PASSWORD_MIN_LENGTH = 8;
export const PASSWORD_MAX_LENGTH = 128;

// Deliberately permissive: one "@", a dot in the domain, no whitespace.
// Exact deliverability rules are the server's call.
const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export function emailError(email: string): string | null {
  const value = email.trim();
  if (!value) return "Email is required.";
  if (!EMAIL_PATTERN.test(value)) return "Enter a valid email address.";
  return null;
}

export interface PasswordCheck {
  label: string;
  met: boolean;
}

export function passwordChecks(password: string): PasswordCheck[] {
  return [
    { label: `At least ${PASSWORD_MIN_LENGTH} characters`, met: password.length >= PASSWORD_MIN_LENGTH },
    { label: "Lowercase letter", met: /[a-z]/.test(password) },
    { label: "Uppercase letter", met: /[A-Z]/.test(password) },
    { label: "Number", met: /[0-9]/.test(password) },
    { label: "Special character", met: /[^A-Za-z0-9]/.test(password) },
  ];
}

function characterClasses(password: string): number {
  return passwordChecks(password).slice(1).filter((check) => check.met).length;
}

export function passwordError(password: string): string | null {
  if (!password) return "Password is required.";
  if (password.length < PASSWORD_MIN_LENGTH) {
    return `Password must be at least ${PASSWORD_MIN_LENGTH} characters.`;
  }
  if (password.length > PASSWORD_MAX_LENGTH) {
    return `Password must be at most ${PASSWORD_MAX_LENGTH} characters.`;
  }
  if (characterClasses(password) < 3) {
    return "Use at least three of: lowercase, uppercase, numbers, special characters.";
  }
  return null;
}

export type StrengthLevel = 0 | 1 | 2 | 3 | 4;

export interface PasswordStrength {
  level: StrengthLevel;
  label: "Too weak" | "Weak" | "Fair" | "Good" | "Strong";
}

/** Heuristic meter: acceptability is decided by passwordError, not by this. */
export function passwordStrength(password: string): PasswordStrength {
  if (!password || passwordError(password)) {
    const level: StrengthLevel = password.length >= 6 && characterClasses(password) >= 2 ? 1 : 0;
    return { level, label: level === 0 ? "Too weak" : "Weak" };
  }
  let score = characterClasses(password) >= 4 ? 1 : 0;
  if (password.length >= 12) score += 1;
  if (password.length >= 16) score += 1;
  if (/(.)\1{2,}/.test(password)) score -= 1;
  const level = Math.min(4, Math.max(2, 2 + score)) as StrengthLevel;
  return { level, label: level === 2 ? "Fair" : level === 3 ? "Good" : "Strong" };
}

export function confirmError(password: string, confirm: string): string | null {
  if (!confirm) return "Confirm your password.";
  if (password !== confirm) return "Passwords do not match.";
  return null;
}

/**
 * Where to go after signing in. Only same-origin application paths are
 * honored, so a crafted ?next= cannot bounce the user to another site.
 */
export function safeNextPath(next: string | null | undefined, fallback = "/app"): string {
  if (!next) return fallback;
  if (!next.startsWith("/") || next.startsWith("//") || next.startsWith("/\\")) return fallback;
  if (/^\/(login|signup|forgot-password|reset-password)(\/|\?|$)/.test(next)) return fallback;
  return next;
}
