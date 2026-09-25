import { describe, expect, it } from "vitest";

import { confirmError, emailError, passwordError, passwordStrength, safeNextPath } from "./validation";

describe("auth validation", () => {
  it("accepts ordinary emails and rejects malformed ones", () => {
    expect(emailError("ada@example.com")).toBeNull();
    for (const bad of ["", "ada", "ada@", "@example.com", "a b@example.com", "ada@example"]) {
      expect(emailError(bad)).not.toBeNull();
    }
  });

  it("mirrors the server password policy: 8+ chars and three character classes", () => {
    expect(passwordError("Correct-Horse-9")).toBeNull();
    expect(passwordError("lowerUPPER1")).toBeNull();
    expect(passwordError("Short1!")).toMatch(/at least 8/);
    expect(passwordError("alllowercase1")).toMatch(/three of/);
    expect(passwordError("x".repeat(126) + "A1!")).toMatch(/at most 128/);
  });

  it("grades strength only once the policy is met", () => {
    expect(passwordStrength("").label).toBe("Too weak");
    expect(passwordStrength("abcdef12").label).toBe("Weak");
    expect(passwordStrength("lowerUPPER1").label).toBe("Fair");
    expect(passwordStrength("Correct-Horse-9x").label).toBe("Strong");
  });

  it("requires matching confirmation", () => {
    expect(confirmError("a", "")).toBe("Confirm your password.");
    expect(confirmError("a", "b")).toBe("Passwords do not match.");
    expect(confirmError("a", "a")).toBeNull();
  });

  it("only follows same-site application paths after sign-in", () => {
    expect(safeNextPath("/app/upload")).toBe("/app/upload");
    expect(safeNextPath("/app/cases/1/jobs/2?x=1#y")).toBe("/app/cases/1/jobs/2?x=1#y");
    for (const bad of [null, "", "https://evil.example", "//evil.example", "/\\evil.example", "javascript:alert(1)", "/login", "/signup?next=/app"]) {
      expect(safeNextPath(bad)).toBe("/app");
    }
  });
});
