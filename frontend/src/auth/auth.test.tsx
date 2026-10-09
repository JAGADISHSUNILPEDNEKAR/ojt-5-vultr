import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

// The 3D landing page and viewer are irrelevant here and need WebGL.
vi.mock("../landing/LandingApp", () => ({ default: () => <div>Landing</div> }));
vi.mock("../pages/ViewerPage", () => ({ ViewerPage: () => <div>Viewer</div> }));

import { AppRoutes } from "../App";
import { fetchJobs, uploadCaseFile } from "../lib/api";
import { json, mockBackend, sessionBody, TEST_USER } from "../test/authBackend";
import { AuthProvider } from "./AuthContext";
import { getCsrfToken, setCsrfToken } from "./session";

function LocationProbe() {
  const location = useLocation();
  return <div data-testid="location">{`${location.pathname}${location.search}`}</div>;
}

function renderApp(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AuthProvider>
        <AppRoutes />
        <LocationProbe />
      </AuthProvider>
    </MemoryRouter>,
  );
}

const currentPath = () => screen.getByTestId("location").textContent;

afterEach(() => {
  vi.unstubAllGlobals();
  setCsrfToken(null);
});

describe("authentication loading state", () => {
  it("shows a session check and renders nothing protected until /auth/me answers", async () => {
    let answer: (response: Response) => void = () => {};
    const backend = mockBackend({
      routes: { "GET /api/v1/auth/me": () => new Promise<Response>((resolve) => (answer = resolve)) },
    });
    renderApp("/app/upload");

    expect(screen.getByRole("status")).toHaveTextContent("Checking your session");
    expect(screen.queryByText("Tumor Segmentation Workbench")).not.toBeInTheDocument();
    // No medical-data request is made before authentication is known.
    expect(backend.calls.map((c) => c.path)).toEqual(["/api/v1/auth/me"]);

    await act(async () => answer(json(200, sessionBody())));
    expect(await screen.findByRole("heading", { name: /upload/i })).toBeInTheDocument();
  });
});

describe("protected routes", () => {
  it("redirects an unauthenticated visitor to /login, preserving the requested URL", async () => {
    mockBackend({ signedIn: false });
    renderApp("/app/cases/c1/jobs/j1?tab=report");

    expect(await screen.findByRole("heading", { name: "Welcome back" })).toBeInTheDocument();
    expect(currentPath()).toBe(`/login?next=${encodeURIComponent("/app/cases/c1/jobs/j1?tab=report")}`);
    expect(screen.getByText(/Sign in to continue to the page you requested/)).toBeInTheDocument();
  });

  it("returns to the originally requested page after signing in", async () => {
    const backend = mockBackend({
      signedIn: false,
      routes: {
        "POST /api/v1/auth/login": () => {
          backend.state.signedIn = true;
          return json(200, sessionBody());
        },
      },
    });
    renderApp("/app/upload");
    const user = userEvent.setup();

    await user.type(await screen.findByLabelText("Email"), "ada@example.com");
    await user.type(screen.getByLabelText("Password"), "Correct-Horse-9");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    await waitFor(() => expect(currentPath()).toBe("/app/upload"));
    const [login] = backend.callsTo("POST", "/api/v1/auth/login");
    expect(login!.body).toEqual({ email: "ada@example.com", password: "Correct-Horse-9", remember_me: false });
    expect(login!.credentials).toBe("include");
  });

  it("gives an authenticated user the workbench with their identity in the header", async () => {
    mockBackend({ signedIn: true });
    renderApp("/app");

    const menuButton = await screen.findByRole("button", { name: `Account menu for ${TEST_USER.full_name}` });
    expect(screen.getByText(`Signed in as ${TEST_USER.full_name}`)).toBeInTheDocument();
    await userEvent.click(menuButton);
    expect(screen.getByText(TEST_USER.email)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Profile" })).toHaveAttribute("href", "/app/account");
    expect(screen.getByRole("link", { name: "Settings" })).toHaveAttribute("href", "/app/account#security");
    expect(screen.getByRole("button", { name: "Sign out" })).toBeInTheDocument();
  });

  it("sends signed-in users away from /login and /signup", async () => {
    mockBackend({ signedIn: true });
    renderApp("/login");
    await waitFor(() => expect(currentPath()).toBe("/app"));
  });

  it("ignores an off-site ?next= after sign-in", async () => {
    mockBackend({ signedIn: true });
    renderApp("/signup?next=//evil.example/steal");
    await waitFor(() => expect(currentPath()).toBe("/app"));
  });
});

describe("login page", () => {
  it("renders the form with branding, show/hide password, remember me and links", async () => {
    mockBackend();
    renderApp("/login");

    expect(await screen.findByRole("heading", { name: "Welcome back" })).toBeInTheDocument();
    expect(screen.getByLabelText("About the Tumor Segmentation Workbench")).toBeInTheDocument();
    const password = screen.getByLabelText("Password");
    expect(password).toHaveAttribute("type", "password");
    await userEvent.click(screen.getByRole("button", { name: "Show password" }));
    expect(password).toHaveAttribute("type", "text");
    expect(screen.getByRole("checkbox", { name: /Keep me signed in/ })).not.toBeChecked();
    expect(screen.getByRole("link", { name: "Forgot password?" })).toHaveAttribute("href", "/forgot-password");
    expect(screen.getByRole("link", { name: "Create an account" })).toHaveAttribute("href", "/signup");
  });

  it("validates inline without calling the server", async () => {
    const backend = mockBackend();
    renderApp("/login");
    await userEvent.click(await screen.findByRole("button", { name: "Sign in" }));

    expect(screen.getByText("Email is required.")).toBeInTheDocument();
    expect(screen.getByText("Password is required.")).toBeInTheDocument();
    expect(backend.callsTo("POST", "/api/v1/auth/login")).toHaveLength(0);
  });

  it("shows a generic error for failed login, clears the password and stays signed out", async () => {
    mockBackend({
      routes: {
        "POST /api/v1/auth/login": () =>
          json(401, { error: "INVALID_CREDENTIALS", detail: "Invalid email or password." }),
      },
    });
    renderApp("/login");
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText("Email"), "ada@example.com");
    await user.type(screen.getByLabelText("Password"), "Wrong-Pass-1");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Invalid email or password.");
    expect(screen.getByLabelText("Password")).toHaveValue("");
    expect(currentPath()).toBe("/login");
  });

  it("shows a loading state while signing in", async () => {
    let answer: (response: Response) => void = () => {};
    mockBackend({
      routes: { "POST /api/v1/auth/login": () => new Promise<Response>((resolve) => (answer = resolve)) },
    });
    renderApp("/login");
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText("Email"), "ada@example.com");
    await user.type(screen.getByLabelText("Password"), "Correct-Horse-9");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    const busy = screen.getByRole("button", { name: /Signing in/ });
    expect(busy).toBeDisabled();
    await act(async () => answer(json(401, { error: "INVALID_CREDENTIALS", detail: "Invalid email or password." })));
  });
});

describe("signup page", () => {
  it("renders all fields, the strength meter and the research-use acknowledgement", async () => {
    mockBackend();
    renderApp("/signup");
    expect(await screen.findByRole("heading", { name: "Create your account" })).toBeInTheDocument();
    for (const label of ["Full name", "Email", "Password", "Confirm password"]) {
      expect(screen.getByLabelText(label)).toBeInTheDocument();
    }
    expect(screen.getByRole("checkbox", { name: /research prototype/ })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/login");

    await userEvent.type(screen.getByLabelText("Password"), "abc");
    expect(screen.getByText("Too weak")).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Password"), "DEF123!xyz789");
    expect(screen.getByText("Strong")).toBeInTheDocument();
  });

  it("reports every validation problem inline and does not submit", async () => {
    const backend = mockBackend();
    renderApp("/signup");
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText("Email"), "not-an-email");
    await user.type(screen.getByLabelText("Password"), "alllowercase");
    await user.type(screen.getByLabelText("Confirm password"), "different");
    await user.click(screen.getByRole("button", { name: "Create account" }));

    expect(screen.getByText("Full name is required.")).toBeInTheDocument();
    expect(screen.getByText("Enter a valid email address.")).toBeInTheDocument();
    expect(screen.getByText(/at least three of/)).toBeInTheDocument();
    expect(screen.getByText("Passwords do not match.")).toBeInTheDocument();
    expect(screen.getByText("Please confirm to continue.")).toBeInTheDocument();
    expect(backend.callsTo("POST", "/api/v1/auth/signup")).toHaveLength(0);
  });

  it("creates the account, signs in and shows a success notice in the workbench", async () => {
    const backend = mockBackend({
      routes: {
        "POST /api/v1/auth/signup": () => {
          backend.state.signedIn = true;
          return json(201, sessionBody());
        },
      },
    });
    renderApp("/signup");
    await fillValidSignup();

    expect(await screen.findByText(`Account created. Welcome, ${TEST_USER.full_name}.`)).toBeInTheDocument();
    expect(currentPath()).toBe("/app");
    expect(backend.callsTo("POST", "/api/v1/auth/signup")[0]!.body).toMatchObject({
      full_name: "Ada Lovelace",
      email: "ada@example.com",
      acknowledged_research_use: true,
    });
  });

  it("shows a duplicate email next to the email field", async () => {
    mockBackend({
      routes: {
        "POST /api/v1/auth/signup": () =>
          json(409, { error: "EMAIL_TAKEN", detail: "An account with this email already exists." }),
      },
    });
    renderApp("/signup");
    await fillValidSignup();
    expect(await screen.findByText(/already exists\. Sign in instead/)).toBeInTheDocument();
  });
});

describe("logout", () => {
  it("ends the session server-side with the CSRF token and blocks protected pages afterwards", async () => {
    const backend = mockBackend({ signedIn: true });
    renderApp("/app");
    await userEvent.click(await screen.findByRole("button", { name: /Account menu/ }));
    await userEvent.click(screen.getByRole("button", { name: "Sign out" }));

    expect(await screen.findByText("You have been signed out.")).toBeInTheDocument();
    expect(currentPath()).toBe("/login");
    const [logout] = backend.callsTo("POST", "/api/v1/auth/logout");
    expect(logout!.headers["X-CSRF-Token"]).toBe("csrf-1");
    expect(logout!.credentials).toBe("include");
    expect(getCsrfToken()).toBeNull();
  });
});

describe("API client session handling", () => {
  it("attaches credentials to every request and the CSRF token only to state changes", async () => {
    const backend = mockBackend({ signedIn: true, routes: { "POST /api/v1/cases": () => json(201, {}) } });
    setCsrfToken("csrf-xyz");
    await fetchJobs();
    const { createCase } = await import("../lib/api");
    await createCase();
    const get = backend.callsTo("GET", "/api/v1/jobs")[0]!;
    const post = backend.callsTo("POST", "/api/v1/cases")[0]!;
    expect(get.credentials).toBe("include");
    expect(get.headers["X-CSRF-Token"]).toBeUndefined();
    expect(post.headers["X-CSRF-Token"]).toBe("csrf-xyz");
  });

  it("refreshes once on 401, retries, and does not loop", async () => {
    let jobCalls = 0;
    const backend = mockBackend({
      signedIn: true,
      routes: {
        "GET /api/v1/jobs": () => (++jobCalls === 1 ? json(401, { error: "AUTH_REQUIRED", detail: "x" }) : json(200, [])),
      },
    });
    await expect(fetchJobs()).resolves.toEqual([]);
    expect(backend.callsTo("POST", "/api/v1/auth/refresh")).toHaveLength(1);
    expect(getCsrfToken()).toBe("csrf-2");
  });

  it("signs the UI out when the session has expired, keeping the page to return to", async () => {
    const backend = mockBackend({ signedIn: true });
    renderApp("/app");
    await screen.findByRole("button", { name: /Account menu/ });

    backend.state.signedIn = false; // session expires server-side
    await act(async () => {
      await expect(fetchJobs()).rejects.toMatchObject({ status: 401 });
    });

    expect(await screen.findByText("Your session has expired. Sign in again to continue.")).toBeInTheDocument();
    expect(currentPath()).toBe(`/login?next=${encodeURIComponent("/app")}`);
    // One refresh attempt for the failed request — no refresh loop.
    expect(backend.callsTo("POST", "/api/v1/auth/refresh")).toHaveLength(1);
  });

  it("recovers from a stale CSRF token by re-reading it once", async () => {
    let attempts = 0;
    const backend = mockBackend({
      signedIn: true,
      routes: {
        "POST /api/v1/cases": (call) => {
          attempts += 1;
          return call.headers["X-CSRF-Token"] === "csrf-1"
            ? json(201, { case_id: "c1" })
            : json(403, { error: "CSRF_FAILED", detail: "stale" });
        },
      },
    });
    setCsrfToken("stale-token");
    const { createCase } = await import("../lib/api");
    await expect(createCase()).resolves.toMatchObject({ case_id: "c1" });
    expect(attempts).toBe(2);
    expect(backend.callsTo("GET", "/api/v1/auth/me")).toHaveLength(1);
  });

  it("sends the session cookie and CSRF header with XHR uploads", async () => {
    const opened: { withCredentials?: boolean; headers: Record<string, string> } = { headers: {} };
    class FakeXhr {
      upload = { onprogress: null };
      status = 200;
      response = { case_id: "c1" };
      responseType = "";
      withCredentials = false;
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      open() {}
      setRequestHeader(name: string, value: string) {
        opened.headers[name] = value;
      }
      send() {
        opened.withCredentials = this.withCredentials;
        this.onload?.();
      }
    }
    vi.stubGlobal("XMLHttpRequest", FakeXhr);
    setCsrfToken("csrf-up");
    await uploadCaseFile("c1", "t1", new File([new Uint8Array([1])], "t1.nii.gz"), () => {});
    expect(opened.withCredentials).toBe(true);
    expect(opened.headers["X-CSRF-Token"]).toBe("csrf-up");
  });
});

describe("password reset pages", () => {
  it("answers forgot-password generically", async () => {
    const message = "If an account exists for this email, a password reset link has been sent.";
    const backend = mockBackend({ routes: { "POST /api/v1/auth/forgot-password": () => json(202, { message }) } });
    renderApp("/forgot-password");
    await userEvent.type(await screen.findByLabelText("Email"), "someone@example.com");
    await userEvent.click(screen.getByRole("button", { name: "Send reset link" }));
    expect(await screen.findByText(message)).toBeInTheDocument();
    expect(backend.callsTo("POST", "/api/v1/auth/forgot-password")[0]!.body).toEqual({ email: "someone@example.com" });
  });

  it("asks for a new link when the reset token is missing", async () => {
    mockBackend();
    renderApp("/reset-password");
    expect(await screen.findByText(/needs the link from your password reset email/)).toBeInTheDocument();
  });

  it("sets a new password and returns to sign in", async () => {
    const backend = mockBackend({
      routes: { "POST /api/v1/auth/reset-password": () => json(200, { message: "ok" }) },
    });
    renderApp("/reset-password?token=tok_1234567890abcdef");
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText("New password"), "Brand-New-Pass-42");
    await user.type(screen.getByLabelText("Confirm new password"), "Brand-New-Pass-42");
    await user.click(screen.getByRole("button", { name: "Set new password" }));

    expect(await screen.findByText(/Your password has been reset/)).toBeInTheDocument();
    expect(currentPath()).toBe("/login");
    expect(backend.callsTo("POST", "/api/v1/auth/reset-password")[0]!.body).toEqual({
      token: "tok_1234567890abcdef",
      password: "Brand-New-Pass-42",
      confirm_password: "Brand-New-Pass-42",
    });
  });

  it("explains an expired or used reset link", async () => {
    mockBackend({
      routes: {
        "POST /api/v1/auth/reset-password": () =>
          json(400, { error: "RESET_TOKEN_INVALID", detail: "This password reset link is invalid or has expired. Request a new one." }),
      },
    });
    renderApp("/reset-password?token=tok_1234567890abcdef");
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText("New password"), "Brand-New-Pass-42");
    await user.type(screen.getByLabelText("Confirm new password"), "Brand-New-Pass-42");
    await user.click(screen.getByRole("button", { name: "Set new password" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/invalid or has expired/);
    expect(within(alert).getByRole("link", { name: "Request a new link" })).toBeInTheDocument();
  });
});

async function fillValidSignup() {
  const user = userEvent.setup();
  await user.type(await screen.findByLabelText("Full name"), "Ada Lovelace");
  await user.type(screen.getByLabelText("Email"), "ada@example.com");
  await user.type(screen.getByLabelText("Password"), "Correct-Horse-9");
  await user.type(screen.getByLabelText("Confirm password"), "Correct-Horse-9");
  fireEvent.click(screen.getByRole("checkbox", { name: /research prototype/ }));
  await user.click(screen.getByRole("button", { name: "Create account" }));
}
