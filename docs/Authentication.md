# Authentication and data ownership

This document covers how accounts, sessions and per-user ownership of medical
analysis data work, and how to deploy them on Vercel (frontend) and Render
(backend).

> **Compliance.** This is a research prototype. The measures below are
> security controls. They do **not** make the application HIPAA- or
> GDPR-compliant. An operational hash-chained audit trail now records reads
> and writes for the owning account (see [activity_history.md](activity_history.md)).
> That record has not been assessed against 21 CFR Part 11 or HIPAA technical
> safeguards. Compliance would also need, among other things, a BAA/DPA
> with hosting providers, retention policies, encryption at
> rest for uploads, and a documented data-subject-rights process. None of
> these are claimed here.

## Architecture

```
Browser (React)                         FastAPI                          SQLite (existing DB)
────────────────                        ───────                          ────────────────────
AuthProvider ── GET /auth/me ─────────▶ get_current_session ──────────▶ auth_sessions (token SHA-256)
  csrf token (memory only)                                               users (Argon2id hash)
lib/api.ts apiFetch                                                      password_reset_tokens (SHA-256)
  credentials: "include"  ── cookie ──▶ get_current_user
  X-CSRF-Token (unsafe) ──────────────▶   └ CSRF + Origin checks
                                        deps.get_*_service(owner_id) ──▶ cases.user_id / jobs.user_id
```

* **Server-side sessions, not JWTs in the browser.** Login creates a row in
  `auth_sessions`. The browser gets an opaque 256-bit random token in an
  `HttpOnly` cookie (`mts_session`, `Path=/api`). The database stores only its
  SHA-256. Logout, a password change or a password reset delete rows, so an old
  or stolen cookie stops working immediately.
* **Lifetimes.** By default a session ends when the browser closes, lasts at
  most 12 h (`SESSION_TTL_HOURS`) and ends after 60 min idle
  (`SESSION_IDLE_MINUTES`). With "Keep me signed in" the cookie persists for 14
  days (`SESSION_REMEMBER_DAYS`) and the idle timeout does not apply.
* **Refresh.** `POST /auth/refresh` rotates the session token of a live session
  and returns a new CSRF token. The API client calls it once when a request
  gets a 401, then retries once. If the refresh also fails, the UI is signed
  out and the route guard sends the user to `/login?next=<page>`. The refresh
  call itself never triggers a refresh, so there are no loops. An expired
  session cannot be revived; the user must sign in again.
* **CSRF.** Every state-changing request must carry `X-CSRF-Token`, an
  HMAC-SHA256 (keyed by `AUTH_SECRET`) of the session's token hash. The frontend
  receives it in the body of `/auth/login`, `/auth/signup`, `/auth/me` and
  `/auth/refresh` and keeps it in memory only. In addition, unsafe requests
  carrying an `Origin` header that isn't in the CORS allowlist get a 403.
* **Passwords.** Argon2id (argon2-cffi defaults, RFC 9106 low-memory profile).
  Hashes are upgraded on login if the parameters change. Policy: 8–128
  characters, with at least three of lowercase, uppercase, digits and symbols.
  The frontend mirrors this for inline feedback, but the server enforces it.
* **User enumeration.** A wrong password, an unknown email, a malformed email
  and a disabled account all return the same `401 INVALID_CREDENTIALS`. Unknown
  emails spend the same Argon2 time. `forgot-password` always returns the same
  `202` and sends email after the response. Sign-up must reveal an existing
  email (`409 EMAIL_TAKEN`), which is inherent to unique sign-up; that endpoint
  is rate limited per IP.
* **Rate limits.** These are process-local sliding windows, which is correct
  for this single-worker deployment. With multiple workers, move them to a
  shared store such as Redis:
  * Login: 10 attempts per email and 30 per IP per 15 min.
  * Password reset: 5 per email (silently) and 15 per IP per 15 min.
  * Sign-up: 20 per IP per hour.
  * Voice sessions: now limited per account instead of per IP.
* **Logging.** Only `user_id` is logged: never emails, passwords, tokens or
  reset links. The existing log field allowlist enforces this. Validation
  errors return field names and messages, never the submitted values.

### Password reset

1. `POST /auth/forgot-password {email}` creates a 256-bit random token. Only its
   SHA-256 is stored. It expires in 30 min (`PASSWORD_RESET_TTL_MINUTES`) and
   replaces any earlier unused token for that account.
2. The email links to `${FRONTEND_ORIGIN}/reset-password?token=…`. The page
   removes the token from the address bar as soon as it has read it.
3. `POST /auth/reset-password` checks that the token exists, is unused and has
   not expired. It marks the token used (single use), sets the new hash and
   **deletes every session** for that account.

Email delivery (`EMAIL_PROVIDER`):

| Value | Use | Behaviour |
|---|---|---|
| `console` | development (default) | Writes each message as an `.eml` file in `DEV_OUTBOX_DIR` (default `backend/data/dev_outbox/`). Open the newest file to get the link. Refused when `ENVIRONMENT=production`. |
| `smtp` | production | Any SMTP relay. Needs `SMTP_HOST` and `EMAIL_FROM`, usually also `SMTP_USERNAME`/`SMTP_PASSWORD`. |
| `disabled` | — | Accepts requests and sends nothing (logs a warning). |

The project had no email provider before this, so none was replaced.

## Ownership of medical data

`cases.user_id` and `jobs.user_id` record the owning account. Results,
measurements, reports and segmentation files belong to their job, and uploaded
scans belong to their case.

Enforcement is on the backend in two layers:

1. Every medical-data router (`cases`, `predict`, `jobs`, `results`, `voice`)
   has a router-level `Depends(get_current_user)`.
2. `app/api/deps.py` builds `CaseService`, `JobService` and `ResultService`
   with `owner_id=<authenticated user>`, and every lookup in those services
   filters by owner. A route cannot get an unscoped service.

Another user's resource returns the **same 404** as a nonexistent one
(`CASE_NOT_FOUND`, `JOB_NOT_FOUND`, `RESULT_NOT_FOUND`), so identifiers cannot
be probed. The job-queue worker still runs unscoped, because it only handles
job ids that an authorized request already created. Inference,
preprocessing, postprocessing and the model are unchanged.

Only `/health` and `/model/info` remain public (Render health checks).

Authentication endpoints handle account metadata only. No image voxels,
masks or results pass through them or through email, and nothing is sent to
an external LLM for account functionality.

## Database changes

The project has no migration framework (`Base.metadata.create_all` at
startup), so:

* The new tables `users`, `auth_sessions` and `password_reset_tokens` are
  created by `create_all`.
* The new nullable columns `cases.user_id` and `jobs.user_id` (plus indexes) are
  added at startup by `_apply_additive_columns` in `app/db/session.py`. The step
  is idempotent and additive only: it never drops or rewrites data.

**Existing rows** get `user_id = NULL` and are visible to **nobody**. To hand
them to an account, sign up first, then run from `backend/`:

```bash
python scripts/assign_legacy_owner.py --email you@example.org          # dry run
python scripts/assign_legacy_owner.py --email you@example.org --apply
```

If the project adopts Alembic later, fold these two columns into the baseline
migration and remove `_ADDITIVE_COLUMNS`.

## API

All paths are under `/api/v1/auth`.

| Method | Path | Auth | Notes |
|---|---|---|---|
| POST | `/signup` | — | `{full_name, email, password, confirm_password, acknowledged_research_use}` → 201, signs in |
| POST | `/login` | — | `{email, password, remember_me}` → session + csrf |
| POST | `/logout` | cookie + CSRF | 204; deletes the server session, clears the cookie |
| GET | `/me` | cookie | user + csrf; 401 when signed out |
| PATCH | `/me` | cookie + CSRF | `{full_name}` |
| POST | `/refresh` | cookie | rotates the session token |
| POST | `/change-password` | cookie + CSRF | signs out every other session |
| POST | `/forgot-password` | — | always 202 with the same message |
| POST | `/reset-password` | — | `{token, password, confirm_password}` |

New data endpoint: `GET /api/v1/jobs?limit=` lists the signed-in user's jobs,
newest first.

Error codes: `AUTH_REQUIRED` (401), `INVALID_CREDENTIALS` (401),
`CSRF_FAILED` (403), `ORIGIN_REJECTED` (403), `EMAIL_TAKEN` (409),
`RATE_LIMITED` (429), `RESET_TOKEN_INVALID` (400), `validation_error` (422,
with `fields: [{field, message}]`).

## Frontend

* `src/auth/AuthContext.tsx` provides `user`, `isAuthenticated`, `isLoading`,
  `login()`, `signup()`, `logout()` and `refreshSession()`. At startup it calls
  `/auth/me` and shows "Checking your session…" until that answers. It also
  re-checks the session when a tab returns after more than 5 minutes hidden.
* `src/auth/RouteGuards.tsx`:
  * `RequireAuth` wraps all of `/app/*`. Nothing protected mounts before the
    session is known.
  * `PublicOnly` wraps `/login` and `/signup`.
  * `/forgot-password` and `/reset-password` are reachable either way.
  * `?next=` preserves the requested page. Only same-site `/…` paths are
    followed.
* `src/lib/api.ts` (`apiFetch`) is the only place that handles credentials,
  CSRF, 401 refresh and stale-CSRF recovery. The XHR upload path has the same
  handling.
* Pages:
  * `pages/auth/*`: login, signup (strength meter, research-use
    acknowledgement), forgot and reset.
  * `pages/AccountPage.tsx` at `/app/account`: profile and security.
  * The header has a profile menu with name, email, Profile, Settings and
    Sign out.

## Deployment (Vercel + Render)

### Recommended: same-site API through a Vercel rewrite

Browsers increasingly block third-party cookies. A `*.vercel.app` page calling
`*.onrender.com` directly is cross-site, so Safari and Chrome may drop the
session cookie. Proxy `/api` through Vercel so the cookie is first-party.

Edit `frontend/vercel.json`. The `/api` rule must come **before** the SPA
fallback:

```json
{
  "rewrites": [
    { "source": "/api/:path*", "destination": "https://<your-service>.onrender.com/api/:path*" },
    { "source": "/(.*)", "destination": "/" }
  ]
}
```

**Vercel env:** leave `VITE_API_URL` **unset/empty** (same-origin requests).

**Render env (backend):**

```
ENVIRONMENT=production
AUTH_SECRET=<48+ random chars>        # python -c "import secrets; print(secrets.token_urlsafe(48))"
FRONTEND_ORIGIN=https://ojt-5-test.vercel.app
CORS_ORIGINS=https://ojt-5-test.vercel.app
COOKIE_SAMESITE=lax                   # COOKIE_SECURE defaults to true in production
EMAIL_PROVIDER=smtp
EMAIL_FROM=no-reply@<your-domain>
SMTP_HOST=… SMTP_PORT=587 SMTP_USERNAME=… SMTP_PASSWORD=…
DATABASE_URL=sqlite:////data/app.db   # on a Render persistent disk
```

### Alternative: browser calls Render directly

Set `VITE_API_URL=https://<service>.onrender.com` on Vercel and
`COOKIE_SAMESITE=none` on Render (production forces `Secure`). This works in
browsers that allow third-party cookies. Users who block them will be unable
to stay signed in.

### Notes

* The backend refuses to start in production without a 32+ character
  `AUTH_SECRET`, with `COOKIE_SECURE=false`, with `EMAIL_PROVIDER=console`, or
  with `smtp` but no https `FRONTEND_ORIGIN`.
* CORS is credentialed with an explicit allowlist (`CORS_ORIGINS` +
  `FRONTEND_ORIGIN` + `CORS_ORIGIN_REGEX`), never `*`. The previous regex
  allowed **every** `*.vercel.app` site; it now matches only this project's
  preview URLs.
* Uvicorn runs with `--proxy-headers` so rate limiting sees the real client IP
  behind Render's proxy. The trust setting (`--forwarded-allow-ips *`) assumes
  the container is reachable only through that proxy.
* Render's free tier has an ephemeral filesystem. Without a persistent disk
  for `DATABASE_URL` and uploads, accounts and cases disappear on each deploy.

## Roles

`users.role` is one of `attending_radiologist`, `resident`, `oncologist`,
`researcher`, or `auditor`. Signup stores `researcher`. Profile update changes
the name only. `AuthService.assign_role` is not an HTTP route. A permission
check is a backend dependency and does not widen `owner_id`. The matrix, the
read-event inventory, and the hash chain are in
[activity_history.md](activity_history.md).

## Tests

* `backend/tests/test_audit_trail.py`: roles, the permission matrix, owner scope,
  mandatory read events, hash-chain verification, concurrency, restart, and
  migration. `backend/tests/test_activity.py` still covers append-only history,
  field names without values, and exports.
* `backend/tests/test_auth.py`: signup, login, logout, `/me`, expiry, idle
  timeout, refresh rotation, CSRF, origin checks, CORS, rate limits,
  enumeration resistance, and reset (expiry, reuse, supersession, session
  revocation, no token logging). Also covers the production config guards.
* `backend/tests/test_ownership.py`: cross-user isolation for every case, job,
  result, report, measurement, scan and segmentation endpoint, plus
  unauthenticated access and legacy ownerless rows.
* The existing API tests now run as a signed-in user (the `client` fixture);
  `anon_client` is unauthenticated.
* `frontend/src/auth/auth.test.tsx`: loading state, redirects with `next`,
  login and signup rendering, validation, success and failure, logout, 401
  refresh without loops, stale-CSRF recovery, uploads with credentials, and
  the reset pages. `validation.test.ts` covers the rule mirrors and
  `safeNextPath`.
