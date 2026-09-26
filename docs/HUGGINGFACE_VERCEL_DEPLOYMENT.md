# Deploying Backend to Hugging Face Spaces & Frontend to Vercel

This guide provides end-to-end instructions for deploying the **Medical Tumor Segmentation** project with:
- **Backend API & Real PyTorch Inference**: Hosted on **Hugging Face Spaces** (Docker SDK).
- **Frontend Workbench**: Hosted on **Vercel**.

---

## Why Hugging Face Spaces (Solving the Render OOM)

| Hosting Provider | Free Tier RAM | Free Tier vCPU | PyTorch 3D Inference Status |
|---|---|---|---|
| **Render** | **512 MB** | 0.5 vCPU | ❌ **OOM (Out Of Memory Crash)**. 3D MRI volume loading and sliding-window tensor operations require ~1.5–2 GB RAM peak. |
| **Hugging Face Spaces** | **16 GB** | 2 vCPU | ✅ **Flawless Execution**. 32× more memory than Render, providing ample headroom for full 3D BraTS U-Net inference on CPU. |

---

## Part 1: Deploy Backend to Hugging Face Spaces

### Step 1.1: Create a New Space (100% Free)
1. Log in to your [Hugging Face](https://huggingface.co) account (`Jagadish16`).
2. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
3. Set your Space configuration:
   - **Space name**: `ojt-5-backend`
   - **License**: `mit` or `apache-2.0`
   - **Select the Space SDK**: Click **Gradio** (which is **100% Free**!) $\rightarrow$ choose **Blank**.
   - **Space hardware**: Select **CPU Basic · 2 vCPU · 16 GB RAM · Free** (or **ZeroGPU Free**).
   - **Privacy**: Select **Public** (required for the Vercel frontend to reach the API).
4. Click **Create Space**.

### Step 1.2: Configure Environment Variables in Hugging Face
In your new Space, navigate to **Settings** $\rightarrow$ **Variables and secrets**:

Add the following **Variables** (or Secrets for sensitive keys):

| Variable / Secret | Type | Recommended Value | Description |
|---|---|---|---|
| `ENVIRONMENT` | Variable | `production` | Enables production mode and security guards. |
| `INFERENCE_BACKEND` | Variable | `pytorch` | **Enables the real trained 3D U-Net checkpoint** (`models/best_model.pth`). |
| `MODEL_PATH` | Variable | `/app/models/best_model.pth` | Absolute path to the trained weights inside the container. |
| `INFERENCE_DEVICE` | Variable | `cpu` | Uses CPU with multi-threading. |
| `AUTH_SECRET` | Secret | *Generate random 64-char string* | `python3 -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `COOKIE_SECURE` | Variable | `true` | Required for HTTPS security. |
| `COOKIE_SAMESITE` | Variable | `none` | **CRITICAL**: Allows cross-site session cookies between Vercel and HF Spaces. |
| `CORS_ORIGINS` | Variable | `https://your-app.vercel.app,http://localhost:3000` | Replace `https://your-app.vercel.app` with your Vercel URL. |
| `CORS_ORIGIN_REGEX` | Variable | `^https://.*\.vercel\.app$` | Permits all preview and production deployments under your Vercel domain. |
| `FRONTEND_ORIGIN` | Variable | `https://your-app.vercel.app` | Your Vercel production frontend URL. |
| `EMAIL_PROVIDER` | Variable | `disabled` | Set to `disabled` unless configuring external SMTP credentials. |
| `OPENAI_API_KEY` | Secret | *(Optional)* | Your OpenAI key if using the Voice Assistant (`gpt-realtime`). |

### Step 1.3: Push the Repository to Hugging Face
You can push directly from your local terminal to Hugging Face Spaces:

```bash
# In your local repository root (/Users/.../ojt-5-hf):
git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<YOUR_SPACE_NAME>

# Push the main branch to Hugging Face:
git push hf main
```

*(When prompted for credentials, use your Hugging Face username and an **Access Token** with `write` permission from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)).*

### Step 1.4: Verify Backend Health
Once the Space finishes building and starts (takes ~2–3 minutes for the first Docker build):
1. Hugging Face Spaces assigns a direct public URL formatted as:
   `https://<YOUR_HF_USERNAME>-<YOUR_SPACE_NAME>.hf.space`
2. Test the health endpoint in your browser or with curl:
   ```bash
   curl https://<YOUR_HF_USERNAME>-<YOUR_SPACE_NAME>.hf.space/api/v1/health
   ```
   **Expected Response**:
   ```json
   {
     "status": "ok",
     "model_loaded": true,
     "inference_source": "pytorch"
   }
   ```
3. Visiting the root URL (`https://<YOUR_HF_USERNAME>-<YOUR_SPACE_NAME>.hf.space/`) automatically redirects to `/docs` (FastAPI Swagger Interactive UI).

---

## Part 2: Deploy Frontend to Vercel

### Step 2.1: Import Repository on Vercel
1. Log in to [Vercel](https://vercel.com).
2. Click **Add New...** $\rightarrow$ **Project**.
3. Import your GitHub repository: `JAGADISHSUNILPEDNEKAR/ojt-5-hf`.

### Step 2.2: Configure Build Settings
In the Vercel project configuration screen:
1. **Framework Preset**: Select **Vite** (or let it auto-detect).
2. **Root Directory**:
   - Click **Edit** next to Root Directory.
   - Choose `frontend`.
   - Click **Continue**.
3. **Build & Output Settings**:
   - Build Command: `npm run build` (or leave default).
   - Output Directory: `dist` (or leave default).
   - Install Command: `npm install` (or leave default).

### Step 2.3: Configure API Proxy (Automatic via vercel.json)
The project includes a reverse-proxy rewrite in `frontend/vercel.json` routing `/api/*` to `https://jagadish16-ojt-5-backend.hf.space/api/*`.
This provides same-origin requests from the browser to `/api/*`, which:
1. Prevents Hugging Face Spaces's edge router from dropping `Access-Control-Allow-Credentials: true` during CORS preflight (`OPTIONS`) requests.
2. Ensures session cookies (`mts_session`) are treated as first-party cookies, working reliably across all browsers (including Safari and Chrome with strict third-party cookie blocking).

*(Optional)* You can still set `VITE_API_URL` if you want local development or staging to target a different host. On `*.vercel.app` domains, the application automatically routes same-origin requests through the `/api` reverse proxy.

### Step 2.4: Deploy
1. Click **Deploy**.
2. Wait ~45 seconds for Vercel to install dependencies and run `vite build`.
3. Once finished, Vercel gives you your live URL: `https://<project-name>.vercel.app`.

### Step 2.5: Verify Deployment
1. Visit your Vercel URL (e.g. `https://ojt-5-hf.vercel.app/signup`).
2. Create an account. Requests are seamlessly proxied to the Hugging Face Space backend, setting your session cookie and redirecting to the workbench.

---

## Part 3: Architecture & Security Highlights

### Direct Browser-to-Backend Architecture
```
┌─────────────────────────────────┐
│     Vercel Edge CDN             │
│  (Static React + Vite SPA)      │
│  https://your-app.vercel.app    │
└────────────────┬────────────────┘
                 │
                 │ Direct HTTPS requests (credentials: "include")
                 │ Large NIfTI MRI Volumes (Up to 500 MB)
                 ▼
┌────────────────────────────────────────────────────────┐
│             Hugging Face Spaces (Docker)               │
│  https://<user>-<space>.hf.space                       │
│                                                        │
│  • 16 GB RAM (No OOM during 3D sliding window)         │
│  • 3D U-Net Model (models/best_model.pth)              │
│  • Session Authentication with Argon2id                │
│  • CORS Allowlist + Cookie SameSite=None, Secure       │
└────────────────────────────────────────────────────────┘
```

### Why We Avoided Vercel Rewrites for Large Files
Vercel Serverless Function and Edge proxy rewrites enforce a strict **4.5 MB request body limit** on the free tier. Because 3D medical MRI scans (NIfTI `.nii` / `.nii.gz`) routinely exceed 5–50 MB, routing file uploads through Vercel proxies causes immediate `413 Payload Too Large` errors. 

By having the frontend communicate directly with Hugging Face via `VITE_API_URL` and configuring `COOKIE_SAMESITE=none` and `COOKIE_SECURE=true`, uploads stream directly to Hugging Face without any proxy bottlenecks.
