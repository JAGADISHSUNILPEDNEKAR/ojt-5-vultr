FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=7860 \
    HOME=/home/user \
    INFERENCE_BACKEND=pytorch \
    MODEL_PATH=/app/models/best_model.pth \
    INFERENCE_DEVICE=cpu \
    CLASSIFIER_ENABLED=true \
    CLASSIFIER_MODEL_PATH=/app/models/classifier.pth \
    CLASSIFIER_DEVICE=cpu \
    WHO_GRADE_ENABLED=true \
    WHO_GRADE_CHECKPOINT_20240517=/app/models/stage_b_cf_1p75_seed20240517.pth \
    WHO_GRADE_CHECKPOINT_20240518=/app/models/stage_b_cf_1p75_seed20240518.pth \
    WHO_GRADE_CHECKPOINT_20240519=/app/models/stage_b_cf_1p75_seed20240519.pth \
    WHO_GRADE_DEVICE=cpu \
    UPLOAD_DIR=/app/data/uploads \
    RESULTS_DIR=/app/data/results \
    TEMP_DIR=/app/data/tmp \
    DATABASE_URL=sqlite:////app/data/app.db

# Hugging Face Spaces runs containers as non-root user UID 1000
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU torch explicitly first to avoid multi-GB CUDA wheels on CPU
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# ── DICOM clinical-dicom-v2 toolchain (ED-15/16) ────────────────────────────
# Registration (Greedy) and skull stripping (HD-BET) run in their own
# interpreters as subprocesses; only picsl-greedy and hd-bet are version-pinned
# by the app. Assets are downloaded at build time and SHA-256-verified against
# the app's pins; a mismatch fails the build. Attribution:
#   SRI24 atlas via CaPTk (CBICA, University of Pennsylvania), CC BY-SA 3.0
#   HD-BET 2.0 weights (Isensee et al.), CC BY 4.0
# On a CPU Space HD-BET is expected to exceed memory (~24 GB peak measured):
# the study is then refused with a skull-stripping failure. For GPU hardware,
# build with --build-arg HDBET_TORCH_INDEX=https://download.pytorch.org/whl/cu121
# and set DICOM_SKULLSTRIP_DEVICE=cuda.
ARG HDBET_TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN python -m venv /opt/dicom-reg && \
    /opt/dicom-reg/bin/pip install --no-cache-dir picsl_greedy==1.4.0.3 SimpleITK nibabel numpy && \
    python -m venv /opt/dicom-ss && \
    /opt/dicom-ss/bin/pip install --no-cache-dir torch --index-url ${HDBET_TORCH_INDEX} && \
    /opt/dicom-ss/bin/pip install --no-cache-dir hd-bet==2.0.1 nnunetv2==2.8.1
COPY docker/fetch_dicom_assets.py /opt/fetch_dicom_assets.py
RUN python -I /opt/fetch_dicom_assets.py /opt/dicom-assets && rm /opt/fetch_dicom_assets.py
# Paths only: with these set the app runs clinical-dicom-v2 preprocessing.
# Handing results to the model stays OFF until the Space variables
# ENABLE_DICOM_INFERENCE=true (and, for real scans, DICOM_QA_NMI_T1CE_MIN=1.08)
# are set in Settings -> Variables (owner decision OD-1; ED-16 is not approved).
ENV DICOM_REGISTRATION_PYTHON=/opt/dicom-reg/bin/python \
    DICOM_SKULLSTRIP_PYTHON=/opt/dicom-ss/bin/python \
    DICOM_SRI24_ATLAS_PATH=/opt/dicom-assets/atlastImage.nii.gz \
    DICOM_HDBET_PARAMS_DIR=/opt/dicom-assets/hdbet/release_2.0.0 \
    DICOM_SKULLSTRIP_DEVICE=cpu \
    DICOM_TOOL_THREADS=2

# Copy application source code and model checkpoint
COPY backend/scripts /app/scripts
COPY backend/app /app/app
COPY models /app/models

# Prepare runtime writable directories and permissions for UID 1000
RUN mkdir -p /app/data/uploads /app/data/results /app/data/tmp && \
    chown -R 1000:1000 /app /home/user

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/api/v1/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
