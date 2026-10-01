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
