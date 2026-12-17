
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/model_cache \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

# Install Linux OCR and runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-tam \
    tesseract-ocr-osd \
    libgomp1 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch
RUN python -m pip install --upgrade pip && \
    python -m pip install \
    torch==2.15.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install pinned Python dependencies
COPY requirements-docker.txt .

RUN python -m pip install -r requirements-docker.txt && \
    python -m pip check

# Copy application source
COPY . .

# Create runtime directories
RUN mkdir -p \
    /app/data/raw \
    /app/data/processed \
    /app/model_cache

EXPOSE 8000

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=120s \
    --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/health || exit 1

CMD ["python", "docker_entrypoint.py"]
