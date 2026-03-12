# ─────────────────────────────────────────────────────────────────────────────
# AI-Driven Clinical Trial Optimization System
# Multi-stage Docker build
# ─────────────────────────────────────────────────────────────────────────────

# ── Build stage ───────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3-pip \
        build-essential git wget curl \
        librdkit-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m pip install --upgrade pip setuptools wheel

WORKDIR /install
COPY requirements.txt .

# Install CPU-only torch first to resolve deps; GPU torch replaces it
RUN pip install --no-cache-dir \
    torch==2.1.2+cu121 torchvision==0.16.2+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir -r requirements.txt


# ── Runtime stage ────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CONFIG_PATH=/app/config/config.yaml \
    CHECKPOINT_PATH=/app/checkpoints/best_model.pt

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin           /usr/local/bin

WORKDIR /app
COPY . .

# Create directories
RUN mkdir -p data/raw data/processed checkpoints logs

# Expose ports: 8000 = FastAPI, 8501 = Streamlit
EXPOSE 8000 8501

# Default: run FastAPI backend
CMD ["uvicorn", "backend.api:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1"]
