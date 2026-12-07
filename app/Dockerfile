# Multi-stage Dockerfile for Hugging Face Spaces (Docker SDK, port 7860) & Local Docker

# ---- Stage 1: Build React + Tailwind Frontend ----
FROM node:22-slim AS frontend-builder
WORKDIR /build/frontend

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund

COPY frontend/ ./
RUN npm run build

# ---- Stage 2: Python FastAPI + Core DL Inference Backend ----
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    EASYOCR_MODULE_PATH=/home/user/.cache/easyocr \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics \
    PORT=7860

# System libraries required by OpenCV, Pillow, and font rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /app/requirements.txt

COPY backend/ /app/backend/
COPY assets/ /app/assets/
COPY models/ /app/models/
COPY scripts/ /app/scripts/
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

RUN mkdir -p /home/user/.cache/huggingface /home/user/.cache/easyocr /home/user/.config/Ultralytics && \
    chown -R user:user /app /home/user

USER user
EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
