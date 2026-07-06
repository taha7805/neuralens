# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /build

# System deps for dlib / OpenCV compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake \
    libopenblas-dev liblapack-dev \
    libx11-dev libgl1-mesa-glx libglib2.0-0 \
    libsm6 libxrender1 libxext6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

LABEL maintainer="NeuraLens <hello@neuralens.ai>"
LABEL org.opencontainers.image.title="NeuraLens"
LABEL org.opencontainers.image.description="Unified Computer Vision Platform"
LABEL org.opencontainers.image.version="1.0.0"

WORKDIR /app

# Only runtime system libraries (no compilers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas0 \
    libgl1-mesa-glx libglib2.0-0 \
    libsm6 libxrender1 libxext6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY . .

# Create required runtime directories
RUN mkdir -p models logs assets/faces assets/screenshots

# Non-root user for security
RUN useradd --no-create-home --shell /bin/false neuralens && \
    chown -R neuralens:neuralens /app
USER neuralens

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "run.py"]
