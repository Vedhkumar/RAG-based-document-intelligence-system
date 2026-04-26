# ─────────────────────────────────────────────────────────────
# Multi-stage Dockerfile for the RAG Document Intelligence System
# ─────────────────────────────────────────────────────────────

# ── Stage 1: Build dependencies ─────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# System-level packages required by faiss-cpu / pypdf
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install .

# ── Stage 2: Runtime image ──────────────────────────────────
FROM python:3.12-slim AS runtime

LABEL maintainer="Vedh Kumar"
LABEL description="RAG Document Intelligence System — FastAPI + LangChain + FAISS"

WORKDIR /app

# Copy pre-built site-packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY src/ ./src/
COPY main.py ./

# Create data directories
RUN mkdir -p /app/data/uploads /app/data/faiss_index

# Non-root user for security
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Expose the FastAPI port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
