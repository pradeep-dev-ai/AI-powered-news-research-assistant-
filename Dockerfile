# ── Stage: runtime image ──────────────────────────────────────────────────────
# Use the official slim Python image to keep the final image small.
# python:3.11-slim is a good balance of size and compatibility.
FROM python:3.11-slim

# ── System dependencies ───────────────────────────────────────────────────────
# unstructured (used by UnstructuredURLLoader) needs libmagic and poppler
# at the OS level for file-type detection and PDF parsing.
# gcc / g++ are required to compile faiss-cpu from source if no wheel exists.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libmagic1 \
    poppler-utils \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies ───────────────────────────────────────────────
# Copy requirements first (before app code) so Docker can cache this layer.
# The layer is only rebuilt when requirements.txt changes, not on every code edit.
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Copy application code ─────────────────────────────────────────────────────
COPY rockybot_app.py .

# ── Streamlit configuration ───────────────────────────────────────────────────
# Disable the browser tab opening attempt and the "Are you sure?" exit prompt.
# headless=true   → don't try to open a browser inside the container
# enableCORS=false → allow iframe embedding if needed
# port=8501       → standard Streamlit port (must match EXPOSE below)
RUN mkdir -p /root/.streamlit && \
    printf '[server]\nheadless = true\nenableCORS = false\nport = 8501\n\n[browser]\ngatherUsageStats = false\n' \
    > /root/.streamlit/config.toml

# ── Expose port ───────────────────────────────────────────────────────────────
EXPOSE 8501

# ── Health check ──────────────────────────────────────────────────────────────
# Docker will mark the container unhealthy if the Streamlit port stops responding.
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# ── Entry point ───────────────────────────────────────────────────────────────
# OPENAI_API_KEY must be supplied at runtime via --env-file or -e flag.
# It is intentionally NOT baked into the image.
ENTRYPOINT ["streamlit", "run", "rockybot_app.py", "--server.port=8501", "--server.address=0.0.0.0"]