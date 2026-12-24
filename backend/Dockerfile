# syntax=docker/dockerfile:1.7
#
# MuryaCare API. Build from the repository root so the image can include data/ and evals/:
#   docker build -f backend/Dockerfile -t muryacare-api .
#
# The guideline index, the embedding model and both MMS voices are built into the image, so a
# container starts without downloading anything. Only INFERENCE_API_KEY is needed at runtime.

FROM python:3.12-slim AS build

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

# The repository layout is kept under /app, because the app finds data/ and evals/ from its
# own location (app/config.py: REPO_ROOT).
WORKDIR /app/backend

# Dependencies first, for layer caching. The voice extra brings CPU-only PyTorch.
COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra voice --no-install-project

COPY backend/app ./app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra voice

# Committed seed excerpts only. The WHO PDFs never enter the image (see .dockerignore).
COPY data/manifest.json /app/data/manifest.json
COPY data/raw_guidelines/seed_who_chw_protocols.md /app/data/raw_guidelines/seed_who_chw_protocols.md

ENV PATH=/app/.venv/bin:$PATH
# Build the search index (this downloads the embedding model into data/models), then load each
# voice once so its weights are cached in the image too.
RUN python -m app.services.ingestion \
 && python -c "from app.config import MODEL_CACHE_DIR, get_settings; \
from app.services.tts import MMSVoice; \
s = get_settings(); \
[MMSVoice(name, MODEL_CACHE_DIR) for name in (s.tts_model_en, s.tts_model_ha)]"

# The benchmark reports for /api/v1/evals/latest and /comparison, if they have been committed.
RUN --mount=type=bind,target=/context \
    mkdir -p /app/evals/reports \
 && for report in latest_report.json comparison_report.json; do \
      if [ -f "/context/evals/reports/$report" ]; then \
        cp "/context/evals/reports/$report" /app/evals/reports/; \
      fi; \
    done


FROM python:3.12-slim AS runtime

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Everything is in the image: never reach out to Hugging Face at runtime.
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    # The audit log. On a host without a persistent disk it is lost on restart; point
    # DATABASE_URL at a database server to keep it.
    DATABASE_URL=sqlite:////tmp/muryacare.db

RUN useradd --create-home --uid 10001 muryacare
COPY --from=build --chown=muryacare:muryacare /app /app
USER muryacare
WORKDIR /app/backend

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)"

# --proxy-headers: behind Azure's ingress, take the client address from X-Forwarded-For so
# rate limits apply per user, not to the proxy. Only the ingress can reach the container.
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header"]
