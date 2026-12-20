# MuryaCare

A multilingual (English and Hausa) voice assistant that helps community health workers look up
approved WHO guidance. It is decision support only: it does not diagnose or prescribe.

The full specification is in [SPEC.md](SPEC.md). The project is built in phases, and only the
guideline search index (Phases 0 and 1) exists so far.

**This is a demo. Do not use it to care for patients.** No clinician has reviewed its content.

## Setup

You need [uv](https://docs.astral.sh/uv/), Python 3.11 or newer, and Node.js 24.

```bash
cp .env.example .env
cd backend && uv sync
cd ../frontend && npm ci
```

## Checks

```bash
cd backend && uv run ruff check . && uv run mypy app && uv run pytest
cd frontend && npm run lint && npm run typecheck && npm test && npm run build
```

Backend tests run offline and need no API key.

## Guideline index

Run these from the repository root. [data/README.md](data/README.md) explains where the text comes from.

```bash
# Offline test index, no API key needed
uv run --project backend python -m app.services.ingestion --mock

# Real index, needs OPENAI_API_KEY in .env
uv run --project backend python -m app.services.ingestion
```
