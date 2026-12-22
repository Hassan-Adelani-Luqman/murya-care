# MuryaCare

A multilingual (English and Hausa) voice assistant that helps community health workers look up
approved WHO guidance. It is decision support only: it does not diagnose or prescribe.

The full specification is in [SPEC.md](SPEC.md). The project is built in phases. So far it has
the guideline search index (Phase 1), the safety checks, answer generator and verifier
(Phase 2), and speech recognition, spoken answers and the end-to-end question pipeline
(Phase 3), the HTTP API with an audit log, feedback and rate limits (Phase 4), a 45-case
benchmark (Phase 5), and the web app with its benchmark dashboard (Phase 6).

**This is a demo. Do not use it to care for patients.** No clinician has reviewed its content.

## Setup

You need [uv](https://docs.astral.sh/uv/), Python 3.11 or newer, and Node.js 24.

```bash
cp .env.example .env
cd backend && uv sync
cd ../frontend && npm ci
```

## AI services

The demo runs on free services:

| Job | Service |
|---|---|
| Answers and Hausa query translation | `openai/gpt-oss-120b` on Groq's free tier |
| Speech recognition | `whisper-large-v3` on Groq |
| Search embeddings | `BAAI/bge-small-en-v1.5`, run locally (about 70 MB, downloaded on first use) |
| Spoken answers | Meta MMS voices, run locally (optional, see below) |

To use Groq, create a free key at [console.groq.com/keys](https://console.groq.com/keys) and put
it in `.env` as `INFERENCE_API_KEY`. Never commit `.env` or paste the key anywhere else.

Spoken answers need extra packages (CPU-only PyTorch and `transformers`, about 1 GB). Tests do not:

```bash
cd backend && uv sync --extra voice
```

The voices are Meta's MMS-TTS models, licensed CC BY-NC 4.0 (non-commercial use, with credit).

## Checks

```bash
cd backend && uv run ruff check . && uv run mypy app && uv run pytest --cov=app
cd frontend && npm run lint && npm run typecheck && npm test && npm run build
```

Backend tests run offline and need no API key.

## Run the API

Build the guideline index first (below), then:

```bash
cd backend && uv run uvicorn app.main:create_app --factory --port 8000
```

Open http://localhost:8000/docs for the endpoints, and http://localhost:8000/api/v1/health to see
whether everything loaded. The audit log is written to `muryacare.db` in the repository root
unless `DATABASE_URL` says otherwise. It holds only scrubbed text.

## Run the web app

With the API running on port 8000:

```bash
cd frontend && npm run dev   # http://localhost:3000
```

The app reads the API address from `NEXT_PUBLIC_API_URL` in `frontend/.env.local` (default
`http://localhost:8000`); the API must list the app's address in `ALLOWED_ORIGINS`. `/` is the
assistant: record or type a question, or try one of the four demo questions. `/evals` shows the
latest benchmark. If the API is down, it shows the copy of `evals/reports/latest_report.json`
bundled at build time. Recordings stay in the browser's memory and go only to the API.

## Benchmark

```bash
cd backend && uv run python -m evals.run_evals --mock   # offline
cd backend && uv run python -m evals.run_evals --live --resume   # real models, resumable
```

See [evals/README.md](evals/README.md) for the dataset, metrics, judge and calibration notes.

## Guideline index

Run these from the repository root. [data/README.md](data/README.md) explains where the text comes from.

```bash
# Offline test index, no API key needed
uv run --project backend python -m app.services.ingestion --mock

# Real index, computed locally. Downloads the embedding model the first time; no key needed.
uv run --project backend python -m app.services.ingestion
```
