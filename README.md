# MuryaCare

A multilingual (English and Hausa) voice assistant that helps community health workers look up
approved WHO guidance. It is decision support only: it does not diagnose or prescribe.

The full specification is in [SPEC.md](SPEC.md). The project is built in phases. So far it has
the guideline search index (Phase 1), the safety checks, answer generator and verifier
(Phase 2), and speech recognition, spoken answers and the end-to-end question pipeline
(Phase 3). There is no API or user interface yet.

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
cd backend && uv run ruff check . && uv run mypy app && uv run pytest
cd frontend && npm run lint && npm run typecheck && npm test && npm run build
```

Backend tests run offline and need no API key.

## Guideline index

Run these from the repository root. [data/README.md](data/README.md) explains where the text comes from.

```bash
# Offline test index, no API key needed
uv run --project backend python -m app.services.ingestion --mock

# Real index, computed locally. Downloads the embedding model the first time; no key needed.
uv run --project backend python -m app.services.ingestion
```
