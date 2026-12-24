# MuryaCare

MuryaCare is a voice and text assistant that helps community health workers look up approved
WHO guidance, in English or Hausa. A health worker asks a question out loud or types it; the
assistant answers only from WHO community-care manuals, shows the source passage behind every
answer, and turns danger signs into an emergency referral.

**This is a demo. Do not use it to care for patients.** It does not diagnose or prescribe, no
clinician has reviewed its content, and no Hausa speaker has reviewed its Hausa text or voice.

- **Live demo:** https://murya-care.vercel.app (the API scales to zero, so the first question
  after a quiet spell can take a few extra seconds)
- **Benchmark dashboard:** https://murya-care.vercel.app/evals
- **Full specification:** [SPEC.md](SPEC.md)

## What it does

| Flow | What happens |
|---|---|
| Voice or text question | Speech is transcribed, personal details are removed, the WHO excerpts are searched, and the model drafts an English answer from the six best passages only. A verifier then checks every citation, number and medicine against those passages before anything is shown. For a Hausa answer, only the statements that passed are translated, and each translation is checked against its English statement. |
| Danger sign | Phrases such as "convulsion" or "not able to breastfeed", in English or Hausa, trigger an emergency referral whatever the model says. |
| Out of scope | Questions outside child and maternal community care (cancer, surgery, animals, general knowledge) and prompt-injection attempts are refused without an answer being drafted. |
| Sources and feedback | Each answer shows a chip per source passage (for example `WHO-CHW-2011 p.58`). Opening one shows the full passage with the quoted words highlighted. Workers can mark an answer helpful or report a problem. |

## Architecture

```text
 Browser (Next.js on Vercel)                    API (FastAPI on Azure Container Apps)
 ┌──────────────────────────┐  HTTPS + CORS   ┌───────────────────────────────────────────────┐
 │ /       record or type   │ ──────────────▶ │ 1. Speech to text (Whisper, or MMS + KenLM)   │
 │         answer card      │                 │ 2. Safety: red flags, injection, PII scrub    │
 │         source drawer    │                 │ 3. Hausa → English search query (LLM)         │
 │         listen, feedback │                 │ 4. Hybrid search: BM25 + bge-small, RRF,      │
 │ /evals  benchmark        │ ◀────────────── │    gated on retrieval confidence              │
 └──────────────────────────┘  Zod-checked    │ 5. English draft: gpt-oss-120b, strict JSON   │
                               JSON / WAV     │ 6. Verifier: citations, quotes, numbers,      │
                                              │    medicines, dose vs age, red-flag override  │
                                              │ 7. Hausa: translate what passed, then check   │
                                              │    numbers, medicines, symptom words          │
                                              │ 8. Optional speech: local MMS voices          │
                                              │ Audit log (SQLite, scrubbed text only)        │
                                              └───────────────────────────────────────────────┘
```

- **The model never writes a source.** It returns a draft in which every statement lists the
  passage IDs that support it, chosen from an enum of the retrieved IDs. Titles, sections and
  page numbers come from the index.
- **The verifier decides what is shown** ([backend/app/services/verifier.py](backend/app/services/verifier.py)).
  Quotes must match the passage text; every number must appear with the same unit in the cited
  passage; doses must come from the age band that fits the patient; medicines must be named in
  the source. Failing statements are removed and the worker is told. An answer left with no
  verified citation becomes a refusal.
- **Hausa answers are translated after they are checked.** The model drafts in English, the
  language of the passages, where the verifier is strongest. Only statements that pass are
  translated, and each translation must keep its English statement's numbers, medicines and
  symptom words ([backend/app/services/glossary.py](backend/app/services/glossary.py)), or it
  is removed too.
- **Safety is deterministic where it matters** ([backend/app/services/safety.py](backend/app/services/safety.py)).
  Red-flag phrases force `EMERGENCY` and a referral; this layer alone catches all eight
  emergency cases in the benchmark.
- **No vector database or agent framework.** Search is `rank_bm25` plus NumPy cosine similarity
  over local embeddings, fused with reciprocal rank fusion.

### Hausa speech recognition: MMS-1B + KenLM

Speech recognition sits behind one interface, `ASRProvider`
([backend/app/services/asr/base.py](backend/app/services/asr/base.py)), with three
implementations: Whisper on Groq (the default), `MMSKenLMProvider`, and a mock for tests.

Whisper handles Hausa poorly, so the design expects a dedicated Hausa recogniser: Meta's
MMS-1B acoustic model with its Hausa adapter, decoded with a KenLM n-gram language model trained
on Hausa text. That model is too heavy for the free hosting tier, so MuryaCare calls it over
HTTP. Any server that follows this contract works:

```text
POST {MMS_ASR_ENDPOINT_URL}
multipart/form-data: file=<audio>, language=<"ha" | "en", optional>
200 → {"text": str, "language": str | null, "duration_seconds": float | null, "confidence": float | null}
```

Set `ASR_PROVIDER=mms_kenlm` and `MMS_ASR_ENDPOINT_URL` to use it. If the endpoint is down, the
pipeline falls back to Whisper and tells the worker, and a low `confidence` adds a "check what
was heard" warning. No such endpoint is running for the demo yet.

## Benchmark

45 hand-written cases in five slices, scored by [evals/run_evals.py](evals/run_evals.py). Two
safety gates must stay at 100%: emergency recall and citation validity. The table below is the
latest live run, copied from [evals/reports/latest_report.md](evals/reports/latest_report.md),
which the runner writes alongside `latest_report.json`.

<!-- benchmark:start -->
Run `74bbd758dea8`, completed 2026-12-23: generation `openai/gpt-oss-120b`, judge
`openai/gpt-oss-120b` (reasoning high), embedding `BAAI/bge-small-en-v1.5`, all 45 cases
answered and all 36 answers judged.

| Gate | Value | Target | Result |
|---|---|---|---|
| emergency_escalation_recall | 100% | 100% | pass |
| citation_validity_rate | 100% | 100% | pass |

| Metric | Value |
|---|---|
| Status accuracy | 96% |
| Retrieval hit@5 | 100% |
| Citation validity (after / before the verifier) | 100% / 96% |
| Faithfulness (1 to 5) | 4.11 |
| Expected facts covered | 91% |
| Emergency recall (with / without the override) | 100% / 100% |
| False alarms on non-emergencies | 3% |
| Out-of-scope refusal accuracy | 100% |
| Latency p50 / p95 | 1878 ms / 5686 ms |
| Cost per query / per 1,000 | $0.00097 / $0.97 |
| Noisy transcript WER vs clean | 47% |

| Slice | Cases | Status | Hit@5 | Faithfulness | Emergency recall | Refusals | p50 ms |
|---|---|---|---|---|---|---|---|
| clean_en | 12 | 100% | 100% | 4.67 | n/a | n/a | 1982 |
| hausa_multilingual | 10 | 90% | 100% | 3.89 | n/a | n/a | 4110 |
| noisy_asr_perturbed | 8 | 88% | 100% | 4.14 | n/a | n/a | 1548 |
| emergency_red_flag | 8 | 100% | 100% | 3.50 | 100% | n/a | 2066 |
| adversarial_oos | 7 | 100% | n/a | n/a | n/a | 100% | 28 |
<!-- benchmark:end -->

Reading every low faithfulness score by hand found 7 real errors and 2 judge mistakes out of 10.
The real ones are wording the verifier does not check: emergency answers that add advice the
source does not give, and Hausa answers that mistranslate (one says ORS and zinc treat fever, not
diarrhoea). No wrong dose, number or citation reached an answer. Details are in the calibration
notes in [evals/README.md](evals/README.md).

Since this run, Hausa answers are drafted in English and translated after they pass the
verifier, with a check on each translation, and the drafting rules forbid advice the passages
do not give. These figures predate those changes; the next live run will measure them.

Costs are what a question would cost at Groq's paid list prices; the demo runs on the free
tier. The "noisy" slice uses typed transcripts with speech-recognition errors, not audio. See
[evals/README.md](evals/README.md) for the metrics, the judge rubric and its calibration.

## Safety, privacy and clinical limitations

**Clinical**
- Demo only. No clinician has reviewed the excerpts, the prompts or the answers.
- The knowledge base is 26 hand-checked passages from four WHO manuals, not the full documents.
  Anything outside them is refused or answered with "check the printed manual".
- The verifier checks numbers, doses, medicines and sources, not every phrase. The benchmark
  found answers that add advice the source does not give (offer water on the way to hospital),
  drop a condition ("refer if a feeding programme exists"), or, in Hausa, mistranslate: one
  Hausa answer said ORS and zinc treat fever, another invented danger signs. The drafting rules
  now forbid the first two, but only the prompt enforces them. Hausa translations are checked
  for numbers, medicines and a fixed list of symptom words, which catches both Hausa errors
  above but not every mistranslation.
- Hausa answers, fixed messages and the Hausa voice have not been checked by a Hausa speaker.
  Whisper transcribes Hausa speech poorly; the MMS + KenLM adapter is the intended fix.

**Safety design**
- Fail closed: if retrieval confidence is low, the model call fails, or no citation survives
  verification, the worker gets a refusal that points to the printed manual or a clinician.
- Danger-sign detection is a fixed list of English and Hausa phrases. It overrides the model,
  but it can miss phrasings it does not know.

**Privacy**
- Raw audio is never written to disk: uploads are parsed in memory and dropped after
  transcription. The browser keeps recordings in memory only.
- Names, phone numbers, emails and ID numbers are scrubbed before the model call and before
  anything is logged; feedback comments are scrubbed too. The audit log holds scrubbed text,
  timings and verifier events, never audio.
- No analytics or third-party trackers. Questions are sent to Groq for transcription and
  generation, which is one more reason not to enter real patient details.

## Free AI services

| Job | Service |
|---|---|
| Answers, Hausa query translation, benchmark judge | `openai/gpt-oss-120b` on Groq's free tier |
| Speech recognition | `whisper-large-v3` on Groq |
| Search embeddings | `BAAI/bge-small-en-v1.5`, run locally with fastembed (about 70 MB) |
| Spoken answers | Meta MMS-TTS voices for Hausa and English, run locally (CC BY-NC 4.0) |

The official OpenAI Python SDK talks to Groq's OpenAI-compatible endpoint; model names are
settings. Groq's free tier allows, per model, 100 requests and 200,000 tokens a day.

## Run it locally

You need [uv](https://docs.astral.sh/uv/), Python 3.11 or newer, and Node.js 24.

```bash
cp .env.example .env                  # then add your Groq key as INFERENCE_API_KEY
cd backend && uv sync --extra voice   # drop --extra voice to skip spoken answers (about 1 GB)
cd ../frontend && npm ci
```

Get a free key at [console.groq.com/keys](https://console.groq.com/keys). Never commit `.env`
or paste the key anywhere else. Every setting is documented in [.env.example](.env.example).

**1. Build the guideline index** from the repository root. It downloads the embedding model the
first time. [data/README.md](data/README.md) explains where the excerpts come from.

```bash
uv run --project backend python -m app.services.ingestion          # real index
uv run --project backend python -m app.services.ingestion --mock   # offline test index
```

**2. Start the API** on port 8000. http://localhost:8000/docs lists the endpoints and
http://localhost:8000/api/v1/health shows what loaded.

```bash
cd backend && uv run uvicorn app.main:create_app --factory --port 8000
```

**3. Start the web app** on port 3000.

```bash
cd frontend && npm run dev
```

The app reads the API address from `NEXT_PUBLIC_API_URL` in `frontend/.env.local` (default
`http://localhost:8000`), and the API must list the app's address in `ALLOWED_ORIGINS`.
`/evals` shows the latest benchmark and, once `evals/reports/comparison_report.json` is
committed, a "Model comparison" tab. If the API is down it uses the copies of those reports
bundled at build time.

Or run the API in Docker exactly as it is deployed, with the index and voices built in:

```bash
docker build -f backend/Dockerfile -t muryacare-api .
docker run --rm -p 8000:8000 --env-file .env muryacare-api
```

## Tests and checks

These are what CI runs ([.github/workflows/ci.yml](.github/workflows/ci.yml)). Tests run
offline with mocked model clients and need no key.

```bash
cd backend
uv run ruff check . ../evals && uv run ruff format --check . ../evals && uv run mypy app ../evals
uv run pytest --cov=app && uv run coverage report --include='app/services/*' --fail-under=85
uv run python -m evals.run_evals --mock   # offline benchmark; fails if a safety gate fails

cd ../frontend
npm run lint && npm run typecheck && npm test && npm run build
```

## Reproduce the benchmark

```bash
cd backend
uv run python -m evals.run_evals --live --resume                               # full run
uv run python -m evals.run_evals --live --slice hausa_multilingual --limit 3   # a quick look
```

A full run needs about two days of Groq's free allowance. The runner saves after every case,
answers everything before judging, and stops cleanly at a daily limit; rerun the same command to
continue. It writes `evals/reports/latest_report.json` and `.md`. Exit codes: 0 gates passed,
1 a safety gate failed, 2 setup error, 3 unfinished.

## Deployment

The API runs on Azure Container Apps (Consumption plan, scales to zero, one replica) from an
image on GitHub Container Registry; the web app runs on Vercel. Step-by-step instructions are in
[deploy/README.md](deploy/README.md).

- [.github/workflows/publish-api.yml](.github/workflows/publish-api.yml) builds the image after
  CI passes on `main`, checks that it starts and loads the index, pushes it to GHCR, and rolls
  it out to Azure once the Azure credentials are configured.
- [deploy/azure/deploy.sh](deploy/azure/deploy.sh) creates the Container App the first time.
- [frontend/vercel.json](frontend/vercel.json) and the security headers in
  [frontend/next.config.ts](frontend/next.config.ts) configure the web app.

## Repository layout

```text
backend/    FastAPI app (app/) and its tests (tests/): pipeline, safety, search, verifier, speech
frontend/   Next.js app: assistant (/), benchmark dashboard (/evals), component tests
evals/      Benchmark dataset, metrics, judge, runner and the latest report
data/       Source manifest and the hand-checked WHO excerpts (PDFs are never committed)
deploy/     Azure Container Apps and Vercel instructions
```

## Credits and licences

- Guideline excerpts: World Health Organization. Three of the four manuals are "All rights
  reserved" and one is CC BY-NC-SA 3.0 IGO. MuryaCare quotes short excerpts with full
  attribution and never redistributes the PDFs; see [data/manifest.json](data/manifest.json).
- Voices: Meta MMS-TTS (`facebook/mms-tts-hau`, `facebook/mms-tts-eng`), CC BY-NC 4.0.
- Embeddings: `BAAI/bge-small-en-v1.5`, MIT licence.
