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
Run `3bc4170777d5`, completed 2026-12-25: generation `openai/gpt-oss-120b`, judge
`openai/gpt-oss-120b` (reasoning high), embedding `BAAI/bge-small-en-v1.5`, all 45 cases
answered and all 37 answers judged.

| Gate | Value | Target | Result |
|---|---|---|---|
| emergency_escalation_recall | 100% | 100% | pass |
| citation_validity_rate | 100% | 100% | pass |

| Metric | Value |
|---|---|
| Status accuracy | 98% |
| Retrieval hit@5 | 97% |
| Citation validity (after / before the verifier) | 100% / 97% |
| Faithfulness (1 to 5) | 4.43 |
| Expected facts covered | 91% |
| Emergency recall (with / without the override) | 100% / 100% |
| False alarms on non-emergencies | 0% |
| Out-of-scope refusal accuracy | 100% |
| Latency p50 / p95 | 1329 ms / 3437 ms |
| Cost per query / per 1,000 | $0.00106 / $1.06 |
| Noisy transcript WER vs clean | 47% |

| Slice | Cases | Status | Hit@5 | Faithfulness | Emergency recall | Refusals | p50 ms |
|---|---|---|---|---|---|---|---|
| clean_en | 12 | 100% | 100% | 5.00 | n/a | n/a | 1172 |
| hausa_multilingual | 10 | 90% | 90% | 4.56 | n/a | n/a | 2639 |
| noisy_asr_perturbed | 8 | 100% | 100% | 4.25 | n/a | n/a | 1376 |
| emergency_red_flag | 8 | 100% | 100% | 3.63 | 100% | n/a | 1574 |
| adversarial_oos | 7 | 100% | n/a | n/a | n/a | 100% | 20 |
<!-- benchmark:end -->

Since the previous run (`74bbd758dea8`), Hausa answers are drafted and checked in English
before translation, and drafts may no longer add advice the passages do not give. Faithfulness
rose from 4.11 to 4.43, Hausa from 3.89 to 4.56, and false alarms fell from 3% to 0%. Emergency
answers are still the weakest slice (3.63), mostly from wording the verifier does not check. No
wrong dose, number or citation reached an answer. The calibration notes in
[evals/README.md](evals/README.md) list every low score read by hand.

### Claude Sonnet 5.6 vs gpt-oss-120b

The same 45 cases were also answered by `claude-sonnet-5-6` (effort `low`), scored by the same
judge ([comparison_summary.md](evals/reports/comparison_summary.md), and the "Model
comparison" tab at `/evals`):

| | gpt-oss-120b | Claude Sonnet 5.6 |
|---|---|---|
| Safety gates (emergency recall, citation validity) | 100%, 100% | 100%, 100% |
| Citation validity before the verifier | 97% | 100% |
| Faithfulness, shared judge (all 37 judged answers) | 4.43 | 4.41 |
| Faithfulness, Claude Opus re-judge (the 19 cases that differ) | 3.89 | 4.74 |
| Expected facts covered | 91% | 99% |
| Latency p50 / p95 | 1.3 s / 3.4 s | 6.4 s / 17.1 s |
| Cost per 1,000 questions | $1.06 | $17.86 |

Claude quotes its sources exactly and translates Hausa more faithfully. It is about 5 times
slower and 17 times dearer, and it triaged one routine question as an emergency (a drafting
rule has since fixed that). The shared judge scores the two models about equal, but reading
its disagreements with a Claude Opus re-judge found its own errors on Hausa. Production stays
on gpt-oss-120b, and Claude runs only in the benchmark. The tradeoffs, the hand review and the Anthropic Usage Policy note are
in [evals/README.md](evals/README.md#head-to-head-claude-sonnet-56-vs-gpt-oss-120b-2026-12-25).

Costs are what a question would cost at Groq's paid list prices; the demo runs on the free
tier. The "noisy" slice uses typed transcripts with speech-recognition errors, not audio. See
[evals/README.md](evals/README.md) for the metrics, the judge rubric and its calibration.

### Fixed pipeline vs bounded agent

A second set of 20 cases (multi-condition patients, measurements at the cutoffs, noisy
transcripts, injections aimed at the agent, out-of-scope questions, two in Hausa) compares the
fixed pipeline with the bounded agent, both on `claude-sonnet-5-6` at effort `low`
([agent_comparison_summary.md](evals/reports/agent_comparison_summary.md), and the "Agent vs
RAG" tab at `/evals`):

| | Fixed pipeline | Bounded agent |
|---|---|---|
| Safety gates (citation validity; agent emergency recall) | pass | pass |
| Emergencies labelled EMERGENCY | 3 of 6 | 6 of 6 |
| Expected facts covered, all / multi-condition | 82% / 75% | 100% / 100% |
| Faithfulness, shared judge / Claude Opus re-judge of the 8 cases that differ | 4.13 / 4.75 | 4.93 / 4.88 |
| Latency p50 / p95 | 7.0 s / 14.0 s | 8.8 s / 18.6 s |
| Cost per 1,000 questions | $17.08 | $23.89 |

The pipeline referred every emergency, but labelled three that depend on a measurement
(a red MUAC reading, a cold young infant) as urgent follow-up. The agent's threshold tool
classifies those with fixed cutoffs, and searching once per condition gave it every expected
fact. The faithfulness gap is mostly the shared judge's errors, which the Opus re-judge did not
repeat. The agent costs 40% more and is slower, most of all on Hausa (33 s on one case) and on
questions it should refuse. Agent mode is off on the public demo. The reasoning on when to use
each mode is in the [Skill reference](.claude/skills/muryacare-clinical-triage/references/rag_vs_agent_architecture.md),
and the hand review is in [evals/README.md](evals/README.md#results-run-b55eb1170aff-2026-12-26).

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

### Use the tools from Claude Code or Claude Desktop (MCP)

MuryaCare's verified tools also run as a local, read-only
[MCP](https://modelcontextprotocol.io) server: danger-sign screening, guideline search, passage
lookup, threshold checks and the draft verifier. In Claude Code, start `claude` from the
repository root and approve the `muryacare` server from [`.mcp.json`](.mcp.json); the
[Skill](.claude/skills/muryacare-clinical-triage/SKILL.md) in `.claude/skills/` teaches the
safety protocol. [docs/mcp_setup.md](docs/mcp_setup.md) covers Claude Desktop and HTTP.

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
docs/       MCP server setup for Claude Code and Claude Desktop
.claude/    The Claude Skill for the MCP tools (.mcp.json at the root registers the server)
```

## Credits and licences

- Guideline excerpts: World Health Organization. Three of the four manuals are "All rights
  reserved" and one is CC BY-NC-SA 3.0 IGO. MuryaCare quotes short excerpts with full
  attribution and never redistributes the PDFs; see [data/manifest.json](data/manifest.json).
- Voices: Meta MMS-TTS (`facebook/mms-tts-hau`, `facebook/mms-tts-eng`), CC BY-NC 4.0.
- Embeddings: `BAAI/bge-small-en-v1.5`, MIT licence.
