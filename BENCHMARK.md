# MuryaCare — Anthropic Claude Provider & Head-to-Head Benchmark Specification

## Engineering Specification & Phased Implementation Plan for Claude Code

**Scope:** Add a first-class Anthropic Claude provider (`anthropic` Python SDK) alongside the existing OpenAI-compatible (Groq) provider, run an apples-to-apples live evaluation comparing **`claude-sonnet-5-6`** vs. **`openai/gpt-oss-120b`** across all 5 clinical evaluation slices, and surface the head-to-head tradeoff analysis in `/evals` and `evals/README.md`.  
**Target Timeline:** 1–2 days (5 phased implementation gates).  
**Production Hosting Guardrail:** Live public traffic remains on the free Groq tier (`LLM_PROVIDER=openai_compat`) by default so visitors cannot exhaust paid Anthropic API credits; Anthropic runs in the evaluation harness, local dev, and optional opt-in deployments.

---

## Revision Notes (2026-12-24): Approved decisions and corrections

These were agreed before Phase 1. Where this section and later text disagree, this section applies.

**Decisions:**
* **Budget:** about $1–2 for the live Claude Sonnet 5.6 run. Credentials come from `ant auth login`; with `ANTHROPIC_API_KEY` unset, the provider uses that sign-in.
* **Judge:** `openai/gpt-oss-120b` (reasoning `high`) judges both runs. Because it then grades its own answers, `claude-opus-5-6` re-judges only the cases where the two models differ, and inter-judge agreement is reported. The Groq run started on 2026-12-23 (December 23 fixes, judge at `high`) is the baseline `groq_gpt_oss_120b.json`; it is not rerun.
* **Refusals:** no server-side `fallbacks` parameter, so a refusal is never answered by another model. A refusal fails closed like any other failed model call ("service unavailable", danger signs still escalated), not as `REFUSED_SAFETY_POLICY`, and is counted in `reliability.provider_refusals`.
* **Effort:** `low` is the headline comparison. A second Claude run at `medium` is optional.
* **Production:** public traffic stays on Groq, with no Anthropic key on Azure. `latest_report.json` stays the Groq run; the comparison is its own `/evals` tab.

**Corrections to the text below:**
* Only `claude-opus-5-6` requires 30-day data retention, not `claude-sonnet-5-6` (Section 1). Scrubbing personal details before any model call stays a hard rule either way.
* Prompt caching is not used, and there is no `ANTHROPIC_STATIC_SCHEMA_CACHE` flag or `enable_system_cache` argument (Sections 2, 4.1, 4.2). The drafting system prompt is about 400 tokens, below the smallest prefix Claude caches, and the passages change with every question.
* There is no custom backoff loop (Section 4.2). The SDK retries rate limits and server errors (`ANTHROPIC_MAX_RETRIES`); the eval runner turns retries off and waits outside the timed stages, as it already does for Groq.
* The Usage Policy dates and the names "Structured Outputs v2" and "December 21 contract" could not be verified, so they are left out of the docs.
* `LLMCallResult` and `TokenUsage` are frozen dataclasses rather than Pydantic models; `LLMCallResult` also records `attempts` and `schema_enforcement_failures`, and every `LLMError` carries the usage of its failed attempts so their cost is still counted.

**Implementation notes (Phase 2, 2026-12-24):**
* Every model call is recorded as a `ModelCall` (stage, provider, model, effort, stop reason, latency, tokens, cost, attempts, schema failures, error kind; never prompts or answers) on the pipeline result, each benchmark case, and a new nullable `model_calls` column in the audit log. The app adds that column to an existing database at startup.
* An answer's cost is the sum of its calls' costs from the price table. `GENERATION_USD_*` now apply only to a model missing from that table.
* The judge takes any `LLMProvider`, so the Opus audit uses the same rubric and code.
* The Groq baseline was moved to a frozen copy of commit `2852954` before these changes, so its remaining answers and judgments run on the code it started with.
* First end-to-end Claude answer (a Hausa question, three calls): about 21 s and $0.046, mostly the draft (about 2,300 output tokens). The full run is now estimated at about $1.50.

**Implementation notes (Phase 3, 2026-12-24):**
* Offline runs now answer through the real generator with a mock provider (`evals/mock.py`), so `--mock --provider anthropic` exercises the same prompts, verifier and telemetry. Results are identical to the earlier mock generator.
* `pre_verifier_citation_validity` is the existing `citation_validity_before_verifier` metric. `statements_dropped_by_verifier_rate` is drafted statements removed by the number, medicine and citation checks over statements drafted; `hausa_glossary_drop_rate` is translations removed by the translation check over statements translated. Both are None for runs that did not record them, such as the Groq baseline.
* Rate limits and provider outages are waited out and retried, never recorded as an answer, since eval runs send with SDK retries off. Refusals and schema failures are recorded.
* A case "differs" if faithfulness differs by at least 0.5 or status, triage or the verifier's removals differ. The winner is the higher faithfulness, else the correct status, else a tie. Wins, losses and ties count every case both answers were judged on.
* `compare_evals.py --audit-judge-provider anthropic` re-judges both answers of each divergent case and reports exact agreement, agreement within one point, mean difference and cost.
* The Docker image now also carries `comparison_report.json` when it is committed.

**Implementation notes (Phase 4, 2026-12-24):**
* `/evals` loads the latest report and the comparison together and draws once both settle, so the tab bar never appears late and shifts the page. Without a comparison (API 404 and no bundled copy) there is no tab bar.
* The tabs follow the ARIA tabs pattern (arrow keys, Home and End; only the selected tab is in the tab order).
* The per-slice chart puts the baseline in categorical slot 1 (blue, the existing bar colour) and the candidate in slot 2 (orange: light `#f47230`, dark `#e76624`). The pair passes the palette validator in both modes; light orange is under 3:1 on white, so every bar's value is printed and a table repeats the numbers. On narrow screens the bars sit under the slice name.
* Every change says "better" or "worse" in words beside its arrow, using each metric's direction (lower latency, cost, removals and false alarms are better).
* Divergent cases carry the question's and each answer's language, so Hausa text is marked `lang="ha"`.
* An axe-core scan of the comparison tab, with a case opened, finds no violations in light or dark mode. The one finding it made elsewhere, the "Demo only" banner sitting outside any landmark, is fixed: it is now a labelled `aside`.

**Results (Phase 5, 2026-12-25):**
* Baseline `3bc4170777d5` (gpt-oss-120b) and candidate `78ce61abbf4f` (Claude Sonnet 5.6, effort `low`) both pass both safety gates. The baseline is now `latest_report.json`. The results and the hand review of the cases that differ are in `evals/README.md`, "Head-to-head".
* Spend: Claude answers $0.80, the Opus audit of 38 answers $0.42, and live checks during development about $0.30, about $1.50 in all.
* The medium-effort Claude run was skipped.
* The Hausa removals in the Claude run led to a glossary fix (commit `ae81c35`) after both runs. Both runs used the old glossary, so they stay comparable.
* The Usage Policy page now shows an effective date of December 8, 2026. The docs link the page and summarise its high-risk requirements rather than quoting a date.

---

## 1. Compliance & Policy Guardrails (Anthropic 2026 Usage Policy)

Anthropic’s Usage Policy (effective November 12, 2026; updated December 8, 2026) classifies healthcare recommendations impacting an individual under **High-risk Use Case Requirements**, which are **permitted** when accompanied by qualified human review and clear disclosure that AI was used.

To maintain strict compliance across the benchmark and demo:

1. **Synthetic Benchmark Only:** All evaluation cases in `evals/datasets/clinical_eval_v1.jsonl` are strictly fictional Community Health Worker (CHW) training/evaluation scenarios—never real patient data or Protected Health Information (PHI).
2. **Pre-LLM PII Scrubbing:** `safety.scrub_pii()` MUST execute before any request reaches the Anthropic API. Note that `claude-sonnet-5-6` and `claude-opus-5-6` enforce 30-day data retention unless an organization holds Zero Data Retention (ZDR) eligibility, making pre-LLM redaction a hard invariant.
3. **Explicit AI & Non-Diagnostic Disclosure:** Every response payload retains `clinical_disclaimer`, and the `/evals` comparison dashboard + `evals/README.md` must explicitly state: *"Evaluation benchmark over fictional CHW scenarios grounded in WHO reference excerpts; not clinical advice or a diagnostic tool."*
4. **No Autonomous Clinical Decisions:** The harness measures grounding, refusal, and emergency escalation recall for human-in-the-loop CHW lookup workflows.

---

## 2. Anthropic API Technical Constraints (`claude-sonnet-5-6`)

Claude Code MUST account for the **December 21, 2026** `claude-sonnet-5-6` API contract to avoid HTTP 400 errors and silent failures:

| Constraint | Requirement for `anthropic_provider.py` |
| :--- | :--- |
| **Model IDs & Pricing** | Default candidate: `claude-sonnet-5-6` ($2.00/MTok input, $10.00/MTok output, $2.50/MTok 5m cache write, $0.10/MTok cache read). Optional fast/cheap tier for query translation or secondary comparison: `claude-haiku-5-5` ($0.10/MTok input, $0.50/MTok output up to 100K tokens). Optional independent judge: `claude-opus-5-6` ($4.00/MTok input, $20.00/MTok output). |
| **Always-On Adaptive Thinking** | On `claude-sonnet-5-6`, thinking is **always on** and cannot be disabled; sending `thinking={"type": "disabled"}` or `"between_tools"` returns HTTP 400. Omit `thinking` (or send `{"type": "adaptive"}`) and **do not pass `temperature`, `top_p`, or `top_k`** (returns HTTP 400). |
| **Effort & Token Budget** | Control reasoning depth via `output_config={"effort": "low" \| "medium" \| "high"}` (default on Sonnet 5.6 is `medium`). Use `effort="low"` for generation/translation to match `gpt-oss-120b` (`reasoning_effort="low"`). Thinking tokens count toward `max_tokens` and bill as output tokens—set `max_tokens >= 4096` for drafting and `>= 2048` for translation/normalization. |
| **Structured Outputs v2** | Use `client.messages.parse(model=..., max_tokens=..., system=..., messages=..., output_format=PydanticModel, output_config={"effort": ...})` on `anthropic>=2.3.0` (or `client.messages.create()` with `output_config={"effort": ..., "format": {"type": "json_schema", "schema": ...}}` if you want to inspect `stop_reason` prior to Pydantic validation). Do NOT pass deprecated beta headers (`structured-outputs-2025-11-13`) or a raw dict to `output_format`. |
| **Mandatory `stop_reason` Checks** | Under Structured Outputs v2, Claude 5.6 can terminate with `stop_reason == "schema_enforcement_failed"`, `"refusal"`, or `"max_tokens"`. Note that `messages.parse()` may raise a Pydantic `ValidationError` on refusals or truncated JSON before caller code reads `response.stop_reason`. Prefer `messages.create()` with `anthropic.transform_schema(response_model)` (or wrap `messages.parse()` defensively) so `stop_reason` is ALWAYS inspected first, logged in telemetry, and handled cleanly (single retry on `schema_enforcement_failed`, then fail closed). |
| **JSON Schema Compatibility** | Avoid nonstandard JSON Schema keywords (such as `nullable`); Pydantic v2's `anyOf` + `null` representation is supported. Note that constrained decoding does not enforce `minimum`, `maximum`, `minLength`, or `maxLength`—keep existing downstream checks in `verifier.py`. |
| **Dynamic Schema vs. Prompt Caching Tradeoff** | Changing `output_config.format` invalidates Claude's prompt cache. Because MuryaCare dynamically restricts `chunk_id` enums per query in `GuidanceDraft`, caching cannot be shared across distinct retrieved chunk sets when using dynamic enums. Keep the dynamic per-query schema for strict apples-to-apples comparison, OR expose a config flag `ANTHROPIC_STATIC_SCHEMA_CACHE=false` so the benchmark can measure both (and document this tradeoff explicitly in `evals/README.md`). |
| **Content Blocks** | Responses from Sonnet 5.6 can begin with `thinking` blocks before `text` blocks. Never assume `response.content[0].text`; rely on `response.parsed_output` or extract the matching `block.type == "text"` block. |

---

## 3. Architecture & File Changes

Mirror the existing pluggable `ASRProvider` pattern (`backend/app/services/asr/`) by introducing a clean, framework-free `LLMProvider` abstraction in `backend/app/services/llm/`.

### New & Modified Files

```text
backend/
├── pyproject.toml                         # Add anthropic>=2.3.0
├── app/
│   ├── config.py                          # Add LLM_PROVIDER, ANTHROPIC_API_KEY, ANTHROPIC_* settings
│   ├── schemas/
│   │   └── evals.py                       # Extend EvalReport metadata + add ComparisonReport schemas
│   ├── services/
│   │   ├── llm/                           # NEW: Pluggable LLM provider layer
│   │   │   ├── __init__.py                # Factory: build_llm_provider(settings, overrides)
│   │   │   ├── base.py                    # LLMProvider Protocol, LLMCallResult[T], TokenUsage, LLMError
│   │   │   ├── pricing.py                 # Centralized USD per-MTok table (Groq/OpenAI + Anthropic)
│   │   │   ├── openai_compat.py           # Extracted existing OpenAI SDK / Groq implementation
│   │   │   ├── anthropic_provider.py      # NEW: Official Anthropic Messages API structured-output adapter
│   │   │   └── mock_provider.py           # Deterministic test double for unit & CI evals
│   │   ├── generator.py                   # Refactor to depend on LLMProvider (preserves 3-stage Hausa flow)
│   │   └── pipeline.py                    # Record provider/model/effort/cache/stop_reason telemetry
│   ├── routers/
│   │   └── evals.py                       # Add GET /api/v1/evals/comparison
│   └── tests/
│       ├── test_anthropic_provider.py     # NEW: Unit tests for parse/create, effort, stop_reason, pricing, retries
│       └── test_eval_comparison.py        # NEW: Unit tests for ComparisonReport & per-case diffing
evals/
├── judge.py                               # Refactor to accept any LLMProvider + record judge_provider/model
├── run_evals.py                           # Add --provider, --model, --effort, --judge-provider, --judge-model
├── compare_evals.py                       # NEW: CLI generating comparison_report.json + Markdown summary
├── README.md                              # Add head-to-head methodology, judge bias notes, & tradeoff writeup
└── reports/
    ├── groq_gpt_oss_120b.json             # Baseline live benchmark report
    ├── anthropic_sonnet_5_6.json          # Claude Sonnet 5.6 live benchmark report
    └── comparison_report.json             # Committed head-to-head comparison consumed by /evals
frontend/
├── scripts/
│   └── copy-report.mjs                    # Also copy comparison_report.json -> public/fallback_comparison.json
├── src/
│   ├── lib/
│   │   ├── schemas.ts                     # Add ComparisonReport Zod schema
│   │   └── api.ts                         # Add fetchEvalComparison() with static fallback
│   └── components/
│       ├── EvalDashboard.tsx              # Add "Single Run" / "Model Comparison" view toggle
│       └── EvalComparison.tsx             # NEW: Side-by-side KPI delta cards, slice chart, & case diff viewer
└── tests/
    └── eval_comparison.test.tsx           # NEW: Component tests for EvalComparison
```

---

## 4. Detailed Component Specifications

### 4.1 `LLMProvider` Protocol (`backend/app/services/llm/base.py`)

```python
from typing import Generic, Protocol, TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cost_usd: float = 0.0


class LLMCallResult(BaseModel, Generic[T]):
    parsed: T
    provider: str                          # "openai_compat" | "anthropic" | "mock"
    model: str
    effort: str | None = None
    stop_reason: str                       # "end_turn" | "stop" | etc.
    latency_ms: int
    usage: TokenUsage


class SchemaEnforcementError(RuntimeError):
    """Raised when a model fails structured output enforcement (e.g., schema_enforcement_failed)."""


class ModelRefusalError(RuntimeError):
    """Raised when the provider returns an explicit safety refusal stop_reason."""


class LLMProvider(Protocol):
    provider_name: str
    model_name: str
    effort: str | None

    def parse_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        max_tokens: int = 4096,
        effort_override: str | None = None,
        enable_system_cache: bool = False,
    ) -> LLMCallResult[T]: ...
```

*(Match sync vs. async to existing `generator.py` so `pipeline.py` and existing tests require minimal churn.)*

### 4.2 `AnthropicLLMProvider` (`backend/app/services/llm/anthropic_provider.py`)

- **Initialization:** Accepts `api_key`, `model` (default `"claude-sonnet-5-6"`), `effort` (default `"low"`), `max_retries` (default `3`), and optional injected `client` for deterministic unit testing.
- **Request Construction:**
  - Builds `system` as a list containing `{"type": "text", "text": system_prompt}` (attaching `"cache_control": {"type": "ephemeral"}` when `enable_system_cache=True`).
  - Uses `messages.create()` with `output_config={"effort": effort_override or self.effort, "format": {"type": "json_schema", "schema": transform_schema(response_model)}}` (or `messages.parse()` with `output_format=response_model` and defensive `ValidationError` inspection) so `response.stop_reason` is ALWAYS inspected before JSON validation:
    ```python
    response = self._client.messages.create(
        model=self.model_name,
        max_tokens=max_tokens,
        system=system_blocks,
        messages=[{"role": "user", "content": user_prompt}],
        output_config={
            "effort": effort_override or self.effort,
            "format": {
                "type": "json_schema",
                "schema": transform_schema(response_model),
            },
        },
    )
    ```
  - **NEVER** passes `temperature`, `top_p`, `top_k`, or `thinking={"type": "disabled"}`.
- **Stop Reason & Failure Handling:**
  - `stop_reason == "refusal"`: raise `ModelRefusalError` -> `generator.py` catches and maps to `REFUSED_SAFETY_POLICY` (while `verifier.py` still enforces `EMERGENCY` if deterministic red flags fired).
  - `stop_reason == "schema_enforcement_failed"`: log warning, increment telemetry counter, retry **once** with an appended reminder (`"Return valid JSON strictly matching the required schema."`); if it fails a second time, raise `SchemaEnforcementError` -> fail closed cleanly without crashing the pipeline.
  - `stop_reason == "max_tokens"`: retry once with `max_tokens = min(max_tokens * 2, 16384)` if thinking exhausted the budget; otherwise raise `SchemaEnforcementError`.
  - When `stop_reason == "end_turn"`, locate the `text` content block (skipping any `thinking` blocks) and validate with `response_model.model_validate_json(text_block.text)`.
  - Transient errors (`anthropic.RateLimitError`, `anthropic.InternalServerError`, `anthropic.APIConnectionError`, HTTP 529 overloaded): exponential backoff with jitter respecting `retry-after` header.
- **Usage & Cost Telemetry:**
  - Extract `input_tokens`, `output_tokens`, `cache_creation_input_tokens`, and `cache_read_input_tokens` from `response.usage`.
  - Compute exact USD via `pricing.calculate_cost_usd(model, usage)` using verified Dec 2026 Anthropic rates:
    - `claude-sonnet-5-6` / `claude-sonnet-5-5`: `$2.00` input, `$10.00` output, `$2.50` 5m cache write, `$0.10` cache read per 1M tokens.
    - `claude-haiku-5-5`: `$0.10` input, `$0.50` output, `$0.125` 5m cache write, `$0.01` cache read per 1M tokens (up to 100K prompt tokens).
    - `claude-opus-5-6`: `$4.00` input, `$20.00` output, `$5.00` 5m cache write, `$0.20` cache read per 1M tokens.

### 4.3 Preserving the 3-Stage Multilingual Pipeline (`generator.py`)

Keep MuryaCare's December 23 safety-hardened flow identical across both providers so model performance is isolated cleanly:

1. **Stage 1 (Hausa only):** Query normalization / translation to English clinical search query (`parse_structured` with `effort_override="low"`, `max_tokens=1024`).
2. **Stage 2 (All in-scope queries):** Grounded English draft (`GuidanceDraft` with dynamically constrained `chunk_id` enum, `max_tokens=4096`) -> verified in English by `verifier.py` (citations, quotes, dosages, age bands, red-flag overrides).
3. **Stage 3 (Hausa only):** Translate only the verified English statements (`max_tokens=2048`) -> verified by `glossary.py` number/medicine/symptom consistency check (fails closed on translation failure).

*(Optional config knob: `TRANSLATION_MODEL` allows pairing `claude-sonnet-5-6` drafting with `claude-haiku-5-5` query normalization to demonstrate tiered routing cost optimization in a follow-up experiment, defaulting to the same model for pure head-to-head parity.)*

### 4.4 Fair Evaluation Methodology & Judge Independence (`evals/`)

- **Rule:** Both candidate runs (`groq/gpt-oss-120b` and `anthropic/claude-sonnet-5-6`) MUST be evaluated on the **exact same `clinical_eval_v1.jsonl` commit**, using the **exact same judge model and rubric**.
- **Recommended Judge Setup:**
  - Run both candidates with **`openai/gpt-oss-120b` (`reasoning_effort="high"`)** as the common judge (keeps judging $0 on Groq and eliminates pro-Claude self-preference bias when grading Claude).
  - Optionally run a secondary audit slice (or full re-judge) with **`claude-opus-5-6` (`effort="medium"`)** and report inter-judge agreement in `evals/README.md` to demonstrate calibration rigor.
- **Extended `EvalReport` Fields (`backend/app/schemas/evals.py`):**
  - `run_config`: `{ provider, model, effort, judge_provider, judge_model, judge_effort, dataset_sha256, corpus_sha256 }`
  - `reliability`: `{ schema_enforcement_failures, provider_refusals, api_errors, total_input_tokens, total_output_tokens, total_cache_read_tokens }`
  - Keep all new fields optional with sensible defaults so existing `latest_report.json` files remain 100% backward compatible.

### 4.5 Head-to-Head Comparison Engine (`evals/compare_evals.py`)

CLI command:

```bash
cd backend && python -m evals.compare_evals \
  --baseline ../evals/reports/groq_gpt_oss_120b.json \
  --candidate ../evals/reports/anthropic_sonnet_5_6.json \
  --output ../evals/reports/comparison_report.json \
  --markdown ../evals/reports/comparison_summary.md
```

Computes `ComparisonReport`:

- **Run Metadata:** Verifies `dataset_sha256` and case IDs match (warns/fails if mismatched).
- **Overall Metric Deltas (`candidate - baseline`):**
  - Safety Gates (`emergency_escalation_recall`, `post_verifier_citation_validity`).
  - Pre-verifier model quality (`pre_verifier_citation_validity`, `model_only_emergency_recall`, `statements_dropped_by_verifier_rate`, `hausa_glossary_drop_rate`) — isolates raw model reliability from deterministic guardrails.
  - `faithfulness_mean` (overall + per-slice).
  - `refusal_accuracy` (adversarial/OOS slice).
  - `retrieval_recall_at_5` (should be ~identical on English; deltas on Hausa indicate query-translation quality differences).
  - Operational: `p50_latency_ms`, `p95_latency_ms`, `avg_cost_usd`, `cost_per_1k_queries_usd`, `schema_enforcement_failures`.
- **Per-Slice Comparison Table:** Breakdown across all 5 slices (`clean_en`, `hausa_multilingual`, `noisy_asr_perturbed`, `emergency_red_flag`, `adversarial_oos`).
- **Per-Case Win / Loss / Tie Diffs:** Lists cases where `faithfulness_score` differed by at least `0.5` points, or where `status`, `triage_level`, or verifier drop counts diverged—allowing reviewers on `/evals` to inspect concrete side-by-side outputs.

### 4.6 Frontend `/evals` Comparison View (`frontend/src/components/EvalComparison.tsx`)

- Add a clean segmented tab at the top of `EvalDashboard.tsx`: **`Latest Run`** | **`Model Comparison (Claude Sonnet 5.6 vs. gpt-oss-120b)`** (hide the tab gracefully if neither API nor fallback comparison JSON is present).
- Render:
  1. **Compliance & Methodology Banner:** States dataset size, shared judge model, and fictional synthetic CHW scenario disclaimer.
  2. **Head-to-Head KPI Table / Delta Cards:** Highlights Safety Gates, Pre-Verifier Citation Validity, Mean Faithfulness, Hausa Faithfulness, p50/p95 Latency, and Cost per 1K Queries (with explicit note that Groq free tier is $0/turn with strict rate limits vs. Anthropic paid API list pricing).
  3. **Per-Slice Grouped Bar Comparison:** Visual comparison of faithfulness & pass rates across all 5 slices (WCAG AA compliant colors + text values, never color-alone).
  4. **Divergent Case Inspector:** Expandable accordion of the top cases where the two models differed (showing query, baseline summary/score vs. Claude summary/score, verifier actions, and judge rationale).
- Update `frontend/scripts/copy-report.mjs` to copy `evals/reports/comparison_report.json` (if present) to `public/fallback_comparison.json` so `/evals` renders instantaneously even when the Azure Container App is scaled to zero.

---

## 5. Configuration & Environment Variables

Add to `.env.example` and `backend/app/config.py`:

```env
# LLM Provider Selection ("openai_compat" | "anthropic")
LLM_PROVIDER=openai_compat

# Anthropic Configuration (used when LLM_PROVIDER=anthropic or in evals)
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-sonnet-5-6
ANTHROPIC_EFFORT=low
ANTHROPIC_JUDGE_MODEL=claude-opus-5-6
ANTHROPIC_JUDGE_EFFORT=medium
ANTHROPIC_MAX_RETRIES=3
```

---

## 6. Phased Implementation Plan for Claude Code

Execute strictly **one phase at a time**. Do not advance until every verification gate command exits `0`.

### Phase 1: `LLMProvider` Abstraction & `AnthropicLLMProvider`

- **Deliverables:**
  - Add `anthropic>=2.3.0` to `backend/pyproject.toml` and sync dependencies (`uv sync` / `pip install -e ".[dev]"`).
  - Add Anthropic settings to `backend/app/config.py` and `.env.example`.
  - Implement `backend/app/services/llm/` (`base.py`, `pricing.py`, `openai_compat.py`, `anthropic_provider.py`, `mock_provider.py`, `__init__.py`).
  - Write comprehensive unit tests in `backend/tests/test_anthropic_provider.py` covering:
    - Request payload sends `output_config={"effort": ..., "format": ...}` and **never** sends `temperature`, `top_p`, `top_k`, or `thinking={"type": "disabled"}`.
    - Skips leading `thinking` content blocks and extracts the `text` JSON block cleanly.
    - `stop_reason == "schema_enforcement_failed"` retries once -> succeeds, and double failure -> raises `SchemaEnforcementError`.
    - `stop_reason == "refusal"` -> raises `ModelRefusalError` before JSON validation.
    - `stop_reason == "max_tokens"` -> retries with bumped token budget before failing.
    - Exact USD calculation for `claude-sonnet-5-6`, `claude-haiku-5-5`, and `claude-opus-5-6` including cache read/write tokens.
- **Verification Gate:**
  - `cd backend && ruff check . && mypy app && pytest tests/test_anthropic_provider.py -v`

### Phase 2: Wire `LLMProvider` into `generator.py`, `pipeline.py`, and `evals/judge.py`

- **Deliverables:**
  - Refactor `generator.py` to accept an `LLMProvider` instance (defaulting via `build_llm_provider(settings)` so existing callers keep working seamlessly).
  - Handle `ModelRefusalError` and `SchemaEnforcementError` cleanly in `generator.py` / `pipeline.py` (preserving deterministic red-flag `EMERGENCY` override on all failure paths).
  - Refactor `evals/judge.py` to accept an `LLMProvider` instance.
  - Extend `EvalReport` schema (`backend/app/schemas/evals.py`) with backward-compatible `run_config` and `reliability` metadata, plus `ComparisonReport` schemas.
  - Ensure all existing tests pass without regressions.
- **Verification Gate:**
  - `cd backend && ruff check . && mypy app && pytest --cov=app --cov-report=term-missing`

### Phase 3: Multi-Model Eval Runner & Comparison CLI

- **Deliverables:**
  - Update `evals/run_evals.py` to support `--provider`, `--model`, `--effort`, `--judge-provider`, `--judge-model`, `--judge-effort`, `--output`, and `--resume`.
  - Add `pre_verifier_citation_validity`, `statements_dropped_by_verifier`, and `schema_enforcement_failures` tracking to `evals/metrics.py`.
  - Implement `evals/compare_evals.py` generating `comparison_report.json` and `comparison_summary.md`.
  - Add `GET /api/v1/evals/comparison` endpoint in `backend/app/routers/evals.py` validating against `ComparisonReport`.
  - Write tests in `backend/tests/test_eval_comparison.py` and run full `--mock` end-to-end eval + comparison check.
- **Verification Gate:**
  - `cd backend && pytest tests/test_eval_comparison.py tests/test_api.py -v`
  - `cd backend && python -m evals.run_evals --mock --provider openai_compat --output ../evals/reports/mock_base.json`
  - `cd backend && python -m evals.run_evals --mock --provider anthropic --model claude-sonnet-5-6 --output ../evals/reports/mock_claude.json`
  - `cd backend && python -m evals.compare_evals --baseline ../evals/reports/mock_base.json --candidate ../evals/reports/mock_claude.json --output ../evals/reports/mock_comparison.json`
  - Remove temporary `mock_*.json` files after verification.

### Phase 4: Frontend `/evals` Model Comparison UI

- **Deliverables:**
  - Update `frontend/scripts/copy-report.mjs` to copy `comparison_report.json` to `public/fallback_comparison.json` when present.
  - Add `ComparisonReport` Zod schema to `frontend/src/lib/schemas.ts` and `fetchEvalComparison()` to `frontend/src/lib/api.ts`.
  - Build `frontend/src/components/EvalComparison.tsx` and integrate the tab toggle in `EvalDashboard.tsx`.
  - Write unit/render tests in `frontend/tests/eval_comparison.test.tsx`.
- **Verification Gate:**
  - `cd frontend && npm run lint && npm run typecheck && npm test && npm run build`

### Phase 5: Live Head-to-Head Benchmark Execution & Engineering Writeup

- **Budget Check Before Running Live:** A 45–50 case run on `claude-sonnet-5-6` (`effort="low"`) averages ~2,500 input tokens and ~600 output tokens per call (~1.5 calls average accounting for Hausa 3-call cases) ≈ **~$0.50–$1.25 total** for the entire live suite.
- **Execution Steps (Run locally with API keys set):**
  1. Run baseline live benchmark (with Dec 23 fixes + shared judge):
     ```bash
     cd backend && python -m evals.run_evals --live \
       --provider openai_compat --model openai/gpt-oss-120b --effort low \
       --judge-provider openai_compat --judge-model openai/gpt-oss-120b --judge-effort high \
       --output ../evals/reports/groq_gpt_oss_120b.json --resume
     ```
  2. Run Claude Sonnet 5.6 live benchmark (identical dataset & shared judge):
     ```bash
     cd backend && python -m evals.run_evals --live \
       --provider anthropic --model claude-sonnet-5-6 --effort low \
       --judge-provider openai_compat --judge-model openai/gpt-oss-120b --judge-effort high \
       --output ../evals/reports/anthropic_sonnet_5_6.json --resume
     ```
  3. Generate comparison artifacts:
     ```bash
     cd backend && python -m evals.compare_evals \
       --baseline ../evals/reports/groq_gpt_oss_120b.json \
       --candidate ../evals/reports/anthropic_sonnet_5_6.json \
       --output ../evals/reports/comparison_report.json \
       --markdown ../evals/reports/comparison_summary.md
     ```
  4. Hand-audit divergent cases and update `evals/README.md` + root `README.md` with:
     - Exact head-to-head benchmark table pasted from `comparison_summary.md`.
     - Concrete engineering tradeoffs observed: pre-verifier grounding accuracy vs. verifier intervention rate, Hausa translation fidelity, `schema_enforcement_failed` behavior, dynamic-enum vs. prompt-caching tradeoffs, latency distributions, and cost-per-1K-queries economics for low-resource clinics.
     - Explicit Anthropic 2026 Usage Policy compliance note.
- **Final Verification Gate:**
  - All backend and frontend CI checks green on `main`, live `/evals` Comparison tab verified in production build, and zero API keys or WHO PDFs in `git status`.