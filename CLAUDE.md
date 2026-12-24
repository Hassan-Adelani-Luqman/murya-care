# CLAUDE.md — Engineering Rules for MuryaCare

You are building **MuryaCare**, a Multilingual Clinical Guidance Voice Assistant specified in `SPEC.md`. Follow these non-negotiable engineering rules on every turn:

1. **Follow `SPEC.md` strictly, one phase at a time.** Do not jump ahead to future phases. At the end of each phase, run every command in that phase's **Verification Gate**, fix all errors, and summarize exact test/lint outputs before stopping for review.
2. **Never fabricate clinical guidelines or medical dosages.** All guideline chunks in `data/raw_guidelines/` must accurately reflect open-access WHO IMCI / CHW public protocols with explicit source document, section, and page attribution in `data/manifest.json`.
3. **Zero framework bloat.** Do NOT install LangChain, LlamaIndex, CrewAI, or Chroma/Pinecone. Use the official `openai` and `anthropic` Python SDKs, Pydantic v2, `rank_bm25`, `numpy`, and `sqlalchemy`.
4. **Safety is fail-closed.**
   - Never bypass `verifier.py` or `safety.py`.
   - Deterministic red-flag detection MUST override LLM triage to `EMERGENCY` + `escalation_required=True`.
   - Zero verified citations on an `ANSWERED` response MUST downgrade to `REFUSED_INSUFFICIENT_EVIDENCE`.
   - Never persist raw audio or unscrubbed PII to disk or SQLite.
5. **Deterministic CI testing.** Unit and API tests MUST run offline using injected mock providers (`MockASRProvider`, mocked OpenAI client) with zero live network calls. Live API calls occur only when explicitly running the app or `evals/run_evals.py --live`.
6. **Code quality bar.**
   - Backend: Python 3.11+, full type hints, `ruff check .` clean, `mypy app` clean, `pytest` green.
   - Frontend: Strict TypeScript (no `any`), Zod validation on API responses, accessible ARIA attributes, keyboard navigation, and `prefers-reduced-motion` support.