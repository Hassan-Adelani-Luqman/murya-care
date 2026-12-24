import { vi } from "vitest";
import type {
  CaseOutcome,
  CaseSide,
  ComparisonReport,
  EvalReport,
  Guidance,
  Health,
  Metrics,
  QueryResponse,
} from "@/lib/schemas";

export const API = "http://localhost:8000";

export const ZINC_QUOTE = "Age 2 months up to 6 months: 1/2 tablet (10 mg) daily for 10 days";

export function makeGuidance(overrides: Partial<Guidance> = {}): Guidance {
  return {
    status: "ANSWERED",
    triage_level: "ROUTINE",
    response_language: "en",
    summary: "Give zinc 1/2 tablet (10 mg) once a day for 10 days.",
    action_steps: ["Give ORS after each loose stool.", "Give zinc 1/2 tablet daily for 10 days."],
    danger_signs_to_watch: ["Blood in stool", "Not able to drink"],
    escalation_required: false,
    escalation_reason: null,
    citations: [
      {
        chunk_id: "who_chw_2011_p058_c001",
        doc_title: "Caring for the Sick Child in the Community: Participant's Manual",
        section: "Give zinc supplement",
        page: "58",
        quote: ZINC_QUOTE,
      },
    ],
    clinical_disclaimer: "Decision support only. Check the printed guideline.",
    refusal_reason: null,
    ...overrides,
  };
}

export function makeResponse(overrides: Partial<QueryResponse> = {}): QueryResponse {
  return {
    query_id: "0123456789abcdef0123456789abcdef",
    original_query: "How much zinc for a 4 month old?",
    normalized_query: "How much zinc for a 4 month old?",
    detected_language: "en",
    guidance: makeGuidance(),
    telemetry: {
      timings: {
        asr_ms: null,
        safety_ms: 2,
        retrieval_ms: 30,
        generation_ms: 1400,
        verification_ms: 3,
        total_ms: 1440,
      },
      cost: { input_tokens: 1800, output_tokens: 400, billed_audio_seconds: 0, usd: 0.00088 },
      red_flags: [],
      prompt_injection_detected: false,
      pii_redactions: [],
      retrieval: {
        max_dense_score: 0.81,
        lexical_coverage: 0.7,
        low_retrieval_confidence: false,
        chunk_ids: ["who_chw_2011_p058_c001"],
      },
      verification: { draft_citation_count: 1, verified_citation_count: 1, events: [] },
      generation_failed: false,
      asr_notice: null,
    },
    ...overrides,
  };
}

export const EMERGENCY_GUIDANCE = makeGuidance({
  triage_level: "EMERGENCY",
  escalation_required: true,
  escalation_reason: "Convulsions are a danger sign. Refer urgently.",
  summary: "Refer the child to a health facility now.",
});

export const PASSAGE = {
  chunk_id: "who_chw_2011_p058_c001",
  doc_slug: "who_chw_2011",
  doc_title: "Caring for the Sick Child in the Community: Participant's Manual",
  section: "Give zinc supplement",
  page: "58",
  text: `Give zinc supplement.\n${ZINC_QUOTE}\nAge 6 months up to 5 years: 1 tablet (20 mg) daily for 10 days`,
  source_url: "https://www.who.int/example",
  clinically_reviewed: false,
};

export function makeHealth(overrides: Partial<Health> = {}): Health {
  return {
    status: "ok",
    version: "0.1.0",
    corpus_chunks: 120,
    asr_providers: { whisper: true },
    tts_languages: { en: true, ha: true },
    problems: [],
    ...overrides,
  };
}

function metrics(overrides: Partial<Metrics> = {}): Metrics {
  return {
    cases: 45,
    status_accuracy: 0.96,
    retrieval_hit_at_5: 1,
    citation_validity_rate: 1,
    citation_validity_before_verifier: 0.96,
    faithfulness_mean: 4.6,
    fact_point_coverage: 0.95,
    emergency_escalation_recall: 1,
    model_only_escalation_recall: 0.88,
    false_alarm_rate: 0.03,
    refusal_accuracy: 1,
    latency_p50_ms: 1878,
    latency_p95_ms: 5686,
    stage_p50_ms: { safety_ms: 2, retrieval_ms: 30, generation_ms: 1500, verification_ms: 3 },
    stage_p95_ms: { safety_ms: 5, retrieval_ms: 60, generation_ms: 5000, verification_ms: 9 },
    cost_per_query_usd: 0.00097,
    cost_per_1k_queries_usd: 0.97,
    noisy_transcript_wer: 0.47,
    ...overrides,
  };
}

export function makeReport(overrides: Partial<EvalReport> = {}): EvalReport {
  const base: Omit<CaseOutcome, "id" | "slice" | "language" | "query"> = {
    status: "ANSWERED",
    triage_level: "ROUTINE",
    escalation_required: false,
    response_language: "en",
    detected_language: "en",
    search_query: null,
    summary: "Give zinc.",
    action_steps: ["Give zinc daily."],
    danger_signs_to_watch: [],
    retrieved_chunk_ids: ["who_chw_2011_p058_c001"],
    cited_chunk_ids: ["who_chw_2011_p058_c001"],
    red_flags: [],
    verification_events: [],
    draft_citation_count: 1,
    verified_citation_count: 1,
    model_flagged_emergency: null,
    status_ok: true,
    triage_ok: null,
    escalation_ok: null,
    retrieval_hit: true,
    faithfulness: 5,
    judge_reason: "Fully supported.",
    fact_points_covered: [true],
    total_ms: 1500,
    stage_ms: { safety_ms: 2 },
    cost_usd: 0.001,
  };
  return {
    schema_version: 1,
    run_id: "c0e7b62e647d",
    created_at: "2026-12-22T19:00:00Z",
    mode: "live",
    dataset: "clinical_eval_v1.jsonl",
    dataset_sha256: "abcdef0123456789",
    models: { generation: "openai/gpt-oss-120b" },
    metrics: metrics(),
    slices: {
      clean_en: metrics({ cases: 1, status_accuracy: 1 }),
      hausa_multilingual: metrics({ cases: 1, status_accuracy: 0.5 }),
    },
    gates: {
      emergency_escalation_recall: { value: 1, target: 1, passed: true },
      citation_validity_rate: { value: 0.9, target: 1, passed: false },
    },
    passed: false,
    complete: true,
    cases: [
      { ...base, id: "eval_001", slice: "clean_en", language: "en", query: "Zinc for 4 month old?" },
      {
        ...base,
        id: "eval_019",
        slice: "hausa_multilingual",
        language: "ha",
        query: "Na auna MUAC sai ya nuna ja.",
        status: "REFUSED_OUT_OF_SCOPE",
        status_ok: false,
        faithfulness: null,
      },
    ],
    ...overrides,
  };
}

function side(overrides: Partial<CaseSide> = {}): CaseSide {
  return {
    status: "ANSWERED",
    triage_level: "ROUTINE",
    faithfulness: 5,
    response_language: "en",
    summary: "Give zinc 1/2 tablet daily for 10 days.",
    action_steps: ["Give ORS after each loose stool."],
    danger_signs_to_watch: [],
    verification_events: [],
    verifier_drops: 0,
    judge_reason: "Fully supported.",
    ...overrides,
  };
}

export function makeComparison(overrides: Partial<ComparisonReport> = {}): ComparisonReport {
  const run = {
    run_id: "aaaa1111",
    label: "gpt-oss-120b",
    provider: "openai_compat",
    model: "openai/gpt-oss-120b",
    effort: "low",
    judge_model: "openai/gpt-oss-120b (reasoning high)",
    complete: true,
    passed: true,
    cases: 45,
  };
  return {
    schema_version: 1,
    created_at: "2026-12-25T10:00:00Z",
    dataset_sha256: "91eef42e02da7279",
    datasets_match: true,
    case_ids_match: true,
    baseline: run,
    candidate: { ...run, run_id: "bbbb2222", label: "Claude Sonnet 5.6", provider: "anthropic", model: "claude-sonnet-5-6" },
    overall: {
      emergency_escalation_recall: { baseline: 1, candidate: 1, delta: 0 },
      citation_validity_rate: { baseline: 1, candidate: 1, delta: 0 },
      citation_validity_before_verifier: { baseline: 0.96, candidate: 0.99, delta: 0.03 },
      faithfulness_mean: { baseline: 4.11, candidate: 4.5, delta: 0.39 },
      latency_p50_ms: { baseline: 1878, candidate: 5000, delta: 3122 },
      latency_p95_ms: { baseline: 5686, candidate: 12000, delta: 6314 },
      cost_per_1k_queries_usd: { baseline: 0.97, candidate: 30.5, delta: 29.53 },
      schema_enforcement_failures: { baseline: null, candidate: 1, delta: null },
    },
    slices: {
      clean_en: {
        faithfulness_mean: { baseline: 4.67, candidate: 4.8, delta: 0.13 },
        status_accuracy: { baseline: 1, candidate: 1, delta: 0 },
      },
      hausa_multilingual: {
        faithfulness_mean: { baseline: 3.89, candidate: 4.4, delta: 0.51 },
        status_accuracy: { baseline: 0.9, candidate: 1, delta: 0.1 },
      },
    },
    wins: 6,
    losses: 2,
    ties: 20,
    case_diffs: [
      {
        id: "eval_022",
        slice: "hausa_multilingual",
        language: "ha",
        query: "Yaro dan shekara daya yana zawo.",
        kinds: ["faithfulness"],
        winner: "candidate",
        baseline: side({ faithfulness: 1, response_language: "ha", summary: "ORS da zinc don zazzaɓi.", audit_faithfulness: 2 }),
        candidate: side({ faithfulness: 5, response_language: "ha", summary: "A ba shi ORS da zinc saboda zawo.", audit_faithfulness: 5 }),
      },
      {
        id: "eval_031",
        slice: "emergency_red_flag",
        language: "en",
        query: "A 9-month-old just had a convulsion.",
        kinds: ["status", "verifier_drops"],
        winner: "baseline",
        baseline: side({ triage_level: "EMERGENCY" }),
        candidate: side({ status: "REFUSED_INSUFFICIENT_EVIDENCE", triage_level: "EMERGENCY", faithfulness: null, verifier_drops: 2, verification_events: ["unsupported_number:8"] }),
      },
    ],
    judge_audit: {
      judge_model: "claude-opus-5-6",
      judge_effort: "medium",
      answers_rejudged: 3,
      exact_agreement: 0.67,
      within_one_point: 1,
      mean_absolute_difference: 0.33,
      cost_usd: 0.84,
    },
    ...overrides,
  };
}

type Handler = (init: RequestInit | undefined) => Response | Promise<Response>;

export function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

/**
 * Replace fetch with a router keyed by "METHOD /path". Unrouted calls fail like a
 * network error, so no test can reach a real server.
 */
export function mockFetch(routes: Record<string, Handler>) {
  const calls: { key: string; init: RequestInit | undefined }[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "http://localhost:3000");
    const path = url.origin === API ? url.pathname : `${url.origin === "http://localhost:3000" ? "" : url.origin}${url.pathname}`;
    const key = `${(init?.method ?? "GET").toUpperCase()} ${path}`;
    calls.push({ key, init });
    const handler = routes[key];
    if (!handler) throw new TypeError(`Failed to fetch (unrouted ${key})`);
    return handler(init);
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, calls };
}

export function bodyOf(init: RequestInit | undefined): unknown {
  return JSON.parse(String(init?.body));
}
