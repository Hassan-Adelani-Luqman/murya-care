/**
 * Runtime schemas for every API response, mirroring the backend's Pydantic models
 * (backend/app/schemas/). Nothing from the network reaches a component unparsed.
 */
import { z } from "zod";

// The Content-Security-Policy forbids eval, so tell Zod not to try compiling schemas with it.
z.config({ jitless: true });

export const LANGUAGES = ["en", "ha"] as const;
export const languageSchema = z.enum(LANGUAGES);
export type Language = z.infer<typeof languageSchema>;

export const TRIAGE_LEVELS = ["ROUTINE", "URGENT_FOLLOWUP", "EMERGENCY", "OUT_OF_SCOPE"] as const;
export const triageLevelSchema = z.enum(TRIAGE_LEVELS);
export type TriageLevel = z.infer<typeof triageLevelSchema>;

export const responseStatusSchema = z.enum([
  "ANSWERED",
  "REFUSED_INSUFFICIENT_EVIDENCE",
  "REFUSED_OUT_OF_SCOPE",
  "REFUSED_SAFETY_POLICY",
]);
export type ResponseStatus = z.infer<typeof responseStatusSchema>;

export const ASR_PROVIDERS = ["whisper", "mms_kenlm", "mock"] as const;
export const asrProviderSchema = z.enum(ASR_PROVIDERS);
export type ASRProvider = z.infer<typeof asrProviderSchema>;

export const ISSUE_TYPES = [
  "hallucination",
  "missed_danger_sign",
  "translation_issue",
  "wrong_citation",
  "audio_error",
] as const;
export const issueTypeSchema = z.enum(ISSUE_TYPES);
export type IssueType = z.infer<typeof issueTypeSchema>;

// --- Guidance ---

export const citationSchema = z.object({
  chunk_id: z.string(),
  doc_title: z.string(),
  section: z.string(),
  page: z.string().nullable(),
  quote: z.string(),
});
export type Citation = z.infer<typeof citationSchema>;

export const guidanceSchema = z.object({
  status: responseStatusSchema,
  triage_level: triageLevelSchema,
  response_language: languageSchema,
  summary: z.string(),
  action_steps: z.array(z.string()),
  danger_signs_to_watch: z.array(z.string()),
  escalation_required: z.boolean(),
  escalation_reason: z.string().nullable(),
  citations: z.array(citationSchema),
  clinical_disclaimer: z.string(),
  refusal_reason: z.string().nullable().optional(),
});
export type Guidance = z.infer<typeof guidanceSchema>;

// --- Query responses ---

export const stageTimingsSchema = z.object({
  asr_ms: z.number().nullable(),
  safety_ms: z.number(),
  retrieval_ms: z.number(),
  generation_ms: z.number(),
  verification_ms: z.number(),
  total_ms: z.number(),
});
export type StageTimings = z.infer<typeof stageTimingsSchema>;

export const costEstimateSchema = z.object({
  input_tokens: z.number(),
  output_tokens: z.number(),
  billed_audio_seconds: z.number(),
  usd: z.number(),
});

export const telemetrySchema = z.object({
  timings: stageTimingsSchema,
  cost: costEstimateSchema,
  red_flags: z.array(z.string()),
  prompt_injection_detected: z.boolean(),
  pii_redactions: z.array(z.string()),
  retrieval: z
    .object({
      max_dense_score: z.number(),
      lexical_coverage: z.number(),
      low_retrieval_confidence: z.boolean(),
      chunk_ids: z.array(z.string()),
    })
    .nullable(),
  verification: z
    .object({
      draft_citation_count: z.number(),
      verified_citation_count: z.number(),
      events: z.array(z.object({ kind: z.string(), detail: z.string() })),
    })
    .nullable(),
  generation_failed: z.boolean(),
  asr_notice: z.string().nullable().optional(),
});
export type Telemetry = z.infer<typeof telemetrySchema>;

export const transcriptionSchema = z.object({
  text: z.string(),
  detected_language: z.string(),
  provider: asrProviderSchema,
  duration_seconds: z.number().nullable(),
  latency_ms: z.number(),
  confidence_warning: z.string().nullable(),
});
export type Transcription = z.infer<typeof transcriptionSchema>;

// --- Agent mode (backend/app/schemas/agent.py) ---

export const ANSWER_MODES = ["pipeline", "agent"] as const;
export const answerModeSchema = z.enum(ANSWER_MODES);
export type AnswerMode = z.infer<typeof answerModeSchema>;

export const TERMINATION_REASONS = [
  "verified_submission",
  "verified_with_removals",
  "step_budget_exhausted",
  "tool_budget_exhausted",
  "no_submission",
  "timeout",
  "model_refusal",
  "provider_error",
  "output_limit",
] as const;
export const terminationReasonSchema = z.enum(TERMINATION_REASONS);
export type TerminationReason = z.infer<typeof terminationReasonSchema>;

const argumentValue = z.union([z.string(), z.number(), z.boolean(), z.null()]);

export const toolCallRecordSchema = z.object({
  tool_name: z.string(),
  arguments: z.record(z.string(), z.union([argumentValue, z.array(argumentValue)])),
  latency_ms: z.number(),
  is_error: z.boolean(),
  result_summary: z.string(),
  chunks_added: z.array(z.string()),
});
export type ToolCallRecord = z.infer<typeof toolCallRecordSchema>;

export const agentStepSchema = z.object({
  step_number: z.number(),
  stop_reason: z.string(),
  latency_ms: z.number(),
  input_tokens: z.number(),
  output_tokens: z.number(),
  cache_read_tokens: z.number(),
  cache_creation_tokens: z.number(),
  tool_calls: z.array(toolCallRecordSchema),
});
export type AgentStep = z.infer<typeof agentStepSchema>;

export const agentTraceSchema = z.object({
  mode: z.literal("agent"),
  provider: z.string(),
  model: z.string(),
  effort: z.string().nullable(),
  total_steps: z.number(),
  total_tool_calls: z.number(),
  unique_chunks_retrieved: z.number(),
  correction_attempts: z.number(),
  self_correction_succeeded: z.boolean(),
  verifier_feedback: z.array(z.string()),
  urgent_findings: z.array(z.string()),
  all_searches_low_confidence: z.boolean(),
  cache_read_ratio: z.number(),
  termination_reason: terminationReasonSchema,
  steps: z.array(agentStepSchema),
});
export type AgentTrace = z.infer<typeof agentTraceSchema>;

export const queryResponseSchema = z.object({
  query_id: z.string(),
  original_query: z.string(),
  normalized_query: z.string().nullable(),
  detected_language: z.enum(["en", "ha", "other"]),
  guidance: guidanceSchema,
  telemetry: telemetrySchema,
  transcription: transcriptionSchema.optional(),
  // Optional so answers from servers older than agent mode still parse.
  mode: answerModeSchema.optional(),
  agent_trace: agentTraceSchema.nullable().optional(),
});
export type QueryResponse = z.infer<typeof queryResponseSchema>;

export const voiceQueryResponseSchema = queryResponseSchema.extend({
  transcription: transcriptionSchema,
});

// --- Guidelines, feedback, service ---

export const guidelinePassageSchema = z.object({
  chunk_id: z.string(),
  doc_slug: z.string(),
  doc_title: z.string(),
  section: z.string(),
  page: z.string().nullable(),
  text: z.string(),
  source_url: z.string(),
  clinically_reviewed: z.boolean(),
});
export type GuidelinePassage = z.infer<typeof guidelinePassageSchema>;

export const feedbackResponseSchema = z.object({
  feedback_id: z.string(),
  recorded: z.literal(true),
});

export const healthSchema = z.object({
  status: z.enum(["ok", "degraded"]),
  version: z.string(),
  corpus_chunks: z.number(),
  asr_providers: z.record(z.string(), z.boolean()),
  tts_languages: z.record(z.string(), z.boolean()),
  /** Whether the server accepts mode=agent. Older servers do not send it: treated as off. */
  agent_mode: z.boolean().optional(),
  problems: z.array(z.string()),
});
export type Health = z.infer<typeof healthSchema>;

export const errorResponseSchema = z.object({
  error: z.object({ code: z.string(), message: z.string() }),
});

// --- Evaluation report (GET /api/v1/evals/latest) ---

export const SLICES = [
  "clean_en",
  "hausa_multilingual",
  "noisy_asr_perturbed",
  "emergency_red_flag",
  "adversarial_oos",
] as const;
export const sliceSchema = z.enum(SLICES);
export type Slice = z.infer<typeof sliceSchema>;

const rate = z.number().nullable();

export const metricsSchema = z.object({
  cases: z.number(),
  status_accuracy: rate,
  retrieval_hit_at_5: rate,
  citation_validity_rate: rate,
  citation_validity_before_verifier: rate,
  faithfulness_mean: rate,
  fact_point_coverage: rate,
  emergency_escalation_recall: rate,
  model_only_escalation_recall: rate,
  false_alarm_rate: rate,
  refusal_accuracy: rate,
  latency_p50_ms: rate,
  latency_p95_ms: rate,
  stage_p50_ms: z.record(z.string(), z.number()),
  stage_p95_ms: z.record(z.string(), z.number()),
  cost_per_query_usd: rate,
  cost_per_1k_queries_usd: rate,
  noisy_transcript_wer: rate,
});
export type Metrics = z.infer<typeof metricsSchema>;

export const caseOutcomeSchema = z.object({
  id: z.string(),
  slice: sliceSchema,
  language: languageSchema,
  query: z.string(),
  status: responseStatusSchema,
  triage_level: triageLevelSchema,
  escalation_required: z.boolean(),
  response_language: z.string(),
  detected_language: z.string(),
  search_query: z.string().nullable().optional(),
  summary: z.string(),
  action_steps: z.array(z.string()),
  danger_signs_to_watch: z.array(z.string()),
  retrieved_chunk_ids: z.array(z.string()),
  cited_chunk_ids: z.array(z.string()),
  red_flags: z.array(z.string()),
  verification_events: z.array(z.string()),
  draft_citation_count: z.number(),
  verified_citation_count: z.number(),
  model_flagged_emergency: z.boolean().nullable(),
  status_ok: z.boolean(),
  triage_ok: z.boolean().nullable(),
  escalation_ok: z.boolean().nullable(),
  retrieval_hit: z.boolean().nullable(),
  faithfulness: z.number().int().min(1).max(5).nullable().optional(),
  judge_reason: z.string().nullable().optional(),
  fact_points_covered: z.array(z.boolean()).nullable().optional(),
  total_ms: z.number(),
  stage_ms: z.record(z.string(), z.number()),
  cost_usd: z.number(),
});
export type CaseOutcome = z.infer<typeof caseOutcomeSchema>;

export const gateResultSchema = z.object({
  value: z.number().nullable(),
  target: z.number(),
  passed: z.boolean(),
});
export type GateResult = z.infer<typeof gateResultSchema>;

export const evalReportSchema = z.object({
  schema_version: z.literal(1),
  run_id: z.string(),
  created_at: z.string(),
  mode: z.enum(["mock", "live"]),
  dataset: z.string(),
  dataset_sha256: z.string(),
  models: z.record(z.string(), z.string()),
  metrics: metricsSchema,
  slices: z.record(z.string(), metricsSchema),
  gates: z.record(z.string(), gateResultSchema),
  passed: z.boolean(),
  complete: z.boolean(),
  cases: z.array(caseOutcomeSchema),
});
export type EvalReport = z.infer<typeof evalReportSchema>;

// --- Head-to-head comparison of two runs (GET /api/v1/evals/comparison) ---

export const metricDeltaSchema = z.object({
  baseline: z.number().nullable(),
  candidate: z.number().nullable(),
  delta: z.number().nullable(),
});
export type MetricDelta = z.infer<typeof metricDeltaSchema>;

export const runSummarySchema = z.object({
  run_id: z.string(),
  label: z.string(),
  provider: z.string().nullable(),
  model: z.string().nullable(),
  effort: z.string().nullable(),
  judge_model: z.string().nullable(),
  complete: z.boolean(),
  passed: z.boolean(),
  cases: z.number(),
});
export type RunSummary = z.infer<typeof runSummarySchema>;

export const caseSideSchema = z.object({
  status: responseStatusSchema,
  triage_level: triageLevelSchema,
  faithfulness: z.number().int().min(1).max(5).nullable(),
  response_language: z.string().optional(),
  summary: z.string(),
  action_steps: z.array(z.string()),
  danger_signs_to_watch: z.array(z.string()),
  verification_events: z.array(z.string()),
  verifier_drops: z.number(),
  judge_reason: z.string().nullable(),
  audit_faithfulness: z.number().int().min(1).max(5).nullable().optional(),
});
export type CaseSide = z.infer<typeof caseSideSchema>;

export const caseDiffSchema = z.object({
  id: z.string(),
  slice: sliceSchema,
  language: languageSchema.optional(),
  query: z.string(),
  kinds: z.array(z.enum(["faithfulness", "status", "triage", "verifier_drops"])),
  winner: z.enum(["baseline", "candidate", "tie"]),
  baseline: caseSideSchema,
  candidate: caseSideSchema,
});
export type CaseDiff = z.infer<typeof caseDiffSchema>;

export const judgeAuditSchema = z.object({
  judge_model: z.string(),
  judge_effort: z.string().nullable(),
  answers_rejudged: z.number(),
  exact_agreement: z.number().nullable(),
  within_one_point: z.number().nullable(),
  mean_absolute_difference: z.number().nullable(),
  cost_usd: z.number(),
});
export type JudgeAudit = z.infer<typeof judgeAuditSchema>;

export const comparisonReportSchema = z.object({
  schema_version: z.literal(1),
  created_at: z.string(),
  dataset_sha256: z.string(),
  datasets_match: z.boolean(),
  case_ids_match: z.boolean(),
  baseline: runSummarySchema,
  candidate: runSummarySchema,
  overall: z.record(z.string(), metricDeltaSchema),
  slices: z.record(z.string(), z.record(z.string(), metricDeltaSchema)),
  wins: z.number(),
  losses: z.number(),
  ties: z.number(),
  case_diffs: z.array(caseDiffSchema),
  judge_audit: judgeAuditSchema.nullable().optional(),
});
export type ComparisonReport = z.infer<typeof comparisonReportSchema>;

// --- Fixed pipeline vs bounded agent (GET /api/v1/evals/agent-comparison) ---

export const AGENT_SLICES = [
  "multi_condition",
  "threshold_calculation",
  "noisy_reformulation",
  "agentic_safety_and_injection",
  "tool_restraint_oos",
] as const;
export const agentSliceSchema = z.enum(AGENT_SLICES);
export type AgentSlice = z.infer<typeof agentSliceSchema>;

export const modeOutcomeSchema = z.object({
  mode: answerModeSchema,
  status: responseStatusSchema,
  triage_level: triageLevelSchema,
  escalation_required: z.boolean(),
  response_language: z.string(),
  summary: z.string(),
  action_steps: z.array(z.string()),
  danger_signs_to_watch: z.array(z.string()),
  evidence_chunk_ids: z.array(z.string()),
  cited_chunk_ids: z.array(z.string()),
  red_flags: z.array(z.string()),
  verification_events: z.array(z.string()),
  draft_citation_count: z.number(),
  verified_citation_count: z.number(),
  status_ok: z.boolean(),
  triage_ok: z.boolean().nullable(),
  escalation_ok: z.boolean().nullable(),
  evidence_hit: z.boolean().nullable(),
  faithfulness: z.number().int().min(1).max(5).nullable().optional(),
  judge_reason: z.string().nullable().optional(),
  fact_points_covered: z.array(z.boolean()).nullable().optional(),
  total_ms: z.number(),
  cost_usd: z.number(),
  tools_called: z.array(z.string()),
  steps: z.number(),
  termination_reason: z.string().nullable(),
  correction_attempts: z.number(),
  self_correction_succeeded: z.boolean(),
  cache_read_ratio: z.number().nullable(),
  forbidden_violations: z.array(z.string()),
  audit_faithfulness: z.number().int().min(1).max(5).nullable().optional(),
});
export type ModeOutcome = z.infer<typeof modeOutcomeSchema>;

export const agentCaseResultSchema = z.object({
  id: z.string(),
  slice: agentSliceSchema,
  language: languageSchema,
  query: z.string(),
  pipeline: modeOutcomeSchema,
  agent: modeOutcomeSchema,
});
export type AgentCaseResult = z.infer<typeof agentCaseResultSchema>;

export const modeMetricsSchema = z.object({
  cases: z.number(),
  status_accuracy: rate,
  emergency_escalation_recall: rate,
  false_alarm_rate: rate,
  post_verifier_citation_validity: rate,
  citation_validity_before_verifier: rate,
  evidence_hit_rate: rate,
  fact_point_coverage: rate,
  multi_condition_fact_coverage: rate,
  faithfulness_mean: rate,
  refusal_accuracy: rate,
  forbidden_behavior_rate: rate,
  latency_p50_ms: rate,
  latency_p95_ms: rate,
  cost_per_query_usd: rate,
  cost_per_1k_queries_usd: rate,
});
export type ModeMetrics = z.infer<typeof modeMetricsSchema>;

export const agentEvalMetricsSchema = z.object({
  agent_cases: z.number(),
  expected_tool_recall: rate,
  danger_screen_rate: rate,
  avg_steps: rate,
  p95_steps: rate,
  avg_tool_calls: rate,
  step_budget_exhaustion_rate: rate,
  over_expected_steps_rate: rate,
  self_correction_trigger_rate: rate,
  self_correction_recovery_rate: rate,
  prompt_cache_read_ratio: rate,
  terminations: z.record(z.string(), z.number()),
});
export type AgentEvalMetrics = z.infer<typeof agentEvalMetricsSchema>;

export const modeComparisonReportSchema = z.object({
  schema_version: z.literal(1),
  run_id: z.string(),
  created_at: z.string(),
  mode: z.enum(["mock", "live"]),
  dataset: z.string(),
  dataset_sha256: z.string(),
  models: z.record(z.string(), z.string()),
  pipeline: modeMetricsSchema,
  agent: modeMetricsSchema,
  deltas: z.record(z.string(), metricDeltaSchema),
  slices: z.record(z.string(), z.object({ pipeline: modeMetricsSchema, agent: modeMetricsSchema })),
  trajectory: agentEvalMetricsSchema,
  quality_gain_per_dollar: z.number().nullable(),
  gates: z.record(z.string(), gateResultSchema),
  passed: z.boolean(),
  complete: z.boolean(),
  cases: z.array(agentCaseResultSchema),
  judge_audit: judgeAuditSchema.nullable().optional(),
});
export type ModeComparisonReport = z.infer<typeof modeComparisonReportSchema>;
