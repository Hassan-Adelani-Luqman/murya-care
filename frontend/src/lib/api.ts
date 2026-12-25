/**
 * Typed client for the MuryaCare API. Every response is checked against a Zod schema,
 * and every failure becomes an ApiError whose message is safe to show to the user.
 */
import { z } from "zod";
import {
  comparisonReportSchema,
  errorResponseSchema,
  evalReportSchema,
  feedbackResponseSchema,
  guidelinePassageSchema,
  healthSchema,
  modeComparisonReportSchema,
  queryResponseSchema,
  voiceQueryResponseSchema,
  type AnswerMode,
  type ComparisonReport,
  type EvalReport,
  type GuidelinePassage,
  type Health,
  type IssueType,
  type Language,
  type ModeComparisonReport,
  type QueryResponse,
} from "@/lib/schemas";

/** The API origin and path, without stray whitespace or trailing slashes. */
export function normalizeBaseUrl(raw: string | undefined): string {
  return (raw ?? "http://localhost:8000").trim().replace(/\/+$/, "");
}

// A space pasted into the hosting dashboard would otherwise end up inside every request URL,
// and the Content Security Policy (built from the trimmed origin) would block them all.
export const API_BASE_URL = normalizeBaseUrl(process.env.NEXT_PUBLIC_API_URL);

/** Bundled copy of evals/reports/latest_report.json, used when the API is asleep. */
export const FALLBACK_REPORT_PATH = "/fallback_report.json";
/** Bundled copy of evals/reports/comparison_report.json, when one has been committed. */
export const FALLBACK_COMPARISON_PATH = "/fallback_comparison.json";
/** Bundled copy of evals/reports/agent_comparison_report.json, when one has been committed. */
export const FALLBACK_AGENT_COMPARISON_PATH = "/fallback_agent_comparison.json";

export const MAX_QUESTION_CHARS = 1000;
export const MAX_FEEDBACK_COMMENT_CHARS = 500;
export const MAX_AUDIO_BYTES = 10 * 1024 * 1024;

// Model calls can wait out a rate limit, and the first Hausa voice load takes ~20 s.
const TIMEOUTS_MS = { read: 15_000, query: 90_000, speech: 60_000 } as const;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly status: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

const NETWORK_MESSAGE =
  "Cannot reach the MuryaCare server. Check your connection, or try again in a minute: the demo server sleeps when idle.";

async function send(path: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "TimeoutError") {
      throw new ApiError("The server took too long to answer. Please try again.", "timeout");
    }
    throw new ApiError(NETWORK_MESSAGE, "network_error");
  }
  if (!response.ok) {
    throw await toApiError(response);
  }
  return response;
}

async function toApiError(response: Response): Promise<ApiError> {
  const body: unknown = await response.json().catch(() => null);
  const parsed = errorResponseSchema.safeParse(body);
  if (parsed.success) {
    return new ApiError(parsed.data.error.message, parsed.data.error.code, response.status);
  }
  return new ApiError(
    `The server returned an error (${response.status}). Please try again.`,
    "http_error",
    response.status,
  );
}

async function parseJson<T>(response: Response, schema: z.ZodType<T>): Promise<T> {
  const body: unknown = await response.json().catch(() => null);
  const parsed = schema.safeParse(body);
  if (!parsed.success) {
    throw new ApiError(
      "The server sent an answer this page cannot read. Please reload the page.",
      "invalid_response",
      response.status,
    );
  }
  return parsed.data;
}

function jsonPost(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export async function getHealth(): Promise<Health> {
  const response = await send("/api/v1/health", { method: "GET" }, TIMEOUTS_MS.read);
  return parseJson(response, healthSchema);
}

// "mode" is sent only for agent mode, so the standard mode keeps working against a server
// older than agent mode, which rejects fields it does not know.
export async function queryText(
  query: string,
  languageHint?: Language,
  mode: AnswerMode = "pipeline",
): Promise<QueryResponse> {
  const body = { query, language_hint: languageHint ?? null, ...(mode === "agent" ? { mode } : {}) };
  const response = await send("/api/v1/query/text", jsonPost(body), TIMEOUTS_MS.query);
  return parseJson(response, queryResponseSchema);
}

export async function queryVoice(
  audio: Blob,
  languageHint?: Language,
  mode: AnswerMode = "pipeline",
): Promise<QueryResponse> {
  const form = new FormData();
  form.append("audio", audio, `recording.${audioExtension(audio.type)}`);
  if (languageHint) {
    form.append("language_hint", languageHint);
  }
  if (mode === "agent") {
    form.append("mode", mode);
  }
  // No Content-Type header: the browser adds the multipart boundary itself.
  const response = await send(
    "/api/v1/query/voice",
    { method: "POST", body: form },
    TIMEOUTS_MS.query,
  );
  return parseJson(response, voiceQueryResponseSchema);
}

export function audioExtension(mimeType: string): string {
  const base = mimeType.split(";")[0].trim().toLowerCase();
  if (base.endsWith("mp4") || base.endsWith("m4a")) return "mp4";
  if (base.endsWith("ogg")) return "ogg";
  if (base.endsWith("wav")) return "wav";
  if (base.endsWith("mpeg")) return "mp3";
  return "webm";
}

export interface SpeechAudio {
  audio: Blob;
  notice: string | null;
  attribution: string | null;
}

export async function synthesizeSpeech(text: string, language: Language): Promise<SpeechAudio> {
  const response = await send("/api/v1/tts", jsonPost({ text, language }), TIMEOUTS_MS.speech);
  const audio = await response.blob();
  if (!audio.type.startsWith("audio/")) {
    throw new ApiError("The server did not send audio.", "invalid_response", response.status);
  }
  return {
    audio,
    notice: response.headers.get("X-Audio-Notice"),
    attribution: response.headers.get("X-Audio-Attribution"),
  };
}

export async function getPassage(chunkId: string): Promise<GuidelinePassage> {
  const response = await send(
    `/api/v1/guidelines/${encodeURIComponent(chunkId)}`,
    { method: "GET" },
    TIMEOUTS_MS.read,
  );
  return parseJson(response, guidelinePassageSchema);
}

export interface FeedbackInput {
  queryId: string;
  helpful: boolean;
  issueType?: IssueType;
  comment?: string;
}

export async function submitFeedback(input: FeedbackInput): Promise<string> {
  const response = await send(
    "/api/v1/feedback",
    jsonPost({
      query_id: input.queryId,
      helpful: input.helpful,
      issue_type: input.issueType ?? null,
      comment: input.comment?.trim() ? input.comment.trim() : null,
    }),
    TIMEOUTS_MS.read,
  );
  const body = await parseJson(response, feedbackResponseSchema);
  return body.feedback_id;
}

export interface LoadedReport {
  report: EvalReport;
  source: "api" | "bundled";
}

/** The latest benchmark from the API, or the copy bundled at build time if the API is down. */
export async function getLatestReport(): Promise<LoadedReport> {
  try {
    const response = await send("/api/v1/evals/latest", { method: "GET" }, TIMEOUTS_MS.read);
    return { report: await parseJson(response, evalReportSchema), source: "api" };
  } catch (apiError) {
    try {
      const response = await fetch(FALLBACK_REPORT_PATH, {
        signal: AbortSignal.timeout(TIMEOUTS_MS.read),
      });
      if (!response.ok) throw apiError;
      return { report: await parseJson(response, evalReportSchema), source: "bundled" };
    } catch {
      throw apiError;
    }
  }
}

export interface LoadedComparison {
  report: ComparisonReport;
  source: "api" | "bundled";
}

/**
 * The model comparison from the API, else the bundled copy, else null. It never throws:
 * no comparison simply means the comparison tab is not shown.
 */
export async function fetchEvalComparison(): Promise<LoadedComparison | null> {
  try {
    const response = await send("/api/v1/evals/comparison", { method: "GET" }, TIMEOUTS_MS.read);
    return { report: await parseJson(response, comparisonReportSchema), source: "api" };
  } catch {
    try {
      const response = await fetch(FALLBACK_COMPARISON_PATH, {
        signal: AbortSignal.timeout(TIMEOUTS_MS.read),
      });
      if (!response.ok) return null;
      return { report: await parseJson(response, comparisonReportSchema), source: "bundled" };
    } catch {
      return null;
    }
  }
}

export interface LoadedAgentComparison {
  report: ModeComparisonReport;
  source: "api" | "bundled";
}

/**
 * The pipeline vs agent comparison from the API, else the bundled copy, else null. It never
 * throws: no comparison simply means its tab is not shown.
 */
export async function fetchAgentComparison(): Promise<LoadedAgentComparison | null> {
  try {
    const response = await send(
      "/api/v1/evals/agent-comparison",
      { method: "GET" },
      TIMEOUTS_MS.read,
    );
    return { report: await parseJson(response, modeComparisonReportSchema), source: "api" };
  } catch {
    try {
      const response = await fetch(FALLBACK_AGENT_COMPARISON_PATH, {
        signal: AbortSignal.timeout(TIMEOUTS_MS.read),
      });
      if (!response.ok) return null;
      return {
        report: await parseJson(response, modeComparisonReportSchema),
        source: "bundled",
      };
    } catch {
      return null;
    }
  }
}
