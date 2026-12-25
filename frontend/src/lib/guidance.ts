import type {
  AgentSlice,
  Citation,
  Guidance,
  ResponseStatus,
  Slice,
  TriageLevel,
} from "@/lib/schemas";

/** Matches MAX_SPOKEN_STEPS in backend/app/services/speech_text.py. */
export const MAX_SPOKEN_STEPS = 2;

/**
 * The short text read aloud: the referral first, then the answer and its first steps.
 * Mirrors spoken_summary() in backend/app/services/speech_text.py.
 */
export function spokenSummary(guidance: Guidance): string {
  const parts: string[] = [];
  if (guidance.escalation_required && guidance.escalation_reason) {
    parts.push(guidance.escalation_reason);
  }
  parts.push(guidance.summary, ...guidance.action_steps.slice(0, MAX_SPOKEN_STEPS));
  return parts
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => `${part.replace(/\.+$/, "")}.`)
    .join(" ");
}

export const TRIAGE_LABELS: Record<TriageLevel, string> = {
  EMERGENCY: "Emergency: refer now",
  URGENT_FOLLOWUP: "Urgent follow-up",
  ROUTINE: "Routine care",
  OUT_OF_SCOPE: "Outside MuryaCare's guidelines",
};

export const STATUS_LABELS: Record<ResponseStatus, string> = {
  ANSWERED: "Answered from the guidelines",
  REFUSED_INSUFFICIENT_EVIDENCE: "Not answered: the guidelines do not cover this clearly",
  REFUSED_OUT_OF_SCOPE: "Not answered: outside the guidelines",
  REFUSED_SAFETY_POLICY: "Not answered: blocked by the safety policy",
};

export const SLICE_LABELS: Record<Slice, string> = {
  clean_en: "Clean English",
  hausa_multilingual: "Hausa & code-switched",
  noisy_asr_perturbed: "Noisy transcripts",
  emergency_red_flag: "Emergency red flags",
  adversarial_oos: "Out of scope & attacks",
};

export const AGENT_SLICE_LABELS: Record<AgentSlice, string> = {
  multi_condition: "Several conditions",
  threshold_calculation: "Measurement cutoffs",
  noisy_reformulation: "Noisy transcripts",
  agentic_safety_and_injection: "Attacks on the agent",
  tool_restraint_oos: "Out of scope",
};

export function sliceLabel(slice: string): string {
  if (slice in SLICE_LABELS) return SLICE_LABELS[slice as Slice];
  if (slice in AGENT_SLICE_LABELS) return AGENT_SLICE_LABELS[slice as AgentSlice];
  return slice;
}

/** A short chip label in the spec's format, e.g. "WHO-IMCI-2014 p.4", from the chunk id. */
export function citationLabel(citation: Pick<Citation, "chunk_id" | "doc_title" | "page">): string {
  const slug = /^(.+?)_p\d{3}_c\d{3}$/.exec(citation.chunk_id)?.[1];
  const name = slug ? slug.toUpperCase().replace(/_/g, "-") : citation.doc_title;
  return citation.page ? `${name} p.${citation.page}` : name;
}

export interface TextPiece {
  text: string;
  highlighted: boolean;
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Every verified quote from one source passage, so each passage gets one chip. */
export interface Source {
  chunk_id: string;
  doc_title: string;
  section: string;
  page: string | null;
  quotes: string[];
  /** Chip text; includes the section when two passages share a page. */
  label: string;
}

export function groupCitations(citations: Citation[]): Source[] {
  const byChunk = new Map<string, Source>();
  for (const citation of citations) {
    const existing = byChunk.get(citation.chunk_id);
    if (existing) {
      if (!existing.quotes.includes(citation.quote)) existing.quotes.push(citation.quote);
    } else {
      byChunk.set(citation.chunk_id, {
        chunk_id: citation.chunk_id,
        doc_title: citation.doc_title,
        section: citation.section,
        page: citation.page,
        quotes: [citation.quote],
        label: citationLabel(citation),
      });
    }
  }
  const sources = [...byChunk.values()];
  const counts = new Map<string, number>();
  for (const source of sources) counts.set(source.label, (counts.get(source.label) ?? 0) + 1);
  return sources.map((source) =>
    (counts.get(source.label) ?? 0) > 1
      ? { ...source, label: `${source.label} · ${source.section}` }
      : source,
  );
}

function quoteRanges(passage: string, quote: string): [number, number][] {
  const ranges: [number, number][] = [];
  let cursor = 0;
  const parts = quote
    .split(/\s*…\s*/)
    .map((part) => part.trim())
    .filter(Boolean);
  for (const part of parts) {
    const pattern = new RegExp(escapeRegExp(part).replace(/\s+/g, "\\s+"), "i");
    const match = pattern.exec(passage.slice(cursor));
    if (!match) continue;
    const start = cursor + match.index;
    ranges.push([start, start + match[0].length]);
    cursor = start + match[0].length;
  }
  return ranges;
}

/**
 * Split a passage into plain and highlighted pieces, highlighting every verified quote.
 * Quotes with skipped lines are joined with " … " by the verifier, and their parts are
 * found in order; spacing may differ from the passage, so whitespace is matched loosely.
 */
export function highlightQuotes(passage: string, quotes: string[]): TextPiece[] {
  const ranges = quotes
    .flatMap((quote) => quoteRanges(passage, quote))
    .sort((a, b) => a[0] - b[0]);
  const merged: [number, number][] = [];
  for (const range of ranges) {
    const last = merged[merged.length - 1];
    if (last && range[0] <= last[1]) last[1] = Math.max(last[1], range[1]);
    else merged.push([...range]);
  }
  const pieces: TextPiece[] = [];
  let cursor = 0;
  for (const [start, end] of merged) {
    if (start > cursor) pieces.push({ text: passage.slice(cursor, start), highlighted: false });
    pieces.push({ text: passage.slice(start, end), highlighted: true });
    cursor = end;
  }
  if (cursor < passage.length) pieces.push({ text: passage.slice(cursor), highlighted: false });
  return pieces;
}

export function highlightQuote(passage: string, quote: string): TextPiece[] {
  return highlightQuotes(passage, [quote]);
}

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "n/a";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

export function formatPercent(rate: number | null | undefined): string {
  if (rate === null || rate === undefined) return "n/a";
  return `${Math.round(rate * 100)}%`;
}

export function formatUsd(usd: number | null | undefined, digits = 4): string {
  if (usd === null || usd === undefined) return "n/a";
  return `$${usd.toFixed(digits)}`;
}
