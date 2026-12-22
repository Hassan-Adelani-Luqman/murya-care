"use client";

import { BookOpen, ChevronDown, Info, TriangleAlert } from "lucide-react";
import { FeedbackBar } from "@/components/FeedbackBar";
import { ListenButton } from "@/components/ListenButton";
import { TriageBanner } from "@/components/TriageBanner";
import {
  STATUS_LABELS,
  groupCitations,
  formatMs,
  formatUsd,
  spokenSummary,
  type Source,
} from "@/lib/guidance";
import type { QueryResponse } from "@/lib/schemas";

interface GuidanceCardProps {
  response: QueryResponse;
  /** Whether the server can speak the answer's language, from /health. */
  speechAvailable: boolean;
  onOpenSource: (source: Source) => void;
}

/** The structured answer: triage, summary, steps, danger signs, sources, audio, feedback. */
export function GuidanceCard({ response, speechAvailable, onOpenSource }: GuidanceCardProps) {
  const { guidance, telemetry, transcription } = response;
  const language = guidance.response_language;
  const answered = guidance.status === "ANSWERED";
  const sources = groupCitations(guidance.citations);

  return (
    <article
      aria-labelledby="guidance-heading"
      className="flex flex-col gap-5 rounded-xl border border-border bg-surface p-4 sm:p-6"
    >
      <h2 id="guidance-heading" className="sr-only">
        Guidance
      </h2>

      <TriageBanner
        level={guidance.triage_level}
        escalationRequired={guidance.escalation_required}
        escalationReason={guidance.escalation_reason}
        language={language}
      />

      {transcription && (
        <section aria-label="What MuryaCare heard" className="rounded-md bg-accent-soft p-3 text-sm">
          <p>
            <span className="font-semibold">We heard: </span>
            <q lang={transcription.detected_language === "ha" ? "ha" : undefined}>
              {transcription.text || "(nothing)"}
            </q>
          </p>
          {transcription.confidence_warning && (
            <p className="mt-1 flex items-start gap-1 text-urgent-fg">
              <TriangleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
              {transcription.confidence_warning}
            </p>
          )}
        </section>
      )}
      {telemetry.asr_notice && (
        <p className="flex items-start gap-2 text-sm text-urgent-fg">
          <Info aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
          {telemetry.asr_notice}
        </p>
      )}

      {!answered && (
        <p className="text-sm font-semibold uppercase tracking-wide text-muted">
          {telemetry.generation_failed
            ? "Not answered: the answer service is unavailable. Try again shortly."
            : STATUS_LABELS[guidance.status]}
        </p>
      )}

      <section aria-labelledby="summary-heading">
        <h3 id="summary-heading" className="text-sm font-semibold uppercase text-muted">
          {answered ? "Answer" : "Why there is no answer"}
        </h3>
        <p className="mt-1 text-lg leading-relaxed" lang={language}>
          {guidance.summary}
        </p>
        {guidance.refusal_reason && guidance.refusal_reason !== guidance.summary && (
          <p className="mt-1 text-muted" lang={language}>
            {guidance.refusal_reason}
          </p>
        )}
      </section>

      {guidance.action_steps.length > 0 && (
        <section aria-labelledby="steps-heading">
          <h3 id="steps-heading" className="text-sm font-semibold uppercase text-muted">
            Action steps
          </h3>
          <ol className="mt-2 flex list-decimal flex-col gap-2 pl-6" lang={language}>
            {guidance.action_steps.map((step, index) => (
              <li key={index} className="leading-relaxed">
                {step}
              </li>
            ))}
          </ol>
        </section>
      )}

      {guidance.danger_signs_to_watch.length > 0 && (
        <section aria-labelledby="danger-heading">
          <h3
            id="danger-heading"
            className="flex items-center gap-1 text-sm font-semibold uppercase text-emergency-fg"
          >
            <TriangleAlert aria-hidden="true" className="size-4" />
            Danger signs: refer at once if you see
          </h3>
          <ul className="mt-2 flex list-disc flex-col gap-1 pl-6" lang={language}>
            {guidance.danger_signs_to_watch.map((sign, index) => (
              <li key={index}>{sign}</li>
            ))}
          </ul>
        </section>
      )}

      {sources.length > 0 && (
        <section aria-labelledby="sources-heading">
          <h3 id="sources-heading" className="text-sm font-semibold uppercase text-muted">
            Verified sources
          </h3>
          <ul className="mt-2 flex flex-wrap gap-2">
            {sources.map((source) => (
              <li key={source.chunk_id}>
                <button
                  type="button"
                  onClick={() => onOpenSource(source)}
                  aria-haspopup="dialog"
                  aria-label={`Source: ${source.doc_title}, ${source.section}${
                    source.page ? `, page ${source.page}` : ""
                  }`}
                  className="inline-flex min-h-11 items-center gap-1 rounded-full border border-accent bg-accent-soft px-3 text-sm font-semibold text-accent hover:underline"
                >
                  <BookOpen aria-hidden="true" className="size-4" />
                  {source.label}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      <ListenButton
        text={spokenSummary(guidance)}
        language={language}
        available={speechAvailable}
      />

      <details className="group rounded-md border border-border">
        <summary className="flex min-h-11 cursor-pointer list-none items-center justify-between gap-2 px-3 text-sm font-medium">
          <span>
            Latency {formatMs(telemetry.timings.total_ms)} · Cost {formatUsd(telemetry.cost.usd)}
          </span>
          <ChevronDown
            aria-hidden="true"
            className="size-4 motion-safe:transition-transform group-open:rotate-180"
          />
        </summary>
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 border-t border-border p-3 text-sm sm:grid-cols-3">
          {telemetry.timings.asr_ms !== null && <Stat label="Speech to text" value={formatMs(telemetry.timings.asr_ms)} />}
          <Stat label="Safety checks" value={formatMs(telemetry.timings.safety_ms)} />
          <Stat label="Retrieval" value={formatMs(telemetry.timings.retrieval_ms)} />
          <Stat label="Generation" value={formatMs(telemetry.timings.generation_ms)} />
          <Stat label="Verification" value={formatMs(telemetry.timings.verification_ms)} />
          <Stat
            label="Tokens in / out"
            value={`${telemetry.cost.input_tokens} / ${telemetry.cost.output_tokens}`}
          />
          {telemetry.verification && (
            <Stat
              label="Citations verified"
              value={`${telemetry.verification.verified_citation_count} of ${telemetry.verification.draft_citation_count}`}
            />
          )}
        </dl>
        <p className="border-t border-border px-3 py-2 text-xs text-muted">
          Cost is an estimate at paid list prices; the demo runs on a free tier.
        </p>
      </details>

      <FeedbackBar queryId={response.query_id} />

      <p className="border-t border-border pt-3 text-sm text-muted" lang={language}>
        {guidance.clinical_disclaimer}
      </p>
    </article>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-muted">{label}</dt>
      <dd className="font-medium tabular-nums">{value}</dd>
    </div>
  );
}
