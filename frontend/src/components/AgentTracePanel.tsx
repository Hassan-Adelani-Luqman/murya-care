"use client";

import { ChevronDown, CircleAlert, CircleCheck, Wrench } from "lucide-react";
import { useId, useState } from "react";
import { formatMs, formatPercent, formatUsd } from "@/lib/guidance";
import type { AgentStep, AgentTrace, TerminationReason, ToolCallRecord } from "@/lib/schemas";

export const TOOL_LABELS: Record<string, string> = {
  screen_danger_signs: "Danger-sign screen",
  search_who_guidelines: "Guideline search",
  get_guideline_passage: "Read a passage",
  check_clinical_thresholds: "Measurement check",
  submit_clinical_guidance: "Submit for verification",
};

export const TERMINATION_LABELS: Record<TerminationReason, string> = {
  verified_submission: "Answer passed the verifier",
  verified_with_removals: "Answer kept only what the verifier passed",
  step_budget_exhausted: "Stopped at the turn limit",
  tool_budget_exhausted: "Stopped at the tool-call limit",
  no_submission: "Stopped: no answer was submitted",
  timeout: "Stopped at the time limit",
  model_refusal: "The model declined to answer",
  provider_error: "The model service failed",
  output_limit: "The model ran out of room",
};

const URGENT_LABELS: Record<string, string> = {
  severe_malnutrition_muac: "Red MUAC reading (severe malnutrition)",
  young_infant_fast_breathing: "Fast breathing in an infant under 7 days",
  young_infant_high_temperature: "High temperature in a young infant",
  young_infant_low_temperature: "Low temperature in a young infant",
};

export function toolLabel(name: string): string {
  return TOOL_LABELS[name] ?? name;
}

function formatArgument(value: ToolCallRecord["arguments"][string]): string {
  if (Array.isArray(value)) return value.length ? value.join(", ") : "none";
  if (value === null) return "none";
  return String(value);
}

interface AgentTracePanelProps {
  trace: AgentTrace;
  /** Whole answer, from the response telemetry. */
  totalMs: number;
  costUsd: number;
}

/** What the agent did for one answer: summary pills, then a step-by-step tool timeline. */
export function AgentTracePanel({ trace, totalMs, costUsd }: AgentTracePanelProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const corrected = trace.correction_attempts > 0;
  const correctionText = !corrected
    ? "None needed"
    : trace.self_correction_succeeded
      ? `${trace.correction_attempts}, fixed`
      : `${trace.correction_attempts}, not fixed`;

  return (
    <section
      aria-labelledby={`${id}-heading`}
      className="flex flex-col gap-3 rounded-xl border border-border bg-surface p-4 sm:p-6"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id={`${id}-heading`} className="flex items-center gap-2 text-lg font-bold">
          <Wrench aria-hidden="true" className="size-5" />
          How the agent worked
        </h2>
        <p className="text-sm text-muted">
          {trace.model}
          {trace.effort ? ` (effort ${trace.effort})` : ""}
        </p>
      </div>

      <dl className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-3">
        <Pill label="Steps" value={String(trace.total_steps)} />
        <Pill label="Tool calls" value={String(trace.total_tool_calls)} />
        <Pill label="Passages inspected" value={String(trace.unique_chunks_retrieved)} />
        <Pill label="Verifier corrections" value={correctionText} />
        <Pill label="Prompt cache hits" value={formatPercent(trace.cache_read_ratio)} />
        <Pill label="Time and cost" value={`${formatMs(totalMs)} · ${formatUsd(costUsd, 4)}`} />
      </dl>

      <p className="flex items-start gap-2 text-sm">
        {trace.termination_reason === "verified_submission" ? (
          <CircleCheck aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-routine-fg" />
        ) : (
          <CircleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-urgent-fg" />
        )}
        <span>
          <span className="font-semibold">Ending: </span>
          {TERMINATION_LABELS[trace.termination_reason]}
        </span>
      </p>

      {trace.urgent_findings.length > 0 && (
        <p className="rounded-md border-2 border-emergency-border bg-emergency-bg p-2 text-sm text-emergency-fg">
          <span className="font-semibold">Urgent measurement: </span>
          {trace.urgent_findings.map((flag) => URGENT_LABELS[flag] ?? flag).join("; ")}. This
          makes the answer an emergency referral.
        </p>
      )}

      {corrected && (
        <div className="rounded-md border-2 border-urgent-border bg-urgent-bg p-2 text-sm text-urgent-fg">
          <p className="font-semibold">
            The verifier sent the first answer back
            {trace.self_correction_succeeded ? ", and the agent fixed it." : "."}
          </p>
          <ul className="mt-1 list-disc pl-5">
            {trace.verifier_feedback.map((issue) => (
              <li key={issue} className="break-words">
                {issue}
              </li>
            ))}
          </ul>
        </div>
      )}

      <button
        type="button"
        aria-expanded={open}
        aria-controls={`${id}-steps`}
        onClick={() => setOpen((value) => !value)}
        className="inline-flex min-h-11 items-center gap-2 self-start rounded-md border border-border px-4 text-sm font-semibold hover:border-accent focus-visible:outline-3 focus-visible:outline-offset-2 focus-visible:outline-accent"
      >
        <ChevronDown
          aria-hidden="true"
          className={`size-4 motion-safe:transition-transform ${open ? "rotate-180" : ""}`}
        />
        {open ? "Hide the steps" : "Show each step"}
      </button>

      <ol id={`${id}-steps`} hidden={!open} className="flex flex-col gap-3">
        {trace.steps.map((step) => (
          <StepItem key={step.step_number} step={step} />
        ))}
      </ol>
    </section>
  );
}

function Pill({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col rounded-md bg-neutral-bg px-3 py-2">
      <dt className="text-xs text-muted">{label}</dt>
      <dd className="font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

function StepItem({ step }: { step: AgentStep }) {
  const cached = step.cache_read_tokens > 0 ? `, ${step.cache_read_tokens} from cache` : "";
  return (
    <li className="rounded-md border border-border p-3 text-sm">
      <p className="font-semibold">
        Step {step.step_number}{" "}
        <span className="font-normal text-muted">
          · {formatMs(step.latency_ms)} · {step.input_tokens} in, {step.output_tokens} out tokens
          {cached}
        </span>
      </p>
      {step.tool_calls.length === 0 ? (
        <p className="mt-1 text-muted">No tool call: the model answered in text.</p>
      ) : (
        <ul className="mt-2 flex flex-col gap-2">
          {step.tool_calls.map((call, index) => (
            <ToolCallItem key={`${call.tool_name}-${index}`} call={call} />
          ))}
        </ul>
      )}
    </li>
  );
}

function ToolCallItem({ call }: { call: ToolCallRecord }) {
  const entries = Object.entries(call.arguments);
  return (
    <li
      className={`rounded-md p-2 ${call.is_error ? "border-2 border-urgent-border bg-urgent-bg text-urgent-fg" : "bg-neutral-bg"}`}
    >
      <p className="flex flex-wrap items-center gap-2 font-medium">
        {toolLabel(call.tool_name)}
        {call.is_error && (
          <span className="inline-flex items-center gap-1 text-xs font-semibold">
            <CircleAlert aria-hidden="true" className="size-3.5" />
            error
          </span>
        )}
        <span className="text-xs font-normal text-muted">{formatMs(call.latency_ms)}</span>
      </p>
      {entries.length > 0 && (
        <dl className="mt-1 grid grid-cols-[auto_1fr] gap-x-2 text-xs">
          {entries.map(([key, value]) => (
            <div key={key} className="contents">
              <dt className="text-muted">{key}</dt>
              <dd className="break-words">{formatArgument(value)}</dd>
            </div>
          ))}
        </dl>
      )}
      <p className="mt-1 break-words text-xs">{call.result_summary}</p>
    </li>
  );
}
