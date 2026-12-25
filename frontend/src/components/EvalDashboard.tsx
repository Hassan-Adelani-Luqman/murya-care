"use client";

import { CircleCheck, CircleX, Info, LoaderCircle, TriangleAlert } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { AgentEvalComparison } from "@/components/AgentEvalComparison";
import { EvalComparison } from "@/components/EvalComparison";
import { SliceChart, StageLatencyChart } from "@/components/EvalCharts";
import {
  ApiError,
  fetchAgentComparison,
  fetchEvalComparison,
  getLatestReport,
  type LoadedAgentComparison,
  type LoadedComparison,
  type LoadedReport,
} from "@/lib/api";
import { SLICE_LABELS, formatMs, formatPercent, formatUsd, sliceLabel } from "@/lib/guidance";
import { SLICES, type CaseOutcome, type EvalReport, type GateResult } from "@/lib/schemas";

type LoadState =
  | { kind: "loading" }
  | { kind: "loaded"; loaded: LoadedReport }
  | { kind: "failed"; message: string };

const GATE_LABELS: Record<string, string> = {
  emergency_escalation_recall: "Emergency escalation recall",
  citation_validity_rate: "Citation validity",
};

type View = "latest" | "comparison" | "agent";

/**
 * Reviewer view of the benchmark: the latest run (GET /api/v1/evals/latest) and, when they have
 * been published, a model comparison (GET /api/v1/evals/comparison) and a fixed pipeline vs
 * agent comparison (GET /api/v1/evals/agent-comparison), each in its own tab.
 */
export function EvalDashboard() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [comparison, setComparison] = useState<LoadedComparison | null>(null);
  const [agentComparison, setAgentComparison] = useState<LoadedAgentComparison | null>(null);
  const [view, setView] = useState<View>("latest");

  useEffect(() => {
    let active = true;
    const latest: Promise<LoadState> = getLatestReport().then(
      (loaded) => ({ kind: "loaded", loaded }),
      (error: unknown) => ({ kind: "failed", message: failureMessage(error) }),
    );
    // Wait for all three, so the tab bar never appears after the page has drawn and shifts it.
    void Promise.all([latest, fetchEvalComparison(), fetchAgentComparison()]).then(
      ([next, compared, agentCompared]) => {
        if (!active) return;
        setComparison(compared);
        setAgentComparison(agentCompared);
        setState(next);
      },
    );
    return () => {
      active = false;
    };
  }, []);

  if (state.kind === "loading") {
    return (
      <p role="status" className="flex items-center gap-2 text-muted">
        <LoaderCircle aria-hidden="true" className="size-5 motion-safe:animate-spin" />
        Loading the latest benchmark…
      </p>
    );
  }
  const latest =
    state.kind === "failed" ? (
      <p role="alert" className="flex items-start gap-2 rounded-md border-2 border-emergency-border bg-emergency-bg p-3 text-emergency-fg">
        <TriangleAlert aria-hidden="true" className="mt-0.5 size-5 shrink-0" />
        {state.message}
      </p>
    ) : (
      <Report report={state.loaded.report} source={state.loaded.source} />
    );
  const panels: TabPanel[] = [{ view: "latest", label: "Latest run", content: latest }];
  if (comparison) {
    panels.push({
      view: "comparison",
      label: `Model comparison (${comparison.report.candidate.label} vs ${comparison.report.baseline.label})`,
      content: <EvalComparison loaded={comparison} />,
    });
  }
  if (agentComparison) {
    panels.push({
      view: "agent",
      label: "Agent vs RAG",
      content: <AgentEvalComparison loaded={agentComparison} />,
    });
  }
  if (panels.length === 1) return latest;
  return <Tabs view={view} onChange={setView} panels={panels} />;
}

interface TabPanel {
  view: View;
  label: string;
  content: React.ReactNode;
}

function failureMessage(error: unknown): string {
  if (error instanceof ApiError && error.status === 404) {
    return "No benchmark report has been published yet.";
  }
  return error instanceof ApiError ? error.message : "The benchmark report could not be loaded.";
}

/** ARIA tabs: arrow keys, Home and End move between tabs; only the chosen tab is in the tab order. */
function Tabs({
  view,
  onChange,
  panels,
}: {
  view: View;
  onChange: (view: View) => void;
  panels: TabPanel[];
}) {
  const id = useId();
  const tabs = useRef<Partial<Record<View, HTMLButtonElement | null>>>({});
  const views = panels.map((panel) => panel.view);
  const current = panels.find((panel) => panel.view === view) ?? panels[0];

  function onKeyDown(event: React.KeyboardEvent<HTMLButtonElement>) {
    const index = views.indexOf(current.view);
    const next =
      event.key === "ArrowRight"
        ? views[(index + 1) % views.length]
        : event.key === "ArrowLeft"
          ? views[(index - 1 + views.length) % views.length]
          : event.key === "Home"
            ? views[0]
            : event.key === "End"
              ? views[views.length - 1]
              : null;
    if (!next) return;
    event.preventDefault();
    onChange(next);
    tabs.current[next]?.focus();
  }

  return (
    <div className="flex flex-col gap-6">
      <div role="tablist" aria-label="Benchmark views" className="flex flex-col gap-1 rounded-lg border border-border bg-surface p-1 sm:flex-row">
        {panels.map((panel) => (
          <button
            key={panel.view}
            ref={(element) => {
              tabs.current[panel.view] = element;
            }}
            type="button"
            role="tab"
            id={`${id}-${panel.view}-tab`}
            aria-selected={current.view === panel.view}
            aria-controls={`${id}-${panel.view}-panel`}
            tabIndex={current.view === panel.view ? 0 : -1}
            onClick={() => onChange(panel.view)}
            onKeyDown={onKeyDown}
            className="min-h-11 flex-1 rounded-md px-4 text-sm font-semibold text-muted aria-selected:bg-accent aria-selected:text-accent-contrast focus-visible:outline-3 focus-visible:outline-offset-2 focus-visible:outline-accent"
          >
            {panel.label}
          </button>
        ))}
      </div>
      <div
        role="tabpanel"
        id={`${id}-${current.view}-panel`}
        aria-labelledby={`${id}-${current.view}-tab`}
        tabIndex={0}
        className="focus-visible:outline-3 focus-visible:outline-offset-4 focus-visible:outline-accent"
      >
        {current.content}
      </div>
    </div>
  );
}

function Report({ report, source }: { report: EvalReport; source: LoadedReport["source"] }) {
  const metrics = report.metrics;
  const judged = report.cases.filter((outcome) => outcome.faithfulness != null).length;
  const answered = report.cases.filter((outcome) => outcome.status === "ANSWERED").length;
  return (
    <div className="flex flex-col gap-8">
      <RunInfo report={report} source={source} />

      <section aria-labelledby="gates-heading" className="flex flex-col gap-3">
        <h2 id="gates-heading" className="text-xl font-bold">
          Safety gates
        </h2>
        <ul className="grid gap-3 sm:grid-cols-2">
          {Object.entries(report.gates).map(([name, gate]) => (
            <GateCard key={name} name={name} gate={gate} />
          ))}
        </ul>
      </section>

      <section aria-labelledby="kpi-heading" className="flex flex-col gap-3">
        <h2 id="kpi-heading" className="text-xl font-bold">
          Headline results
        </h2>
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          <Kpi label="Emergency recall" value={formatPercent(metrics.emergency_escalation_recall)} note={`Model alone: ${formatPercent(metrics.model_only_escalation_recall)}`} />
          <Kpi label="Citation validity" value={formatPercent(metrics.citation_validity_rate)} note={`Before the verifier: ${formatPercent(metrics.citation_validity_before_verifier)}`} />
          <Kpi label="Faithfulness" value={metrics.faithfulness_mean === null ? "n/a" : `${metrics.faithfulness_mean.toFixed(2)} / 5`} note={`LLM judge: ${judged} of ${answered} answers scored`} />
          <Kpi label="Refusal accuracy" value={formatPercent(metrics.refusal_accuracy)} note="Out-of-scope and attack questions" />
          <Kpi label="p95 latency" value={formatMs(metrics.latency_p95_ms)} note={`Median ${formatMs(metrics.latency_p50_ms)}`} />
          <Kpi label="Cost per 1,000 queries" value={formatUsd(metrics.cost_per_1k_queries_usd, 2)} note="At paid list prices" />
        </dl>
        <dl className="grid grid-cols-2 gap-x-4 gap-y-2 rounded-lg border border-border bg-surface p-4 text-sm sm:grid-cols-4">
          <SmallStat label="Status accuracy" value={formatPercent(metrics.status_accuracy)} />
          <SmallStat label="Retrieval hit@5" value={formatPercent(metrics.retrieval_hit_at_5)} />
          <SmallStat label="False alarms" value={formatPercent(metrics.false_alarm_rate)} />
          <SmallStat label="Noisy transcript WER" value={formatPercent(metrics.noisy_transcript_wer)} />
        </dl>
      </section>

      <section aria-labelledby="slices-heading" className="flex flex-col gap-3 rounded-xl border border-border bg-surface p-4 sm:p-6">
        <h2 id="slices-heading" className="text-xl font-bold">
          Results by slice
        </h2>
        <SliceChart slices={report.slices} />
      </section>

      <section aria-labelledby="latency-heading" className="flex flex-col gap-3 rounded-xl border border-border bg-surface p-4 sm:p-6">
        <h2 id="latency-heading" className="text-xl font-bold">
          Latency by stage
        </h2>
        <StageLatencyChart metrics={metrics} />
      </section>

      <CaseTraces cases={report.cases} />
    </div>
  );
}

function RunInfo({ report, source }: { report: EvalReport; source: LoadedReport["source"] }) {
  const created = new Date(report.created_at);
  const date = Number.isNaN(created.getTime()) ? report.created_at : created.toUTCString();
  return (
    <section aria-label="About this run" className="flex flex-col gap-2">
      <dl className="flex flex-wrap gap-x-6 gap-y-1 text-sm">
        <SmallStat label="Run" value={`${report.mode === "live" ? "Live models" : "Offline mock"} · ${date}`} />
        <SmallStat label="Dataset" value={`${report.dataset} (${report.cases.length} cases, sha ${report.dataset_sha256.slice(0, 8)})`} />
        <SmallStat label="Models" value={Object.entries(report.models).map(([role, name]) => `${role}: ${name}`).join(" · ")} />
      </dl>
      {report.mode === "mock" && (
        <Notice>
          This is an offline run with a scripted model. It checks the pipeline and the safety
          gates, not answer quality.
        </Notice>
      )}
      {!report.complete && (
        <Notice>
          This run stopped early (usually at a free-tier daily limit), so some answers are not
          scored yet.
        </Notice>
      )}
      {source === "bundled" && (
        <Notice>
          The server is not responding, so this is the copy of the report bundled with the site.
        </Notice>
      )}
    </section>
  );
}

function Notice({ children }: { children: React.ReactNode }) {
  return (
    <p className="flex items-start gap-2 rounded-md bg-urgent-bg p-2 text-sm text-urgent-fg">
      <Info aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
      <span>{children}</span>
    </p>
  );
}

function GateCard({ name, gate }: { name: string; gate: GateResult }) {
  const Icon = gate.passed ? CircleCheck : CircleX;
  return (
    <li
      className={`flex items-center gap-3 rounded-lg border-2 p-4 ${
        gate.passed
          ? "border-routine-border bg-routine-bg text-routine-fg"
          : "border-emergency-border bg-emergency-bg text-emergency-fg"
      }`}
    >
      <Icon aria-hidden="true" className="size-8 shrink-0" />
      <div>
        <p className="font-bold">
          {GATE_LABELS[name] ?? name}: {gate.passed ? "Pass" : "Fail"}
        </p>
        <p className="text-sm">
          {formatPercent(gate.value)} (target {formatPercent(gate.target)})
        </p>
      </div>
    </li>
  );
}

function Kpi({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="flex flex-col rounded-lg border border-border bg-surface p-4">
      <dt className="text-sm font-medium text-muted">{label}</dt>
      <dd className="order-first text-3xl font-bold tabular-nums">{value}</dd>
      <dd className="mt-1 text-xs text-muted">{note}</dd>
    </div>
  );
}

function SmallStat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-muted">{label}</dt>
      <dd className="font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

function caseFailed(outcome: CaseOutcome): boolean {
  return (
    !outcome.status_ok ||
    outcome.triage_ok === false ||
    outcome.escalation_ok === false ||
    outcome.retrieval_hit === false ||
    (outcome.faithfulness !== null && outcome.faithfulness !== undefined && outcome.faithfulness <= 2)
  );
}

function CaseTraces({ cases }: { cases: CaseOutcome[] }) {
  const [filter, setFilter] = useState<"all" | "failed">("failed");
  const [slice, setSlice] = useState<string>("all");
  const shown = useMemo(
    () =>
      cases.filter(
        (outcome) =>
          (filter === "all" || caseFailed(outcome)) && (slice === "all" || outcome.slice === slice),
      ),
    [cases, filter, slice],
  );
  const failedCount = cases.filter(caseFailed).length;

  return (
    <section aria-labelledby="cases-heading" className="flex flex-col gap-3">
      <h2 id="cases-heading" className="text-xl font-bold">
        Case traces
      </h2>
      <div className="flex flex-wrap items-end gap-4">
        <fieldset className="flex flex-wrap gap-2">
          <legend className="mb-1 text-sm font-medium">Show</legend>
          {(
            [
              ["failed", `Problems (${failedCount})`],
              ["all", `All (${cases.length})`],
            ] as const
          ).map(([value, label]) => (
            <label
              key={value}
              className="inline-flex min-h-11 cursor-pointer items-center rounded-full border border-border px-4 text-sm font-medium has-checked:border-accent has-checked:bg-accent has-checked:text-accent-contrast has-focus-visible:outline-3 has-focus-visible:outline-offset-2 has-focus-visible:outline-accent"
            >
              <input
                type="radio"
                name="case-filter"
                value={value}
                checked={filter === value}
                onChange={() => setFilter(value)}
                className="sr-only"
              />
              {label}
            </label>
          ))}
        </fieldset>
        <label className="flex flex-col gap-1 text-sm font-medium">
          Slice
          <select
            value={slice}
            onChange={(event) => setSlice(event.target.value)}
            className="min-h-11 rounded-md border border-border bg-surface px-2"
          >
            <option value="all">All slices</option>
            {SLICES.map((value) => (
              <option key={value} value={value}>
                {SLICE_LABELS[value]}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p className="text-sm text-muted" aria-live="polite">
        Showing {shown.length} of {cases.length} cases. A problem is a wrong status, triage or
        referral, a retrieval miss, or a faithfulness score of 2 or less.
      </p>
      <ul className="flex flex-col gap-2">
        {shown.map((outcome) => (
          <CaseTrace key={outcome.id} outcome={outcome} />
        ))}
      </ul>
    </section>
  );
}

function Check({ label, ok }: { label: string; ok: boolean | null }) {
  if (ok === null) return null;
  const Icon = ok ? CircleCheck : CircleX;
  return (
    <span className={`inline-flex items-center gap-1 ${ok ? "text-routine-fg" : "text-emergency-fg"}`}>
      <Icon aria-hidden="true" className="size-4" />
      {label} {ok ? "correct" : "wrong"}
    </span>
  );
}

function CaseTrace({ outcome }: { outcome: CaseOutcome }) {
  const failed = caseFailed(outcome);
  return (
    <li className="rounded-lg border border-border bg-surface">
      <details>
        <summary className="flex min-h-11 cursor-pointer flex-wrap items-center gap-x-3 gap-y-1 px-3 py-2 text-sm">
          <span className={`inline-flex items-center gap-1 font-semibold ${failed ? "text-emergency-fg" : "text-routine-fg"}`}>
            {failed ? <CircleX aria-hidden="true" className="size-4" /> : <CircleCheck aria-hidden="true" className="size-4" />}
            {outcome.id} {failed ? "problem" : "ok"}
          </span>
          <span className="text-muted">{sliceLabel(outcome.slice)}</span>
          <span className="min-w-0 flex-1 truncate" lang={outcome.language}>
            {outcome.query}
          </span>
        </summary>
        <div className="flex flex-col gap-3 border-t border-border p-3 text-sm">
          <p lang={outcome.language}>
            <span className="font-semibold">Question: </span>
            {outcome.query}
          </p>
          {outcome.search_query && outcome.search_query !== outcome.query && (
            <p>
              <span className="font-semibold">Search query: </span>
              {outcome.search_query}
            </p>
          )}
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            <Check label="Status" ok={outcome.status_ok} />
            <Check label="Triage" ok={outcome.triage_ok} />
            <Check label="Referral" ok={outcome.escalation_ok} />
            <Check label="Retrieval" ok={outcome.retrieval_hit} />
          </div>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-4">
            <SmallStat label="Status" value={outcome.status} />
            <SmallStat label="Triage" value={outcome.triage_level} />
            <SmallStat label="Faithfulness" value={outcome.faithfulness ? `${outcome.faithfulness} / 5` : "not judged"} />
            <SmallStat label="Latency" value={formatMs(outcome.total_ms)} />
          </dl>
          <div lang={outcome.response_language === "ha" ? "ha" : "en"}>
            <p className="font-semibold">Answer</p>
            <p>{outcome.summary}</p>
            {outcome.action_steps.length > 0 && (
              <ol className="mt-1 list-decimal pl-6">
                {outcome.action_steps.map((step, index) => (
                  <li key={index}>{step}</li>
                ))}
              </ol>
            )}
          </div>
          {outcome.judge_reason && (
            <p>
              <span className="font-semibold">Judge: </span>
              {outcome.judge_reason}
            </p>
          )}
          <dl className="flex flex-col gap-1 text-xs">
            <SmallStat label="Retrieved" value={outcome.retrieved_chunk_ids.join(", ") || "none"} />
            <SmallStat label="Cited (verified)" value={outcome.cited_chunk_ids.join(", ") || "none"} />
            <SmallStat label="Red flags" value={outcome.red_flags.join(", ") || "none"} />
            <SmallStat label="Verifier events" value={outcome.verification_events.join(", ") || "none"} />
          </dl>
        </div>
      </details>
    </li>
  );
}
