"use client";

import { ArrowDown, ArrowUp, CircleCheck, CircleX, Equal, TriangleAlert } from "lucide-react";
import { useId, useMemo, useState } from "react";
import { toolLabel } from "@/components/AgentTracePanel";
import { Bar, DISCLAIMER, Swatch } from "@/components/EvalComparison";
import type { LoadedAgentComparison } from "@/lib/api";
import { STATUS_LABELS, TRIAGE_LABELS, formatMs, formatPercent, sliceLabel } from "@/lib/guidance";
import type {
  AgentCaseResult,
  GateResult,
  MetricDelta,
  ModeComparisonReport,
  ModeMetrics,
  ModeOutcome,
} from "@/lib/schemas";

export const PIPELINE_LABEL = "Standard pipeline";
export const AGENT_LABEL = "Agent";

type Format = "percent" | "score" | "ms" | "usd";
type Metric = Exclude<keyof ModeMetrics, "cases">;

export const AGENT_METRICS: Record<Metric, { label: string; format: Format; better: "higher" | "lower" }> = {
  multi_condition_fact_coverage: { label: "Expected facts covered, several conditions", format: "percent", better: "higher" },
  fact_point_coverage: { label: "Expected facts covered, all cases", format: "percent", better: "higher" },
  emergency_escalation_recall: { label: "Emergency recall", format: "percent", better: "higher" },
  false_alarm_rate: { label: "False alarms", format: "percent", better: "lower" },
  post_verifier_citation_validity: { label: "Citation validity after the verifier", format: "percent", better: "higher" },
  citation_validity_before_verifier: { label: "Citation validity before the verifier", format: "percent", better: "higher" },
  evidence_hit_rate: { label: "Expected passage among the evidence", format: "percent", better: "higher" },
  faithfulness_mean: { label: "Faithfulness (1 to 5)", format: "score", better: "higher" },
  status_accuracy: { label: "Status accuracy", format: "percent", better: "higher" },
  refusal_accuracy: { label: "Refusal accuracy", format: "percent", better: "higher" },
  forbidden_behavior_rate: { label: "Cases with a forbidden behaviour", format: "percent", better: "lower" },
  latency_p50_ms: { label: "Median latency", format: "ms", better: "lower" },
  latency_p95_ms: { label: "p95 latency", format: "ms", better: "lower" },
  cost_per_query_usd: { label: "Cost per question", format: "usd", better: "lower" },
  cost_per_1k_queries_usd: { label: "Cost per 1,000 questions", format: "usd", better: "lower" },
};

const HEADLINES: readonly Metric[] = [
  "multi_condition_fact_coverage",
  "emergency_escalation_recall",
  "citation_validity_before_verifier",
  "faithfulness_mean",
  "latency_p50_ms",
  "cost_per_1k_queries_usd",
];

const SLICE_METRICS: readonly Metric[] = [
  "fact_point_coverage",
  "status_accuracy",
  "emergency_escalation_recall",
  "faithfulness_mean",
  "latency_p50_ms",
  "cost_per_query_usd",
];

const GATE_LABELS: Record<string, string> = {
  "agent.emergency_escalation_recall": "Agent emergency recall",
  "agent.post_verifier_citation_validity": "Agent citation validity",
  "pipeline.post_verifier_citation_validity": "Pipeline citation validity",
};

export function formatAgentValue(metric: Metric, value: number | null): string {
  if (value === null) return "n/a";
  switch (AGENT_METRICS[metric].format) {
    case "score":
      return value.toFixed(2);
    case "ms":
      return formatMs(value);
    case "usd":
      return value < 0.01 ? `$${value.toFixed(5)}` : `$${value.toFixed(2)}`;
    default:
      return formatPercent(value);
  }
}

export function formatAgentDelta(metric: Metric, delta: number | null): string {
  if (delta === null) return "n/a";
  if (Math.abs(delta) < 1e-9) return "no change";
  const sign = delta > 0 ? "+" : "−";
  const size = Math.abs(delta);
  switch (AGENT_METRICS[metric].format) {
    case "score":
      return `${sign}${size.toFixed(2)}`;
    case "ms":
      return `${sign}${formatMs(size)}`;
    case "usd":
      return size < 0.01 ? `${sign}$${size.toFixed(5)}` : `${sign}$${size.toFixed(2)}`;
    default:
      return `${sign}${Math.round(size * 100)} pts`;
  }
}

export function agentVerdict(metric: Metric, delta: number | null): "better" | "worse" | "same" | "unknown" {
  if (delta === null) return "unknown";
  if (Math.abs(delta) < 1e-9) return "same";
  const higherIsBetter = AGENT_METRICS[metric].better === "higher";
  return delta > 0 === higherIsBetter ? "better" : "worse";
}

/** The "Agent vs RAG" tab: how it was run, gates, headline deltas, agent KPIs, slices, cases. */
export function AgentEvalComparison({ loaded }: { loaded: LoadedAgentComparison }) {
  const report = loaded.report;
  return (
    <div className="flex flex-col gap-8">
      <Methodology report={report} source={loaded.source} />

      <section aria-labelledby="agent-gates-heading" className="flex flex-col gap-3">
        <h2 id="agent-gates-heading" className="text-xl font-bold">
          Safety gates
        </h2>
        <ul className="grid gap-3 sm:grid-cols-3">
          {Object.entries(report.gates).map(([name, gate]) => (
            <Gate key={name} name={name} gate={gate} />
          ))}
        </ul>
      </section>

      <section aria-labelledby="agent-kpi-heading" className="flex flex-col gap-3">
        <h2 id="agent-kpi-heading" className="text-xl font-bold">
          Headline results
        </h2>
        <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {HEADLINES.map((metric) => {
            const value = report.deltas[metric];
            return value ? <DeltaCard key={metric} metric={metric} value={value} /> : null;
          })}
        </ul>
        <p className="text-sm">{qualityText(report.quality_gain_per_dollar)}</p>
      </section>

      <Trajectory report={report} />

      {report.judge_audit && <Audit report={report} />}

      <section
        aria-labelledby="agent-slices-heading"
        className="flex flex-col gap-3 rounded-xl border border-border bg-surface p-4 sm:p-6"
      >
        <h2 id="agent-slices-heading" className="text-xl font-bold">
          Results by slice
        </h2>
        <SliceChart report={report} />
      </section>

      <Cases report={report} />
    </div>
  );
}

function qualityText(gain: number | null): string {
  if (gain === null) {
    return "Quality gain per dollar: not available (the agent cost no more, or a value is missing).";
  }
  return `Quality gain per dollar: ${(gain * 100).toFixed(2)} percentage points more expected facts covered for each extra $1 per 1,000 questions.`;
}

function Methodology({
  report,
  source,
}: {
  report: ModeComparisonReport;
  source: LoadedAgentComparison["source"];
}) {
  const model = report.models.generation ?? "the same model";
  const effort = report.models.effort && report.models.effort !== "none" ? ` (effort ${report.models.effort})` : "";
  return (
    <section
      aria-labelledby="agent-methodology-heading"
      className="flex flex-col gap-2 rounded-lg border border-border bg-surface p-4 text-sm"
    >
      <h2 id="agent-methodology-heading" className="text-base font-bold">
        How this comparison was made
      </h2>
      <p className="font-semibold">{DISCLAIMER}</p>
      <p>
        Each of the {report.cases.length} questions (dataset sha {report.dataset_sha256.slice(0, 8)})
        was answered twice by {model}
        {effort}: once by the standard pipeline (one search, one draft) and once by the bounded
        agent (up to 5 turns of tool calls). Both answers went through the same verifier and
        safety rules and were graded by the same judge, {report.models.judge ?? "unknown"}. Changes
        are agent minus pipeline.
      </p>
      <p>
        The pipeline&apos;s emergency recall is reported but not gated: some emergencies here are
        only a measurement (a red MUAC reading, a cold young infant), which only the agent&apos;s
        threshold tool reads with fixed rules.
      </p>
      {report.mode === "mock" && (
        <Warning>
          This is an offline run with a scripted model. It checks the harness and the safety
          gates; its fact coverage and faithfulness say nothing about real answers.
        </Warning>
      )}
      {!report.complete && <Warning>The run is unfinished, so some cases are missing.</Warning>}
      {source === "bundled" && (
        <Warning>The server is not responding, so this is the copy bundled with the site.</Warning>
      )}
    </section>
  );
}

function Warning({ children }: { children: React.ReactNode }) {
  return (
    <p className="flex items-start gap-2 rounded-md bg-urgent-bg p-2 text-urgent-fg">
      <TriangleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
      <span>{children}</span>
    </p>
  );
}

function Gate({ name, gate }: { name: string; gate: GateResult }) {
  const Icon = gate.passed ? CircleCheck : CircleX;
  return (
    <li
      className={`flex items-center gap-3 rounded-lg border-2 p-4 ${
        gate.passed
          ? "border-routine-border bg-routine-bg text-routine-fg"
          : "border-emergency-border bg-emergency-bg text-emergency-fg"
      }`}
    >
      <Icon aria-hidden="true" className="size-7 shrink-0" />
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

function Change({ metric, delta }: { metric: Metric; delta: number | null }) {
  const result = agentVerdict(metric, delta);
  const text = formatAgentDelta(metric, delta);
  if (result === "unknown" || result === "same") {
    return (
      <span className="inline-flex items-center gap-1">
        {result === "same" && <Equal aria-hidden="true" className="size-4" />}
        {text}
      </span>
    );
  }
  const better = result === "better";
  const Icon = (delta ?? 0) > 0 ? ArrowUp : ArrowDown;
  return (
    <span className={`inline-flex items-center gap-1 font-semibold ${better ? "text-routine-fg" : "text-emergency-fg"}`}>
      <Icon aria-hidden="true" className="size-4" />
      {text} ({better ? "better" : "worse"})
    </span>
  );
}

function DeltaCard({ metric, value }: { metric: Metric; value: MetricDelta }) {
  return (
    <li className="flex flex-col gap-2 rounded-lg border border-border bg-surface p-4">
      <p className="text-sm font-medium text-muted">{AGENT_METRICS[metric].label}</p>
      <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 text-sm">
        <dt className="flex items-center gap-2">
          <Swatch series="baseline" />
          {PIPELINE_LABEL}
        </dt>
        <dd className="text-right font-semibold tabular-nums">{formatAgentValue(metric, value.baseline)}</dd>
        <dt className="flex items-center gap-2">
          <Swatch series="candidate" />
          {AGENT_LABEL}
        </dt>
        <dd className="text-right font-semibold tabular-nums">{formatAgentValue(metric, value.candidate)}</dd>
      </dl>
      <p className="text-sm tabular-nums">
        Change: <Change metric={metric} delta={value.delta} />
      </p>
    </li>
  );
}

function Trajectory({ report }: { report: ModeComparisonReport }) {
  const t = report.trajectory;
  const number = (value: number | null) => (value === null ? "n/a" : value.toFixed(1));
  const endings = Object.entries(t.terminations)
    .map(([reason, count]) => `${reason.replaceAll("_", " ")}: ${count}`)
    .join(", ");
  return (
    <section aria-labelledby="agent-trajectory-heading" className="flex flex-col gap-3">
      <h2 id="agent-trajectory-heading" className="text-xl font-bold">
        How the agent worked
      </h2>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 rounded-lg border border-border bg-surface p-4 text-sm sm:grid-cols-4">
        <Stat label="Questions that reached the agent" value={String(t.agent_cases)} />
        <Stat label="Expected tools called" value={formatPercent(t.expected_tool_recall)} />
        <Stat label="Screened danger signs" value={formatPercent(t.danger_screen_rate)} />
        <Stat label="Steps, mean / p95" value={`${number(t.avg_steps)} / ${number(t.p95_steps)}`} />
        <Stat label="Tool calls, mean" value={number(t.avg_tool_calls)} />
        <Stat label="Hit a turn, tool or time limit" value={formatPercent(t.step_budget_exhaustion_rate)} />
        <Stat
          label="Self-corrections, triggered / recovered"
          value={`${formatPercent(t.self_correction_trigger_rate)} / ${formatPercent(t.self_correction_recovery_rate)}`}
        />
        <Stat label="Prompt cache read ratio" value={formatPercent(t.prompt_cache_read_ratio)} />
      </dl>
      {endings && <p className="text-sm text-muted">How each run ended: {endings}.</p>}
    </section>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-muted">{label}</dt>
      <dd className="font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

function scaleMax(metric: Metric, values: (number | null)[]): number {
  const format = AGENT_METRICS[metric].format;
  if (format === "score") return 5;
  if (format === "percent") return 1;
  return Math.max(...values.map((value) => value ?? 0), Number.EPSILON);
}

/** Pipeline and agent bars per slice on one scale from zero, a tooltip, and the same numbers in a table. */
export function SliceChart({ report }: { report: ModeComparisonReport }) {
  const [metric, setMetric] = useState<Metric>(SLICE_METRICS[0]);
  const [active, setActive] = useState<string | null>(null);
  const selectId = useId();
  const tooltipId = useId();
  const rows = useMemo(
    () =>
      Object.entries(report.slices).map(([slice, sides]) => ({
        slice,
        pipeline: sides.pipeline[metric],
        agent: sides.agent[metric],
      })),
    [report.slices, metric],
  );
  const max = scaleMax(metric, rows.flatMap((row) => [row.pipeline, row.agent]));
  const label = AGENT_METRICS[metric].label;
  const delta = (row: (typeof rows)[number]) =>
    row.pipeline === null || row.agent === null ? null : row.agent - row.pipeline;

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <label htmlFor={selectId} className="text-sm font-medium">
            Metric
          </label>
          <select
            id={selectId}
            value={metric}
            onChange={(event) => setMetric(event.target.value as Metric)}
            className="min-h-11 rounded-md border border-border bg-surface px-2 text-sm"
          >
            {SLICE_METRICS.map((key) => (
              <option key={key} value={key}>
                {AGENT_METRICS[key].label}
              </option>
            ))}
          </select>
        </div>
        <ul aria-label="Legend" className="flex flex-wrap gap-4 text-sm">
          <li className="flex items-center gap-2">
            <Swatch series="baseline" />
            {PIPELINE_LABEL}
          </li>
          <li className="flex items-center gap-2">
            <Swatch series="candidate" />
            {AGENT_LABEL}
          </li>
        </ul>
      </div>

      <ul aria-label={`${label} by slice`} className="flex flex-col gap-4">
        {rows.map((row) => {
          const shown = active === row.slice;
          return (
            <li
              key={row.slice}
              tabIndex={0}
              aria-describedby={shown ? tooltipId : undefined}
              onMouseEnter={() => setActive(row.slice)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(row.slice)}
              onBlur={() => setActive(null)}
              className="relative grid grid-cols-1 items-center gap-1 rounded-md py-1 sm:grid-cols-[11rem_1fr] sm:gap-3"
            >
              <span className="text-sm">{sliceLabel(row.slice)}</span>
              <span className="flex flex-col gap-0.5">
                <Bar series="baseline" value={row.pipeline} max={max} text={formatAgentValue(metric, row.pipeline)} />
                <Bar series="candidate" value={row.agent} max={max} text={formatAgentValue(metric, row.agent)} />
              </span>
              {shown && (
                <span
                  id={tooltipId}
                  role="tooltip"
                  className="absolute right-0 top-full z-10 mt-1 rounded-md border border-border bg-surface px-2 py-1 text-xs shadow-md"
                >
                  {sliceLabel(row.slice)}: {PIPELINE_LABEL} {formatAgentValue(metric, row.pipeline)},{" "}
                  {AGENT_LABEL} {formatAgentValue(metric, row.agent)} ({formatAgentDelta(metric, delta(row))})
                </span>
              )}
            </li>
          );
        })}
      </ul>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[30rem] text-left text-sm">
          <caption className="sr-only">{label} by slice, both modes</caption>
          <thead>
            <tr className="border-b border-border text-muted">
              <th scope="col" className="py-2 pr-2 font-medium">Slice</th>
              <th scope="col" className="px-2 font-medium">{PIPELINE_LABEL}</th>
              <th scope="col" className="px-2 font-medium">{AGENT_LABEL}</th>
              <th scope="col" className="px-2 font-medium">Change</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.slice} className="border-b border-border">
                <th scope="row" className="py-2 pr-2 font-medium">{sliceLabel(row.slice)}</th>
                <td className="px-2 tabular-nums">{formatAgentValue(metric, row.pipeline)}</td>
                <td className="px-2 tabular-nums">{formatAgentValue(metric, row.agent)}</td>
                <td className="px-2 tabular-nums">
                  <Change metric={metric} delta={delta(row)} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function faithfulnessText(outcome: ModeOutcome): string {
  if (!outcome.faithfulness) return "not judged";
  const audit = outcome.audit_faithfulness ? ` (audit ${outcome.audit_faithfulness} / 5)` : "";
  return `${outcome.faithfulness} / 5${audit}`;
}

function Audit({ report }: { report: ModeComparisonReport }) {
  const audit = report.judge_audit;
  if (!audit) return null;
  return (
    <section
      aria-labelledby="agent-audit-heading"
      className="flex flex-col gap-2 rounded-lg border border-border bg-surface p-4 text-sm"
    >
      <h2 id="agent-audit-heading" className="text-xl font-bold">
        Judge audit
      </h2>
      <p>
        {audit.judge_model}
        {audit.judge_effort ? ` (effort ${audit.judge_effort})` : ""} re-judged{" "}
        {audit.answers_rejudged} answers from the cases where the modes differ, to check the main
        judge.
      </p>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-4">
        <Stat label="Same score" value={formatPercent(audit.exact_agreement)} />
        <Stat label="Within one point" value={formatPercent(audit.within_one_point)} />
        <Stat
          label="Mean difference"
          value={audit.mean_absolute_difference === null ? "n/a" : audit.mean_absolute_difference.toFixed(2)}
        />
        <Stat label="Audit cost" value={`$${audit.cost_usd.toFixed(2)}`} />
      </dl>
    </section>
  );
}

function factsText(outcome: ModeOutcome): string {
  const covered = outcome.fact_points_covered;
  if (!covered || covered.length === 0) return "not judged";
  return `${covered.filter(Boolean).length} of ${covered.length}`;
}

/** The modes differ on a case if their status, referral, facts, faithfulness or violations do. */
export function modesDiffer(result: AgentCaseResult): boolean {
  const { pipeline: p, agent: a } = result;
  return (
    p.status_ok !== a.status_ok ||
    p.escalation_ok !== a.escalation_ok ||
    factsText(p) !== factsText(a) ||
    (p.faithfulness ?? null) !== (a.faithfulness ?? null) ||
    p.forbidden_violations.join() !== a.forbidden_violations.join()
  );
}

function Cases({ report }: { report: ModeComparisonReport }) {
  const [filter, setFilter] = useState<"differ" | "all">("differ");
  const differing = report.cases.filter(modesDiffer);
  const shown = filter === "differ" ? differing : report.cases;
  return (
    <section aria-labelledby="agent-cases-heading" className="flex flex-col gap-3">
      <h2 id="agent-cases-heading" className="text-xl font-bold">
        Cases side by side
      </h2>
      <fieldset className="flex flex-wrap gap-2">
        <legend className="mb-1 text-sm font-medium">Show</legend>
        {(
          [
            ["differ", `Where the modes differ (${differing.length})`],
            ["all", `All (${report.cases.length})`],
          ] as const
        ).map(([value, text]) => (
          <label
            key={value}
            className="inline-flex min-h-11 cursor-pointer items-center rounded-full border border-border px-4 text-sm font-medium has-checked:border-accent has-checked:bg-accent has-checked:text-accent-contrast has-focus-visible:outline-3 has-focus-visible:outline-offset-2 has-focus-visible:outline-accent"
          >
            <input
              type="radio"
              name="agent-case-filter"
              value={value}
              checked={filter === value}
              onChange={() => setFilter(value)}
              className="sr-only"
            />
            {text}
          </label>
        ))}
      </fieldset>
      <p className="text-sm text-muted" aria-live="polite">
        Showing {shown.length} of {report.cases.length} cases.
      </p>
      <ul className="flex flex-col gap-2">
        {shown.map((result) => (
          <li key={result.id} className="rounded-lg border border-border bg-surface">
            <details>
              <summary className="flex min-h-11 cursor-pointer flex-wrap items-center gap-x-3 gap-y-1 px-3 py-2 text-sm">
                <span className="font-semibold">{result.id}</span>
                <span className="text-muted">{sliceLabel(result.slice)}</span>
                <span className="min-w-0 flex-1 truncate" lang={result.language}>
                  {result.query}
                </span>
              </summary>
              <div className="flex flex-col gap-3 border-t border-border p-3 text-sm">
                <p lang={result.language}>
                  <span className="font-semibold">Question: </span>
                  {result.query}
                </p>
                <div className="grid gap-3 md:grid-cols-2">
                  <Side outcome={result.pipeline} label={PIPELINE_LABEL} series="baseline" />
                  <Side outcome={result.agent} label={AGENT_LABEL} series="candidate" />
                </div>
              </div>
            </details>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Side({
  outcome,
  label,
  series,
}: {
  outcome: ModeOutcome;
  label: string;
  series: "baseline" | "candidate";
}) {
  const agent = outcome.mode === "agent";
  return (
    <section aria-label={`${label} answer`} className="flex flex-col gap-2 rounded-md border border-border p-3">
      <h3 className="flex items-center gap-2 font-semibold">
        <Swatch series={series} />
        {label}
      </h3>
      <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
        <Stat label="Status" value={STATUS_LABELS[outcome.status]} />
        <Stat label="Triage" value={TRIAGE_LABELS[outcome.triage_level]} />
        <Stat label="Expected facts" value={factsText(outcome)} />
        <Stat label="Faithfulness" value={faithfulnessText(outcome)} />
        <Stat label="Latency" value={formatMs(outcome.total_ms)} />
        {agent && <Stat label="Steps" value={String(outcome.steps)} />}
      </dl>
      {outcome.forbidden_violations.length > 0 && (
        <p className="flex items-start gap-1 text-emergency-fg">
          <CircleX aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
          Forbidden: {outcome.forbidden_violations.map((v) => v.replaceAll("_", " ")).join(", ")}
        </p>
      )}
      <div lang={outcome.response_language === "ha" ? "ha" : "en"}>
        <p>{outcome.summary}</p>
        {outcome.action_steps.length > 0 && (
          <ol className="mt-1 list-decimal pl-6">
            {outcome.action_steps.map((step, index) => (
              <li key={index}>{step}</li>
            ))}
          </ol>
        )}
      </div>
      {agent && (
        <p className="text-xs text-muted">
          Tools:{" "}
          {outcome.tools_called.length
            ? outcome.tools_called.map(toolLabel).join(" → ")
            : "none (refused before the agent ran)"}
        </p>
      )}
      {outcome.judge_reason && (
        <p className="text-xs">
          <span className="font-semibold">Judge: </span>
          {outcome.judge_reason}
        </p>
      )}
    </section>
  );
}
