"use client";

import { ArrowDown, ArrowUp, Equal, Info, TriangleAlert } from "lucide-react";
import { useId, useMemo, useState } from "react";
import { STATUS_LABELS, TRIAGE_LABELS, formatMs, formatPercent, sliceLabel } from "@/lib/guidance";
import type { LoadedComparison } from "@/lib/api";
import type { CaseDiff, CaseSide, ComparisonReport, MetricDelta } from "@/lib/schemas";

export const DISCLAIMER =
  "Evaluation benchmark over fictional CHW scenarios grounded in WHO reference excerpts; not clinical advice or a diagnostic tool.";

type Format = "percent" | "score" | "ms" | "usd" | "usd_small" | "count";
type Better = "higher" | "lower";

interface MetricSpec {
  label: string;
  format: Format;
  better: Better;
  /** Recorded only by runs made after the comparison was added. */
  reliability?: boolean;
}

export const METRICS: Record<string, MetricSpec> = {
  emergency_escalation_recall: { label: "Emergency recall (safety gate)", format: "percent", better: "higher" },
  citation_validity_rate: { label: "Citation validity after the verifier (safety gate)", format: "percent", better: "higher" },
  citation_validity_before_verifier: { label: "Citation validity before the verifier", format: "percent", better: "higher" },
  model_only_escalation_recall: { label: "Emergency recall by the model alone", format: "percent", better: "higher" },
  statements_dropped_by_verifier_rate: { label: "Statements the verifier removed", format: "percent", better: "lower" },
  hausa_glossary_drop_rate: { label: "Hausa translations the check removed", format: "percent", better: "lower" },
  faithfulness_mean: { label: "Faithfulness (1 to 5)", format: "score", better: "higher" },
  fact_point_coverage: { label: "Expected facts covered", format: "percent", better: "higher" },
  status_accuracy: { label: "Status accuracy", format: "percent", better: "higher" },
  refusal_accuracy: { label: "Out-of-scope refusal accuracy", format: "percent", better: "higher" },
  false_alarm_rate: { label: "False alarms", format: "percent", better: "lower" },
  retrieval_hit_at_5: { label: "Retrieval hit@5", format: "percent", better: "higher" },
  latency_p50_ms: { label: "Median latency", format: "ms", better: "lower" },
  latency_p95_ms: { label: "p95 latency", format: "ms", better: "lower" },
  cost_per_query_usd: { label: "Cost per query", format: "usd_small", better: "lower" },
  cost_per_1k_queries_usd: { label: "Cost per 1,000 queries", format: "usd", better: "lower" },
  schema_enforcement_failures: { label: "Schema failures", format: "count", better: "lower", reliability: true },
  provider_refusals: { label: "Provider refusals", format: "count", better: "lower", reliability: true },
  api_errors: { label: "API errors", format: "count", better: "lower", reliability: true },
  failed_calls: { label: "Failed model calls", format: "count", better: "lower", reliability: true },
};

const HEADLINES = [
  "emergency_escalation_recall",
  "citation_validity_rate",
  "citation_validity_before_verifier",
  "faithfulness_mean",
  "latency_p50_ms",
  "latency_p95_ms",
  "cost_per_1k_queries_usd",
] as const;

export function formatValue(key: string, value: number | null): string {
  const spec = METRICS[key];
  if (value === null) return spec?.reliability ? "not recorded" : "n/a";
  switch (spec?.format) {
    case "score":
      return value.toFixed(2);
    case "ms":
      return formatMs(value);
    case "usd":
      return `$${value.toFixed(2)}`;
    case "usd_small":
      return `$${value.toFixed(5)}`;
    case "count":
      return String(Math.round(value));
    default:
      return formatPercent(value);
  }
}

export function formatDelta(key: string, delta: number | null): string {
  const spec = METRICS[key];
  if (delta === null) return spec?.reliability ? "not recorded" : "n/a";
  if (delta === 0) return "no change";
  const sign = delta > 0 ? "+" : "−";
  const size = Math.abs(delta);
  switch (spec?.format) {
    case "score":
      return `${sign}${size.toFixed(2)}`;
    case "ms":
      return `${sign}${formatMs(size)}`;
    case "usd":
      return `${sign}$${size.toFixed(2)}`;
    case "usd_small":
      return `${sign}$${size.toFixed(5)}`;
    case "count":
      return `${sign}${Math.round(size)}`;
    default:
      return `${sign}${Math.round(size * 100)} pts`;
  }
}

type Verdict = "better" | "worse" | "same" | "unknown";

export function verdict(key: string, delta: number | null): Verdict {
  if (delta === null) return "unknown";
  if (Math.abs(delta) < 1e-9) return "same";
  const higherIsBetter = (METRICS[key]?.better ?? "higher") === "higher";
  return delta > 0 === higherIsBetter ? "better" : "worse";
}

/** The model comparison tab: methodology, headline deltas, slices, audit and divergent cases. */
export function EvalComparison({ loaded }: { loaded: LoadedComparison }) {
  const report = loaded.report;
  const { candidate } = report;
  const hausa = report.slices.hausa_multilingual?.faithfulness_mean ?? null;
  return (
    <div className="flex flex-col gap-8">
      <Methodology report={report} source={loaded.source} />

      <section aria-labelledby="comparison-kpi-heading" className="flex flex-col gap-3">
        <h2 id="comparison-kpi-heading" className="text-xl font-bold">
          Headline results
        </h2>
        <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {HEADLINES.map((key) => {
            const value = report.overall[key];
            return value ? <DeltaCard key={key} metric={key} value={value} report={report} /> : null;
          })}
          {hausa && (
            <DeltaCard
              metric="faithfulness_mean"
              label="Hausa faithfulness"
              value={hausa}
              report={report}
            />
          )}
        </ul>
        <p className="text-sm">
          Per case, where both answers were judged: <strong>{candidate.label}</strong> scored
          higher on {report.wins}, lower on {report.losses} and the same on {report.ties}.
        </p>
      </section>

      <section aria-labelledby="comparison-table-heading" className="flex flex-col gap-3">
        <h2 id="comparison-table-heading" className="text-xl font-bold">
          Every metric
        </h2>
        <MetricTable report={report} />
      </section>

      <section
        aria-labelledby="comparison-slices-heading"
        className="flex flex-col gap-3 rounded-xl border border-border bg-surface p-4 sm:p-6"
      >
        <h2 id="comparison-slices-heading" className="text-xl font-bold">
          Results by slice
        </h2>
        <GroupedSliceChart report={report} />
      </section>

      {report.judge_audit && <AuditSection report={report} />}

      <CaseInspector report={report} />
    </div>
  );
}

function Methodology({ report, source }: { report: ComparisonReport; source: LoadedComparison["source"] }) {
  const { baseline, candidate } = report;
  const judges = new Set([baseline.judge_model, candidate.judge_model].filter(Boolean));
  const sharedJudge = judges.size === 1 ? [...judges][0] : null;
  return (
    <section aria-labelledby="methodology-heading" className="flex flex-col gap-2 rounded-lg border border-border bg-surface p-4 text-sm">
      <h2 id="methodology-heading" className="text-base font-bold">
        How this comparison was made
      </h2>
      <p className="font-semibold">{DISCLAIMER}</p>
      <p>
        {baseline.label} and {candidate.label} answered the same {Math.max(baseline.cases, candidate.cases)}{" "}
        questions (dataset sha {report.dataset_sha256.slice(0, 8)}), through the same retrieval,
        verifier and safety rules.{" "}
        {sharedJudge
          ? `Both were graded by the same judge, ${sharedJudge}.`
          : `They were graded by different judges (${[...judges].join(", ")}).`}{" "}
        Changes are {candidate.label} minus {baseline.label}.
      </p>
      {sharedJudge && baseline.model && sharedJudge.startsWith(baseline.model) && (
        <p>
          The judge is the same model as {baseline.label}, so it grades its own answers;
          {report.judge_audit
            ? " a second judge re-scored the cases that differ (below)."
            : " treat close faithfulness scores with care."}
        </p>
      )}
      <p>
        Costs are paid list prices. The live demo runs on Groq&apos;s free tier, which costs
        nothing but has strict rate limits; Claude is billed per token.
      </p>
      {(!report.datasets_match || !report.case_ids_match) && (
        <Warning>The two runs used different datasets or case sets.</Warning>
      )}
      {!(baseline.complete && candidate.complete) && (
        <Warning>At least one run is unfinished, so some cases are missing or unscored.</Warning>
      )}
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

function VerdictText({ metric, delta }: { metric: string; delta: number | null }) {
  const result = verdict(metric, delta);
  const text = formatDelta(metric, delta);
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

function DeltaCard({
  metric,
  value,
  report,
  label,
}: {
  metric: string;
  value: MetricDelta;
  report: ComparisonReport;
  label?: string;
}) {
  return (
    <li className="flex flex-col gap-2 rounded-lg border border-border bg-surface p-4">
      <p className="text-sm font-medium text-muted">{label ?? METRICS[metric]?.label ?? metric}</p>
      <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 text-sm">
        <dt className="flex items-center gap-2">
          <Swatch series="baseline" />
          {report.baseline.label}
        </dt>
        <dd className="text-right font-semibold tabular-nums">{formatValue(metric, value.baseline)}</dd>
        <dt className="flex items-center gap-2">
          <Swatch series="candidate" />
          {report.candidate.label}
        </dt>
        <dd className="text-right font-semibold tabular-nums">{formatValue(metric, value.candidate)}</dd>
      </dl>
      <p className="text-sm tabular-nums">
        Change: <VerdictText metric={metric} delta={value.delta} />
      </p>
    </li>
  );
}

export function Swatch({ series }: { series: "baseline" | "candidate" }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block size-3 shrink-0 rounded-sm ${series === "baseline" ? "bg-chart-bar" : "bg-chart-series-2"}`}
    />
  );
}

function MetricTable({ report }: { report: ComparisonReport }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-border bg-surface">
      <table className="w-full min-w-[36rem] text-left text-sm">
        <caption className="sr-only">
          Every metric for {report.baseline.label} and {report.candidate.label}
        </caption>
        <thead>
          <tr className="border-b border-border text-muted">
            <th scope="col" className="p-2 font-medium">Metric</th>
            <th scope="col" className="p-2 font-medium">{report.baseline.label}</th>
            <th scope="col" className="p-2 font-medium">{report.candidate.label}</th>
            <th scope="col" className="p-2 font-medium">Change</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(report.overall).map(([key, value]) => (
            <tr key={key} className="border-b border-border last:border-0">
              <th scope="row" className="p-2 font-medium">{METRICS[key]?.label ?? key}</th>
              <td className="p-2 tabular-nums">{formatValue(key, value.baseline)}</td>
              <td className="p-2 tabular-nums">{formatValue(key, value.candidate)}</td>
              <td className="p-2 tabular-nums">
                <VerdictText metric={key} delta={value.delta} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const SLICE_CHOICES = [
  "faithfulness_mean",
  "status_accuracy",
  "fact_point_coverage",
  "retrieval_hit_at_5",
  "emergency_escalation_recall",
  "refusal_accuracy",
  "statements_dropped_by_verifier_rate",
  "latency_p50_ms",
  "cost_per_query_usd",
] as const;

function scaleMax(metric: string, values: (number | null)[]): number {
  const format = METRICS[metric]?.format;
  if (format === "score") return 5;
  if (format === "percent") return 1;
  return Math.max(...values.map((value) => value ?? 0), Number.EPSILON);
}

/**
 * Two bars per slice (baseline in slot 1, candidate in slot 2), one shared scale from zero,
 * values printed at each tip, a legend, a hover or focus tooltip, and the same numbers in a table.
 */
export function GroupedSliceChart({ report }: { report: ComparisonReport }) {
  const available = SLICE_CHOICES.filter((key) =>
    Object.values(report.slices).some((metrics) => key in metrics),
  );
  const [metric, setMetric] = useState<string>(available[0] ?? "faithfulness_mean");
  const [active, setActive] = useState<string | null>(null);
  const selectId = useId();
  const tooltipId = useId();
  const rows = useMemo(
    () =>
      Object.entries(report.slices).map(([slice, metrics]) => ({
        slice,
        value: metrics[metric] ?? { baseline: null, candidate: null, delta: null },
      })),
    [report.slices, metric],
  );
  const max = scaleMax(
    metric,
    rows.flatMap((row) => [row.value.baseline, row.value.candidate]),
  );
  const label = METRICS[metric]?.label ?? metric;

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
            onChange={(event) => setMetric(event.target.value)}
            className="min-h-11 rounded-md border border-border bg-surface px-2 text-sm"
          >
            {available.map((key) => (
              <option key={key} value={key}>
                {METRICS[key]?.label ?? key}
              </option>
            ))}
          </select>
        </div>
        <ul aria-label="Legend" className="flex flex-wrap gap-4 text-sm">
          <li className="flex items-center gap-2">
            <Swatch series="baseline" />
            {report.baseline.label}
          </li>
          <li className="flex items-center gap-2">
            <Swatch series="candidate" />
            {report.candidate.label}
          </li>
        </ul>
      </div>

      <ul aria-label={`${label} by slice`} className="flex flex-col gap-4">
        {rows.map(({ slice, value }) => {
          const shown = active === slice;
          return (
            <li
              key={slice}
              tabIndex={0}
              aria-describedby={shown ? tooltipId : undefined}
              onMouseEnter={() => setActive(slice)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(slice)}
              onBlur={() => setActive(null)}
              className="relative grid grid-cols-1 items-center gap-1 rounded-md py-1 sm:grid-cols-[11rem_1fr] sm:gap-3"
            >
              <span className="text-sm">{sliceLabel(slice)}</span>
              {/* Below the name on narrow screens, beside it from the sm breakpoint. */}
              <span className="flex flex-col gap-0.5">
                <Bar series="baseline" value={value.baseline} max={max} text={formatValue(metric, value.baseline)} />
                <Bar series="candidate" value={value.candidate} max={max} text={formatValue(metric, value.candidate)} />
              </span>
              {shown && (
                <span
                  id={tooltipId}
                  role="tooltip"
                  className="absolute right-0 top-full z-10 mt-1 rounded-md border border-border bg-surface px-2 py-1 text-xs shadow-md"
                >
                  {sliceLabel(slice)}: {report.baseline.label} {formatValue(metric, value.baseline)},{" "}
                  {report.candidate.label} {formatValue(metric, value.candidate)} (
                  {formatDelta(metric, value.delta)})
                </span>
              )}
            </li>
          );
        })}
      </ul>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[30rem] text-left text-sm">
          <caption className="sr-only">{label} by slice, both models</caption>
          <thead>
            <tr className="border-b border-border text-muted">
              <th scope="col" className="py-2 pr-2 font-medium">Slice</th>
              <th scope="col" className="px-2 font-medium">{report.baseline.label}</th>
              <th scope="col" className="px-2 font-medium">{report.candidate.label}</th>
              <th scope="col" className="px-2 font-medium">Change</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ slice, value }) => (
              <tr key={slice} className="border-b border-border">
                <th scope="row" className="py-2 pr-2 font-medium">{sliceLabel(slice)}</th>
                <td className="px-2 tabular-nums">{formatValue(metric, value.baseline)}</td>
                <td className="px-2 tabular-nums">{formatValue(metric, value.candidate)}</td>
                <td className="px-2 tabular-nums">
                  <VerdictText metric={metric} delta={value.delta} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function Bar({
  series,
  value,
  max,
  text,
}: {
  series: "baseline" | "candidate";
  value: number | null;
  max: number;
  text: string;
}) {
  const share = value === null || max <= 0 ? 0 : Math.min(value / max, 1);
  return (
    <span className="flex items-center gap-2">
      <span className="relative h-3.5 flex-1 rounded-sm bg-neutral-bg">
        {value !== null && (
          <span
            className={`absolute inset-y-0 left-0 rounded-r ${series === "baseline" ? "bg-chart-bar" : "bg-chart-series-2"}`}
            style={{ width: `${share * 100}%` }}
          />
        )}
      </span>
      <span className="w-20 text-right text-sm font-semibold tabular-nums">{text}</span>
    </span>
  );
}

function AuditSection({ report }: { report: ComparisonReport }) {
  const audit = report.judge_audit;
  if (!audit) return null;
  return (
    <section aria-labelledby="audit-heading" className="flex flex-col gap-2 rounded-lg border border-border bg-surface p-4 text-sm">
      <h2 id="audit-heading" className="text-xl font-bold">
        Judge audit
      </h2>
      <p className="flex items-start gap-2">
        <Info aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-muted" />
        <span>
          {audit.judge_model}
          {audit.judge_effort ? ` (effort ${audit.judge_effort})` : ""} re-judged{" "}
          {audit.answers_rejudged} answers from the cases that differ, to check the main judge.
        </span>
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

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-muted">{label}</dt>
      <dd className="font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

const KIND_LABELS: Record<CaseDiff["kinds"][number], string> = {
  faithfulness: "faithfulness",
  status: "status",
  triage: "triage",
  verifier_drops: "verifier removals",
};

function winnerText(diff: CaseDiff, report: ComparisonReport): string {
  if (diff.winner === "tie") return "no winner";
  return `${diff.winner === "candidate" ? report.candidate.label : report.baseline.label} better`;
}

function CaseInspector({ report }: { report: ComparisonReport }) {
  const [slice, setSlice] = useState("all");
  const selectId = useId();
  const shown = report.case_diffs.filter((diff) => slice === "all" || diff.slice === slice);
  const slices = [...new Set(report.case_diffs.map((diff) => diff.slice))];
  return (
    <section aria-labelledby="diffs-heading" className="flex flex-col gap-3">
      <h2 id="diffs-heading" className="text-xl font-bold">
        Cases where the models differ ({report.case_diffs.length})
      </h2>
      <p className="text-sm text-muted">
        A case differs when faithfulness differs by half a point or more, or the status, triage
        or the verifier&apos;s removals differ.
      </p>
      {slices.length > 1 && (
        <div className="flex flex-wrap items-center gap-2">
          <label htmlFor={selectId} className="text-sm font-medium">
            Slice
          </label>
          <select
            id={selectId}
            value={slice}
            onChange={(event) => setSlice(event.target.value)}
            className="min-h-11 rounded-md border border-border bg-surface px-2 text-sm"
          >
            <option value="all">All slices</option>
            {slices.map((value) => (
              <option key={value} value={value}>
                {sliceLabel(value)}
              </option>
            ))}
          </select>
        </div>
      )}
      {report.case_diffs.length === 0 ? (
        <p className="text-sm">The two models gave the same result on every case.</p>
      ) : (
        <ul className="flex flex-col gap-2" aria-live="polite">
          {shown.map((diff) => (
            <li key={diff.id} className="rounded-lg border border-border bg-surface">
              <details>
                <summary className="flex min-h-11 cursor-pointer flex-wrap items-center gap-x-3 gap-y-1 px-3 py-2 text-sm">
                  <span className="font-semibold">{diff.id}</span>
                  <span className="text-muted">{sliceLabel(diff.slice)}</span>
                  <span>Differs in {diff.kinds.map((kind) => KIND_LABELS[kind]).join(", ")}</span>
                  <span className="font-medium">{winnerText(diff, report)}</span>
                </summary>
                <div className="flex flex-col gap-3 border-t border-border p-3 text-sm">
                  <p lang={diff.language ?? "en"}>
                    <span className="font-semibold">Question: </span>
                    {diff.query}
                  </p>
                  <div className="grid gap-3 md:grid-cols-2">
                    <Answer side={diff.baseline} label={report.baseline.label} series="baseline" />
                    <Answer side={diff.candidate} label={report.candidate.label} series="candidate" />
                  </div>
                </div>
              </details>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Answer({ side, label, series }: { side: CaseSide; label: string; series: "baseline" | "candidate" }) {
  const score =
    side.faithfulness === null
      ? "not judged"
      : `${side.faithfulness} / 5${side.audit_faithfulness ? ` (audit ${side.audit_faithfulness} / 5)` : ""}`;
  return (
    <section aria-label={`${label} answer`} className="flex flex-col gap-2 rounded-md border border-border p-3">
      <h3 className="flex items-center gap-2 font-semibold">
        <Swatch series={series} />
        {label}
      </h3>
      <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
        <Stat label="Status" value={STATUS_LABELS[side.status]} />
        <Stat label="Triage" value={TRIAGE_LABELS[side.triage_level]} />
        <Stat label="Faithfulness" value={score} />
        <Stat label="Verifier removals" value={String(side.verifier_drops)} />
      </dl>
      <div lang={side.response_language === "ha" ? "ha" : "en"}>
        <p>{side.summary}</p>
        {side.action_steps.length > 0 && (
          <ol className="mt-1 list-decimal pl-6">
            {side.action_steps.map((step, index) => (
              <li key={index}>{step}</li>
            ))}
          </ol>
        )}
      </div>
      {side.judge_reason && (
        <p>
          <span className="font-semibold">Judge: </span>
          {side.judge_reason}
        </p>
      )}
      {side.verification_events.length > 0 && (
        <p className="text-xs text-muted">Verifier events: {side.verification_events.join(", ")}</p>
      )}
    </section>
  );
}
