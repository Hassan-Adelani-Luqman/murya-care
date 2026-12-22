"use client";

import { useId, useState } from "react";
import { formatMs, formatPercent, sliceLabel } from "@/lib/guidance";
import type { Metrics } from "@/lib/schemas";

export interface BarDatum {
  key: string;
  label: string;
  value: number | null;
  display: string;
  detail: string;
}

/**
 * Horizontal single-series bars: one hue, value at the tip, recessive track.
 * Hover or keyboard focus shows a tooltip; the paired table carries the same numbers.
 */
export function BarList({ data, max, label }: { data: BarDatum[]; max: number; label: string }) {
  const [active, setActive] = useState<string | null>(null);
  const tooltipId = useId();
  return (
    <ul aria-label={label} className="flex flex-col gap-3">
      {data.map((datum) => {
        const share = datum.value === null || max <= 0 ? 0 : Math.min(datum.value / max, 1);
        const shown = active === datum.key;
        return (
          <li
            key={datum.key}
            tabIndex={0}
            aria-describedby={shown ? tooltipId : undefined}
            onMouseEnter={() => setActive(datum.key)}
            onMouseLeave={() => setActive(null)}
            onFocus={() => setActive(datum.key)}
            onBlur={() => setActive(null)}
            className="relative grid grid-cols-[minmax(7rem,11rem)_1fr] items-center gap-3 rounded-md py-1 sm:grid-cols-[11rem_1fr]"
          >
            <span className="text-sm">{datum.label}</span>
            <span className="flex items-center gap-2">
              <span className="relative h-5 flex-1 rounded-sm bg-neutral-bg">
                {datum.value !== null && (
                  <span
                    className="absolute inset-y-0 left-0 rounded-r bg-chart-bar"
                    style={{ width: `${share * 100}%` }}
                  />
                )}
              </span>
              <span className="w-14 text-right text-sm font-semibold tabular-nums">{datum.display}</span>
            </span>
            {shown && (
              <span
                id={tooltipId}
                role="tooltip"
                className="absolute right-0 top-full z-10 mt-1 rounded-md border border-border bg-surface px-2 py-1 text-xs shadow-md"
              >
                {datum.label}: {datum.display} · {datum.detail}
              </span>
            )}
          </li>
        );
      })}
    </ul>
  );
}

type SliceMetricKey =
  | "status_accuracy"
  | "retrieval_hit_at_5"
  | "citation_validity_rate"
  | "faithfulness_mean"
  | "emergency_escalation_recall"
  | "refusal_accuracy"
  | "latency_p50_ms";

const SLICE_METRICS: readonly { key: SliceMetricKey; label: string; max: number | null }[] = [
  { key: "status_accuracy", label: "Status accuracy", max: 1 },
  { key: "retrieval_hit_at_5", label: "Retrieval hit@5", max: 1 },
  { key: "citation_validity_rate", label: "Citation validity", max: 1 },
  { key: "faithfulness_mean", label: "Faithfulness (1–5)", max: 5 },
  { key: "emergency_escalation_recall", label: "Emergency recall", max: 1 },
  { key: "refusal_accuracy", label: "Refusal accuracy", max: 1 },
  { key: "latency_p50_ms", label: "Median latency", max: null },
];

function formatMetric(key: SliceMetricKey, value: number | null): string {
  if (key === "faithfulness_mean") return value === null ? "n/a" : value.toFixed(2);
  if (key === "latency_p50_ms") return formatMs(value);
  return formatPercent(value);
}

/** Per-slice comparison of one chosen metric, with a full table of every metric. */
export function SliceChart({ slices }: { slices: Record<string, Metrics> }) {
  const [metricKey, setMetricKey] = useState<SliceMetricKey>("status_accuracy");
  const selectId = useId();
  const metric = SLICE_METRICS.find((item) => item.key === metricKey) ?? SLICE_METRICS[0];
  const entries = Object.entries(slices);
  const values = entries.map(([, metrics]) => metrics[metricKey]);
  const max = metric.max ?? Math.max(1, ...values.map((value) => value ?? 0));
  const data: BarDatum[] = entries.map(([slice, metrics]) => ({
    key: slice,
    label: sliceLabel(slice),
    value: metrics[metricKey],
    display: formatMetric(metricKey, metrics[metricKey]),
    detail: `${metrics.cases} cases`,
  }));

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor={selectId} className="text-sm font-medium">
          Metric
        </label>
        <select
          id={selectId}
          value={metricKey}
          onChange={(event) => setMetricKey(event.target.value as SliceMetricKey)}
          className="min-h-11 rounded-md border border-border bg-surface px-2 text-sm"
        >
          {SLICE_METRICS.map((item) => (
            <option key={item.key} value={item.key}>
              {item.label}
            </option>
          ))}
        </select>
      </div>
      <BarList data={data} max={max} label={`${metric.label} by slice`} />
      <div className="overflow-x-auto">
        <table className="w-full min-w-[40rem] text-left text-sm">
          <caption className="sr-only">Every metric by slice</caption>
          <thead>
            <tr className="border-b border-border text-muted">
              <th scope="col" className="py-2 pr-2 font-medium">Slice</th>
              <th scope="col" className="px-2 font-medium">Cases</th>
              {SLICE_METRICS.map((item) => (
                <th key={item.key} scope="col" className="px-2 font-medium">
                  {item.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {entries.map(([slice, metrics]) => (
              <tr key={slice} className="border-b border-border">
                <th scope="row" className="py-2 pr-2 font-medium">{sliceLabel(slice)}</th>
                <td className="px-2 tabular-nums">{metrics.cases}</td>
                {SLICE_METRICS.map((item) => (
                  <td key={item.key} className="px-2 tabular-nums">
                    {formatMetric(item.key, metrics[item.key])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

const STAGE_LABELS: Record<string, string> = {
  asr_ms: "Speech to text",
  safety_ms: "Safety checks",
  retrieval_ms: "Retrieval",
  generation_ms: "Generation",
  verification_ms: "Verification",
  total_ms: "Total",
};

/** Median time per pipeline stage, with p50 and p95 in the table. */
export function StageLatencyChart({ metrics }: { metrics: Metrics }) {
  const stages = Object.keys(metrics.stage_p50_ms).filter((stage) => stage !== "total_ms");
  if (stages.length === 0) {
    return <p className="text-sm text-muted">No stage timings in this report.</p>;
  }
  const max = Math.max(...stages.map((stage) => metrics.stage_p95_ms[stage] ?? 0), 1);
  const data: BarDatum[] = stages.map((stage) => ({
    key: stage,
    label: STAGE_LABELS[stage] ?? stage,
    value: metrics.stage_p50_ms[stage] ?? null,
    display: formatMs(metrics.stage_p50_ms[stage]),
    detail: `p95 ${formatMs(metrics.stage_p95_ms[stage])}`,
  }));
  return (
    <div className="flex flex-col gap-4">
      <BarList data={data} max={max} label="Median latency by pipeline stage" />
      <table className="w-full text-left text-sm">
        <caption className="sr-only">Latency by pipeline stage</caption>
        <thead>
          <tr className="border-b border-border text-muted">
            <th scope="col" className="py-2 font-medium">Stage</th>
            <th scope="col" className="font-medium">Median (p50)</th>
            <th scope="col" className="font-medium">p95</th>
          </tr>
        </thead>
        <tbody>
          {[...stages, "total_ms"].filter((stage) => stage in metrics.stage_p50_ms).map((stage) => (
            <tr key={stage} className="border-b border-border">
              <th scope="row" className="py-2 font-medium">{STAGE_LABELS[stage] ?? stage}</th>
              <td className="tabular-nums">{formatMs(metrics.stage_p50_ms[stage])}</td>
              <td className="tabular-nums">{formatMs(metrics.stage_p95_ms[stage])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
