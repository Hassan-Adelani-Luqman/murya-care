import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { DISCLAIMER, formatDelta, verdict } from "@/components/EvalComparison";
import { EvalDashboard } from "@/components/EvalDashboard";
import { fetchEvalComparison } from "@/lib/api";
import { json, makeComparison, makeReport, mockFetch } from "./fixtures";

const BOTH = {
  "GET /api/v1/evals/latest": () => json(makeReport()),
  "GET /api/v1/evals/comparison": () => json(makeComparison()),
};

async function openComparison() {
  mockFetch(BOTH);
  render(<EvalDashboard />);
  const tab = await screen.findByRole("tab", { name: /Model comparison/ });
  await userEvent.click(tab);
  return tab;
}

describe("fetchEvalComparison", () => {
  test("reads the API first", async () => {
    mockFetch({ "GET /api/v1/evals/comparison": () => json(makeComparison()) });
    const loaded = await fetchEvalComparison();
    expect(loaded?.source).toBe("api");
    expect(loaded?.report.candidate.label).toBe("Claude Sonnet 5.6");
  });

  test("falls back to the bundled copy when the API has none", async () => {
    mockFetch({
      "GET /api/v1/evals/comparison": () =>
        json({ error: { code: "no_comparison_report", message: "None yet." } }, 404),
      "GET /fallback_comparison.json": () => json(makeComparison()),
    });
    expect((await fetchEvalComparison())?.source).toBe("bundled");
  });

  test("is null, not an error, when there is no comparison anywhere", async () => {
    mockFetch({ "GET /fallback_comparison.json": () => new Response("Not found", { status: 404 }) });
    expect(await fetchEvalComparison()).toBeNull();
  });

  test("rejects a report that does not match the schema", async () => {
    mockFetch({
      "GET /api/v1/evals/comparison": () => json({ schema_version: 1, wins: "many" }),
      "GET /fallback_comparison.json": () => json({ nope: true }),
    });
    expect(await fetchEvalComparison()).toBeNull();
  });
});

describe("benchmark tabs", () => {
  test("there is no tab bar without a comparison", async () => {
    mockFetch({ "GET /api/v1/evals/latest": () => json(makeReport()) });
    render(<EvalDashboard />);
    expect(await screen.findByText("Emergency escalation recall: Pass")).toBeInTheDocument();
    expect(screen.queryByRole("tablist")).not.toBeInTheDocument();
  });

  test("the latest run is shown first, and the comparison is one click away", async () => {
    mockFetch(BOTH);
    render(<EvalDashboard />);
    const latest = await screen.findByRole("tab", { name: "Latest run" });
    expect(latest).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel")).toHaveTextContent("Emergency escalation recall: Pass");

    const comparison = screen.getByRole("tab", {
      name: "Model comparison (Claude Sonnet 5.6 vs gpt-oss-120b)",
    });
    expect(comparison).toHaveAttribute("tabindex", "-1");
    await userEvent.click(comparison);
    expect(comparison).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel")).toHaveAccessibleName(/Model comparison/);
    expect(screen.getByText(DISCLAIMER)).toBeInTheDocument();
  });

  test("arrow keys, Home and End move between tabs", async () => {
    mockFetch(BOTH);
    render(<EvalDashboard />);
    const latest = await screen.findByRole("tab", { name: "Latest run" });
    latest.focus();
    await userEvent.keyboard("{ArrowRight}");
    const comparison = screen.getByRole("tab", { name: /Model comparison/ });
    expect(comparison).toHaveFocus();
    expect(comparison).toHaveAttribute("aria-selected", "true");
    await userEvent.keyboard("{Home}");
    expect(latest).toHaveFocus();
    await userEvent.keyboard("{End}");
    expect(comparison).toHaveFocus();
    await userEvent.keyboard("{ArrowRight}");
    expect(latest).toHaveFocus(); // wraps around
  });

  test("the comparison still opens when the latest report cannot load", async () => {
    mockFetch({ "GET /api/v1/evals/comparison": () => json(makeComparison()) });
    render(<EvalDashboard />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot reach the MuryaCare server");
    await userEvent.click(screen.getByRole("tab", { name: /Model comparison/ }));
    expect(screen.getByText(DISCLAIMER)).toBeInTheDocument();
  });
});

describe("EvalComparison", () => {
  test("states the method: same questions, same judge, which grades its own answers", async () => {
    await openComparison();
    const method = screen.getByRole("region", { name: "How this comparison was made" });
    expect(method).toHaveTextContent("answered the same 45 questions");
    expect(method).toHaveTextContent("Both were graded by the same judge, openai/gpt-oss-120b");
    expect(method).toHaveTextContent("grades its own answers");
    expect(method).toHaveTextContent("Groq's free tier");
  });

  test("headline cards give both values and say which way is better in words", async () => {
    await openComparison();
    const cards = within(screen.getByRole("region", { name: "Headline results" }));
    const faithfulness = cards.getByText("Faithfulness (1 to 5)").closest("li");
    expect(faithfulness).toHaveTextContent("4.11");
    expect(faithfulness).toHaveTextContent("+0.39 (better)");
    // Latency and cost: higher is worse.
    expect(cards.getByText("Median latency").closest("li")).toHaveTextContent("+3.1 s (worse)");
    expect(cards.getByText("Cost per 1,000 queries").closest("li")).toHaveTextContent("+$29.53 (worse)");
    expect(cards.getByText("Emergency recall (safety gate)").closest("li")).toHaveTextContent("no change");
    expect(cards.getByText("Hausa faithfulness").closest("li")).toHaveTextContent("+0.51 (better)");
    expect(screen.getByText(/scored\s+higher on 6, lower on 2 and the same on 20/)).toBeInTheDocument();
  });

  test("reliability the baseline did not record says so", async () => {
    await openComparison();
    const table = screen.getByRole("table", { name: /Every metric for gpt-oss-120b/ });
    const row = within(table).getByRole("row", { name: /Schema failures/ });
    expect(row).toHaveTextContent("not recorded");
  });

  test("the slice chart has a legend, values, a tooltip and a table, and follows the metric", async () => {
    await openComparison();
    const chartSection = screen.getByRole("region", { name: "Results by slice" });
    const legend = within(chartSection).getByRole("list", { name: "Legend" });
    expect(legend).toHaveTextContent("gpt-oss-120b");
    expect(legend).toHaveTextContent("Claude Sonnet 5.6");

    const bars = within(chartSection).getByRole("list", { name: "Faithfulness (1 to 5) by slice" });
    expect(bars).toHaveTextContent("3.89");
    expect(bars).toHaveTextContent("4.40");
    const hausa = within(bars).getAllByRole("listitem")[1];
    await userEvent.hover(hausa);
    expect(screen.getByRole("tooltip")).toHaveTextContent(
      "Hausa & code-switched: gpt-oss-120b 3.89, Claude Sonnet 5.6 4.40 (+0.51)",
    );
    expect(within(chartSection).getByRole("table", { name: /by slice, both models/ })).toBeInTheDocument();

    await userEvent.selectOptions(within(chartSection).getByLabelText("Metric"), "status_accuracy");
    expect(within(chartSection).getByRole("list", { name: "Status accuracy by slice" })).toHaveTextContent(
      "90%",
    );
  });

  test("the judge audit is reported", async () => {
    await openComparison();
    const audit = screen.getByRole("region", { name: "Judge audit" });
    expect(audit).toHaveTextContent("claude-opus-5-6 (effort medium) re-judged 3 answers");
    expect(audit).toHaveTextContent("67%");
    expect(audit).toHaveTextContent("$0.84");
  });

  test("divergent cases open to both answers, in the right language", async () => {
    await openComparison();
    const cases = screen.getByRole("region", { name: "Cases where the models differ (2)" });
    expect(cases).toHaveTextContent("eval_022");
    expect(cases).toHaveTextContent("Claude Sonnet 5.6 better");
    expect(cases).toHaveTextContent("gpt-oss-120b better");
    await userEvent.click(within(cases).getByText("eval_022"));

    const hausaCase = within(within(cases).getByText("eval_022").closest("li") as HTMLElement);
    const hausaQuestion = hausaCase.getByText("Yaro dan shekara daya yana zawo.");
    expect(hausaQuestion.closest("p")).toHaveAttribute("lang", "ha");
    const baseline = hausaCase.getByRole("region", { name: "gpt-oss-120b answer" });
    expect(baseline).toHaveTextContent("1 / 5 (audit 2 / 5)");
    expect(within(baseline).getByText("ORS da zinc don zazzaɓi.").closest("div")).toHaveAttribute("lang", "ha");
    const candidate = hausaCase.getByRole("region", { name: "Claude Sonnet 5.6 answer" });
    expect(candidate).toHaveTextContent("5 / 5 (audit 5 / 5)");

    await userEvent.selectOptions(within(cases).getByLabelText("Slice"), "emergency_red_flag");
    expect(cases).not.toHaveTextContent("eval_022");
    expect(cases).toHaveTextContent("eval_031");
  });

  test("warns when the runs are not comparable or not finished", async () => {
    mockFetch({
      "GET /api/v1/evals/latest": () => json(makeReport()),
      "GET /api/v1/evals/comparison": () =>
        json(makeComparison({ datasets_match: false, case_diffs: [] })),
    });
    render(<EvalDashboard />);
    await userEvent.click(await screen.findByRole("tab", { name: /Model comparison/ }));
    expect(screen.getByText("The two runs used different datasets or case sets.")).toBeInTheDocument();
    expect(screen.getByText("The two models gave the same result on every case.")).toBeInTheDocument();
  });
});

describe("comparison formatting", () => {
  test("deltas read in points, scores, time and money, with a direction", () => {
    expect(formatDelta("citation_validity_before_verifier", 0.03)).toBe("+3 pts");
    expect(formatDelta("faithfulness_mean", -0.25)).toBe("−0.25");
    expect(formatDelta("latency_p95_ms", 6314)).toBe("+6.3 s");
    expect(formatDelta("schema_enforcement_failures", null)).toBe("not recorded");
    expect(formatDelta("faithfulness_mean", null)).toBe("n/a");
    expect(verdict("false_alarm_rate", 0.05)).toBe("worse");
    expect(verdict("statements_dropped_by_verifier_rate", -0.1)).toBe("better");
    expect(verdict("faithfulness_mean", 0)).toBe("same");
    expect(verdict("faithfulness_mean", null)).toBe("unknown");
  });
});
