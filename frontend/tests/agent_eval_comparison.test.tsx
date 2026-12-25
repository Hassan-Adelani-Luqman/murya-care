import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import {
  AgentEvalComparison,
  agentVerdict,
  formatAgentDelta,
  modesDiffer,
} from "@/components/AgentEvalComparison";
import { EvalDashboard } from "@/components/EvalDashboard";
import { fetchAgentComparison } from "@/lib/api";
import {
  json,
  makeAgentCase,
  makeAgentComparison,
  makeComparison,
  makeModeOutcome,
  makeReport,
  mockFetch,
} from "./fixtures";

function renderTab(report = makeAgentComparison(), source: "api" | "bundled" = "api") {
  return render(<AgentEvalComparison loaded={{ report, source }} />);
}

describe("fetchAgentComparison", () => {
  test("reads the API first", async () => {
    mockFetch({ "GET /api/v1/evals/agent-comparison": () => json(makeAgentComparison()) });
    const loaded = await fetchAgentComparison();
    expect(loaded?.source).toBe("api");
    expect(loaded?.report.trajectory.agent_cases).toBe(18);
  });

  test("falls back to the bundled copy when the API has none", async () => {
    mockFetch({
      "GET /api/v1/evals/agent-comparison": () =>
        json({ error: { code: "no_agent_comparison", message: "None yet." } }, 404),
      "GET /fallback_agent_comparison.json": () => json(makeAgentComparison()),
    });
    expect((await fetchAgentComparison())?.source).toBe("bundled");
  });

  test("is null, not an error, when there is none anywhere or it is malformed", async () => {
    mockFetch({
      "GET /fallback_agent_comparison.json": () => new Response("Not found", { status: 404 }),
    });
    expect(await fetchAgentComparison()).toBeNull();
    mockFetch({
      "GET /api/v1/evals/agent-comparison": () => json({ schema_version: 1, cases: "many" }),
      "GET /fallback_agent_comparison.json": () => json({ nope: true }),
    });
    expect(await fetchAgentComparison()).toBeNull();
  });
});

describe("benchmark tabs with the agent comparison", () => {
  test("the Agent vs RAG tab appears beside the others, and the keys reach it", async () => {
    mockFetch({
      "GET /api/v1/evals/latest": () => json(makeReport()),
      "GET /api/v1/evals/comparison": () => json(makeComparison()),
      "GET /api/v1/evals/agent-comparison": () => json(makeAgentComparison()),
    });
    render(<EvalDashboard />);
    const latest = await screen.findByRole("tab", { name: "Latest run" });
    expect(screen.getAllByRole("tab")).toHaveLength(3);

    latest.focus();
    await userEvent.keyboard("{End}");
    const agent = screen.getByRole("tab", { name: "Agent vs RAG" });
    expect(agent).toHaveFocus();
    expect(agent).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel")).toHaveAccessibleName("Agent vs RAG");
    expect(screen.getByRole("heading", { name: "How the agent worked" })).toBeInTheDocument();

    await userEvent.keyboard("{ArrowRight}");
    expect(latest).toHaveFocus();
  });

  test("the agent tab appears even without a model comparison", async () => {
    mockFetch({
      "GET /api/v1/evals/latest": () => json(makeReport()),
      "GET /api/v1/evals/agent-comparison": () => json(makeAgentComparison()),
    });
    render(<EvalDashboard />);
    await screen.findByRole("tab", { name: "Agent vs RAG" });
    expect(screen.getAllByRole("tab")).toHaveLength(2);
  });
});

describe("AgentEvalComparison", () => {
  test("says how it was made, with the shared model and judge", () => {
    renderTab();
    const method = screen.getByRole("region", { name: "How this comparison was made" });
    expect(method).toHaveTextContent("answered twice by claude-sonnet-5-6 (effort low)");
    expect(method).toHaveTextContent("same judge, openai/gpt-oss-120b (reasoning high)");
    expect(method).toHaveTextContent("emergency recall is reported but not gated");
    expect(within(method).queryByText(/offline run/)).not.toBeInTheDocument();
  });

  test("a mock or bundled report is flagged", () => {
    renderTab(makeAgentComparison({ mode: "mock", complete: false }), "bundled");
    expect(screen.getByText(/offline run with a scripted model/)).toBeInTheDocument();
    expect(screen.getByText(/The run is unfinished/)).toBeInTheDocument();
    expect(screen.getByText(/copy bundled with the site/)).toBeInTheDocument();
  });

  test("shows the three gates with words, not colour alone", () => {
    renderTab(
      makeAgentComparison({
        gates: {
          "agent.emergency_escalation_recall": { value: 0.75, target: 1, passed: false },
          "agent.post_verifier_citation_validity": { value: 1, target: 1, passed: true },
          "pipeline.post_verifier_citation_validity": { value: 1, target: 1, passed: true },
        },
      }),
    );
    expect(screen.getByText("Agent emergency recall: Fail")).toBeInTheDocument();
    expect(screen.getByText("75% (target 100%)")).toBeInTheDocument();
    expect(screen.getByText("Pipeline citation validity: Pass")).toBeInTheDocument();
  });

  test("headline cards compare the modes and say which is better", () => {
    renderTab();
    const card = screen.getByText("Expected facts covered, several conditions").closest("li");
    expect(card).not.toBeNull();
    const content = within(card as HTMLElement);
    expect(content.getByText("50%")).toBeInTheDocument();
    expect(content.getByText("85%")).toBeInTheDocument();
    expect(card).toHaveTextContent("+35 pts (better)");
    const cost = screen.getByText("Cost per 1,000 questions").closest("li");
    expect(cost).toHaveTextContent("+$22.00 (worse)");
    expect(screen.getByText(/0.91 percentage points more expected facts/)).toBeInTheDocument();
  });

  test("shows how the agent worked", () => {
    renderTab();
    const section = screen.getByRole("heading", { name: "How the agent worked" }).parentElement;
    const stats = within(section as HTMLElement);
    expect(stats.getByText("Questions that reached the agent").nextElementSibling).toHaveTextContent("18");
    expect(stats.getByText("Steps, mean / p95").nextElementSibling).toHaveTextContent("2.4 / 3.0");
    expect(stats.getByText("Prompt cache read ratio").nextElementSibling).toHaveTextContent("42%");
    expect(section).toHaveTextContent("verified submission: 17");
  });

  test("the slice chart has a legend, a table, a metric picker and a focus tooltip", async () => {
    renderTab();
    expect(screen.getByRole("list", { name: "Legend" })).toHaveTextContent("Standard pipeline");
    const table = screen.getByRole("table", { name: /by slice, both modes/ });
    expect(within(table).getByRole("rowheader", { name: "Several conditions" })).toBeInTheDocument();

    await userEvent.selectOptions(screen.getByLabelText("Metric"), "emergency_escalation_recall");
    const row = within(table).getByRole("rowheader", { name: "Measurement cutoffs" }).closest("tr");
    expect(row).toHaveTextContent("0%");
    expect(row).toHaveTextContent("+100 pts (better)");

    const bars = screen.getByRole("list", { name: "Emergency recall by slice" });
    const first = within(bars).getAllByRole("listitem")[0];
    act(() => first.focus());
    expect(screen.getByRole("tooltip")).toHaveTextContent("Several conditions: Standard pipeline");
  });

  test("cases where the modes differ are shown first, side by side", async () => {
    renderTab();
    expect(screen.getByRole("radio", { name: "Where the modes differ (2)" })).toBeChecked();
    expect(screen.getByText("agent_001")).toBeInTheDocument();
    expect(screen.queryByText("agent_016")).not.toBeInTheDocument();

    await userEvent.click(screen.getByText("agent_008"));
    const row = within(screen.getByText("agent_008").closest("li") as HTMLElement);
    const pipeline = row.getByRole("region", { name: "Standard pipeline answer" });
    expect(pipeline).toHaveTextContent("Forbidden: miss emergency");
    const agent = row.getByRole("region", { name: "Agent answer" });
    expect(agent).toHaveTextContent("Emergency: refer now");
    expect(agent).toHaveTextContent("Danger-sign screen → Measurement check");

    await userEvent.click(screen.getByRole("radio", { name: "All (3)" }));
    expect(screen.getByText("agent_016")).toBeInTheDocument();
  });
});

describe("judge audit", () => {
  test("an audited report shows the agreement and each audit score", async () => {
    const report = makeAgentComparison({
      judge_audit: {
        judge_model: "claude-opus-5-6",
        judge_effort: "medium",
        answers_rejudged: 6,
        exact_agreement: 0.5,
        within_one_point: 1,
        mean_absolute_difference: 0.5,
        cost_usd: 0.31,
      },
    });
    report.cases[0] = {
      ...report.cases[0],
      agent: { ...report.cases[0].agent, faithfulness: 4, audit_faithfulness: 5 },
    };
    renderTab(report);
    const audit = screen.getByRole("region", { name: "Judge audit" });
    expect(audit).toHaveTextContent("claude-opus-5-6 (effort medium) re-judged 6 answers");
    expect(within(audit).getByText("Same score").nextElementSibling).toHaveTextContent("50%");
    expect(within(audit).getByText("Audit cost").nextElementSibling).toHaveTextContent("$0.31");
    await userEvent.click(screen.getByText("agent_001"));
    const row = within(screen.getByText("agent_001").closest("li") as HTMLElement);
    expect(row.getByRole("region", { name: "Agent answer" })).toHaveTextContent("4 / 5 (audit 5 / 5)");
  });

  test("no audit section without an audit", () => {
    renderTab();
    expect(screen.queryByRole("region", { name: "Judge audit" })).not.toBeInTheDocument();
  });
});

describe("comparison helpers", () => {
  test("deltas read as points, money and time", () => {
    expect(formatAgentDelta("fact_point_coverage", 0.35)).toBe("+35 pts");
    expect(formatAgentDelta("cost_per_1k_queries_usd", -2)).toBe("−$2.00");
    expect(formatAgentDelta("latency_p50_ms", 7000)).toBe("+7.0 s");
    expect(formatAgentDelta("faithfulness_mean", 0)).toBe("no change");
    expect(formatAgentDelta("faithfulness_mean", null)).toBe("n/a");
  });

  test("lower is better for cost, latency and false alarms", () => {
    expect(agentVerdict("cost_per_1k_queries_usd", 5)).toBe("worse");
    expect(agentVerdict("false_alarm_rate", -0.1)).toBe("better");
    expect(agentVerdict("emergency_escalation_recall", 0.4)).toBe("better");
    expect(agentVerdict("status_accuracy", null)).toBe("unknown");
  });

  test("two answers differ on status, referral, facts, faithfulness or violations", () => {
    const same = makeAgentCase({ agent: makeModeOutcome({ mode: "agent" }) });
    expect(modesDiffer(same)).toBe(false);
    const referral = makeAgentCase({
      agent: makeModeOutcome({ mode: "agent", escalation_ok: false }),
    });
    expect(modesDiffer(referral)).toBe(true);
  });
});
