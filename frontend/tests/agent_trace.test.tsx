import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { AgentTracePanel } from "@/components/AgentTracePanel";
import { Assistant } from "@/components/Assistant";
import { queryVoice } from "@/lib/api";
import { SCENARIOS } from "@/lib/scenarios";
import { bodyOf, json, makeHealth, makeResponse, makeTrace, mockFetch } from "./fixtures";

function pill(name: string): HTMLElement {
  const term = screen.getByText(name, { selector: "dt" });
  return term.nextElementSibling as HTMLElement;
}

describe("AgentTracePanel", () => {
  test("summarises the run in pills", () => {
    render(<AgentTracePanel trace={makeTrace()} totalMs={13400} costUsd={0.039} />);
    expect(screen.getByRole("heading", { name: "How the agent worked" })).toBeInTheDocument();
    expect(pill("Steps")).toHaveTextContent("3");
    expect(pill("Tool calls")).toHaveTextContent("5");
    expect(pill("Passages inspected")).toHaveTextContent("4");
    expect(pill("Verifier corrections")).toHaveTextContent("1, fixed");
    expect(pill("Prompt cache hits")).toHaveTextContent("31%");
    expect(pill("Time and cost")).toHaveTextContent("13.4 s · $0.0390");
    expect(screen.getByText("Answer passed the verifier")).toBeInTheDocument();
    expect(screen.getByText("claude-sonnet-5-6 (effort low)")).toBeInTheDocument();
  });

  test("the steps open and close with the keyboard", async () => {
    render(<AgentTracePanel trace={makeTrace()} totalMs={13400} costUsd={0.039} />);
    const toggle = screen.getByRole("button", { name: "Show each step" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    const steps = document.getElementById(toggle.getAttribute("aria-controls") ?? "");
    expect(steps).not.toBeVisible();

    toggle.focus();
    await userEvent.keyboard("{Enter}");
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle).toHaveAccessibleName("Hide the steps");
    expect(steps).toBeVisible();

    expect(within(steps as HTMLElement).getAllByRole("listitem").length).toBeGreaterThan(3);
    expect(within(steps as HTMLElement).getByText("Measurement check")).toBeInTheDocument();
    expect(within(steps as HTMLElement).getByText("diarrhoea ORS zinc")).toBeInTheDocument();
    expect(within(steps as HTMLElement).getByText("breaths_per_minute 54: fast_breathing")).toBeInTheDocument();
    // The rejected first submission is marked with a word, not colour alone.
    expect(within(steps as HTMLElement).getByText("error")).toBeInTheDocument();

    await userEvent.keyboard(" ");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(steps).not.toBeVisible();
  });

  test("the verifier's feedback is shown when the agent corrected an answer", () => {
    render(<AgentTracePanel trace={makeTrace()} totalMs={1} costUsd={0} />);
    expect(screen.getByText(/The verifier sent the first answer back, and the agent fixed it/)).toBeInTheDocument();
    expect(screen.getByText("citation_hallucination_caught:who_imci_p999")).toBeInTheDocument();
  });

  test("no correction, an urgent measurement and a budget ending are each explained", () => {
    const trace = makeTrace({
      correction_attempts: 0,
      self_correction_succeeded: false,
      verifier_feedback: [],
      urgent_findings: ["severe_malnutrition_muac"],
      termination_reason: "step_budget_exhausted",
    });
    render(<AgentTracePanel trace={trace} totalMs={1} costUsd={0} />);
    expect(pill("Verifier corrections")).toHaveTextContent("None needed");
    expect(screen.queryByText(/sent the first answer back/)).not.toBeInTheDocument();
    expect(screen.getByText(/Red MUAC reading \(severe malnutrition\)/)).toBeInTheDocument();
    expect(screen.getByText("Stopped at the turn limit")).toBeInTheDocument();
  });
});

describe("answer mode", () => {
  test("agent mode is offered when the server has it, and its trace is shown", async () => {
    const { calls } = mockFetch({
      "GET /api/v1/health": () => json(makeHealth({ agent_mode: true })),
      "POST /api/v1/query/text": () => json(makeResponse({ mode: "agent", agent_trace: makeTrace() })),
    });
    render(<Assistant />);
    const agent = await screen.findByRole("radio", { name: /Agent \(multi-step\)/ });
    await screen.findByText(/Agent mode takes longer/);
    expect(agent).toBeEnabled();
    expect(screen.getByRole("radio", { name: /Standard \(fast\)/ })).toBeChecked();

    await userEvent.click(agent);
    await userEvent.type(screen.getByLabelText("Or type your question"), "zinc{Enter}");

    expect(await screen.findByRole("heading", { name: "How the agent worked" })).toBeInTheDocument();
    const query = calls.find((call) => call.key === "POST /api/v1/query/text");
    expect(bodyOf(query?.init)).toEqual({ query: "zinc", language_hint: null, mode: "agent" });
  });

  test("agent mode is disabled with a reason when the server does not have it", async () => {
    const { calls } = mockFetch({
      "GET /api/v1/health": () => json(makeHealth()),
      "POST /api/v1/query/text": () => json(makeResponse()),
    });
    render(<Assistant />);
    expect(await screen.findByText(/Agent mode is off on this server/)).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Agent \(multi-step\)/ })).toBeDisabled();

    await userEvent.type(screen.getByLabelText("Or type your question"), "zinc{Enter}");
    await screen.findByRole("region", { name: "Latest answer" });
    const query = calls.find((call) => call.key === "POST /api/v1/query/text");
    // No mode field at all, so a server older than agent mode accepts the request.
    expect(bodyOf(query?.init)).toEqual({ query: "zinc", language_hint: null });
    expect(screen.queryByRole("heading", { name: "How the agent worked" })).not.toBeInTheDocument();
  });

  const multi = SCENARIOS.find((scenario) => scenario.id === "multi-condition-agent");

  test("the multi-condition demo uses agent mode when it is available", async () => {
    const { calls } = mockFetch({
      "GET /api/v1/health": () => json(makeHealth({ agent_mode: true })),
      "POST /api/v1/query/text": () => json(makeResponse({ mode: "agent", agent_trace: makeTrace() })),
    });
    render(<Assistant />);
    await screen.findByText(/Agent mode takes longer/);
    await userEvent.click(screen.getByRole("button", { name: multi?.label }));

    await screen.findByRole("heading", { name: "How the agent worked" });
    const query = calls.find((call) => call.key === "POST /api/v1/query/text");
    expect(bodyOf(query?.init)).toEqual({ query: multi?.query, language_hint: "en", mode: "agent" });
    expect(screen.getByRole("radio", { name: /Agent \(multi-step\)/ })).toBeChecked();
  });

  test("the multi-condition demo still works in standard mode", async () => {
    const { calls } = mockFetch({
      "GET /api/v1/health": () => json(makeHealth()),
      "POST /api/v1/query/text": () => json(makeResponse()),
    });
    render(<Assistant />);
    await screen.findByText(/Agent mode is off/);
    await userEvent.click(screen.getByRole("button", { name: multi?.label }));

    await screen.findByRole("region", { name: "Latest answer" });
    const query = calls.find((call) => call.key === "POST /api/v1/query/text");
    expect(bodyOf(query?.init)).toEqual({ query: multi?.query, language_hint: "en" });
  });

  test("a voice question sends the mode only in agent mode", async () => {
    const transcription = {
      text: "zinc",
      detected_language: "en",
      provider: "whisper" as const,
      duration_seconds: 2,
      latency_ms: 300,
      confidence_warning: null,
    };
    const { calls } = mockFetch({
      "POST /api/v1/query/voice": () => json(makeResponse({ transcription })),
    });
    const audio = new Blob(["x"], { type: "audio/webm" });
    await queryVoice(audio, undefined, "agent");
    await queryVoice(audio);
    const forms = calls.map((call) => call.init?.body as FormData);
    expect(forms[0].get("mode")).toBe("agent");
    expect(forms[1].get("mode")).toBeNull();
  });
});
