import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { Assistant } from "@/components/Assistant";
import { CitationDrawer } from "@/components/CitationDrawer";
import { EvalDashboard } from "@/components/EvalDashboard";
import { FeedbackBar } from "@/components/FeedbackBar";
import { GuidanceCard } from "@/components/GuidanceCard";
import { LanguageSelector } from "@/components/LanguageSelector";
import { ListenButton } from "@/components/ListenButton";
import { TriageBanner } from "@/components/TriageBanner";
import { VoiceRecorder } from "@/components/VoiceRecorder";
import { SCENARIOS } from "@/lib/scenarios";
import { groupCitations } from "@/lib/guidance";
import {
  EMERGENCY_GUIDANCE,
  PASSAGE,
  ZINC_QUOTE,
  bodyOf,
  json,
  makeGuidance,
  makeHealth,
  makeReport,
  makeResponse,
  mockFetch,
} from "./fixtures";

const SOURCE = groupCitations(makeGuidance().citations)[0];

describe("TriageBanner", () => {
  test("an emergency is announced as an alert, with a text label and the reason", () => {
    render(
      <TriageBanner
        level="EMERGENCY"
        escalationRequired
        escalationReason="Convulsions are a danger sign."
        language="en"
      />,
    );
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Emergency: refer now");
    expect(alert).toHaveTextContent("Convulsions are a danger sign.");
  });

  test("routine care is a polite status, never an alert", () => {
    render(<TriageBanner level="ROUTINE" escalationRequired={false} escalationReason={null} language="en" />);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Routine care");
  });

  test("each level has its own label, so colour is never the only cue", () => {
    const labels = (["ROUTINE", "URGENT_FOLLOWUP", "EMERGENCY", "OUT_OF_SCOPE"] as const).map((level) => {
      const { unmount } = render(
        <TriageBanner level={level} escalationRequired={false} escalationReason={null} language="en" />,
      );
      const text = document.querySelector(`[data-triage="${level}"]`)?.textContent;
      unmount();
      return text;
    });
    expect(new Set(labels).size).toBe(4);
  });
});

describe("GuidanceCard", () => {
  test("shows the answer in order: steps numbered, danger signs, sources", async () => {
    const onOpen = vi.fn();
    render(<GuidanceCard response={makeResponse()} speechAvailable onOpenSource={onOpen} />);

    expect(screen.getByText(/Give zinc 1\/2 tablet \(10 mg\) once a day/)).toBeInTheDocument();
    const steps = screen.getByRole("heading", { name: "Action steps" }).nextElementSibling as HTMLElement;
    expect(steps.tagName).toBe("OL");
    expect(within(steps).getAllByRole("listitem")).toHaveLength(2);
    expect(screen.getByText("Blood in stool")).toBeInTheDocument();
    expect(screen.getByText("Decision support only. Check the printed guideline.")).toBeInTheDocument();

    const chip = screen.getByRole("button", { name: /Source: Caring for the Sick Child.*page 58/ });
    expect(chip).toHaveTextContent("WHO-CHW-2011 p.58");
    await userEvent.click(chip);
    expect(onOpen).toHaveBeenCalledWith(SOURCE);
  });

  test("a refusal says why and lists no steps", () => {
    const response = makeResponse({
      guidance: makeGuidance({
        status: "REFUSED_OUT_OF_SCOPE",
        triage_level: "OUT_OF_SCOPE",
        summary: "MuryaCare only covers community child and maternal health.",
        action_steps: [],
        danger_signs_to_watch: [],
        citations: [],
      }),
    });
    render(<GuidanceCard response={response} speechAvailable onOpenSource={vi.fn()} />);
    expect(screen.getByText("Not answered: outside the guidelines")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Action steps" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Verified sources" })).not.toBeInTheDocument();
  });

  test("two quotes from one passage give one chip, and the drawer shows both", async () => {
    const [first] = makeGuidance().citations;
    const second = { ...first, quote: "Age 6 months up to 5 years: 1 tablet (20 mg) daily for 10 days" };
    const onOpen = vi.fn();
    const response = makeResponse({ guidance: makeGuidance({ citations: [first, second, first] }) });
    render(<GuidanceCard response={response} speechAvailable onOpenSource={onOpen} />);
    const chips = screen.getAllByRole("button", { name: /^Source:/ });
    expect(chips).toHaveLength(1);
    await userEvent.click(chips[0]);
    const source = onOpen.mock.calls[0][0];
    expect(source.quotes).toEqual([first.quote, second.quote]);

    mockFetch({ "GET /api/v1/guidelines/who_chw_2011_p058_c001": () => json(PASSAGE) });
    render(<CitationDrawer source={source} onClose={vi.fn()} />);
    await screen.findByRole("link", { name: /Open the WHO source document/ });
    expect(document.querySelectorAll("mark")).toHaveLength(2);
    expect(screen.getByRole("heading", { name: "Verified quotes" })).toBeInTheDocument();
  });

  test("a failed model call is not blamed on the guidelines", () => {
    const base = makeResponse();
    const response = makeResponse({
      guidance: makeGuidance({
        status: "REFUSED_INSUFFICIENT_EVIDENCE",
        triage_level: "OUT_OF_SCOPE",
        summary: "MuryaCare cannot prepare an answer right now.",
        action_steps: [],
        citations: [],
      }),
      telemetry: { ...base.telemetry, generation_failed: true },
    });
    render(<GuidanceCard response={response} speechAvailable onOpenSource={vi.fn()} />);
    expect(screen.getByText(/the answer service is unavailable/)).toBeInTheDocument();
    expect(screen.queryByText(/do not cover this/)).not.toBeInTheDocument();
  });

  test("a voice answer shows what was heard and any recogniser warning", () => {
    const response = makeResponse({
      transcription: {
        text: "zinc for baby",
        detected_language: "en",
        provider: "whisper",
        duration_seconds: 1.2,
        latency_ms: 300,
        confidence_warning: "The recording was very short.",
      },
    });
    render(<GuidanceCard response={response} speechAvailable onOpenSource={vi.fn()} />);
    expect(screen.getByText("zinc for baby")).toBeInTheDocument();
    expect(screen.getByText("The recording was very short.")).toBeInTheDocument();
  });

  test("Hausa answers are marked as Hausa for screen readers", () => {
    const response = makeResponse({
      guidance: makeGuidance({ response_language: "ha", summary: "Ka ba shi zinc." }),
    });
    render(<GuidanceCard response={response} speechAvailable onOpenSource={vi.fn()} />);
    expect(screen.getByText("Ka ba shi zinc.")).toHaveAttribute("lang", "ha");
  });

  test("latency and cost sit in a collapsible section", async () => {
    render(<GuidanceCard response={makeResponse()} speechAvailable onOpenSource={vi.fn()} />);
    const summary = screen.getByText(/Latency 1\.4 s · Cost \$0\.0009/);
    await userEvent.click(summary);
    expect(screen.getByText("Generation")).toBeVisible();
    expect(screen.getByText("1 of 1")).toBeInTheDocument();
  });
});

describe("CitationDrawer", () => {
  test("loads the passage, highlights the quote and warns it is not clinically reviewed", async () => {
    mockFetch({ "GET /api/v1/guidelines/who_chw_2011_p058_c001": () => json(PASSAGE) });
    render(<CitationDrawer source={SOURCE} onClose={vi.fn()} />);

    const dialog = screen.getByRole("dialog", { name: SOURCE.doc_title });
    expect(dialog).toHaveAttribute("aria-modal", "true");
    const mark = await within(dialog).findByText(ZINC_QUOTE, { selector: "mark" });
    expect(mark).toBeInTheDocument();
    expect(within(dialog).getByText(/not yet reviewed by a clinician/)).toBeInTheDocument();
    expect(within(dialog).getByRole("link", { name: /Open the WHO source document/ })).toHaveAttribute(
      "href",
      PASSAGE.source_url,
    );
  });

  test("focus moves in, Escape closes, and focus returns to the opener", async () => {
    mockFetch({ "GET /api/v1/guidelines/who_chw_2011_p058_c001": () => json(PASSAGE) });
    const onClose = vi.fn();
    const opener = document.createElement("button");
    document.body.appendChild(opener);
    opener.focus();

    const { rerender } = render(<CitationDrawer source={SOURCE} onClose={onClose} />);
    expect(screen.getByRole("button", { name: "Close source passage" })).toHaveFocus();
    await screen.findByRole("link", { name: /Open the WHO source document/ });

    await userEvent.keyboard("{Escape}");
    expect(onClose).toHaveBeenCalledOnce();

    rerender(<CitationDrawer source={null} onClose={onClose} />);
    expect(opener).toHaveFocus();
    opener.remove();
  });

  test("Tab stays inside the drawer", async () => {
    mockFetch({ "GET /api/v1/guidelines/who_chw_2011_p058_c001": () => json(PASSAGE) });
    render(<CitationDrawer source={SOURCE} onClose={vi.fn()} />);
    const link = await screen.findByRole("link", { name: /Open the WHO source document/ });
    const close = screen.getByRole("button", { name: "Close source passage" });

    await userEvent.tab();
    expect(link).toHaveFocus();
    await userEvent.tab();
    expect(close).toHaveFocus();
    await userEvent.tab({ shift: true });
    expect(link).toHaveFocus();
  });

  test("a failed load is reported but the verified quote still shows", async () => {
    mockFetch({
      "GET /api/v1/guidelines/who_chw_2011_p058_c001": () =>
        json({ error: { code: "unknown_chunk", message: "No guideline passage has that id." } }, 404),
    });
    render(<CitationDrawer source={SOURCE} onClose={vi.fn()} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("No guideline passage has that id.");
    expect(screen.getByText(ZINC_QUOTE)).toBeInTheDocument();
  });
});

describe("FeedbackBar", () => {
  test("Helpful is recorded in one tap", async () => {
    const { calls } = mockFetch({
      "POST /api/v1/feedback": () => json({ feedback_id: "f1", recorded: true }, 201),
    });
    render(<FeedbackBar queryId={"a".repeat(32)} />);

    await userEvent.click(screen.getByRole("button", { name: "Helpful" }));

    expect(await screen.findByRole("status")).toHaveTextContent("Your feedback was recorded");
    expect(bodyOf(calls[0].init)).toMatchObject({ helpful: true, issue_type: null });
  });

  test("an issue report sends its type and comment", async () => {
    const { calls } = mockFetch({
      "POST /api/v1/feedback": () => json({ feedback_id: "f2", recorded: true }, 201),
    });
    render(<FeedbackBar queryId={"b".repeat(32)} />);

    const report = screen.getByRole("button", { name: "Report an issue" });
    expect(report).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(report);
    expect(report).toHaveAttribute("aria-expanded", "true");
    await userEvent.selectOptions(screen.getByLabelText("What went wrong?"), "wrong_citation");
    await userEvent.type(screen.getByLabelText(/Comment/), "Page is wrong");
    await userEvent.click(screen.getByRole("button", { name: "Send report" }));

    await screen.findByText(/Your feedback was recorded/);
    expect(bodyOf(calls[0].init)).toEqual({
      query_id: "b".repeat(32),
      helpful: false,
      issue_type: "wrong_citation",
      comment: "Page is wrong",
    });
  });

  test("a failure is shown and the controls stay usable", async () => {
    mockFetch({
      "POST /api/v1/feedback": () =>
        json({ error: { code: "unknown_query", message: "No answer has that query_id." } }, 404),
    });
    render(<FeedbackBar queryId={"c".repeat(32)} />);
    await userEvent.click(screen.getByRole("button", { name: "Helpful" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("No answer has that query_id.");
    expect(screen.getByRole("button", { name: "Helpful" })).toBeEnabled();
  });
});

describe("ListenButton", () => {
  test("fetches the audio once, plays it and shows the Hausa voice notice", async () => {
    const { calls } = mockFetch({
      "POST /api/v1/tts": () =>
        new Response(new Blob(["RIFF"], { type: "audio/wav" }), {
          headers: {
            "Content-Type": "audio/wav",
            "X-Audio-Notice": "Hausa voice not yet reviewed by a Hausa speaker.",
            "X-Audio-Attribution": "Voices: Meta MMS-TTS, CC BY-NC 4.0.",
          },
        }),
    });
    render(<ListenButton text="Ka ba shi zinc." language="ha" available />);

    await userEvent.click(screen.getByRole("button", { name: "Listen" }));

    expect(await screen.findByText(/Hausa voice not yet reviewed/)).toBeInTheDocument();
    expect(screen.getByText(/Meta MMS-TTS/)).toBeInTheDocument();
    expect(document.querySelector("audio")).toHaveAttribute("src", "blob:test-audio");
    expect(bodyOf(calls[0].init)).toEqual({ text: "Ka ba shi zinc.", language: "ha" });

    await userEvent.click(screen.getByRole("button", { name: "Listen" }));
    expect(calls).toHaveLength(1);
  });

  test("text the voice cannot say gives a readable error", async () => {
    mockFetch({
      "POST /api/v1/tts": () =>
        json({ error: { code: "audio_unavailable", message: "This text cannot be read aloud safely. Please read it." } }, 503),
    });
    render(<ListenButton text="x" language="en" available />);
    await userEvent.click(screen.getByRole("button", { name: "Listen" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("cannot be read aloud safely");
  });

  test("says so when the server has no voice", () => {
    render(<ListenButton text="x" language="en" available={false} />);
    expect(screen.queryByRole("button", { name: "Listen" })).not.toBeInTheDocument();
    expect(screen.getByText(/Audio is not available/)).toBeInTheDocument();
  });
});

describe("LanguageSelector", () => {
  test("is a radio group that reports the chosen language and the recogniser", async () => {
    const onChange = vi.fn();
    render(
      <LanguageSelector
        value="auto"
        onChange={onChange}
        health={{ kind: "ready", health: makeHealth() }}
      />,
    );
    expect(screen.getByRole("group", { name: "Question and answer language" })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Auto-detect" })).toBeChecked();
    await userEvent.click(screen.getByRole("radio", { name: "Hausa" }));
    expect(onChange).toHaveBeenCalledWith("ha");
    expect(screen.getByText("Speech recognition: Whisper large-v3")).toBeInTheDocument();
  });

  test("shows when speech recognition is offline", () => {
    render(
      <LanguageSelector
        value="en"
        onChange={vi.fn()}
        health={{ kind: "ready", health: makeHealth({ asr_providers: { whisper: false } }) }}
      />,
    );
    expect(screen.getByText(/Speech recognition offline/)).toBeInTheDocument();
  });
});

class FakeRecorder {
  static isTypeSupported = (type: string) => type === "audio/webm;codecs=opus";
  static instances: FakeRecorder[] = [];
  state: RecordingState = "inactive";
  mimeType: string;
  ondataavailable: ((event: { data: Blob }) => void) | null = null;
  onstop: (() => void) | null = null;
  constructor(_stream: MediaStream, options?: { mimeType?: string }) {
    this.mimeType = options?.mimeType ?? "";
    FakeRecorder.instances.push(this);
  }
  start() {
    this.state = "recording";
  }
  stop() {
    this.state = "inactive";
    this.ondataavailable?.({ data: new Blob(["voice"], { type: this.mimeType }) });
    this.onstop?.();
  }
}

function installMicrophone(getUserMedia: () => Promise<MediaStream>) {
  FakeRecorder.instances = [];
  vi.stubGlobal("MediaRecorder", FakeRecorder);
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn(getUserMedia) },
  });
}

const fakeStream = () => {
  const track = { stop: vi.fn() };
  return { stream: { getTracks: () => [track] } as unknown as MediaStream, track };
};

describe("VoiceRecorder", () => {
  test("browsers without MediaRecorder get a text fallback", () => {
    vi.stubGlobal("MediaRecorder", undefined);
    render(<VoiceRecorder onRecorded={vi.fn()} />);
    expect(screen.getByText(/This browser cannot record audio/)).toBeInTheDocument();
  });

  test("a blocked microphone explains how to continue", async () => {
    installMicrophone(() => Promise.reject(new DOMException("denied", "NotAllowedError")));
    render(<VoiceRecorder onRecorded={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Start recording a question" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Microphone access is blocked/);
  });

  test("records, shows a timer, then hands over the audio and frees the microphone", async () => {
    const { stream, track } = fakeStream();
    installMicrophone(() => Promise.resolve(stream));
    let now = 1_000_000;
    vi.spyOn(Date, "now").mockImplementation(() => now);
    const onRecorded = vi.fn();
    render(<VoiceRecorder onRecorded={onRecorded} />);

    await userEvent.click(screen.getByRole("button", { name: "Start recording a question" }));
    const stop = await screen.findByRole("button", { name: "Stop recording and send" });
    expect(screen.getByText(/Recording 0:00/)).toBeInTheDocument();

    now += 3_000;
    await userEvent.click(stop);

    expect(onRecorded).toHaveBeenCalledOnce();
    const audio = onRecorded.mock.calls[0][0] as Blob;
    expect(audio.type).toBe("audio/webm;codecs=opus");
    expect(track.stop).toHaveBeenCalled();
    expect(screen.getByText(/Recording finished/)).toBeInTheDocument();
  });

  test("a recording under a second is not sent", async () => {
    const { stream } = fakeStream();
    installMicrophone(() => Promise.resolve(stream));
    vi.spyOn(Date, "now").mockReturnValue(5_000);
    const onRecorded = vi.fn();
    render(<VoiceRecorder onRecorded={onRecorded} />);
    await userEvent.click(screen.getByRole("button", { name: "Start recording a question" }));
    await userEvent.click(await screen.findByRole("button", { name: "Stop recording and send" }));
    expect(onRecorded).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent(/too short/);
  });

  test("recording stops by itself at 60 seconds", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    try {
      const { stream } = fakeStream();
      installMicrophone(() => Promise.resolve(stream));
      let now = 0;
      vi.spyOn(Date, "now").mockImplementation(() => now);
      const onRecorded = vi.fn();
      render(<VoiceRecorder onRecorded={onRecorded} />);
      await act(async () => {
        screen.getByRole("button", { name: "Start recording a question" }).click();
      });
      now = 60_000;
      act(() => {
        vi.advanceTimersByTime(250);
      });
      expect(onRecorded).toHaveBeenCalledOnce();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("Assistant", () => {
  test("a demo scenario asks its question with its language and shows the answer", async () => {
    const { calls } = mockFetch({
      "GET /api/v1/health": () => json(makeHealth()),
      "POST /api/v1/query/text": () =>
        json(makeResponse({ guidance: { ...EMERGENCY_GUIDANCE, response_language: "en" } })),
    });
    render(<Assistant />);
    await screen.findByText("Speech recognition: Whisper large-v3");

    const scenario = SCENARIOS.find((item) => item.id === "hausa-malaria");
    await userEvent.click(screen.getByRole("button", { name: scenario?.label }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Emergency: refer now");
    const query = calls.find((call) => call.key === "POST /api/v1/query/text");
    expect(bodyOf(query?.init)).toEqual({ query: scenario?.query, language_hint: "ha" });
    expect(screen.getByRole("radio", { name: "Hausa" })).toBeChecked();
    expect(screen.getByRole("region", { name: "Latest answer" })).toHaveFocus();
  });

  test("Enter sends a typed question; a server error keeps the question for a retry", async () => {
    mockFetch({
      "GET /api/v1/health": () => json(makeHealth()),
      "POST /api/v1/query/text": () =>
        json({ error: { code: "rate_limited", message: "Too many requests. Try again in a minute." } }, 429),
    });
    render(<Assistant />);
    const box = screen.getByLabelText("Or type your question");
    await userEvent.type(box, "zinc for a baby{Enter}");

    expect(await screen.findByRole("alert")).toHaveTextContent("Too many requests");
    expect(box).toHaveValue("zinc for a baby");
  });

  test("the Ask button is disabled until there is a question", () => {
    render(<Assistant />);
    expect(screen.getByRole("button", { name: "Ask" })).toBeDisabled();
  });

  test("opening a source shows the drawer, and closing it returns focus to the chip", async () => {
    mockFetch({
      "GET /api/v1/health": () => json(makeHealth()),
      "POST /api/v1/query/text": () => json(makeResponse()),
      "GET /api/v1/guidelines/who_chw_2011_p058_c001": () => json(PASSAGE),
    });
    render(<Assistant />);
    await userEvent.type(screen.getByLabelText("Or type your question"), "zinc{Enter}");
    const chip = await screen.findByRole("button", { name: /Source: Caring for the Sick Child/ });

    await userEvent.click(chip);
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(chip).toHaveFocus();
  });

  test("a voice question shows what was heard; a voice failure points to typing", async () => {
    const { stream } = fakeStream();
    installMicrophone(() => Promise.resolve(stream));
    let now = 0;
    vi.spyOn(Date, "now").mockImplementation(() => now);
    mockFetch({
      "GET /api/v1/health": () => json(makeHealth()),
      "POST /api/v1/query/voice": () =>
        json({ error: { code: "asr_failed", message: "The recording could not be transcribed." } }, 502),
    });
    render(<Assistant />);
    await screen.findByText("Speech recognition: Whisper large-v3");

    await userEvent.click(screen.getByRole("button", { name: "Start recording a question" }));
    now = 4_000;
    await userEvent.click(await screen.findByRole("button", { name: "Stop recording and send" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The recording could not be transcribed. You can type the question instead.",
    );
    expect(screen.getByLabelText("Or type your question")).toHaveFocus();
  });

  test("the microphone is disabled when the server has no speech recogniser", async () => {
    mockFetch({ "GET /api/v1/health": () => json(makeHealth({ asr_providers: { whisper: false } })) });
    installMicrophone(() => Promise.resolve(fakeStream().stream));
    render(<Assistant />);
    await screen.findByText(/Speech recognition offline/);
    expect(screen.getByRole("button", { name: "Start recording a question" })).toBeDisabled();
  });
});

describe("EvalDashboard", () => {
  test("shows gates with pass/fail words, KPIs and slices", async () => {
    mockFetch({ "GET /api/v1/evals/latest": () => json(makeReport()) });
    render(<EvalDashboard />);

    expect(await screen.findByText("Emergency escalation recall: Pass")).toBeInTheDocument();
    expect(screen.getByText("Citation validity: Fail")).toBeInTheDocument();
    expect(screen.getByText("4.60 / 5")).toBeInTheDocument();
    expect(screen.getByText("LLM judge: 1 of 1 answers scored")).toBeInTheDocument();
    expect(screen.getByText("5.7 s")).toBeInTheDocument();
    expect(screen.getByText("$0.97")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Every metric by slice" })).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Status accuracy by slice" })).toHaveTextContent("50%");
  });

  test("the slice chart follows the chosen metric", async () => {
    mockFetch({ "GET /api/v1/evals/latest": () => json(makeReport()) });
    render(<EvalDashboard />);
    await userEvent.selectOptions(await screen.findByLabelText("Metric"), "faithfulness_mean");
    expect(screen.getByRole("list", { name: "Faithfulness (1–5) by slice" })).toBeInTheDocument();
  });

  test("case traces start on problems and can show everything", async () => {
    mockFetch({ "GET /api/v1/evals/latest": () => json(makeReport()) });
    render(<EvalDashboard />);
    expect(await screen.findByText("eval_019 problem")).toBeInTheDocument();
    expect(screen.queryByText("eval_001 ok")).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("radio", { name: "All (2)" }));
    expect(screen.getByText("eval_001 ok")).toBeInTheDocument();

    await userEvent.click(screen.getByText("eval_019 problem"));
    expect(screen.getByText("Status wrong")).toBeVisible();
  });

  test("falls back to the bundled report and says so", async () => {
    mockFetch({ "GET /fallback_report.json": () => json(makeReport({ mode: "mock", complete: false })) });
    render(<EvalDashboard />);
    expect(await screen.findByText(/bundled with the site/)).toBeInTheDocument();
    expect(screen.getByText(/offline run with a scripted model/)).toBeInTheDocument();
    expect(screen.getByText(/stopped early/)).toBeInTheDocument();
  });

  test("explains when there is no report at all", async () => {
    mockFetch({
      "GET /api/v1/evals/latest": () =>
        json({ error: { code: "report_not_found", message: "No report." } }, 404),
    });
    render(<EvalDashboard />);
    expect(await screen.findByRole("alert")).toHaveTextContent("No benchmark report has been published yet.");
  });
});
