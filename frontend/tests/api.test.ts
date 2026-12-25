import { describe, expect, test } from "vitest";
import {
  ApiError,
  audioExtension,
  getLatestReport,
  normalizeBaseUrl,
  queryText,
  queryVoice,
  submitFeedback,
  synthesizeSpeech,
} from "@/lib/api";
import { citationLabel, groupCitations, highlightQuote, highlightQuotes, spokenSummary } from "@/lib/guidance";
import { EMERGENCY_GUIDANCE, ZINC_QUOTE, bodyOf, json, makeReport, makeResponse, mockFetch } from "./fixtures";

describe("normalizeBaseUrl", () => {
  test("drops whitespace and trailing slashes from the configured address", () => {
    expect(normalizeBaseUrl("https://api.example.org \n")).toBe("https://api.example.org");
    expect(normalizeBaseUrl("  https://api.example.org/// ")).toBe("https://api.example.org");
  });

  test("falls back to the local API", () => {
    expect(normalizeBaseUrl(undefined)).toBe("http://localhost:8000");
  });
});

describe("api client", () => {
  test("queryText sends the question and parses the answer", async () => {
    const { calls } = mockFetch({ "POST /api/v1/query/text": () => json(makeResponse()) });

    const response = await queryText("How much zinc?", "ha");

    expect(response.guidance.status).toBe("ANSWERED");
    expect(bodyOf(calls[0].init)).toEqual({ query: "How much zinc?", language_hint: "ha" });
  });

  test("auto-detect sends no language hint", async () => {
    const { calls } = mockFetch({ "POST /api/v1/query/text": () => json(makeResponse()) });
    await queryText("How much zinc?");
    expect(bodyOf(calls[0].init)).toEqual({ query: "How much zinc?", language_hint: null });
  });

  test("a response that does not match the schema is rejected", async () => {
    mockFetch({
      "POST /api/v1/query/text": () =>
        json({ ...makeResponse(), guidance: { ...makeResponse().guidance, triage_level: "PANIC" } }),
    });
    await expect(queryText("q")).rejects.toMatchObject({ code: "invalid_response" });
  });

  test("the server's error envelope becomes an ApiError with its message", async () => {
    mockFetch({
      "POST /api/v1/query/text": () =>
        json({ error: { code: "rate_limited", message: "Too many requests." } }, 429),
    });
    const error = await queryText("q").catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ code: "rate_limited", status: 429, message: "Too many requests." });
  });

  test("a network failure gives a plain message", async () => {
    mockFetch({});
    await expect(queryText("q")).rejects.toMatchObject({ code: "network_error" });
  });

  test("queryVoice uploads multipart audio with a matching file name", async () => {
    const { calls } = mockFetch({
      "POST /api/v1/query/voice": () =>
        json({
          ...makeResponse(),
          transcription: {
            text: "zinc dose",
            detected_language: "en",
            provider: "whisper",
            duration_seconds: 2,
            latency_ms: 400,
            confidence_warning: null,
          },
        }),
    });

    const response = await queryVoice(new Blob(["abc"], { type: "audio/mp4" }), "en");

    const form = calls[0].init?.body as FormData;
    expect((form.get("audio") as File).name).toBe("recording.mp4");
    expect(form.get("language_hint")).toBe("en");
    expect(calls[0].init?.headers).toBeUndefined();
    expect(response.transcription?.text).toBe("zinc dose");
  });

  test("audio file extensions follow the recorder's MIME type", () => {
    expect(audioExtension("audio/webm;codecs=opus")).toBe("webm");
    expect(audioExtension("audio/mp4")).toBe("mp4");
    expect(audioExtension("audio/ogg;codecs=opus")).toBe("ogg");
    expect(audioExtension("")).toBe("webm");
  });

  test("synthesizeSpeech returns the audio and its notice headers", async () => {
    mockFetch({
      "POST /api/v1/tts": () =>
        new Response(new Blob(["RIFF"], { type: "audio/wav" }), {
          headers: {
            "Content-Type": "audio/wav",
            "X-Audio-Notice": "Hausa voice not yet reviewed by a Hausa speaker.",
          },
        }),
    });
    const speech = await synthesizeSpeech("Ka ba shi zinc.", "ha");
    expect(speech.audio.type).toBe("audio/wav");
    expect(speech.notice).toMatch(/not yet reviewed/);
  });

  test("feedback trims the comment and sends null when it is empty", async () => {
    const { calls } = mockFetch({
      "POST /api/v1/feedback": () => json({ feedback_id: "f1", recorded: true }, 201),
    });
    await submitFeedback({ queryId: "a".repeat(32), helpful: true, comment: "   " });
    expect(bodyOf(calls[0].init)).toEqual({
      query_id: "a".repeat(32),
      helpful: true,
      issue_type: null,
      comment: null,
    });
  });

  test("the bundled report is used when the API cannot be reached", async () => {
    mockFetch({ "GET /fallback_report.json": () => json(makeReport()) });
    const loaded = await getLatestReport();
    expect(loaded.source).toBe("bundled");
    expect(loaded.report.run_id).toBe("c0e7b62e647d");
  });

  test("the API's error is kept when there is no bundled report either", async () => {
    mockFetch({
      "GET /api/v1/evals/latest": () =>
        json({ error: { code: "report_not_found", message: "No report yet." } }, 404),
    });
    await expect(getLatestReport()).rejects.toMatchObject({ status: 404 });
  });
});

describe("guidance helpers", () => {
  test("spoken text puts the referral first and keeps two steps, like the backend", () => {
    const guidance = {
      ...EMERGENCY_GUIDANCE,
      action_steps: ["Step one.", "Step two", "Step three."],
    };
    expect(spokenSummary(guidance)).toBe(
      "Convulsions are a danger sign. Refer urgently. Refer the child to a health facility now. Step one. Step two.",
    );
  });

  test("each part of a gapped quote is highlighted in order", () => {
    const passage = `Title line\n${ZINC_QUOTE}\nMiddle row\nAge 6 months up to 5 years: 1 tablet`;
    const pieces = highlightQuote(passage, `${ZINC_QUOTE} … Age 6 months up to 5 years: 1 tablet`);
    expect(pieces.filter((piece) => piece.highlighted).map((piece) => piece.text)).toEqual([
      ZINC_QUOTE,
      "Age 6 months up to 5 years: 1 tablet",
    ]);
    expect(pieces.map((piece) => piece.text).join("")).toBe(passage);
  });

  test("a quote that is not in the passage highlights nothing", () => {
    const pieces = highlightQuote("Some passage text.", "something else");
    expect(pieces).toEqual([{ text: "Some passage text.", highlighted: false }]);
  });

  test("overlapping quotes merge into one highlight", () => {
    const pieces = highlightQuotes("one two three four", ["one two", "two three"]);
    expect(pieces).toEqual([
      { text: "one two three", highlighted: true },
      { text: " four", highlighted: false },
    ]);
  });

  test("passages that share a page label are told apart by section", () => {
    const base = { doc_title: "Manual", page: "4", quote: "q" };
    const sources = groupCitations([
      { ...base, chunk_id: "who_x_2011_p004_c001", section: "Fever" },
      { ...base, chunk_id: "who_x_2011_p004_c002", section: "Cough" },
    ]);
    expect(sources.map((source) => source.label)).toEqual([
      "WHO-X-2011 p.4 · Fever",
      "WHO-X-2011 p.4 · Cough",
    ]);
  });

  test("citation chips use the spec's short label", () => {
    expect(
      citationLabel({ chunk_id: "who_imci_2014_p004_c002", doc_title: "IMCI Chart Booklet", page: "4" }),
    ).toBe("WHO-IMCI-2014 p.4");
    expect(citationLabel({ chunk_id: "odd-id", doc_title: "A Manual", page: null })).toBe("A Manual");
  });
});
