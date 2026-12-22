"use client";

import { LoaderCircle, Send, TriangleAlert } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { CitationDrawer } from "@/components/CitationDrawer";
import { GuidanceCard } from "@/components/GuidanceCard";
import {
  LanguageSelector,
  activeAsrName,
  type HealthState,
  type LanguageChoice,
} from "@/components/LanguageSelector";
import { VoiceRecorder } from "@/components/VoiceRecorder";
import { ApiError, MAX_QUESTION_CHARS, getHealth, queryText, queryVoice } from "@/lib/api";
import type { Source } from "@/lib/guidance";
import { SCENARIOS, type Scenario } from "@/lib/scenarios";
import type { Language, QueryResponse } from "@/lib/schemas";

type Pending = "text" | "voice" | null;

function hint(choice: LanguageChoice): Language | undefined {
  return choice === "auto" ? undefined : choice;
}

function errorMessage(error: unknown): string {
  return error instanceof ApiError ? error.message : "Something went wrong. Please try again.";
}

/** The health worker's screen: record or type a question, then read or hear the guidance. */
export function Assistant() {
  const [language, setLanguage] = useState<LanguageChoice>("auto");
  const [health, setHealth] = useState<HealthState>({ kind: "checking" });
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState<Pending>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [source, setSource] = useState<Source | null>(null);
  const resultRef = useRef<HTMLElement>(null);
  const textRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    let active = true;
    getHealth()
      .then((data) => active && setHealth({ kind: "ready", health: data }))
      .catch((caught: unknown) => active && setHealth({ kind: "offline", message: errorMessage(caught) }));
    return () => {
      active = false;
    };
  }, []);

  // Take keyboard and screen-reader users straight to a new answer.
  useEffect(() => {
    if (result) resultRef.current?.focus();
  }, [result]);

  async function run(kind: Exclude<Pending, null>, ask: () => Promise<QueryResponse>) {
    setPending(kind);
    setError(null);
    setResult(null);
    try {
      setResult(await ask());
    } catch (caught) {
      const message = errorMessage(caught);
      setError(kind === "voice" ? `${message} You can type the question instead.` : message);
      if (kind === "voice") textRef.current?.focus();
    } finally {
      setPending(null);
    }
  }

  function askText(text: string, choice: LanguageChoice = language) {
    const trimmed = text.trim();
    if (!trimmed || pending) return;
    void run("text", () => queryText(trimmed, hint(choice)));
  }

  function askScenario(scenario: Scenario) {
    const choice = scenario.language ?? "auto";
    setQuestion(scenario.query);
    setLanguage(choice);
    askText(scenario.query, choice);
  }

  const busy = pending !== null;
  const noRecogniser = health.kind === "ready" && activeAsrName(health) === null;
  const speechAvailable =
    !!result && health.kind === "ready" && health.health.tts_languages[result.guidance.response_language] === true;

  return (
    <div className="flex flex-col gap-6">
      <section aria-labelledby="ask-heading" className="flex flex-col gap-5 rounded-xl border border-border bg-surface p-4 sm:p-6">
        <h2 id="ask-heading" className="sr-only">
          Ask a question
        </h2>
        <LanguageSelector value={language} onChange={setLanguage} health={health} disabled={busy} />
        {health.kind === "offline" && (
          <p className="text-sm text-muted">{health.message}</p>
        )}

        <VoiceRecorder
          disabled={busy || noRecogniser}
          onRecorded={(audio) => void run("voice", () => queryVoice(audio, hint(language)))}
        />

        <form
          className="flex flex-col gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            askText(question);
          }}
        >
          <label htmlFor="question" className="font-medium">
            Or type your question
          </label>
          <textarea
            id="question"
            ref={textRef}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                askText(question);
              }
            }}
            maxLength={MAX_QUESTION_CHARS}
            rows={3}
            aria-describedby="question-help"
            placeholder="e.g. How much zinc for a 9 month old with diarrhoea?"
            className="rounded-md border border-border bg-surface p-3 text-base"
          />
          <div className="flex items-center justify-between gap-2">
            <p id="question-help" className="text-xs text-muted">
              Enter to send, Shift+Enter for a new line. {question.length}/{MAX_QUESTION_CHARS}
            </p>
            <button
              type="submit"
              disabled={busy || !question.trim()}
              className="inline-flex min-h-11 items-center gap-2 rounded-md bg-accent px-5 font-semibold text-accent-contrast disabled:opacity-50"
            >
              <Send aria-hidden="true" className="size-4" />
              Ask
            </button>
          </div>
        </form>

        <div>
          <h3 className="text-sm font-semibold text-muted">Try a demo question</h3>
          <ul className="mt-2 grid gap-2 sm:grid-cols-2">
            {SCENARIOS.map((scenario) => (
              <li key={scenario.id}>
                <button
                  type="button"
                  onClick={() => askScenario(scenario)}
                  disabled={busy}
                  className="min-h-11 w-full rounded-md border border-border px-3 py-2 text-left text-sm font-medium hover:border-accent hover:bg-accent-soft disabled:opacity-50"
                >
                  {scenario.label}
                </button>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <div aria-live="polite" className="sr-only">
        {pending === "voice" ? "Transcribing and finding guidance…" : pending ? "Finding guidance…" : ""}
      </div>

      {pending && (
        <p className="flex items-center justify-center gap-2 text-muted">
          <LoaderCircle aria-hidden="true" className="size-5 motion-safe:animate-spin" />
          {pending === "voice" ? "Transcribing and finding guidance…" : "Finding guidance…"}
        </p>
      )}

      {error && (
        <p role="alert" className="flex items-start gap-2 rounded-md border-2 border-emergency-border bg-emergency-bg p-3 text-emergency-fg">
          <TriangleAlert aria-hidden="true" className="mt-0.5 size-5 shrink-0" />
          {error}
        </p>
      )}

      {result && (
        <section ref={resultRef} tabIndex={-1} aria-label="Latest answer" className="outline-none">
          <GuidanceCard
            key={result.query_id}
            response={result}
            speechAvailable={speechAvailable}
            onOpenSource={setSource}
          />
        </section>
      )}

      <CitationDrawer source={source} onClose={() => setSource(null)} />
    </div>
  );
}
