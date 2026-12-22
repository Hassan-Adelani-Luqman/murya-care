"use client";

import { AudioLines, Languages } from "lucide-react";
import type { Health, Language } from "@/lib/schemas";

export type LanguageChoice = "auto" | Language;

const CHOICES: readonly { value: LanguageChoice; label: string }[] = [
  { value: "auto", label: "Auto-detect" },
  { value: "en", label: "English" },
  { value: "ha", label: "Hausa" },
];

const ASR_NAMES: Record<string, string> = {
  whisper: "Whisper large-v3",
  mms_kenlm: "MMS-1B + KenLM",
  mock: "Mock recogniser (testing)",
};

export type HealthState =
  | { kind: "checking" }
  | { kind: "ready"; health: Health }
  | { kind: "offline"; message: string };

/** Name of the speech recogniser the server will use, or null if none is ready. */
export function activeAsrName(state: HealthState): string | null {
  if (state.kind !== "ready") return null;
  const provider = Object.entries(state.health.asr_providers).find(([, ready]) => ready)?.[0];
  return provider ? (ASR_NAMES[provider] ?? provider) : null;
}

interface LanguageSelectorProps {
  value: LanguageChoice;
  onChange: (value: LanguageChoice) => void;
  health: HealthState;
  disabled?: boolean;
}

export function LanguageSelector({ value, onChange, health, disabled }: LanguageSelectorProps) {
  const asrName = activeAsrName(health);
  const badge =
    health.kind === "checking"
      ? "Checking the server…"
      : asrName
        ? `Speech recognition: ${asrName}`
        : "Speech recognition offline: type your question";

  return (
    <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
      <fieldset disabled={disabled} className="flex flex-wrap items-center gap-2">
        <legend className="sr-only">Question and answer language</legend>
        <Languages aria-hidden="true" className="size-5 text-muted" />
        {CHOICES.map((choice) => (
          <label
            key={choice.value}
            className="inline-flex min-h-11 cursor-pointer items-center rounded-full border border-border px-4 text-sm font-medium has-checked:border-accent has-checked:bg-accent has-checked:text-accent-contrast has-focus-visible:outline-3 has-focus-visible:outline-offset-2 has-focus-visible:outline-accent"
          >
            <input
              type="radio"
              name="language"
              value={choice.value}
              checked={value === choice.value}
              onChange={() => onChange(choice.value)}
              className="sr-only"
            />
            {choice.label}
          </label>
        ))}
      </fieldset>
      <p
        className={`inline-flex items-center gap-1 self-start rounded-full px-3 py-1 text-xs font-medium ${
          asrName ? "bg-accent-soft text-accent" : "bg-neutral-bg text-neutral-fg"
        }`}
      >
        <AudioLines aria-hidden="true" className="size-4" />
        {badge}
      </p>
    </div>
  );
}
