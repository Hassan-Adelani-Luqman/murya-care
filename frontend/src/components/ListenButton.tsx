"use client";

import { LoaderCircle, Volume2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ApiError, synthesizeSpeech } from "@/lib/api";
import type { Language } from "@/lib/schemas";

interface ListenButtonProps {
  text: string;
  language: Language;
  /** From /health. False when the server has no voice for this language. */
  available: boolean;
}

/** Reads the answer aloud with the server's MMS voice (POST /api/v1/tts). */
export function ListenButton({ text, language, available }: ListenButtonProps) {
  const [loading, setLoading] = useState(false);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [attribution, setAttribution] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement>(null);

  // Audio stays in memory only, and the object URL is released when it is replaced.
  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  useEffect(() => {
    if (audioUrl) void audioRef.current?.play().catch(() => undefined);
  }, [audioUrl]);

  if (!available) {
    return (
      <p className="text-sm text-muted">
        Audio is not available on this server. Please read the answer.
      </p>
    );
  }

  async function listen() {
    if (audioUrl) {
      void audioRef.current?.play().catch(() => undefined);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const speech = await synthesizeSpeech(text, language);
      setNotice(speech.notice);
      setAttribution(speech.attribution);
      setAudioUrl(URL.createObjectURL(speech.audio));
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Audio could not be made.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <button
        type="button"
        onClick={() => void listen()}
        disabled={loading}
        aria-busy={loading}
        className="inline-flex min-h-11 items-center gap-2 self-start rounded-md border border-accent px-4 font-semibold text-accent hover:bg-accent-soft disabled:opacity-60"
      >
        {loading ? (
          <LoaderCircle aria-hidden="true" className="size-5 motion-safe:animate-spin" />
        ) : (
          <Volume2 aria-hidden="true" className="size-5" />
        )}
        {loading ? "Preparing audio…" : "Listen"}
      </button>
      {audioUrl && (
        <audio ref={audioRef} src={audioUrl} controls className="w-full max-w-sm">
          Your browser cannot play this audio.
        </audio>
      )}
      {notice && <p className="text-sm font-medium text-urgent-fg">{notice}</p>}
      {attribution && <p className="text-xs text-muted">{attribution}</p>}
      {error && (
        <p role="alert" className="text-sm text-emergency-fg">
          {error}
        </p>
      )}
    </div>
  );
}
