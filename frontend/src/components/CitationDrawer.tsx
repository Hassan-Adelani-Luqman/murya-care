"use client";

import { ExternalLink, LoaderCircle, TriangleAlert, X } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { ApiError, getPassage } from "@/lib/api";
import { highlightQuotes, type Source } from "@/lib/guidance";
import type { GuidelinePassage } from "@/lib/schemas";

type PassageState =
  | { kind: "loading" }
  | { kind: "loaded"; passage: GuidelinePassage }
  | { kind: "failed"; message: string };

interface CitationDrawerProps {
  source: Source | null;
  onClose: () => void;
}

const FOCUSABLE = 'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])';

/** Slide-over showing the full verified source passage behind a citation chip. */
export function CitationDrawer({ source, onClose }: CitationDrawerProps) {
  if (!source) return null;
  // Keyed so each passage starts with a fresh loading state.
  return <Drawer key={source.chunk_id} source={source} onClose={onClose} />;
}

function Drawer({ source, onClose }: { source: Source; onClose: () => void }) {
  const [state, setState] = useState<PassageState>({ kind: "loading" });
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const titleId = useId();

  useEffect(() => {
    let active = true;
    getPassage(source.chunk_id)
      .then((passage) => active && setState({ kind: "loaded", passage }))
      .catch((error: unknown) => {
        if (!active) return;
        const message =
          error instanceof ApiError ? error.message : "The source passage could not be loaded.";
        setState({ kind: "failed", message });
      });
    return () => {
      active = false;
    };
  }, [source.chunk_id]);

  // Move focus into the drawer, and give it back to the chip that opened it on close.
  useEffect(() => {
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    return () => opener?.focus();
  }, []);

  function onKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      event.stopPropagation();
      onClose();
      return;
    }
    if (event.key !== "Tab" || !panelRef.current) return;
    const focusable = Array.from(panelRef.current.querySelectorAll<HTMLElement>(FOCUSABLE));
    if (focusable.length === 0) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex justify-end" onKeyDown={onKeyDown}>
      <div aria-hidden="true" className="absolute inset-0 bg-black/50" onClick={onClose} />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="relative flex h-full w-full max-w-lg flex-col overflow-y-auto bg-surface shadow-xl motion-safe:animate-[slide-in_150ms_ease-out]"
      >
        <div className="flex items-start justify-between gap-3 border-b border-border p-4">
          <div className="min-w-0">
            <p className="text-sm font-semibold text-muted">{source.label}</p>
            <h2 id={titleId} className="text-lg font-bold">
              {source.doc_title}
            </h2>
            <p className="text-sm text-muted">
              {source.section}
              {source.page ? ` · page ${source.page}` : ""}
            </p>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            className="rounded-md p-2 hover:bg-accent-soft"
            aria-label="Close source passage"
          >
            <X aria-hidden="true" className="size-5" />
          </button>
        </div>

        <div className="flex flex-col gap-4 p-4">
          <section aria-labelledby={`${titleId}-quote`}>
            <h3 id={`${titleId}-quote`} className="text-sm font-semibold uppercase text-muted">
              {source.quotes.length > 1 ? "Verified quotes" : "Verified quote"}
            </h3>
            {source.quotes.map((quote) => (
              <blockquote key={quote} className="mt-1 border-l-4 border-accent pl-3 italic">
                {quote}
              </blockquote>
            ))}
          </section>

          <section aria-labelledby={`${titleId}-passage`} aria-busy={state.kind === "loading"}>
            <h3 id={`${titleId}-passage`} className="text-sm font-semibold uppercase text-muted">
              Full passage
            </h3>
            {state.kind === "loading" && (
              <p className="mt-2 flex items-center gap-2 text-muted">
                <LoaderCircle aria-hidden="true" className="size-4 motion-safe:animate-spin" />
                Loading the source passage…
              </p>
            )}
            {state.kind === "failed" && (
              <p role="alert" className="mt-2 flex items-start gap-2 text-emergency-fg">
                <TriangleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                {state.message}
              </p>
            )}
            {state.kind === "loaded" && <PassageBody passage={state.passage} quotes={source.quotes} />}
          </section>
        </div>
      </div>
    </div>
  );
}

function PassageBody({ passage, quotes }: { passage: GuidelinePassage; quotes: string[] }) {
  return (
    <>
      <p className="mt-2 whitespace-pre-line leading-relaxed">
        {highlightQuotes(passage.text, quotes).map((piece, index) =>
          piece.highlighted ? (
            <mark key={index} className="rounded-sm bg-highlight px-0.5 text-foreground">
              {piece.text}
            </mark>
          ) : (
            <span key={index}>{piece.text}</span>
          ),
        )}
      </p>
      {!passage.clinically_reviewed && (
        <p className="mt-3 flex items-start gap-2 rounded-md bg-urgent-bg p-2 text-sm text-urgent-fg">
          <TriangleAlert aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
          This excerpt has been checked against the WHO document but not yet reviewed by a
          clinician.
        </p>
      )}
      <a
        href={passage.source_url}
        target="_blank"
        rel="noopener noreferrer"
        className="mt-3 inline-flex items-center gap-1 font-medium text-accent underline"
      >
        Open the WHO source document
        <ExternalLink aria-hidden="true" className="size-4" />
        <span className="sr-only">(opens in a new tab)</span>
      </a>
    </>
  );
}
