"use client";

import { CircleCheck, LoaderCircle, ThumbsDown, ThumbsUp } from "lucide-react";
import { useId, useState } from "react";
import { ApiError, MAX_FEEDBACK_COMMENT_CHARS, submitFeedback } from "@/lib/api";
import { ISSUE_TYPES, type IssueType } from "@/lib/schemas";

export const ISSUE_LABELS: Record<IssueType, string> = {
  hallucination: "Says something the guideline does not",
  missed_danger_sign: "Missed a danger sign",
  translation_issue: "Translation problem",
  wrong_citation: "Wrong source cited",
  audio_error: "Speech or audio problem",
};

/** Helpful / Report issue controls, recorded against the answer's query_id. */
export function FeedbackBar({ queryId }: { queryId: string }) {
  const [reportOpen, setReportOpen] = useState(false);
  const [sending, setSending] = useState(false);
  const [done, setDone] = useState(false);
  const [issueType, setIssueType] = useState<IssueType | "">("");
  const [comment, setComment] = useState("");
  const [error, setError] = useState<string | null>(null);
  const formId = useId();

  async function send(helpful: boolean) {
    setSending(true);
    setError(null);
    try {
      await submitFeedback({
        queryId,
        helpful,
        issueType: helpful || issueType === "" ? undefined : issueType,
        comment: helpful ? undefined : comment,
      });
      setDone(true);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Feedback could not be sent.");
    } finally {
      setSending(false);
    }
  }

  if (done) {
    return (
      <p role="status" className="flex items-center gap-2 font-medium text-routine-fg">
        <CircleCheck aria-hidden="true" className="size-5" />
        Thank you. Your feedback was recorded.
      </p>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Rate this answer">
        <span className="text-sm font-medium text-muted">Was this answer useful?</span>
        <button
          type="button"
          onClick={() => void send(true)}
          disabled={sending}
          className="inline-flex min-h-11 items-center gap-2 rounded-md border border-border px-3 hover:bg-accent-soft disabled:opacity-60"
        >
          <ThumbsUp aria-hidden="true" className="size-4" />
          Helpful
        </button>
        <button
          type="button"
          onClick={() => setReportOpen(!reportOpen)}
          disabled={sending}
          aria-expanded={reportOpen}
          aria-controls={formId}
          className="inline-flex min-h-11 items-center gap-2 rounded-md border border-border px-3 hover:bg-accent-soft disabled:opacity-60"
        >
          <ThumbsDown aria-hidden="true" className="size-4" />
          Report an issue
        </button>
      </div>

      {reportOpen && (
        <form
          id={formId}
          className="flex flex-col gap-3 rounded-md border border-border p-3"
          onSubmit={(event) => {
            event.preventDefault();
            void send(false);
          }}
        >
          <label className="flex flex-col gap-1 text-sm font-medium">
            What went wrong?
            <select
              value={issueType}
              onChange={(event) => setIssueType(event.target.value as IssueType | "")}
              className="min-h-11 rounded-md border border-border bg-surface px-2"
            >
              <option value="">Choose an issue (optional)</option>
              {ISSUE_TYPES.map((type) => (
                <option key={type} value={type}>
                  {ISSUE_LABELS[type]}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-sm font-medium">
            Comment (optional, no patient names or phone numbers)
            <textarea
              value={comment}
              onChange={(event) => setComment(event.target.value)}
              maxLength={MAX_FEEDBACK_COMMENT_CHARS}
              rows={2}
              className="rounded-md border border-border bg-surface p-2"
            />
          </label>
          <button
            type="submit"
            disabled={sending}
            className="inline-flex min-h-11 items-center justify-center gap-2 self-start rounded-md bg-accent px-4 font-semibold text-accent-contrast disabled:opacity-60"
          >
            {sending && <LoaderCircle aria-hidden="true" className="size-4 motion-safe:animate-spin" />}
            Send report
          </button>
        </form>
      )}

      {error && (
        <p role="alert" className="text-sm text-emergency-fg">
          {error}
        </p>
      )}
    </div>
  );
}
