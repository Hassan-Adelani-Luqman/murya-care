"use client";

import { Mic, MicOff, Square } from "lucide-react";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { MAX_AUDIO_BYTES } from "@/lib/api";

export const MAX_RECORDING_SECONDS = 60;
const MIN_RECORDING_SECONDS = 1;
// In order of preference; the backend accepts all of them.
const MIME_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];

function canRecord(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.MediaRecorder !== "undefined" &&
    typeof navigator.mediaDevices?.getUserMedia === "function"
  );
}

function pickMimeType(): string | undefined {
  return MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type));
}

function microphoneError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Microphone access is blocked. Allow it in your browser settings, or type the question below.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No microphone was found. Type the question below instead.";
  }
  return "The microphone could not be started. Type the question below instead.";
}

const noSubscription = () => () => undefined;

interface VoiceRecorderProps {
  onRecorded: (audio: Blob) => void;
  /** True while an answer is loading, or when the server has no speech recogniser. */
  disabled?: boolean;
}

type RecorderState =
  | { kind: "idle" }
  | { kind: "starting" }
  | { kind: "recording"; seconds: number }
  | { kind: "error"; message: string };

/** Push-to-record button. Audio is held in memory and only ever sent to the API. */
export function VoiceRecorder({ onRecorded, disabled = false }: VoiceRecorderProps) {
  // Rendered as supported on the server; the browser's real answer replaces it on hydration.
  const supported = useSyncExternalStore(noSubscription, canRecord, () => true);
  const [state, setState] = useState<RecorderState>({ kind: "idle" });
  const [announcement, setAnnouncement] = useState("");
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const startedAtRef = useRef(0);
  const onRecordedRef = useRef(onRecorded);

  useEffect(() => {
    onRecordedRef.current = onRecorded;
  }, [onRecorded]);

  // Release the microphone if the component goes away mid-recording.
  useEffect(() => () => release(), []);

  function release() {
    if (timerRef.current !== null) window.clearInterval(timerRef.current);
    timerRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    const recorder = recorderRef.current;
    recorderRef.current = null;
    if (recorder && recorder.state !== "inactive") {
      recorder.onstop = null;
      recorder.stop();
    }
  }

  async function start() {
    setState({ kind: "starting" });
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      setState({ kind: "error", message: microphoneError(error) });
      return;
    }
    const mimeType = pickMimeType();
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunks.push(event.data);
    };
    recorder.onstop = () => {
      const seconds = (Date.now() - startedAtRef.current) / 1000;
      const audio = new Blob(chunks, { type: recorder.mimeType || mimeType || "audio/webm" });
      chunks.length = 0;
      release();
      if (seconds < MIN_RECORDING_SECONDS || audio.size === 0) {
        setState({ kind: "error", message: "The recording was too short. Hold on a little longer." });
      } else if (audio.size > MAX_AUDIO_BYTES) {
        setState({ kind: "error", message: "The recording is larger than 10 MB. Try a shorter question." });
      } else {
        setState({ kind: "idle" });
        setAnnouncement("Recording finished. Sending your question.");
        onRecordedRef.current(audio);
      }
    };

    streamRef.current = stream;
    recorderRef.current = recorder;
    startedAtRef.current = Date.now();
    recorder.start();
    setState({ kind: "recording", seconds: 0 });
    setAnnouncement(`Recording. Press stop when you finish, or it stops after ${MAX_RECORDING_SECONDS} seconds.`);
    timerRef.current = window.setInterval(() => {
      const seconds = Math.floor((Date.now() - startedAtRef.current) / 1000);
      if (seconds >= MAX_RECORDING_SECONDS) {
        stop();
      } else {
        setState({ kind: "recording", seconds });
      }
    }, 250);
  }

  function stop() {
    if (timerRef.current !== null) window.clearInterval(timerRef.current);
    timerRef.current = null;
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") recorder.stop();
  }

  if (!supported) {
    return (
      <p className="flex items-start gap-2 rounded-md bg-neutral-bg p-3 text-sm text-neutral-fg">
        <MicOff aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
        This browser cannot record audio. Type the question below instead.
      </p>
    );
  }

  const recording = state.kind === "recording";
  const seconds = recording ? state.seconds : 0;
  const remaining = MAX_RECORDING_SECONDS - seconds;

  return (
    <div className="flex flex-col items-center gap-3">
      <button
        type="button"
        onClick={() => (recording ? stop() : void start())}
        disabled={(disabled && !recording) || state.kind === "starting"}
        aria-label={recording ? "Stop recording and send" : "Start recording a question"}
        className={`flex size-24 items-center justify-center rounded-full border-4 shadow-md disabled:cursor-not-allowed disabled:opacity-50 ${
          recording
            ? "border-emergency-border bg-emergency-bg text-emergency-fg"
            : "border-accent bg-accent text-accent-contrast hover:brightness-110"
        }`}
      >
        {recording ? (
          <Square aria-hidden="true" className="size-9" fill="currentColor" />
        ) : (
          <Mic aria-hidden="true" className="size-10" />
        )}
      </button>
      <p className="min-h-6 text-sm font-medium tabular-nums">
        {recording ? (
          <>
            <span className="mr-2 inline-block size-2.5 rounded-full bg-emergency-border motion-safe:animate-pulse" />
            Recording 0:{String(seconds).padStart(2, "0")} · {remaining} s left
          </>
        ) : state.kind === "starting" ? (
          "Waiting for the microphone…"
        ) : (
          "Tap to record, tap again to send"
        )}
      </p>
      {state.kind === "error" && (
        <p role="alert" className="text-center text-sm text-emergency-fg">
          {state.message}
        </p>
      )}
      <p aria-live="polite" className="sr-only">
        {announcement}
      </p>
    </div>
  );
}
