import { useEffect, useRef, useState, type FormEvent } from "react";
import { Loader2, Mic, MicOff, RotateCcw, SendHorizontal, Square, Volume2, VolumeX, X } from "lucide-react";

import type { VoiceAssistantApi } from "../../hooks/useVoiceAssistant";
import { MAX_TEXT_LENGTH } from "../../hooks/useVoiceAssistant";
import type { AssistantStatus } from "../../types/voice";
import { VoiceTranscript } from "./VoiceTranscript";
import { VoiceWaveform } from "./VoiceWaveform";

interface VoicePanelProps {
  assistant: VoiceAssistantApi;
  onClose: () => void;
}

const STATUS_LABEL: Record<AssistantStatus, string> = {
  idle: "Ready",
  connecting: "Connecting…",
  listening: "Listening…",
  thinking: "Thinking…",
  speaking: "Speaking…",
  error: "Unavailable",
};

const STATUS_DOT: Record<AssistantStatus, string> = {
  idle: "bg-slate-400",
  connecting: "bg-amber-500",
  listening: "bg-emerald-500",
  thinking: "bg-accent-600",
  speaking: "bg-accent-700",
  error: "bg-red-500",
};

const SUGGESTIONS = [
  "What am I looking at?",
  "Show me FLAIR",
  "Go to the middle slice",
  "Show the tumor segmentation",
  "How large is the detected region?",
];

const RETRYABLE = new Set(["connection_failed", "session_ended", "service_unavailable", "rate_limited"]);

export function VoicePanel({ assistant, onClose }: VoicePanelProps) {
  const [draft, setDraft] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [assistant.transcript]);
  const { status, connection, micOn, outputMuted, error } = assistant;
  const statusLabel = connection === "disconnected" && status === "idle" ? "Not connected" : STATUS_LABEL[status];
  const busy = status === "speaking" || status === "thinking";
  const waveStream = status === "speaking" ? assistant.remoteStream : assistant.micStream;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const text = draft.trim();
    if (!text) return;
    setDraft("");
    void assistant.sendText(text);
  };

  return (
    <section
      role="dialog"
      aria-label="Imaging assistant"
      onKeyDown={(e) => {
        if (e.key === "Escape") onClose();
      }}
      className="fixed bottom-6 right-6 z-[70] flex max-h-[min(36rem,calc(100vh-3rem))] w-[min(23rem,calc(100vw-2rem))] flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xl"
    >
      <header className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-ink-950">Imaging assistant</h2>
          <p className="mt-0.5 flex items-center gap-1.5 text-xs text-ink-500" role="status" aria-live="polite">
            <span className={`h-2 w-2 rounded-full ${STATUS_DOT[status]}`} aria-hidden="true" />
            {statusLabel}
          </p>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => assistant.setOutputMuted(!outputMuted)}
            aria-label={outputMuted ? "Unmute assistant voice" : "Mute assistant voice"}
            aria-pressed={outputMuted}
            className="rounded-md p-1.5 text-ink-500 transition-colors hover:bg-paper-100 hover:text-ink-900"
          >
            {outputMuted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close imaging assistant"
            className="rounded-md p-1.5 text-ink-500 transition-colors hover:bg-paper-100 hover:text-ink-900"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </header>

      {connection === "connected" && (
        <div className="flex items-center gap-3 border-b border-slate-100 px-4 py-2">
          <VoiceWaveform stream={waveStream} color={status === "speaking" ? "#0f5c66" : "#94a3b8"} />
          {busy && (
            <button
              type="button"
              onClick={assistant.interrupt}
              className="inline-flex flex-shrink-0 items-center gap-1 rounded-md border border-slate-300 px-2 py-1 text-xs font-medium text-ink-700 transition-colors hover:border-accent-600 hover:text-accent-700"
            >
              <Square className="h-3 w-3" aria-hidden="true" />
              Stop
            </button>
          )}
        </div>
      )}

      {error && (
        <div
          role="alert"
          className={`mx-4 mt-3 flex items-start justify-between gap-2 rounded-md border px-3 py-2 text-xs ${
            error.fatal ? "border-red-200 bg-red-50 text-red-800" : "border-amber-300 bg-caution-50 text-caution-800"
          }`}
        >
          <span>{error.message}</span>
          {error.fatal && RETRYABLE.has(error.code) ? (
            <button
              type="button"
              onClick={() => void assistant.reconnect()}
              className="inline-flex flex-shrink-0 items-center gap-1 font-semibold underline-offset-2 hover:underline"
            >
              <RotateCcw className="h-3 w-3" aria-hidden="true" />
              Retry
            </button>
          ) : (
            <button type="button" onClick={assistant.dismissError} aria-label="Dismiss message" className="flex-shrink-0">
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      )}

      <div ref={scrollRef} className="min-h-[7rem] flex-1 overflow-y-auto">
        <VoiceTranscript
          entries={assistant.transcript}
          suggestions={SUGGESTIONS}
          onSuggestion={(s) => void assistant.sendText(s)}
        />
      </div>

      <form onSubmit={submit} className="flex items-center gap-2 border-t border-slate-200 px-3 py-2.5">
        <label htmlFor="assistant-input" className="sr-only">
          Ask about this scan
        </label>
        <input
          id="assistant-input"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          maxLength={MAX_TEXT_LENGTH}
          placeholder="Ask about this scan…"
          autoComplete="off"
          className="min-w-0 flex-1 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm text-ink-950 placeholder:text-ink-500 focus:border-accent-600 focus:outline-none focus:ring-2 focus:ring-accent-600/20"
        />
        <button
          type="submit"
          disabled={!draft.trim() || status === "connecting"}
          aria-label="Send"
          className="rounded-md p-2 text-accent-700 transition-colors hover:bg-paper-100 disabled:opacity-40"
        >
          <SendHorizontal className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => void (micOn ? assistant.stopListening() : assistant.startListening())}
          disabled={status === "connecting"}
          aria-label={micOn ? "Turn microphone off" : "Turn microphone on"}
          aria-pressed={micOn}
          className={`flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full transition-colors disabled:opacity-60 ${
            micOn ? "bg-accent-700 text-white hover:bg-accent-600" : "border border-slate-300 text-ink-700 hover:border-accent-600 hover:text-accent-700"
          }`}
        >
          {status === "connecting" ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : micOn ? (
            <Mic className="h-4 w-4" />
          ) : (
            <MicOff className="h-4 w-4" />
          )}
        </button>
      </form>
      <p className="px-4 pb-2 text-[11px] text-ink-500">
        Research tool. Explains this app&apos;s output; it does not diagnose.
      </p>
    </section>
  );
}
