import { Check } from "lucide-react";

import type { TranscriptEntry } from "../../types/voice";

interface VoiceTranscriptProps {
  entries: TranscriptEntry[];
  suggestions: string[];
  onSuggestion: (text: string) => void;
}

export function VoiceTranscript({ entries, suggestions, onSuggestion }: VoiceTranscriptProps) {
  if (entries.length === 0) {
    return (
      <div className="px-4 py-3">
        <p className="text-sm text-ink-500">
          Ask about the scan on screen, or tell me where to go. For example:
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          {suggestions.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => onSuggestion(s)}
              className="rounded-full border border-slate-200 bg-paper-50 px-3 py-1 text-xs text-ink-700 transition-colors hover:border-accent-600 hover:text-accent-700"
            >
              {s}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <ol className="space-y-2.5 px-4 py-3" aria-live="polite" aria-label="Conversation">
      {entries.map((entry) => {
        if (entry.role === "action") {
          return (
            <li key={entry.id} className="flex items-center gap-1.5 text-xs font-medium text-accent-700">
              <Check className="h-3.5 w-3.5" aria-hidden="true" />
              {entry.text}
            </li>
          );
        }
        const isUser = entry.role === "user";
        return (
          <li key={entry.id} className={isUser ? "flex justify-end" : "flex justify-start"}>
            <div
              className={
                isUser
                  ? "max-w-[85%] rounded-lg rounded-br-sm bg-paper-100 px-3 py-2 text-sm text-ink-900"
                  : "max-w-[90%] text-sm leading-relaxed text-ink-900"
              }
            >
              <span className="sr-only">{isUser ? "You: " : "Assistant: "}</span>
              {entry.text || <span className="text-ink-500">…</span>}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
