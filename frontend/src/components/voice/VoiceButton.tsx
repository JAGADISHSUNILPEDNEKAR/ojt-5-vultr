import { AudioLines } from "lucide-react";

import type { AssistantStatus } from "../../types/voice";

interface VoiceButtonProps {
  status: AssistantStatus;
  onClick: () => void;
}

export function VoiceButton({ status, onClick }: VoiceButtonProps) {
  const live = status === "listening" || status === "speaking" || status === "thinking";
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label="Open imaging assistant"
      title="Imaging assistant"
      className={`fixed bottom-6 right-6 z-[70] flex h-14 w-14 items-center justify-center rounded-full bg-accent-700 text-white shadow-lg transition-colors hover:bg-accent-600 focus:outline-none focus-visible:ring-4 focus-visible:ring-accent-600/30 ${
        live ? "ring-4 ring-accent-600/25" : ""
      }`}
    >
      <AudioLines className="h-6 w-6" aria-hidden="true" />
    </button>
  );
}
