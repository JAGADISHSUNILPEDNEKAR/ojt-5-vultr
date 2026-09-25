import { memo, useCallback, useState } from "react";

import { useVoiceAssistant, type VoiceAssistantOptions } from "../../hooks/useVoiceAssistant";
import type { ViewerController } from "../../types/voice";
import { VoiceButton } from "./VoiceButton";
import { VoicePanel } from "./VoicePanel";

interface VoiceAssistantProps {
  /** Must be referentially stable (see useViewerController). */
  controller: ViewerController;
  options?: VoiceAssistantOptions;
}

/**
 * Floating imaging assistant. Nothing connects until the user speaks or
 * types; closing the panel ends the realtime session and releases the mic.
 */
export const VoiceAssistant = memo(function VoiceAssistant({ controller, options }: VoiceAssistantProps) {
  const [open, setOpen] = useState(false);
  const assistant = useVoiceAssistant(controller, options);
  const { disconnect } = assistant;

  const close = useCallback(() => {
    disconnect();
    setOpen(false);
  }, [disconnect]);

  if (!open) return <VoiceButton status={assistant.status} onClick={() => setOpen(true)} />;
  return <VoicePanel assistant={assistant} onClose={close} />;
});
