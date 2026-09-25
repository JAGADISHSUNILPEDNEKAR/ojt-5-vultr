/**
 * Provider-neutral realtime transport.
 *
 * A transport carries audio and events between the browser and one realtime
 * voice provider. It knows the provider's wire protocol and nothing about the
 * viewer: tool calls are handed to `onToolCall`, and whatever that returns is
 * sent back to the model. Adding a provider means adding a transport and a
 * matching backend `VoiceProvider`; the tool layer and UI are unchanged.
 */

import type { ToolCall, ToolResult, VoiceSessionCredentials } from "../../types/voice";

export interface TransportHandlers {
  /** The connection dropped or the provider ended the session. */
  onDisconnected(reason: "closed" | "failed"): void;
  onUserSpeechStarted(itemId: string): void;
  onUserSpeechStopped(): void;
  onUserTranscript(itemId: string, text: string): void;
  onAssistantTranscriptDelta(responseId: string, delta: string): void;
  onAssistantTranscriptDone(responseId: string, text: string): void;
  onResponseStarted(): void;
  onResponseDone(): void;
  onAssistantAudioStarted(): void;
  onAssistantAudioStopped(): void;
  onToolCall(call: ToolCall): Promise<ToolResult>;
  /** A recoverable provider-side problem, already safe to display. */
  onError(message: string): void;
}

export interface AssistantTransport {
  /** Open the realtime call. `microphone` may be null for typed-only use. */
  connect(credentials: VoiceSessionCredentials, microphone: MediaStream | null): Promise<void>;
  /** Start or stop sending microphone audio without reconnecting. */
  setMicrophone(stream: MediaStream | null): Promise<void>;
  sendText(text: string): void;
  /** Stop the reply in progress and discard audio not yet played. */
  interrupt(): void;
  setOutputMuted(muted: boolean): void;
  /** The assistant's audio, for visualisation. */
  getRemoteStream(): MediaStream | null;
  disconnect(): void;
}

export type TransportFactory = (handlers: TransportHandlers) => AssistantTransport;
