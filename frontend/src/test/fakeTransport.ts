import { vi } from "vitest";

import type { AssistantTransport, TransportHandlers } from "../services/voice/transport";
import type { VoiceSessionCredentials } from "../types/voice";

export const TEST_CREDENTIALS: VoiceSessionCredentials = {
  provider: "fake",
  clientSecret: "ek_test",
  expiresAt: null,
  connectUrl: "https://realtime.test/calls",
  model: "test",
  toolNames: [],
};

/** Scriptable realtime transport: tests play the provider's side. */
export class FakeTransport implements AssistantTransport {
  static instances: FakeTransport[] = [];
  static failNextConnect = false;
  handlers: TransportHandlers;
  microphone: MediaStream | null = null;
  sentText: string[] = [];
  connect = vi.fn(async (_c: VoiceSessionCredentials, mic: MediaStream | null) => {
    if (FakeTransport.failNextConnect) {
      FakeTransport.failNextConnect = false;
      throw new Error("sdp 500");
    }
    this.microphone = mic;
  });
  setMicrophone = vi.fn(async (mic: MediaStream | null) => { this.microphone = mic; });
  sendText = vi.fn((text: string) => { this.sentText.push(text); });
  interrupt = vi.fn();
  setOutputMuted = vi.fn();
  getRemoteStream = vi.fn(() => null);
  disconnect = vi.fn();

  constructor(handlers: TransportHandlers) {
    this.handlers = handlers;
    FakeTransport.instances.push(this);
  }

  static get last(): FakeTransport {
    const t = FakeTransport.instances[FakeTransport.instances.length - 1];
    if (!t) throw new Error("no transport created");
    return t;
  }

  static reset() {
    FakeTransport.instances = [];
    FakeTransport.failNextConnect = false;
  }

  /** Provider-side reply: optional tool calls, then spoken text. */
  async reply(responseId: string, text: string, toolCalls: { name: string; args: unknown }[] = []) {
    const h = this.handlers;
    h.onResponseStarted();
    const results = [];
    for (const [i, call] of toolCalls.entries()) {
      results.push(await h.onToolCall({ callId: `${responseId}-${i}`, name: call.name, arguments: JSON.stringify(call.args) }));
    }
    if (text) {
      h.onAssistantAudioStarted();
      h.onAssistantTranscriptDelta(responseId, text);
      h.onAssistantTranscriptDone(responseId, text);
    }
    return results;
  }
}

export const fakeMicrophone = () =>
  ({ getTracks: () => [{ stop: vi.fn() }], getAudioTracks: () => [{}] }) as unknown as MediaStream;
