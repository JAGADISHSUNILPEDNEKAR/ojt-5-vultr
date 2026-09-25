import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { VoiceSessionCredentials } from "../../types/voice";
import { OpenAIRealtimeTransport, RealtimeConnectionError } from "./openaiRealtimeTransport";
import type { TransportHandlers } from "./transport";

class FakeDataChannel {
  readyState = "connecting";
  sent: Record<string, unknown>[] = [];
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  constructor(public label: string) {}
  send(data: string) { this.sent.push(JSON.parse(data)); }
  close() { this.readyState = "closed"; }
  open() { this.readyState = "open"; this.onopen?.(); }
  emit(event: Record<string, unknown>) { this.onmessage?.({ data: JSON.stringify(event) }); }
}

class FakePeerConnection {
  static last: FakePeerConnection;
  connectionState = "new";
  onconnectionstatechange: (() => void) | null = null;
  ontrack: ((e: unknown) => void) | null = null;
  dc!: FakeDataChannel;
  sender = { replaceTrack: vi.fn(async () => {}) };
  transceiverInit: unknown;
  remote: unknown;
  closed = false;
  constructor() { FakePeerConnection.last = this; }
  addTransceiver(_kind: string, init: unknown) { this.transceiverInit = init; return { sender: this.sender }; }
  createDataChannel(label: string) { this.dc = new FakeDataChannel(label); return this.dc; }
  async createOffer() { return { type: "offer", sdp: "v=0 offer" }; }
  async setLocalDescription() {}
  async setRemoteDescription(desc: unknown) { this.remote = desc; queueMicrotask(() => this.dc.open()); }
  close() { this.closed = true; }
}

const CREDS: VoiceSessionCredentials = {
  provider: "openai-realtime",
  clientSecret: "ek_test",
  expiresAt: null,
  connectUrl: "https://api.openai.com/v1/realtime/calls",
  model: "gpt-realtime",
  toolNames: [],
};

function handlers(over: Partial<TransportHandlers> = {}): TransportHandlers {
  return {
    onDisconnected: vi.fn(),
    onUserSpeechStarted: vi.fn(),
    onUserSpeechStopped: vi.fn(),
    onUserTranscript: vi.fn(),
    onAssistantTranscriptDelta: vi.fn(),
    onAssistantTranscriptDone: vi.fn(),
    onResponseStarted: vi.fn(),
    onResponseDone: vi.fn(),
    onAssistantAudioStarted: vi.fn(),
    onAssistantAudioStopped: vi.fn(),
    onToolCall: vi.fn(async () => ({ ok: true })),
    onError: vi.fn(),
    ...over,
  };
}

const fakeTrack = { kind: "audio" };
const micStream = { getAudioTracks: () => [fakeTrack] } as unknown as MediaStream;
const flush = () => new Promise((r) => setTimeout(r, 0));

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  vi.stubGlobal("RTCPeerConnection", FakePeerConnection);
  fetchMock = vi.fn(async () => new Response("v=0 answer", { status: 201 }));
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

async function connected(h = handlers(), mic: MediaStream | null = micStream) {
  const t = new OpenAIRealtimeTransport(h);
  await t.connect(CREDS, mic);
  return { t, h, pc: FakePeerConnection.last, dc: FakePeerConnection.last.dc };
}

describe("OpenAIRealtimeTransport connection", () => {
  it("exchanges SDP using only the ephemeral secret", async () => {
    const { pc, dc } = await connected();
    expect(fetchMock).toHaveBeenCalledWith(CREDS.connectUrl, expect.objectContaining({
      method: "POST",
      body: "v=0 offer",
      headers: { Authorization: "Bearer ek_test", "Content-Type": "application/sdp" },
    }));
    expect(pc.remote).toEqual({ type: "answer", sdp: "v=0 answer" });
    expect(dc.label).toBe("oai-events");
    expect(pc.transceiverInit).toEqual({ direction: "sendrecv" });
    expect(pc.sender.replaceTrack).toHaveBeenCalledWith(fakeTrack);
  });

  it("connects without a microphone for typed use", async () => {
    const { pc } = await connected(handlers(), null);
    expect(pc.sender.replaceTrack).toHaveBeenCalledWith(null);
  });

  it("fails cleanly when the provider rejects the call", async () => {
    fetchMock.mockResolvedValueOnce(new Response("nope", { status: 401 }));
    const h = handlers();
    const t = new OpenAIRealtimeTransport(h);
    await expect(t.connect(CREDS, null)).rejects.toBeInstanceOf(RealtimeConnectionError);
    expect(FakePeerConnection.last.closed).toBe(true);
    await flush();
    expect(h.onDisconnected).not.toHaveBeenCalled();
  });

  it("fails cleanly on network errors", async () => {
    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    const t = new OpenAIRealtimeTransport(handlers());
    await expect(t.connect(CREDS, null)).rejects.toBeInstanceOf(RealtimeConnectionError);
  });

  it("reports an unexpected drop, but not a deliberate disconnect", async () => {
    const first = await connected();
    first.pc.connectionState = "failed";
    first.pc.onconnectionstatechange?.();
    expect(first.h.onDisconnected).toHaveBeenCalledWith("failed");

    const second = await connected();
    second.t.disconnect();
    second.dc.onclose?.();
    expect(second.h.onDisconnected).not.toHaveBeenCalled();
    expect(second.pc.closed).toBe(true);
  });

  it("switches the microphone without renegotiating", async () => {
    const { t, pc } = await connected(handlers(), null);
    await t.setMicrophone(micStream);
    expect(pc.sender.replaceTrack).toHaveBeenLastCalledWith(fakeTrack);
    await t.setMicrophone(null);
    expect(pc.sender.replaceTrack).toHaveBeenLastCalledWith(null);
  });
});

describe("OpenAIRealtimeTransport events", () => {
  it("maps speech, transcripts and audio playback", async () => {
    const { h, dc } = await connected();
    dc.emit({ type: "input_audio_buffer.speech_started", item_id: "i1" });
    dc.emit({ type: "input_audio_buffer.speech_stopped" });
    dc.emit({ type: "conversation.item.input_audio_transcription.completed", item_id: "i1", transcript: " Show me FLAIR " });
    dc.emit({ type: "response.created" });
    dc.emit({ type: "output_audio_buffer.started" });
    dc.emit({ type: "response.output_audio_transcript.delta", response_id: "r1", delta: "Switching" });
    dc.emit({ type: "response.output_audio_transcript.done", response_id: "r1", transcript: "Switching to FLAIR." });
    dc.emit({ type: "output_audio_buffer.stopped" });

    expect(h.onUserSpeechStarted).toHaveBeenCalledWith("i1");
    expect(h.onUserSpeechStopped).toHaveBeenCalled();
    expect(h.onUserTranscript).toHaveBeenCalledWith("i1", "Show me FLAIR");
    expect(h.onResponseStarted).toHaveBeenCalled();
    expect(h.onAssistantAudioStarted).toHaveBeenCalled();
    expect(h.onAssistantTranscriptDelta).toHaveBeenCalledWith("r1", "Switching");
    expect(h.onAssistantTranscriptDone).toHaveBeenCalledWith("r1", "Switching to FLAIR.");
    expect(h.onAssistantAudioStopped).toHaveBeenCalled();
  });

  it("ignores malformed messages", async () => {
    const { h, dc } = await connected();
    dc.onmessage?.({ data: "not json" });
    expect(h.onError).not.toHaveBeenCalled();
  });

  it("runs tool calls in order, returns outputs, then asks for a reply", async () => {
    const order: string[] = [];
    const h = handlers({
      onToolCall: vi.fn(async (call) => {
        order.push(call.name);
        return { ok: true, name: call.name };
      }),
    });
    const { dc } = await connected(h);
    dc.emit({
      type: "response.done",
      response: {
        status: "completed",
        output: [
          { type: "function_call", call_id: "c1", name: "change_modality", arguments: '{"modality":"FLAIR"}' },
          { type: "function_call", call_id: "c2", name: "change_slice", arguments: '{"position":"middle"}' },
        ],
      },
    });
    await flush();

    expect(order).toEqual(["change_modality", "change_slice"]);
    expect(h.onToolCall).toHaveBeenCalledWith({ callId: "c1", name: "change_modality", arguments: '{"modality":"FLAIR"}' });
    expect(dc.sent).toEqual([
      { type: "conversation.item.create", item: { type: "function_call_output", call_id: "c1", output: '{"ok":true,"name":"change_modality"}' } },
      { type: "conversation.item.create", item: { type: "function_call_output", call_id: "c2", output: '{"ok":true,"name":"change_slice"}' } },
      { type: "response.create" },
    ]);
    expect(h.onResponseDone).not.toHaveBeenCalled();
  });

  it("never runs a call from an interrupted reply, or the same call twice", async () => {
    const { h, dc } = await connected();
    const call = { type: "function_call", call_id: "c1", name: "change_view", arguments: '{"view":"3d"}' };
    dc.emit({ type: "response.done", response: { status: "cancelled", output: [call] } });
    await flush();
    expect(h.onToolCall).not.toHaveBeenCalled();
    expect(h.onResponseDone).toHaveBeenCalledTimes(1);

    dc.emit({ type: "response.done", response: { status: "completed", output: [call] } });
    dc.emit({ type: "response.done", response: { status: "completed", output: [call] } });
    await flush();
    expect(h.onToolCall).toHaveBeenCalledTimes(1);
  });

  it("interrupt cancels the reply and clears queued audio", async () => {
    const { t, dc } = await connected();
    dc.emit({ type: "response.created" });
    dc.emit({ type: "output_audio_buffer.started" });
    t.interrupt();
    expect(dc.sent).toEqual([{ type: "response.cancel" }, { type: "output_audio_buffer.clear" }]);
  });

  it("interrupt is a no-op when nothing is playing", async () => {
    const { t, dc } = await connected();
    t.interrupt();
    expect(dc.sent).toEqual([]);
  });

  it("sends typed input over the same session", async () => {
    const { t, dc } = await connected(handlers(), null);
    t.sendText("Go to slice 80");
    expect(dc.sent).toEqual([
      { type: "conversation.item.create", item: { type: "message", role: "user", content: [{ type: "input_text", text: "Go to slice 80" }] } },
      { type: "response.create" },
    ]);
  });

  it("surfaces provider errors generically and swallows benign races", async () => {
    const { h, dc } = await connected();
    dc.emit({ type: "error", error: { code: "response_cancel_not_active", message: "x" } });
    expect(h.onError).not.toHaveBeenCalled();
    dc.emit({ type: "error", error: { code: "server_error", message: "internal detail" } });
    expect(h.onError).toHaveBeenCalledWith(expect.not.stringContaining("internal detail"));
  });
});
