/**
 * OpenAI Realtime API over WebRTC.
 *
 * Audio flows browser ⇄ provider directly on the peer connection; JSON events
 * flow on the "oai-events" data channel. The call is authorised with the
 * short-lived client secret our backend minted, which already carries the
 * assistant's instructions and tool list — this module never sends either.
 *
 * Interruption: the session uses server-side voice activity detection with
 * `interrupt_response`, so when the user starts talking the provider cancels
 * the reply and clears unplayed audio itself. `interrupt()` does the same on
 * demand (Stop button, or a typed message while the assistant is talking).
 */

import type { ToolCall, VoiceSessionCredentials } from "../../types/voice";
import type { AssistantTransport, TransportHandlers } from "./transport";

const DATA_CHANNEL = "oai-events";
const CONNECT_TIMEOUT_MS = 15_000;

/** Provider errors that are expected races, not problems (e.g. cancelling a finished reply). */
const BENIGN_ERROR_CODES = new Set(["response_cancel_not_active", "conversation_already_has_active_response"]);

type ServerEvent = { type?: string; [key: string]: unknown };

interface FunctionCallItem {
  type: "function_call";
  call_id: string;
  name: string;
  arguments: string;
}

export class RealtimeConnectionError extends Error {}

export class OpenAIRealtimeTransport implements AssistantTransport {
  private pc: RTCPeerConnection | null = null;
  private dc: RTCDataChannel | null = null;
  private sender: RTCRtpSender | null = null;
  private audioEl: HTMLAudioElement | null = null;
  private remoteStream: MediaStream | null = null;
  private closing = false;
  private responseActive = false;
  private audioPlaying = false;
  private readonly handledCalls = new Set<string>();

  constructor(private readonly handlers: TransportHandlers) {}

  async connect(credentials: VoiceSessionCredentials, microphone: MediaStream | null): Promise<void> {
    this.closing = false;
    const pc = new RTCPeerConnection();
    this.pc = pc;

    const audioEl = document.createElement("audio");
    audioEl.autoplay = true;
    this.audioEl = audioEl;
    pc.ontrack = (event) => {
      this.remoteStream = event.streams[0] ?? new MediaStream([event.track]);
      audioEl.srcObject = this.remoteStream;
    };

    // Always negotiate a send-capable audio line so the microphone can be
    // switched on later with replaceTrack, without renegotiating.
    const transceiver = pc.addTransceiver("audio", { direction: "sendrecv" });
    this.sender = transceiver.sender;
    await this.setMicrophone(microphone);

    const dc = pc.createDataChannel(DATA_CHANNEL);
    this.dc = dc;
    dc.onmessage = (event) => this.handleMessage(event.data);
    const opened = new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new RealtimeConnectionError("timeout")), CONNECT_TIMEOUT_MS);
      dc.onopen = () => {
        clearTimeout(timer);
        resolve();
      };
    });
    dc.onclose = () => this.handleClosed("closed");
    pc.onconnectionstatechange = () => {
      if (pc.connectionState === "failed") this.handleClosed("failed");
      else if (pc.connectionState === "closed") this.handleClosed("closed");
    };

    try {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      const response = await fetch(credentials.connectUrl, {
        method: "POST",
        body: offer.sdp,
        headers: {
          Authorization: `Bearer ${credentials.clientSecret}`,
          "Content-Type": "application/sdp",
        },
      });
      if (!response.ok) throw new RealtimeConnectionError(`sdp ${response.status}`);
      await pc.setRemoteDescription({ type: "answer", sdp: await response.text() });
      await opened;
    } catch (err) {
      this.closing = true;
      this.teardown();
      throw err instanceof RealtimeConnectionError ? err : new RealtimeConnectionError("connect");
    }
  }

  async setMicrophone(stream: MediaStream | null): Promise<void> {
    if (!this.sender) return;
    await this.sender.replaceTrack(stream?.getAudioTracks()[0] ?? null);
  }

  sendText(text: string): void {
    this.send({
      type: "conversation.item.create",
      item: { type: "message", role: "user", content: [{ type: "input_text", text }] },
    });
    this.send({ type: "response.create" });
  }

  interrupt(): void {
    if (this.responseActive) this.send({ type: "response.cancel" });
    if (this.audioPlaying) this.send({ type: "output_audio_buffer.clear" });
  }

  setOutputMuted(muted: boolean): void {
    if (this.audioEl) this.audioEl.muted = muted;
  }

  getRemoteStream(): MediaStream | null {
    return this.remoteStream;
  }

  disconnect(): void {
    this.closing = true;
    this.teardown();
  }

  // ─── internals ────────────────────────────────────────────────────────────

  private send(event: Record<string, unknown>): void {
    if (this.dc?.readyState === "open") this.dc.send(JSON.stringify(event));
  }

  private teardown(): void {
    try { this.dc?.close(); } catch { /* already closed */ }
    try { this.pc?.close(); } catch { /* already closed */ }
    if (this.audioEl) this.audioEl.srcObject = null;
    this.dc = null;
    this.pc = null;
    this.sender = null;
    this.remoteStream = null;
    this.responseActive = false;
    this.audioPlaying = false;
  }

  private handleClosed(reason: "closed" | "failed"): void {
    if (this.closing) return;
    this.closing = true;
    this.teardown();
    this.handlers.onDisconnected(reason);
  }

  private handleMessage(data: unknown): void {
    let event: ServerEvent;
    try {
      event = JSON.parse(String(data)) as ServerEvent;
    } catch {
      return;
    }
    const h = this.handlers;
    switch (event.type) {
      case "input_audio_buffer.speech_started":
        h.onUserSpeechStarted(String(event.item_id ?? ""));
        break;
      case "input_audio_buffer.speech_stopped":
        h.onUserSpeechStopped();
        break;
      case "conversation.item.input_audio_transcription.completed":
        if (typeof event.transcript === "string" && event.transcript.trim()) {
          h.onUserTranscript(String(event.item_id ?? ""), event.transcript.trim());
        }
        break;
      case "response.created":
        this.responseActive = true;
        h.onResponseStarted();
        break;
      case "response.output_audio_transcript.delta":
      case "response.output_text.delta":
        if (typeof event.delta === "string") h.onAssistantTranscriptDelta(String(event.response_id ?? ""), event.delta);
        break;
      case "response.output_audio_transcript.done":
        h.onAssistantTranscriptDone(String(event.response_id ?? ""), String(event.transcript ?? ""));
        break;
      case "response.output_text.done":
        h.onAssistantTranscriptDone(String(event.response_id ?? ""), String(event.text ?? ""));
        break;
      case "output_audio_buffer.started":
        this.audioPlaying = true;
        h.onAssistantAudioStarted();
        break;
      case "output_audio_buffer.stopped":
      case "output_audio_buffer.cleared":
        this.audioPlaying = false;
        h.onAssistantAudioStopped();
        break;
      case "response.done":
        this.responseActive = false;
        void this.handleResponseDone(event);
        break;
      case "error": {
        const error = (event.error ?? {}) as { code?: string };
        if (error.code && BENIGN_ERROR_CODES.has(error.code)) break;
        h.onError("The assistant had a problem with that request. Please try again.");
        break;
      }
      default:
        break;
    }
  }

  private async handleResponseDone(event: ServerEvent): Promise<void> {
    const response = (event.response ?? {}) as { status?: string; output?: unknown[] };
    // An interrupted reply may hold a half-formed call: never act on it.
    const calls: ToolCall[] =
      response.status === "cancelled"
        ? []
        : (response.output ?? [])
            .filter((item): item is FunctionCallItem => (item as FunctionCallItem)?.type === "function_call")
            .filter((item) => !this.handledCalls.has(item.call_id))
            .map((item) => ({ callId: item.call_id, name: item.name, arguments: item.arguments ?? "" }));

    if (calls.length === 0) {
      this.handlers.onResponseDone();
      return;
    }
    // Sequential, in the order the model issued them ("switch to FLAIR,
    // then go to the middle slice" depends on the first finishing).
    for (const call of calls) {
      this.handledCalls.add(call.callId);
      const result = await this.handlers.onToolCall(call);
      this.send({
        type: "conversation.item.create",
        item: { type: "function_call_output", call_id: call.callId, output: JSON.stringify(result) },
      });
    }
    this.send({ type: "response.create" });
  }
}

export function createOpenAIRealtimeTransport(handlers: TransportHandlers): AssistantTransport {
  return new OpenAIRealtimeTransport(handlers);
}
