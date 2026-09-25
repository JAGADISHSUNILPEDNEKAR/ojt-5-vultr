/**
 * Runtime of the imaging assistant: session lifecycle, microphone, transcript
 * and status. Voice and typed input share one realtime session and one tool
 * layer, so a typed "go to slice 80" behaves exactly like a spoken one.
 *
 * All state lives here, not in the viewer, so assistant activity (transcript
 * deltas arrive many times a second) never re-renders the MRI planes.
 */

import { useCallback, useEffect, useMemo, useReducer, useRef } from "react";

import { fetchHealth, fetchJob } from "../lib/api";
import { describeToolAction, executeTool, type ToolDeps } from "../services/voice/voiceTools";
import { AssistantSetupError, fetchVoiceCredentials, UNAVAILABLE_MESSAGE } from "../services/voice/voiceSession";
import type { AssistantTransport, TransportFactory, TransportHandlers } from "../services/voice/transport";
import { transportFor } from "../services/voice/transports";
import type {
  AssistantError,
  AssistantStatus,
  ToolCall,
  ToolResult,
  TranscriptEntry,
  ViewerController,
  VoiceSessionCredentials,
} from "../types/voice";

const MAX_TRANSCRIPT = 60;
export const MAX_TEXT_LENGTH = 1000;

type Connection = "disconnected" | "connecting" | "connected";
type Phase = "idle" | "listening" | "thinking" | "speaking";

interface State {
  connection: Connection;
  phase: Phase;
  micOn: boolean;
  userSpeaking: boolean;
  outputMuted: boolean;
  transcript: TranscriptEntry[];
  error: AssistantError | null;
  /** Bumped when the remote audio stream becomes available. */
  remoteAudioVersion: number;
}

type Action =
  | { type: "connection"; connection: Connection }
  | { type: "phase"; phase: Phase }
  | { type: "mic"; on: boolean }
  | { type: "userSpeaking"; speaking: boolean }
  | { type: "muted"; muted: boolean }
  | { type: "error"; error: AssistantError | null }
  | { type: "upsert"; entry: TranscriptEntry; append?: boolean }
  | { type: "add"; entry: TranscriptEntry }
  | { type: "finalizeAssistant" }
  | { type: "remoteAudio" };

const initialState: State = {
  connection: "disconnected",
  phase: "idle",
  micOn: false,
  userSpeaking: false,
  outputMuted: false,
  transcript: [],
  error: null,
  remoteAudioVersion: 0,
};

function capped(list: TranscriptEntry[]): TranscriptEntry[] {
  return list.length > MAX_TRANSCRIPT ? list.slice(list.length - MAX_TRANSCRIPT) : list;
}

function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "connection":
      return action.connection === "disconnected"
        ? { ...state, connection: "disconnected", phase: "idle", micOn: false, userSpeaking: false }
        : { ...state, connection: action.connection };
    case "phase":
      return { ...state, phase: action.phase };
    case "mic":
      return { ...state, micOn: action.on };
    case "userSpeaking":
      return { ...state, userSpeaking: action.speaking };
    case "muted":
      return { ...state, outputMuted: action.muted };
    case "error":
      return { ...state, error: action.error };
    case "remoteAudio":
      return { ...state, remoteAudioVersion: state.remoteAudioVersion + 1 };
    case "add": {
      // A spoken turn whose transcription never arrived leaves an empty
      // placeholder; drop it once the conversation moves on.
      const kept = state.transcript.filter((e) => !(e.role === "user" && !e.final && e.text === ""));
      return { ...state, transcript: capped([...kept, action.entry]) };
    }
    case "upsert": {
      const i = state.transcript.findIndex((e) => e.id === action.entry.id);
      if (i === -1) return reducer(state, { type: "add", entry: action.entry });
      const current = state.transcript[i]!;
      const next: TranscriptEntry = action.append
        ? { ...current, text: current.text + action.entry.text, final: action.entry.final }
        : { ...current, text: action.entry.text || current.text, final: action.entry.final };
      const transcript = state.transcript.slice();
      transcript[i] = next;
      return { ...state, transcript };
    }
    case "finalizeAssistant":
      return {
        ...state,
        transcript: state.transcript.map((e) => (e.role === "assistant" && !e.final ? { ...e, final: true } : e)),
      };
  }
}

export function deriveStatus(state: Pick<State, "connection" | "phase" | "micOn" | "error">): AssistantStatus {
  if (state.error?.fatal && state.connection === "disconnected") return "error";
  if (state.connection === "connecting") return "connecting";
  if (state.connection === "disconnected") return "idle";
  if (state.phase === "thinking" || state.phase === "speaking") return state.phase;
  return state.micOn || state.phase === "listening" ? "listening" : "idle";
}

function micError(err: unknown): AssistantError {
  const name = (err as { name?: string })?.name;
  if (name === "NotAllowedError" || name === "SecurityError") {
    return {
      code: "mic_denied",
      message: "Microphone access was denied. You can type your question instead, or allow the microphone in your browser settings.",
      fatal: false,
    };
  }
  return {
    code: "mic_unavailable",
    message: "No working microphone was found. You can type your question instead.",
    fatal: false,
  };
}

export function isRealtimeSupported(): boolean {
  return typeof window !== "undefined" && typeof window.RTCPeerConnection === "function";
}

export interface VoiceAssistantOptions {
  /** Test seams; production uses the real backend, transport and microphone. */
  fetchCredentials?: () => Promise<VoiceSessionCredentials>;
  resolveTransport?: (provider: string) => TransportFactory | null;
  getMicrophone?: () => Promise<MediaStream>;
  isSupported?: () => boolean;
  toolDeps?: Partial<Omit<ToolDeps, "controller">>;
}

function defaultMicrophone(): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    return Promise.reject(Object.assign(new Error("unsupported"), { name: "NotSupportedError" }));
  }
  return navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
}

let entrySeq = 0;
const nextId = (prefix: string) => `${prefix}-${++entrySeq}`;

export function useVoiceAssistant(controller: ViewerController, options: VoiceAssistantOptions = {}) {
  const [state, dispatch] = useReducer(reducer, initialState);

  const optionsRef = useRef(options);
  optionsRef.current = options;
  const controllerRef = useRef(controller);
  controllerRef.current = controller;

  const transportRef = useRef<AssistantTransport | null>(null);
  const micRef = useRef<MediaStream | null>(null);
  const connectingRef = useRef<Promise<boolean> | null>(null);
  const connectedRef = useRef(false);
  const mutedRef = useRef(false);
  mutedRef.current = state.outputMuted;
  const phaseRef = useRef<Phase>("idle");
  phaseRef.current = state.phase;
  const micOnRef = useRef(false);
  micOnRef.current = state.micOn;

  const releaseMic = useCallback(() => {
    micRef.current?.getTracks().forEach((t) => t.stop());
    micRef.current = null;
  }, []);

  const teardown = useCallback(() => {
    const transport = transportRef.current;
    transportRef.current = null;
    connectedRef.current = false;
    transport?.disconnect();
    releaseMic();
    connectingRef.current = null;
  }, [releaseMic]);

  const idlePhase = (): Phase => (micOnRef.current ? "listening" : "idle");

  const runTool = useCallback(async (call: ToolCall): Promise<ToolResult> => {
    const extra = optionsRef.current.toolDeps ?? {};
    const deps: ToolDeps = {
      controller: controllerRef.current,
      fetchJob: extra.fetchJob ?? fetchJob,
      fetchHealth: extra.fetchHealth ?? fetchHealth,
      timeoutMs: extra.timeoutMs,
    };
    const result = await executeTool(call.name, call.arguments, deps);
    const label = describeToolAction(call.name, result);
    if (label) dispatch({ type: "add", entry: { id: nextId("action"), role: "action", text: label, final: true } });
    return result;
  }, []);

  const handlers = useMemo<TransportHandlers>(() => ({
    onDisconnected: () => {
      teardown();
      dispatch({ type: "connection", connection: "disconnected" });
      dispatch({ type: "finalizeAssistant" });
      dispatch({
        type: "error",
        error: { code: "session_ended", message: "The assistant session ended. Reconnect to continue.", fatal: true },
      });
    },
    onUserSpeechStarted: (itemId) => {
      dispatch({ type: "userSpeaking", speaking: true });
      dispatch({ type: "phase", phase: "listening" });
      dispatch({ type: "finalizeAssistant" });
      dispatch({ type: "upsert", entry: { id: `user-${itemId || nextId("u")}`, role: "user", text: "", final: false } });
    },
    onUserSpeechStopped: () => {
      dispatch({ type: "userSpeaking", speaking: false });
      dispatch({ type: "phase", phase: "thinking" });
    },
    onUserTranscript: (itemId, text) => {
      dispatch({ type: "upsert", entry: { id: `user-${itemId}`, role: "user", text, final: true } });
    },
    onAssistantTranscriptDelta: (responseId, delta) => {
      dispatch({ type: "upsert", append: true, entry: { id: `assistant-${responseId}`, role: "assistant", text: delta, final: false } });
    },
    onAssistantTranscriptDone: (responseId, text) => {
      dispatch({ type: "upsert", entry: { id: `assistant-${responseId}`, role: "assistant", text, final: true } });
    },
    onResponseStarted: () => dispatch({ type: "phase", phase: "thinking" }),
    onResponseDone: () => {
      if (phaseRef.current === "thinking") dispatch({ type: "phase", phase: idlePhase() });
    },
    onAssistantAudioStarted: () => {
      dispatch({ type: "remoteAudio" });
      dispatch({ type: "phase", phase: "speaking" });
    },
    onAssistantAudioStopped: () => {
      if (phaseRef.current === "speaking") dispatch({ type: "phase", phase: idlePhase() });
    },
    onToolCall: runTool,
    onError: (message) => dispatch({ type: "error", error: { code: "service_unavailable", message, fatal: false } }),
  }), [runTool, teardown]);

  /** Open a session if there is none. Resolves true when connected. */
  const ensureConnected = useCallback((microphone: MediaStream | null): Promise<boolean> => {
    if (transportRef.current && connectedRef.current) return Promise.resolve(true);
    if (connectingRef.current) return connectingRef.current;

    const opts = optionsRef.current;
    const attempt = (async () => {
      if (!(opts.isSupported ?? isRealtimeSupported)()) {
        dispatch({
          type: "error",
          error: { code: "unsupported", message: "This browser doesn't support the realtime assistant. The viewer works as usual.", fatal: true },
        });
        return false;
      }
      dispatch({ type: "error", error: null });
      dispatch({ type: "connection", connection: "connecting" });
      try {
        const credentials = await (opts.fetchCredentials ?? fetchVoiceCredentials)();
        const factory = (opts.resolveTransport ?? transportFor)(credentials.provider);
        if (!factory) throw new AssistantSetupError({ code: "service_unavailable", message: UNAVAILABLE_MESSAGE, fatal: true });
        const transport = factory(handlers);
        transportRef.current = transport;
        await transport.connect(credentials, microphone);
        if (transportRef.current !== transport) return false; // closed while connecting
        transport.setOutputMuted(mutedRef.current);
        connectedRef.current = true;
        dispatch({ type: "connection", connection: "connected" });
        dispatch({ type: "phase", phase: microphone ? "listening" : "idle" });
        return true;
      } catch (err) {
        teardown();
        dispatch({ type: "connection", connection: "disconnected" });
        dispatch({
          type: "error",
          error:
            err instanceof AssistantSetupError
              ? err.assistantError
              : { code: "connection_failed", message: UNAVAILABLE_MESSAGE, fatal: true },
        });
        return false;
      } finally {
        connectingRef.current = null;
      }
    })();
    connectingRef.current = attempt;
    return attempt;
  }, [handlers, teardown]);

  const startListening = useCallback(async () => {
    if (micRef.current) return;
    let stream: MediaStream;
    try {
      stream = await (optionsRef.current.getMicrophone ?? defaultMicrophone)();
    } catch (err) {
      dispatch({ type: "error", error: micError(err) });
      return;
    }
    micRef.current = stream;
    dispatch({ type: "error", error: null });
    if (transportRef.current && connectedRef.current) {
      await transportRef.current.setMicrophone(stream);
      dispatch({ type: "mic", on: true });
      if (phaseRef.current === "idle") dispatch({ type: "phase", phase: "listening" });
      return;
    }
    const connected = await ensureConnected(stream);
    if (connected) {
      dispatch({ type: "mic", on: true });
    } else if (micRef.current === stream) {
      releaseMic();
    }
  }, [ensureConnected, releaseMic]);

  const stopListening = useCallback(async () => {
    await transportRef.current?.setMicrophone(null);
    releaseMic();
    dispatch({ type: "mic", on: false });
    dispatch({ type: "userSpeaking", speaking: false });
    if (phaseRef.current === "listening") dispatch({ type: "phase", phase: "idle" });
  }, [releaseMic]);

  const interrupt = useCallback(() => {
    transportRef.current?.interrupt();
    dispatch({ type: "finalizeAssistant" });
    dispatch({ type: "phase", phase: idlePhase() });
  }, []);

  const sendText = useCallback(async (raw: string) => {
    const text = raw.trim().slice(0, MAX_TEXT_LENGTH);
    if (!text) return;
    const connected = await ensureConnected(micRef.current);
    const transport = transportRef.current;
    if (!connected || !transport) return;
    if (phaseRef.current === "speaking" || phaseRef.current === "thinking") interrupt();
    dispatch({ type: "add", entry: { id: nextId("typed"), role: "user", text, final: true } });
    dispatch({ type: "phase", phase: "thinking" });
    transport.sendText(text);
  }, [ensureConnected, interrupt]);

  const setOutputMuted = useCallback((muted: boolean) => {
    transportRef.current?.setOutputMuted(muted);
    dispatch({ type: "muted", muted });
  }, []);

  const disconnect = useCallback(() => {
    teardown();
    dispatch({ type: "connection", connection: "disconnected" });
    dispatch({ type: "finalizeAssistant" });
    dispatch({ type: "error", error: null });
  }, [teardown]);

  const reconnect = useCallback(async () => {
    const wantMic = micOnRef.current;
    disconnect();
    if (wantMic) await startListening();
    else await ensureConnected(null);
  }, [disconnect, ensureConnected, startListening]);

  const dismissError = useCallback(() => dispatch({ type: "error", error: null }), []);

  useEffect(() => teardown, [teardown]);

  return {
    status: deriveStatus(state),
    connection: state.connection,
    micOn: state.micOn,
    userSpeaking: state.userSpeaking,
    outputMuted: state.outputMuted,
    transcript: state.transcript,
    error: state.error,
    micStream: state.micOn ? micRef.current : null,
    remoteStream: state.remoteAudioVersion > 0 ? transportRef.current?.getRemoteStream() ?? null : null,
    startListening,
    stopListening,
    sendText,
    interrupt,
    setOutputMuted,
    disconnect,
    reconnect,
    dismissError,
  };
}

export type VoiceAssistantApi = ReturnType<typeof useVoiceAssistant>;
