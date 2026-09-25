import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../../types/api";
import type { ViewerController, ViewerSnapshot } from "../../types/voice";
import { AssistantSetupError, sessionErrorFrom } from "../../services/voice/voiceSession";
import { FakeTransport, TEST_CREDENTIALS, fakeMicrophone } from "../../test/fakeTransport";
import { VoiceAssistant } from "./VoiceAssistant";
import type { VoiceAssistantOptions } from "../../hooks/useVoiceAssistant";

function controller(): ViewerController {
  const snapshot: ViewerSnapshot = {
    context: {
      caseId: "c", jobId: "j", modality: "FLAIR", mriStatus: "loaded", view: "axial", activePlane: "axial",
      currentSlice: 82, totalSlices: 155,
      slices: { axial: { current: 82, total: 155 }, coronal: { current: 1, total: 240 }, sagittal: { current: 1, total: 240 } },
      segmentationAvailable: true, segmentationVisible: true, inferenceStatus: "completed", inferenceSource: "real", modelVersion: "v1",
    },
    measurements: null,
    provenanceIssues: [],
  };
  return {
    getSnapshot: () => snapshot,
    setModality: vi.fn(),
    setSlice: vi.fn(),
    setView: vi.fn(),
    setSegmentationVisible: vi.fn(),
    waitFor: async () => snapshot,
  };
}

let fetchCredentials: ReturnType<typeof vi.fn>;
let getMicrophone: ReturnType<typeof vi.fn>;

function options(over: Partial<VoiceAssistantOptions> = {}): VoiceAssistantOptions {
  return {
    fetchCredentials,
    getMicrophone,
    resolveTransport: () => (h) => new FakeTransport(h),
    isSupported: () => true,
    ...over,
  };
}

async function openPanel(opts = options()) {
  const user = userEvent.setup();
  const ctrl = controller();
  render(<VoiceAssistant controller={ctrl} options={opts} />);
  await user.click(screen.getByRole("button", { name: /open imaging assistant/i }));
  return { user, ctrl };
}

const status = () => screen.getByRole("status");

beforeEach(() => {
  FakeTransport.reset();
  fetchCredentials = vi.fn(async () => TEST_CREDENTIALS);
  getMicrophone = vi.fn(async () => fakeMicrophone());
});

describe("VoiceAssistant panel", () => {
  it("opens without connecting, and closes by ending the session", async () => {
    const { user } = await openPanel();
    const dialog = screen.getByRole("dialog", { name: /imaging assistant/i });
    expect(within(dialog).getByText("Not connected")).toBeInTheDocument();
    expect(fetchCredentials).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    await waitFor(() => expect(status()).toHaveTextContent("Listening"));
    const transport = FakeTransport.last;

    await user.click(screen.getByRole("button", { name: /close imaging assistant/i }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(transport.disconnect).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /open imaging assistant/i })).toBeInTheDocument();
  });

  it("goes listening → thinking → speaking → listening with a voice turn", async () => {
    const { user } = await openPanel();
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    await waitFor(() => expect(status()).toHaveTextContent("Listening"));
    const t = FakeTransport.last;
    expect(t.microphone).not.toBeNull();

    act(() => {
      t.handlers.onUserSpeechStarted("i1");
      t.handlers.onUserSpeechStopped();
    });
    expect(status()).toHaveTextContent("Thinking");

    act(() => {
      t.handlers.onUserTranscript("i1", "What am I looking at?");
      t.handlers.onResponseStarted();
      t.handlers.onAssistantAudioStarted();
      t.handlers.onAssistantTranscriptDelta("r1", "You're viewing the axial FLAIR ");
      t.handlers.onAssistantTranscriptDelta("r1", "sequence at slice 82.");
    });
    expect(status()).toHaveTextContent("Speaking");
    expect(screen.getByText("What am I looking at?")).toBeInTheDocument();
    expect(screen.getByText("You're viewing the axial FLAIR sequence at slice 82.")).toBeInTheDocument();

    act(() => t.handlers.onAssistantAudioStopped());
    expect(status()).toHaveTextContent("Listening");
  });

  it("stops speaking on demand", async () => {
    const { user } = await openPanel();
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    await waitFor(() => expect(status()).toHaveTextContent("Listening"));
    const t = FakeTransport.last;
    act(() => {
      t.handlers.onResponseStarted();
      t.handlers.onAssistantAudioStarted();
    });
    await user.click(screen.getByRole("button", { name: /^stop$/i }));
    expect(t.interrupt).toHaveBeenCalled();
    expect(status()).toHaveTextContent("Listening");
  });

  it("returns to listening when the user talks over the assistant", async () => {
    const { user } = await openPanel();
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    await waitFor(() => expect(status()).toHaveTextContent("Listening"));
    const t = FakeTransport.last;
    act(() => {
      t.handlers.onResponseStarted();
      t.handlers.onAssistantAudioStarted();
      t.handlers.onAssistantTranscriptDelta("r1", "The FLAIR sequence is");
    });
    expect(status()).toHaveTextContent("Speaking");

    act(() => t.handlers.onUserSpeechStarted("i2"));
    expect(status()).toHaveTextContent("Listening");
    act(() => t.handlers.onUserTranscript("i2", "Wait, show me T1ce."));
    expect(screen.getByText("Wait, show me T1ce.")).toBeInTheDocument();
    expect(screen.getByText("The FLAIR sequence is")).toBeInTheDocument();
  });
});

describe("text fallback", () => {
  it("connects without the microphone and sends typed text over the same session", async () => {
    const { user } = await openPanel();
    await user.type(screen.getByLabelText(/ask about this scan/i), "Go to slice 80{Enter}");

    await waitFor(() => expect(FakeTransport.last.sentText).toEqual(["Go to slice 80"]));
    expect(getMicrophone).not.toHaveBeenCalled();
    expect(FakeTransport.last.connect).toHaveBeenCalledWith(TEST_CREDENTIALS, null);
    expect(screen.getByText("Go to slice 80")).toBeInTheDocument();
    expect(status()).toHaveTextContent("Thinking");
  });

  it("runs tool calls from a typed request and shows the action", async () => {
    const { user, ctrl } = await openPanel();
    await user.click(screen.getByRole("button", { name: "Show me FLAIR" }));
    await waitFor(() => expect(FakeTransport.last.sentText).toEqual(["Show me FLAIR"]));

    const [result] = await act(() =>
      FakeTransport.last.reply("r1", "FLAIR is already displayed.", [{ name: "change_view", args: { view: "sagittal" } }]),
    );
    expect(result).toEqual({ ok: true, view: "sagittal" });
    expect(ctrl.setView).toHaveBeenCalledWith("sagittal");
    expect(screen.getByText("Focused sagittal plane")).toBeInTheDocument();
  });

  it("interrupts a reply in progress when the user types", async () => {
    const { user } = await openPanel();
    await user.type(screen.getByLabelText(/ask about this scan/i), "Explain FLAIR{Enter}");
    await waitFor(() => expect(FakeTransport.last.sentText).toHaveLength(1));
    const t = FakeTransport.last;
    act(() => {
      t.handlers.onResponseStarted();
      t.handlers.onAssistantAudioStarted();
    });
    await user.type(screen.getByLabelText(/ask about this scan/i), "Show me T2{Enter}");
    await waitFor(() => expect(t.sentText).toEqual(["Explain FLAIR", "Show me T2"]));
    expect(t.interrupt).toHaveBeenCalled();
  });
});

describe("errors", () => {
  it("keeps the typed assistant usable when the microphone is denied", async () => {
    getMicrophone.mockRejectedValueOnce(Object.assign(new Error("denied"), { name: "NotAllowedError" }));
    const { user } = await openPanel();
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/microphone access was denied.*type your question/i);
    expect(fetchCredentials).not.toHaveBeenCalled();
    await user.type(screen.getByLabelText(/ask about this scan/i), "What is FLAIR?{Enter}");
    await waitFor(() => expect(FakeTransport.last.sentText).toEqual(["What is FLAIR?"]));
  });

  it("explains an unconfigured server", async () => {
    fetchCredentials.mockRejectedValueOnce(
      new AssistantSetupError(sessionErrorFrom(new ApiError("x", 503, "VOICE_NOT_CONFIGURED"))),
    );
    const { user } = await openPanel();
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/not set up on this server/i);
    expect(status()).toHaveTextContent("Unavailable");
  });

  it("shows a friendly message when the backend is down, and retries", async () => {
    fetchCredentials.mockRejectedValueOnce(new AssistantSetupError(sessionErrorFrom(new TypeError("Failed to fetch"))));
    const { user } = await openPanel();
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("I can't access the voice service right now. You can continue using the viewer or try again.");
    expect(alert).not.toHaveTextContent(/TypeError|fetch/);

    await user.click(within(alert).getByRole("button", { name: /retry/i }));
    await waitFor(() => expect(status()).toHaveTextContent(/Ready|Listening/));
    expect(fetchCredentials).toHaveBeenCalledTimes(2);
  });

  it("handles a failed realtime connection", async () => {
    FakeTransport.failNextConnect = true;
    const { user } = await openPanel();
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/can't access the voice service/);
    expect(FakeTransport.last.disconnect).toHaveBeenCalled();
  });

  it("reports an unsupported browser", async () => {
    const { user } = await openPanel(options({ isSupported: () => false }));
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/doesn't support the realtime assistant/);
  });

  it("offers to reconnect after the session ends, with a fresh session", async () => {
    const { user } = await openPanel();
    await user.click(screen.getByRole("button", { name: /turn microphone on/i }));
    await waitFor(() => expect(status()).toHaveTextContent("Listening"));
    const first = FakeTransport.last;

    act(() => first.handlers.onDisconnected("closed"));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/session ended/i);
    expect(screen.getByRole("button", { name: /turn microphone on/i })).toBeInTheDocument();

    await user.click(within(alert).getByRole("button", { name: /retry/i }));
    await waitFor(() => expect(FakeTransport.instances).toHaveLength(2));
    expect(fetchCredentials).toHaveBeenCalledTimes(2);
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
  });
});
