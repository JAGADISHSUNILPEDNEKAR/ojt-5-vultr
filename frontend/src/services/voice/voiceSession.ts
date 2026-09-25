/**
 * Obtain realtime session credentials from our backend and translate every
 * failure into a message that is safe and useful to show the user.
 */

import { createVoiceSession } from "../../lib/api";
import { ApiError } from "../../types/api";
import type { AssistantError, VoiceSessionCredentials } from "../../types/voice";

export class AssistantSetupError extends Error {
  readonly assistantError: AssistantError;
  constructor(assistantError: AssistantError) {
    super(assistantError.message);
    this.name = "AssistantSetupError";
    this.assistantError = assistantError;
  }
}

export const UNAVAILABLE_MESSAGE =
  "I can't access the voice service right now. You can continue using the viewer or try again.";

export function sessionErrorFrom(err: unknown): AssistantError {
  if (err instanceof ApiError) {
    if (err.code === "VOICE_NOT_CONFIGURED") {
      return {
        code: "not_configured",
        message: "The assistant is not set up on this server. The viewer works as usual.",
        fatal: true,
      };
    }
    if (err.code === "VOICE_RATE_LIMITED" || err.status === 429) {
      return {
        code: "rate_limited",
        message: "Too many assistant sessions were started. Wait a minute and try again.",
        fatal: true,
      };
    }
  }
  return { code: "service_unavailable", message: UNAVAILABLE_MESSAGE, fatal: true };
}

export async function fetchVoiceCredentials(): Promise<VoiceSessionCredentials> {
  let response;
  try {
    response = await createVoiceSession();
  } catch (err) {
    throw new AssistantSetupError(sessionErrorFrom(err));
  }
  if (!response?.client_secret || !response.connect_url?.startsWith("https://")) {
    throw new AssistantSetupError({ code: "service_unavailable", message: UNAVAILABLE_MESSAGE, fatal: true });
  }
  return {
    provider: response.provider,
    clientSecret: response.client_secret,
    expiresAt: response.expires_at,
    connectUrl: response.connect_url,
    model: response.model,
    toolNames: response.tool_names,
  };
}
