/**
 * Realtime transports by the provider name the backend reports. The backend
 * decides which provider a session uses; the browser only needs a matching
 * transport.
 */

import { createOpenAIRealtimeTransport } from "./openaiRealtimeTransport";
import type { TransportFactory } from "./transport";

const TRANSPORTS: Readonly<Record<string, TransportFactory>> = Object.freeze({
  "openai-realtime": createOpenAIRealtimeTransport,
});

export function transportFor(provider: string): TransportFactory | null {
  return Object.prototype.hasOwnProperty.call(TRANSPORTS, provider) ? TRANSPORTS[provider] ?? null : null;
}
