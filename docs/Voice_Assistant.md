# Imaging Assistant (realtime voice)

A voice and text assistant inside the medical viewer. It explains what is on
screen and operates the viewer through a fixed set of validated tools. It
reads the viewer's live state and the backend's stored results. It never keeps
its own copy of any medical data, and it never invents values.

## Architecture

```text
Browser (ViewerPage)
 ├─ useViewerController ── stable, read-through view of the page's own state
 ├─ VoiceAssistant ─ useVoiceAssistant ─ voiceTools (validation → controller)
 │                         │
 │                         └─ AssistantTransport (provider-neutral)
 │                              └─ OpenAIRealtimeTransport ── WebRTC ──► OpenAI Realtime
 │                                                     audio + "oai-events" data channel
 └─ POST /api/v1/voice/session ──► FastAPI VoiceSessionService ──► /v1/realtime/client_secrets
                                   (holds OPENAI_API_KEY; binds instructions + tools)
```

1. The user speaks or types. Nothing connects before then.
2. The browser calls `POST /api/v1/voice/session`. The backend uses the
   server-held key to mint a **client secret** that is short-lived and scoped
   to one session. It also binds the assistant's instructions, safety rules and
   tool list into that session (`backend/app/services/voice/assistant_spec.py`),
   so the browser cannot change them.
3. The browser opens a WebRTC call directly to the provider, using that secret.
   Audio goes both ways on the peer connection and JSON events on the data
   channel. Audio never passes through this API server.
4. When the model calls a tool, the transport hands the call to
   `executeTool()`. That function rejects unknown names, bad JSON and invalid
   values, acts through the `ViewerController`, and returns a small JSON result.
5. **Interruptions:** the session uses server-side voice activity detection
   with `interrupt_response`. When the user starts talking, the provider
   cancels the reply and discards unplayed audio. The Stop button, or typing
   while the assistant talks, sends `response.cancel` plus
   `output_audio_buffer.clear`.

Typed input goes over the same session and tool layer as voice. When text is
used without the microphone, the call is opened without an audio track. The
microphone can be switched on later without renegotiating the call.

### Adding another provider

1. On the backend, implement `VoiceProvider.create_session()`.
2. On the frontend, add an `AssistantTransport` and register it in
   `services/voice/transports.ts` under the provider name the backend returns.

The tool layer, controller and UI stay the same.

## Tools

| Tool | Arguments | Notes |
|---|---|---|
| `get_viewer_state` | none | Modality, active plane or 3D view, 1-based slice per plane, whether segmentation is available and visible, inference status and source |
| `change_modality` | `modality`: `T1` \| `T1CE` \| `T2` \| `FLAIR` | Reports success only after the volume has loaded |
| `change_slice` | `slice` (1-based) **or** `position` (`first`/`middle`/`last`), optional `plane` | Validated against that plane's slice count |
| `change_view` | `view`: `axial` \| `coronal` \| `sagittal` \| `3d` | |
| `toggle_segmentation` | `enabled` | Showing fails, with the reason, when no displayable segmentation exists |
| `get_measurements` | none | The result's own `measurements`, unaltered. Unavailable unless provenance is verified real or explicitly mock |
| `get_analysis_status` | none | Live `GET /jobs/{id}` and `/health` |

`inferenceSource` comes from the viewer's provenance gate (`lib/provenance.ts`):
`real` for verified trained-model output, `mock` for synthetic demo output,
`unverified` when the segmentation is withheld, and `none` or `loading`
otherwise. Every tool result about a mock result carries a note saying it is
not a real model prediction.

**What the model receives:** structured metadata only. That covers the
internal case and job IDs, viewer state and measurement numbers. It never
receives voxels, file names or case upload metadata.

## Voice commands

- **Navigation:** "Show me FLAIR", "Switch to T2", "Go to slice 100",
  "Take me to the middle slice", "Show the sagittal view", "Open the 3D view"
- **Segmentation:** "Show the tumor segmentation", "Hide the segmentation",
  "What does the highlighted region mean?"
- **Measurements:** "How big is the detected tumor?", "What is the tumor
  volume?", "How many voxels are segmented?"
- **Education:** "What is FLAIR?", "Difference between T1 and T2?", "Why
  four modalities?", "Why isn't DWI used?", "What does the model do?"
- **App help:** "How does this system work?", "What happens after I upload an
  MRI?"

Slice numbers are 1-based, matching the viewer's "N / total" readout.

## Setup (development)

```bash
# backend/.env or repo .env
OPENAI_API_KEY=sk-...        # server-side only
```

Start the backend and frontend as usual (`README.md`). Open a completed
analysis in the viewer and click the round assistant button at the bottom
right. Voice needs a secure context: `http://localhost` works, and any other
host needs HTTPS. If `OPENAI_API_KEY` is unset, the endpoint returns
`503 VOICE_NOT_CONFIGURED` and the panel says the assistant is not set up.
The viewer is unaffected.

## Production deployment

- **Secret handling:** set `OPENAI_API_KEY` in the backend's secret store.
  Never set it as `VITE_*` or put it in the frontend build. The session
  response is sent with `Cache-Control: no-store`.
- **Access control:** this application has no user authentication. Anyone who
  can reach `POST /api/v1/voice/session` can start a billed session. The
  built-in limit is per client IP (`VOICE_SESSIONS_PER_MINUTE`, process-local).
  Before a public deployment, put the API behind your authentication layer or
  gateway, and set a spending limit on the OpenAI project.
- **Client IP behind a proxy:** with nginx in front of the API (as in
  `docker/nginx.conf`), start uvicorn with `--proxy-headers` and set
  `FORWARDED_ALLOW_IPS` to the proxy's address. Otherwise every user shares
  the proxy's IP and therefore one rate-limit bucket.
- **Network:** browsers connect directly to `api.openai.com` (HTTPS plus
  WebRTC media over UDP/TCP). If you add a Content-Security-Policy, allow
  `connect-src https://api.openai.com`. The backend needs outbound HTTPS to
  `api.openai.com`.
- **Frontend:** the page must be served over HTTPS for microphone access.
- **Privacy:** audio and transcripts are processed by the voice provider under
  your organization's data-handling terms with them. Review those terms before
  use with real patient data.

## Testing

- `backend/tests/test_voice_session.py`: minting, key never leaked, bound
  instructions and tools, sanitized provider errors, rate limiting, and a tool
  contract that must match the frontend.
- `frontend/src/services/voice/voiceTools.test.ts`: every tool and
  validation path (invalid modality, negative or out-of-range slice,
  unavailable, incomplete or failed segmentation, unknown tools).
- `frontend/src/services/voice/openaiRealtimeTransport.test.ts`: SDP
  exchange, event mapping, ordered tool round-trips, interruption, and
  disconnects.
- `frontend/src/components/voice/VoiceAssistant.test.tsx`: panel open and
  close, listening, thinking and speaking states, transcript, text fallback,
  microphone denied, backend down, reconnect.
- `frontend/src/pages/ViewerPage.voice.test.tsx`: the demo flow driving the
  real viewer, honesty for mock, failed and no-result cases, and no
  identifying data in tool output.

## Limitations

- These tests fake the provider. A live call to the realtime service needs an
  `OPENAI_API_KEY`, and must be checked manually in a browser.
- Reconnecting starts a new provider session, so earlier conversation context
  is not carried over.
- The rate limiter is in-process and suits the single-worker deployment. Use a
  shared store if you scale out.
- Voice activity detection can mistake loud background speech for the user
  and interrupt a reply.
