# System Architecture

Face to Face is architected as a 100% client-side, full-duplex conversational pipeline where UI rendering, audio scheduling, and FSM coordination run on the main thread while all heavy neural inference runs in isolated browser Web Workers. Node.js (via Vite) is used solely to host local development and compile the static `dist/` bundle.

## Execution Threads & Data Flow

```mermaid
flowchart LR
  subgraph MainThread["Main Thread (60 FPS UI + Three.js + Web Audio)"]
    MIC["Mic (AEC/NS/AGC) + Silero VAD"] -->|"16 kHz PCM + turnId"| ORCH["ConversationOrchestrator"]
    CAM["Opt-in Webcam + MediaPipe (15 FPS)"] -->|"VisualPresenceData"| AVATAR["AvatarController (60 FPS)"]
    CAM -->|"Emotion + Lie Cues (5s fresh)"| ORCH
    ORCH -->|"Guardrails + ToolCallParser"| AGENT["SkillRegistry & Approvals"]
    ORCH -->|"CueTagParser: [mood:*], [gesture:*]"| AVATAR
    ORCH -->|"ClauseChunker (unified up to 1600 chars)"| TTS_BRIDGE["ZonosWebGPUTTSProvider"]
    AUDIO["GaplessAudioPlayer + Mastering Chain"] -->|"60 FPS AudioPlaybackFrame"| AVATAR
    MIC -.->|"onSpeechStart -> Barge-In"| ORCH
  end

  subgraph Workers["Isolated Web Workers (WebGPU / WASM)"]
    STT_W["stt.worker.ts\nWhisper (@huggingface/transformers)"]
    LLM_W["llm.worker.ts / LocalEndpointLLMProvider\nWebLLM WebGPU or Local Loopback"]
    TTS_W["zonos3-web/worker.ts + codec-worker.ts\nZONOS3-Mini Backbone + ZAC-1 Codec"]
  end

  ORCH -->|"Zero-copy Float32Array (turnId)"| STT_W
  STT_W -->|"Transcript + sttMs"| ORCH
  ORCH -->|"Normalized messages + AbortSignal"| LLM_W
  LLM_W -->|"Token stream"| ORCH
  TTS_BRIDGE -->|"Clause + voice + steering"| TTS_W
  TTS_W -->|"Streamed 44.1 kHz Float32 PCM"| AUDIO
```

## Finite State Machine (`ConversationOrchestrator`)

Implemented in `src/core/Orchestrator.ts`, the orchestrator manages seven explicit states:

```text
UNINITIALIZED -> LOADING_MODELS -> IDLE -> LISTENING -> TRANSCRIBING -> THINKING -> SPEAKING -> LISTENING
                                              ^                                        |
                                              +---------- instant barge-in ------------+
```

Allowed state transitions (`VALID_TRANSITIONS`):

| Current State | Valid Next States |
| :--- | :--- |
| `UNINITIALIZED` | `LOADING_MODELS` |
| `LOADING_MODELS` | `IDLE`, `UNINITIALIZED` |
| `IDLE` | `LOADING_MODELS`, `LISTENING`, `SPEAKING`, `THINKING` |
| `LISTENING` | `IDLE`, `TRANSCRIBING`, `THINKING`, `SPEAKING`, `LOADING_MODELS` |
| `TRANSCRIBING` | `IDLE`, `LISTENING`, `THINKING` |
| `THINKING` | `IDLE`, `LISTENING`, `SPEAKING` |
| `SPEAKING` | `IDLE`, `LISTENING` |

### Sequential Model Bootstrap

To prevent WebGPU VRAM spikes and out-of-memory failures on startup, `bootstrapModels()` loads providers sequentially rather than concurrently:

1. **Stage `01` - LLM** (WebLLM WebGPU worker or local Ollama / LM Studio connection check)
2. **Stage `02` - STT** (Whisper WebGPU/WASM worker or Browser Web Speech fallback)
3. **Stage `03` - TTS** (ZONOS3-Mini in-browser WebGPU engine and codec workers)
4. **Stage `04` - VAD & Microphone** (Silero VAD + `getUserMedia` with AEC/NS/AGC, activated on **Start Call**)

`PipelinePrepOverlay` (`src/components/PipelinePrepOverlay.tsx`) computes weighted preparation progress (`45%` LLM, `25%` STT, `20%` TTS, `10%` VAD when starting a call; `50% / 30% / 20%` when initializing without starting a call).

## Monotonic `turnId` Isolation & Instant Barge-In

Every turn claims a strictly increasing `turnId` and a fresh `AbortController`.

When user speech starts (`handleUserSpeechStart`) while `bargeInEnabled` is active during `TRANSCRIBING`, `THINKING`, or `SPEAKING`:

1. `bargeInCount` increments in `TurnTelemetry`.
2. `cancelActiveTurn('barge-in')` increments `activeTurnId` so any late outputs from the previous `turnId` are dropped automatically.
3. The active `AbortController` aborts, clearing any pending tool-approval modal.
4. The previous assistant transcript entry is finalized with `interrupted: true` and only the spoken prefix is retained in chat history.
5. In-flight work is cancelled across every stage:
   - `stt.cancel(prevTurnId)`
   - `llm.interrupt()` (WebLLM `interruptGenerate()` or `fetch` abort)
   - `tts.cancelTurn(prevTurnId)` (aborts ZONOS3-Mini worker generation)
   - `audioPlayer.stop()` (20 ms exponential ramp to silence to eliminate audio clicks)
6. Avatar playback resets to `viseme_sil` and the FSM transitions smoothly back to `LISTENING`.

## Concurrent Producer-Consumer Streaming Pipeline

Inside `executeLLMandTTSPipeline()`, text generation and voice synthesis overlap continuously:

1. **Input Guardrails**: User text is scanned for prompt injection and redacted for PII/secrets before entering chat history (`GuardrailsEngine.inspectUserInput`).
2. **History Normalization (`normalizeConversationMessages`)**: Enforces a single leading `system` message (including current local device date/time and opening greeting context on early turns) followed by strictly alternating `user` -> `assistant` -> `user` turns ending in `user`, preserving strict Jinja template compatibility (Gemma, Llama, Mistral, Qwen). History is bounded to the most recent 16 messages.
3. **Bounded Agent Loop (`ToolCallParser`)**: Intercepts inline `[skill:...]` or `<tool_call>` directives while passing ordinary `[mood:...]` text straight through with zero added latency. See [Agent Skills & Guardrails](agent-skills-and-guardrails.md).
4. **Streaming Expression & Reasoning Stripper (`CueTagParser`)**:
   - Strips `<think>...</think>`, `<|thought|>...<|thought|>`, and `<thought>...</thought>` blocks across arbitrary token boundaries so reasoning chains from local LLMs are never spoken or shown.
   - Extracts `[mood:*]` (aliases `emotion:`, `tone:`) and `[gesture:*]` tags across split tokens, updates `AvatarController` immediately, attaches chips to the transcript entry, and strips all tag syntax before TTS.
   - Preserves ordinary bracketed text (such as `[2026]` or `[1]`) and discards dangling partial cue tags on interrupted streams.
5. **Unified Local Speech Chunking (`ClauseChunker`)**:
   - Uses `STANDARD_SPEECH_CHUNKING_CONFIG`: keeps full multi-sentence replies and stories unified in a single continuous ZONOS3-Mini pass up to `1600` characters (~100s of speech, safely inside ZONOS3-Mini's 2000-frame / ~133s ceiling) so there are zero mid-story prosody resets or fade-out / fade-in seams.
   - Only splits at the latest completed sentence boundary when text exceeds `1600` characters, protecting abbreviations (`Mr.`, `Dr.`, `vs.`, `etc.`, `e.g.`, `i.e.`), decimals (`3.14`), and ellipses, while sanitizing markdown symbols, smart quotes, `&`, `%`, and abbreviations for speech.
6. **Sequential Local TTS Worker**:
   - A single sequential TTS consumer worker feeds ZONOS3-Mini's WebGPU worker (which runs one request at a time with native `stream_decode: 'prefix'` PCM streaming) and forwards streamed 44.1 kHz slices directly into `GaplessAudioPlayer` with zero inter-slice gaps.
7. **Output Guardrails**: Every clause passes through `GuardrailsEngine.inspectAssistantOutput` to strip leaked tool tags and redact any sensitive patterns prior to synthesis.

## Call Lifecycle & Memory Management

- **Starting a Call (`startCall`)**: Unlocks `AudioContext` synchronously on the user gesture, initializes Silero VAD (or Web Speech live capture), re-resumes `AudioContext` in case macOS/Bluetooth audio routing suspended playback, transitions to `LISTENING`, and speaks the active persona's greeting on a fresh transcript.
- **Switching Personas (`switchPersona`)**: Cancels active turns, updates persona prompt/voice/speed/steering, resets chat history, and reloads the pipeline while passing `keepWarmTts: true` so the already-loaded ZONOS3-Mini WebGPU engine does not need to reload its ~920 MB weights.
- **Webcam Visual Context (`updateVisualPresence` & `buildVisualPresencePromptNote`)**: Receives ~15 FPS `VisualPresenceData` from `MediaPipePresenceProvider` and injects a freshness-checked (5-second window), allowlist-validated, sanitized visual summary of live emotion, active expressions, and optional deception-cue readings into turn prompts when enabled in Settings.
- **iOS Audio Output Routing (`setIosAudioOutputRoute` & `preparePlaybackAudioRoute`)**: Coordinates `navigator.audioSession` (`playback` for loudspeaker vs. `play-and-record` for top phone earpiece), `GaplessAudioPlayer.setAudioOutputRoute()` (`1.0x` speaker vs. `0.85x` earpiece gain headroom), and `AudioContext` suspend/resume transitions so users can toggle between speakerphone and earpiece cleanly on iOS before or during a call.
- **Ending a Call (`endCall`)**: Disposes VAD, cancels active turns, and by default calls `unloadModels()`, which disposes WebLLM, Whisper STT (gracefully freeing ONNX/WebGPU buffers before terminating the worker), and both ZONOS3-Mini workers to release GPU VRAM immediately. Clicking **Start Call** again reloads cleanly from Browser Cache Storage.

## Status & UI Architecture

`TurnTelemetry` tracks active `turnId` and cumulative `bargeInCount`, displayed alongside `100% On-Device` and live Three.js FPS in the bottom status bar (server-era latency timers are intentionally omitted for the local pipeline).

### Directory & UI Component Map

| Path | Responsibility |
| :--- | :--- |
| `src/App.tsx` | Root controller wiring `ConversationOrchestrator`, `AvatarController`, `MediaPipePresenceProvider`, and persisted `localStorage` settings/migrations |
| `src/core/` | FSM orchestrator, types/interfaces, `ClauseChunker`, `CueTagParser`, `HardwareDiagnostics`, `CacheInspector` |
| `src/agent/` | `GuardrailsEngine`, `SkillRegistry`, `ToolCallParser`, and `skills/builtinSkills.ts` |
| `src/providers/` | Swappable LLM, STT, TTS (`zonos3-web/`), VAD, and Vision providers |
| `src/workers/` | `llm.worker.ts` (WebLLM) and `stt.worker.ts` (Whisper) |
| `src/audio/` | `GaplessAudioPlayer` (Web Audio mastering + scheduling) and `WsolaTimeStretch` |
| `src/avatar/` | `AvatarController`, `PhotorealHumanAvatar`, `ProceduralPersonaMesh`, `PhonemeVisemeMapper` |
| `src/config/` | `personas.ts` (LLM catalog, voice presets, Sarah/Mark personas, defaults) and `zonos3Controls.ts` |
| `src/components/AvatarStage.tsx` | Full-bleed 3D stage, bokeh preparation veil, webcam PiP host, error banner, audio-unlock prompt, tool approval modal, and reminder alerts |
| `src/components/WebcamPipWidget.tsx` | Draggable, corner-pinnable, resizable webcam preview with Camera Debug Mode overlay canvas (green eye boxes, yellow-orange lip/mouth box + lip contours, brown head box) and debug-gated emotion/expression/lie-cue telemetry |
| `src/components/TopHudBar.tsx` | Active persona pill, FSM status indicator, emotion chip, and Transcript drawer toggle |
| `src/components/AvatarSelectorScreen.tsx` | Image-based portrait lobby (`Sarah`, `Mark`, `Anna`, `Kiara`) on page load for launching calls |
| `src/components/CallControlBar.tsx` | Start/End Call, consolidated Voice/Input pill (Mute + VAD/PTT/Web Speech/Text), iOS Speakerphone/Earpiece toggle, Camera toggle, Settings toggle, and live FPS/`Speaker`/`Earpiece` telemetry footer |
| `src/components/PipelinePrepOverlay.tsx` | Shallow depth-of-field **Preparing Local AI** overlay with unified progress ring and collapsed **Local AI (LLM, Speech & TTS)** status card |
| `src/components/TranscriptDrawer.tsx` | Live streaming transcript, mood/gesture chips, tool audit & guardrail badges, and manual text input |
| `src/components/SettingsDrawer.tsx` | Collapsible sections for LLM, STT, TTS/Voice Shaper, VAD, Agentic Guardrails, Camera & Eye Tracking (Emotion, Lie Cues, Debug Mode), System Diagnostics, and Cache management |
| `src/components/ZonosVoiceShaper.tsx` | Interactive WHO pad, English/World Accent Atlas, Texture/Room/Delivery/Mood controls, presets, and Roll-a-Voice |
| `vite.config.ts` & `scripts/run-dev.sh` | Node/Vite local development hosting, COOP/COEP headers, static ML asset plugin, and optional local-dev loopback proxy |
