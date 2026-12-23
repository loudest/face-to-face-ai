# Face to Face: 100% In-Browser AI Persona

A 100% in-browser, zero-cloud interactive face-to-face AI persona web application featuring **Sarah**, **Mark**, **Anna**, and **Kiara**. Speech recognition (Whisper WebGPU/WASM), language generation (WebLLM WebGPU or optional local Ollama / LM Studio), neural voice synthesis (**ZONOS3-Mini** running natively in WebGPU workers with hand-written WGSL shaders), Silero VAD barge-in, iOS speakerphone/earpiece audio routing, standalone local agentic skills and guardrails, optional webcam eye/lip/emotion/deception-cue tracking, and 60 FPS studio facial animation run strictly inside your browser with zero backend server required. Zero audio, video, or text data ever leaves your device.

**Live Demo:** [https://face-to-face.loude.st](https://face-to-face.loude.st)

> **Note on Node.js:** Face to Face is a 100% client-side static browser application. **Node.js (with Vite) is only used to host local development** (and to build the static `dist/` bundle and run tests). In production, you can serve `dist/` from any static file host configured with COOP/COEP headers.

![Face to Face: Sarah and Mark in MacBook 13" Browser View (1080p)](docs/images/sarah-and-mark-macbook13-1080p.png)

## Quick Start & Usage

```bash
make run      # automatically runs `make setup` first if needed, then starts Vite on http://localhost:5173
```

1. Open `http://localhost:5173` (or try the [Live Demo](https://face-to-face.loude.st)) in Chrome 113+, Microsoft Edge 113+, or Safari/iPhone with WebGPU enabled.
2. Select **Sarah**, **Mark**, **Anna**, or **Kiara** from the portrait lobby to launch a call (grant microphone access when prompted).
3. Speak hands-free with automatic Silero VAD turn-taking and instant mid-sentence barge-in, or tap the consolidated **Voice / Input** pill to switch modes (**VAD**, **Push-to-Talk**, or **Text**) and type in the **Transcript** drawer. On iPhone and iPad, tap the dedicated **Speaker / Earpiece** button in the bottom dock to switch hardware output between loudspeaker and phone earpiece at any time.
4. Use the **Camera** toggle for optional local webcam eye-contact, lip and mouth detection, 12-state emotion and micro-expression tracking, and behavioral lie/deception-cue analysis (the camera preview stays clean by default; enable **Camera Debug Mode** locally in Settings to display green eye boxes with iris dots, a yellow-orange lip and mouth tracking box with outer and inner lip contours, a brown head box, and live emotion/expression/`Steady / Guarded / Lie Cues` telemetry). Open **Settings** for WebLLM / Ollama / LM Studio and the ZONOS3 Voice Shaper, and click **End Call** (or the top-left back arrow) to unload models, clear LLM conversation memory, and return to the avatar lobby.

See the full **[Usage Guide](docs/usage.md)** (including individual 1080p MacBook 13" browser views of Sarah and Mark) for every control and workflow.

## High-Level Architecture

All heavy ML inference runs inside isolated browser Web Workers on WebGPU and WASM, keeping the Three.js 60 FPS studio avatar render loop and Web Audio playback smooth and responsive:

```mermaid
flowchart LR
  subgraph MainThread["Main Thread (60 FPS UI + Three.js + Web Audio)"]
    MIC["Mic (WebAudio AEC/NS/AGC) + Silero VAD"] -->|"16 kHz PCM + turnId"| ORCH["ConversationOrchestrator FSM"]
    CAM["Opt-in Webcam + MediaPipe FaceLandmarker (15 FPS)"] -->|"eye/head/lip pose + emotion + cues"| AVATAR["AvatarController (Three.js 60 FPS)"]
    ORCH -->|"CueTagParser: [mood:*], [gesture:*]"| AVATAR
    ORCH -->|"ClauseChunker + Guardrails -> turnId"| TTS_BRIDGE["ZonosWebGPUTTSProvider"]
    AUDIO["GaplessAudioPlayer (WebAudio + Mastering + RMS)"] -->|"60 FPS VisemeCue + RMS"| AVATAR
    MIC -.->|"onSpeechStart -> Barge-In: turnId++, AbortController"| ORCH
  end

  subgraph Workers["100% In-Browser Web Workers (WebGPU / WASM)"]
    STT_W["stt.worker.ts\nWhisper (@huggingface/transformers)\nWebGPU default / WASM fallback"]
    LLM_W["llm.worker.ts / Optional Ollama or LM Studio\nWebLLM WebGPU or Local Loopback"]
    TTS_W["zonos3-web/worker.ts + codec-worker.ts\nZONOS3-Mini Backbone + ZAC-1 Codec (WGSL WebGPU)\n44.1 kHz Prefix Streaming + steer.gguf"]
  end

  ORCH -->|"Transfer Float32Array (turnId)"| STT_W
  STT_W -->|"Transcript + sttMs (turnId)"| ORCH
  ORCH -->|"Chat history + AbortSignal (turnId)"| LLM_W
  LLM_W -->|"Token stream (turnId)"| ORCH
  TTS_BRIDGE -->|"Clause text + voice + steering (turnId)"| TTS_W
  TTS_W -->|"Streamed 44.1 kHz Float32 PCM + VisemeCues"| AUDIO
```

## Documentation

The documentation is organized by subsystem under [`docs/`](docs/README.md):

| Document | Covers |
| :--- | :--- |
| [Documentation Index](docs/README.md) | Topic map and reading paths by role |
| [Usage Guide](docs/usage.md) | Walkthrough of Sarah, Mark, Anna, and Kiara, avatar lobby, calls, barge-in, iOS speaker/earpiece toggle, transcript, webcam lip/emotion/lie tracking, voice shaper, and telemetry |
| [Setup & Development](docs/setup-and-development.md) | Prerequisites, hardware tiers, Node/Vite local dev hosting, `make` targets, static bundling, and optional local LLM setup |
| [System Architecture](docs/architecture.md) | Thread/worker isolation, FSM transitions, turn isolation, barge-in, chunking, cue parsing, iOS audio-route handoff, and UI components |
| [Models, Providers & Personas](docs/models-and-providers.md) | Provider contracts, WebLLM model catalog, Ollama/LM Studio integration, Whisper STT, Silero VAD, MediaPipe lip/emotion/deception tracking, and Sarah/Mark/Anna/Kiara presets |
| [Voice Synthesis & Audio Pipeline](docs/voice-and-audio.md) | ZONOS3-Mini WebGPU workers, Voice Shaper steering controls, WSOLA time-stretching, pause compression, iOS speakerphone/earpiece routing, and studio vocal mastering |
| [Avatar Rendering & Lip-Sync](docs/avatar-and-animation.md) | 2.5D photoreal shader portraits, procedural rig, GLB/VRM loading, acoustic-aligned visemes, and webcam-driven micro-expressions |
| [Agent Skills & Guardrails](docs/agent-skills-and-guardrails.md) | Local agentic loop, inline tool protocol, built-in skills, prompt-injection defense, PII/secret redaction, and write approvals |
| [Security & Offline Caching](docs/security-and-offline-caching.md) | COOP/COEP/CORP isolation headers, Vite local dev proxy hardening, static ML asset bundling, Browser Cache API, IndexedDB, and diagnostics |
| [Testing & Verification](docs/testing-and-verification.md) | TypeScript type-checking, Vitest unit suites, and the end-to-end manual verification checklist |

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for full terms. The vendored `src/providers/tts/zonos3-web` WebGPU runtime is copyright Zyphra, Inc. under the MIT License (see [`src/providers/tts/zonos3-web/LICENSE`](src/providers/tts/zonos3-web/LICENSE)).
