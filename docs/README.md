# Face to Face Documentation

Welcome to the modular documentation for **Face to Face**, a 100% in-browser, zero-cloud interactive AI persona application. All inference, audio processing, and rendering run strictly in the browser; **Node.js (with Vite) is only used to host local development** and compile the static `dist/` bundle.

## Documentation Map

1. **[Usage Guide](usage.md)**
   End-user walkthrough with 1080p MacBook 13" browser previews of Sarah and Mark (plus Anna and Kiara), call lifecycle, hands-free VAD / Push-to-Talk, barge-in, iOS speakerphone/earpiece audio toggle, transcript drawer, webcam lip/emotion/lie tracking, Voice Shaper, and telemetry.
2. **[Setup & Development](setup-and-development.md)**
   Prerequisites, hardware recommendations, Node/Vite local development hosting, Makefile and npm scripts, static `dist/` builds, and connecting optional local Ollama or LM Studio servers.
3. **[System Architecture](architecture.md)**
   Main-thread vs. Web Worker isolation, `ConversationOrchestrator` finite state machine, monotonic `turnId` isolation, instant barge-in, producer-consumer streaming, `ClauseChunker`, `CueTagParser`, call lifecycle, and UI structure.
4. **[Models, Providers & Personas](models-and-providers.md)**
   Swappable provider interfaces, WebLLM model catalog, Ollama and LM Studio streaming providers, Whisper STT, Silero VAD and Push-to-Talk, opt-in MediaPipe webcam eye/lip/head tracking with 12-state emotion and heuristic lie-cue detection, and the Sarah, Mark, Anna, and Kiara persona presets.
5. **[Voice Synthesis & Audio Pipeline](voice-and-audio.md)**
   ZONOS3-Mini WebGPU workers and caching, built-in voices, Voice Shaper mechanistic steering controls, WSOLA pitch-preserving time-stretching, pause compression, iOS speakerphone/earpiece audio output routing, and the 7-stage Web Audio studio vocal mastering chain.
6. **[Avatar Rendering & Lip-Sync](avatar-and-animation.md)**
   Three.js studio lighting, photoreal 2.5D photographic shader portraits, procedural sculpted mesh rig, external GLB/VRM avatar loading, acoustic-aligned Oculus/ARKit/VRM visemes, procedural gaze/blink realism, and webcam emotion/deception-cue micro-expression mirroring.
7. **[Agent Skills & Guardrails](agent-skills-and-guardrails.md)**
   Standalone local agentic loop, inline `[skill:...]` and `<tool_call>` parsing, all six built-in local skills, deterministic prompt-injection defense, PII/secret redaction, loop breaking, and human-in-the-loop approval gating.
8. **[Security & Offline Caching](security-and-offline-caching.md)**
   COOP/COEP/CORP isolation headers for local development and static hosting, Vite local-dev-only loopback proxy rules, static ML asset bundling, Browser Cache API, IndexedDB, and hardware diagnostics.
9. **[Testing & Verification](testing-and-verification.md)**
   Automated TypeScript (`make typecheck`) and frontend unit tests (`make test`), plus the complete manual end-to-end verification checklist.

## Suggested Reading Paths

- **Running and using the app locally:** [Setup & Development](setup-and-development.md) -> [Usage Guide](usage.md) -> [Testing & Verification](testing-and-verification.md)
- **Understanding the real-time voice pipeline:** [System Architecture](architecture.md) -> [Models, Providers & Personas](models-and-providers.md) -> [Voice Synthesis & Audio Pipeline](voice-and-audio.md)
- **Customizing personas, voices, or avatars:** [Models, Providers & Personas](models-and-providers.md) -> [Voice Synthesis & Audio Pipeline](voice-and-audio.md) -> [Avatar Rendering & Lip-Sync](avatar-and-animation.md)
- **Extending skills or reviewing privacy/security:** [Agent Skills & Guardrails](agent-skills-and-guardrails.md) -> [Security & Offline Caching](security-and-offline-caching.md)

Return to the [project root README](../README.md).
