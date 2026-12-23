# Models, Providers & Personas

All pipeline subsystems sit behind typed interfaces in `src/core/interfaces.ts`, allowing engines to be swapped, mocked in unit tests, or configured at runtime via **Pipeline Settings**.

## Provider Contracts (`src/core/interfaces.ts`)

| Interface | Active Implementation(s) | Purpose |
| :--- | :--- | :--- |
| `IVADProvider` | `SileroVADProvider` | Microphone capture (AEC/NS/AGC), hands-free Silero VAD v5, Push-to-Talk 16 kHz PCM capture, live mic RMS meter |
| `ISTTProvider` | `WhisperSTTProvider`, `WebSpeechSTTProvider` | 16 kHz PCM speech-to-text in a Web Worker, or live browser `SpeechRecognition` fallback |
| `ILLMProvider` | `WebLLMProvider`, `LocalEndpointLLMProvider` | Token-streaming chat completions with immediate `interrupt()` cancellation |
| `ITTSProvider` | `ZonosWebGPUTTSProvider` (legacy fallback: `WebSpeechTTSProvider`) | Clause-to-PCM synthesis with streaming `onAudioChunk` callbacks and turn cancellation |
| `IAvatarController` | `AvatarController` | 60 FPS Three.js rendering across photoreal, procedural, GLB, and VRM rigs |
| `IVisionPresenceProvider` | `MediaPipePresenceProvider` | Opt-in local webcam eye/head/lip tracking, 12-state emotion classification, micro-expressions, and heuristic deception-cue analysis at ~15 FPS |

## Language Models (`ILLMProvider`)

### 1. In-Browser WebLLM (`WebLLMProvider`)

Runs `@mlc-ai/web-llm` inside `src/workers/llm.worker.ts` using `CreateWebWorkerMLCEngine`.

- **Default Model**: `Llama-3.2-1B-Instruct-q4f16_1-MLC`
- **Qwen 3.5 Direct Reply Mode**: Automatically passes `extra_body: { enable_thinking: false }` for `Qwen3*` / `Qwen3.5*` models so replies speak immediately without hidden chain-of-thought stalls.
- **Extra Verified Model Record**: `buildWebLLMAppConfig()` appends `gemma-4-E4B-it-q4f16_1-MLC` (pinned commit `ce4e1715eb64792de3491ffda16146bdf683e09c`, `context_window_size: 4096`) when not already in WebLLM's prebuilt list.
- **Custom / Abliterated WebLLM Models**: Available on local development hosts (`localhost` / `127.0.0.1`) under **Agentic Skills & Guardrails** in **Pipeline Settings** and **disabled by default** (marked `HIGH RISK` because guardrails are reduced). On public hosted deployments, interactive configuration sections and abliterated models are hidden and disabled, defaulting to **Gemma 4 E2B** on desktop (or `SmolLM2-360M` on iOS), **Local Whisper** on macOS (or **Browser Web Speech STT** on iOS / other devices), each **avatar's default ZONOS3-Mini TTS voice profile**, and **System Diagnostics & Cache** in Settings.
  - **Enabled:** Only WebLLM tiers with a verified Hugging Face abliterated MLC preset appear in the dropdown:
    - `Llama-3.2-1B-Instruct-q4f16_1-MLC` -> `Sandoche/Llama-3.2-1B-Instruct-abliterated-q4f16_1-MLC` (`1.1 GB` VRAM, desktop/macOS and iOS)
    - `Qwen3.5-2B-q4f16_1-MLC` -> `RaiseRuntimeError/Huihui-Qwen3.5-2B-abliterated-q4f16_1-MLC` (`2.2 GB` VRAM, desktop/macOS)
    - `gemma-4-E2B-it-q4f16_1-MLC` -> `Akatukisatuki/gemma-4-E2B-it-abliterated-q4f16_1-MLC` (`3.4 GB` VRAM, desktop/macOS; converted from [`huihui-ai/Huihui-gemma-4-E2B-it-abliterated`](https://huggingface.co/huihui-ai/Huihui-gemma-4-E2B-it-abliterated))
    - `Qwen3.5-4B-q4f16_1-MLC` -> `kamekichi1231/Huihui-Qwen3.5-4B-abliterated-q4f16_1-MLC` (`3.9 GB` VRAM, desktop/macOS)
  - **Disabled (default):** No abliterated models appear; standard official (non-abliterated) WebLLM tiers compatible with the active platform are shown.
  - **Legacy `ndarray-cache.json` Compatibility:** `src/workers/llm.worker.ts` transparently falls back from `tensor-cache.json` HTTP 404 to `ndarray-cache.json` across both `fetch` (OPFS) and `Cache.prototype.add` (Browser Cache Storage) so older MLC checkpoints (such as `Sandoche/Llama-3.2-1B-Instruct-abliterated-q4f16_1-MLC`) load reliably on both iOS WebKit and macOS/desktop browsers.
  - **Gemma 4 Notes:** Standard Gemma 4 (`E2B FP16`, `E2B FP32`, `E4B FP16`) and abliterated `Gemma 4 E2B FP16` run on macOS/desktop WebGPU (FP16 tiers require `shader-f16`; standard `E2B FP16` automatically falls back to `E2B FP32` if `shader-f16` is unavailable). All Gemma 4 tiers exceed the `2.0 GB` iOS VRAM cap and are excluded on iOS.
- **iOS WebLLM Compatibility Filter (`<= 2.0 GB` VRAM)**: In `src/core/PlatformProfile.ts`, `isWebLLMModelCompatibleWithIOS()` and `reconcileWebLLMSettingsForPlatform()` restrict WebLLM on iOS to MLC models within `IOS_MAX_WEBLLM_VRAM_GB = 2.0` (and enable WebKit worker OPFS streaming via `navigator.storage.getDirectory()` + `createSyncAccessHandle`) to prevent out-of-memory tab crashes:
  - **iOS + Abliterated enabled:** `Llama-3.2-1B-Instruct-q4f16_1-MLC` (`1.1 GB` VRAM, `Sandoche/Llama-3.2-1B-Instruct-abliterated-q4f16_1-MLC`).
  - **iOS + Abliterated disabled:** `SmolLM2-360M-Instruct-q4f16_1-MLC` (`0.4 GB`, default), `SmolLM2-360M-Instruct-q4f32_1-MLC` (`0.6 GB`), `Llama-3.2-1B-Instruct-q4f16_1-MLC` (`1.1 GB`), `Qwen3.5-0.8B-q4f16_1-MLC` (`1.6 GB`), and `Qwen3.5-0.8B-q4f32_1-MLC` (`1.9 GB`).

| Model ID | Label | Tier | Approx. VRAM | Approx. Download | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `Llama-3.2-1B-Instruct-q4f16_1-MLC` | Llama 3.2 1B (Fast) | Lightweight (Default) | 1.1 GB | 710 MB | Lowest first-token latency; ideal for laptops and integrated GPUs |
| `Llama-3.2-3B-Instruct-q4f16_1-MLC` | Llama 3.2 3B (Balanced) | Quality | 2.3 GB | 1,850 MB | Richer depth on 8 GB+ unified/VRAM systems |
| `Qwen3.5-0.8B-q4f16_1-MLC` | Qwen 3.5 0.8B (Ultra-Light FP16) | Lightweight | 1.6 GB | 550 MB | Ultra-light hybrid model (direct reply mode) |
| `Qwen3.5-0.8B-q4f32_1-MLC` | Qwen 3.5 0.8B (Ultra-Light FP32 Compat) | Lightweight | 1.9 GB | 550 MB | Compatible without `shader-f16` |
| `Qwen3.5-2B-q4f16_1-MLC` | Qwen 3.5 2B (Light FP16 Balanced) | Lightweight | 2.2 GB | 1,250 MB | Balanced speed and quality |
| `Qwen3.5-2B-q4f32_1-MLC` | Qwen 3.5 2B (Light FP32 Compat) | Lightweight | 2.6 GB | 1,250 MB | Compatible without `shader-f16` |
| `Qwen3.5-4B-q4f16_1-MLC` | Qwen 3.5 4B (Compact FP16 Quality) | Quality | 3.9 GB | 2,450 MB | Strong instruction following and dialogue coherence |
| `gemma-4-E2B-it-q4f16_1-MLC` | Google Gemma 4 E2B (FP16 Fast) | Lightweight | 3.4 GB | 2,700 MB | Requires `shader-f16` |
| `gemma-4-E2B-it-q4f32_1-MLC` | Google Gemma 4 E2B (FP32 Compat) | Lightweight | 3.9 GB | 2,700 MB | Compatible without `shader-f16` |
| `gemma-4-E4B-it-q4f16_1-MLC` | Google Gemma 4 E4B (FP16 Quality) | Quality | 5.2 GB | 4,250 MB | Higher reasoning; requires `shader-f16` and 8 GB+ VRAM/unified memory |

### 2. Local HTTP Servers (`LocalEndpointLLMProvider`)

Available only when the app itself is hosted locally (`localhost`, `127.0.0.1`, or `::1`). On non-local remote hosts, Ollama and LM Studio endpoint options and the Inference Backend selector are disabled and hidden in **Pipeline Settings**, and inference stays strictly on in-browser **WebLLM**.

When hosted locally, `LocalEndpointLLMProvider` connects strictly to local loopback servers (`http://127.0.0.1`, `http://localhost`, or `http://[::1]`), rejecting any remote host to enforce the on-device privacy boundary. During local development (`make run` or `make preview`), requests automatically route through the Vite local development proxy (`/local-proxy/ollama/*` or `/local-proxy/lmstudio/*` with the `X-Local-LLM-Target` header); when served locally without that dev proxy, requests fall back to direct loopback `fetch(..., { mode: 'cors' })`.

- **Ollama** (default `http://127.0.0.1:11434`, default model `llama3.2:latest`; e.g., `huihui_ai/gemma-4-abliterated:e2b` for the abliterated [`huihui-ai/Huihui-gemma-4-E2B-it-abliterated`](https://huggingface.co/huihui-ai/Huihui-gemma-4-E2B-it-abliterated) variant):
  - Discovers non-embedding models via `GET /api/tags`.
  - Streams NDJSON chat completions via `POST /api/chat` with `think: false` (gracefully retrying without `think` on older servers returning HTTP 400/422) and `num_predict >= 1024`.
  - On `dispose()`, sends `keep_alive: 0` to release Ollama VRAM immediately.
- **LM Studio** (default `http://127.0.0.1:1234`, auto-selects first loaded non-embedding model if blank):
  - Discovers loaded models via `GET /v1/models`.
  - Streams OpenAI-compatible SSE chunks via `POST /v1/chat/completions` with `reasoning_effort: "none"` (gracefully retrying without `reasoning_effort` if rejected) and `max_tokens >= 1024`.

## Speech-to-Text (`ISTTProvider`)

### Whisper Worker (`WhisperSTTProvider` + `src/workers/stt.worker.ts`)

Runs `@huggingface/transformers` inside a dedicated module Web Worker with ONNX WASM assets served same-origin from `/ort-tf/` and weights cached in Browser Cache API (`env.useBrowserCache = true`).

- **Models**: `onnx-community/whisper-base.en` (default) and `onnx-community/whisper-tiny.en`.
- **Compute Devices & Quantization**:
  - `webgpu` (default): `encoder_model: 'fp32'`, `decoder_model_merged: 'q4'`, with `wasm.numThreads = 1` to avoid spawning nested WASM pthreads alongside WebGPU.
  - `wasm`: `dtype: 'q8'`, using up to 4 WASM threads when `SharedArrayBuffer` (COOP/COEP) is active.
  - **Automatic Recovery**: If WebGPU allocation fails or runs out of VRAM, the worker falls back transparently to WASM (`q8`, up to 2 threads).
- **Warmup & Cleanup**: Runs a 0.25-second silent warmup pass during initialization for low first-utterance latency. Strips `[BLANK_AUDIO]` / `(blank audio)` artifacts. On `dispose()`, waits up to 1.5s for the worker to release ONNX/WebGPU GPU buffers before terminating.

### Browser Web Speech Fallback (`WebSpeechSTTProvider`)

Uses `window.SpeechRecognition` / `webkitSpeechRecognition` in continuous mode with interim transcripts for low-end devices where local Whisper is disabled. On **iOS**, local Whisper and Silero VAD are disabled by default to conserve memory and avoid audio-session conflicts, so Browser Web Speech Recognition is selected automatically.

## Voice Activity Detection & Microphone Capture (`SileroVADProvider`)

Located in `src/providers/vad/SileroVADProvider.ts`, built on `@ricky0123/vad-web`:

- **Hardware Audio Processing**: Requests mono microphone capture with `echoCancellation: true`, `noiseSuppression: true`, and `autoGainControl: true`.
- **Silero v5 ONNX**: Loads `silero_vad_v5.onnx` from `/vad/` and ONNX Runtime WASM from `/ort/` in single-threaded SIMD WASM mode (`numThreads = 1`, `proxy = false`) for sub-millisecond inference per 512-sample (32 ms) frame and full compatibility with minified Vite builds.
- **Default Thresholds**: `positiveSpeechThreshold: 0.65`, `negativeSpeechThreshold: 0.42` (or `pos - 0.22`), `redemptionMs: 550`, `minSpeechMs: 240`, `preSpeechPadFrames: 6`.
- **Push-to-Talk (`ptt`) Mode**: Captures raw mono PCM from the hardware-processed mic stream, linearly resamples to 16 kHz, ignores micro-clicks shorter than 180 ms, and emits `onSpeechEnd`.

## Opt-In Local Webcam Presence (`MediaPipePresenceProvider`)

Located in `src/providers/vision/MediaPipePresenceProvider.ts` (disabled by default; toggled via the Camera icon in the bottom bar):

- **Model Integrity & Caching**: Loads `/mediapipe/wasm` locally and downloads `face_landmarker.task` (~3.7 MB) once from Google Storage, verifying its SHA-256 digest (`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`) before storing it in `face-to-face-mediapipe-models-v1`. Corrupted cache entries are evicted automatically.
- **Performance Isolation**: Runs MediaPipe `FaceLandmarker` with GPU-to-CPU automatic fallback and VIDEO-to-IMAGE self-healing at 640x480, throttled to ~15 FPS (`66 ms` minimum interval) to keep the Three.js avatar smoothly at 60 FPS.
- **Head, Eye & Lip/Mouth Detection (`extractTrackingDebugBoxes` & `extractFacialExpressionScores`)**:
  - Tracks normalized nose/head pose (`headX`/`headY`, `headYaw`/`headPitch` from the 4x4 facial transformation matrix) and iris midpoint (`eyeX`/`eyeY` from iris landmarks `#468`/`#473`, with eye-corner fallback).
  - Extracts 20 outer lip landmarks (`OUTER_LIP_LANDMARKS`, including left/right mouth corners `#61` and `#291`) and 20 inner lip landmarks (`INNER_LIP_LANDMARKS`) to build a padded, exponentially smoothed normalized `mouthBox` (`alpha = 0.45`) and smooth `lipOuterContour` / `lipInnerContour` loops (`alpha = 0.55`).
  - Derives lip and facial composites from 52 ARKit blendshapes: `lipCompressionScore` (`mouthPress`, `mouthRoll`, `mouthShrug`), `smirkScore` (unilateral smile asymmetry + lateral mouth pull), `mouthPuckerScore`, `frownScore`, `jawOpenScore`, `gazeAversionScore` (`eyeLook*` horizontal/vertical), `browAsymmetryScore`, `noseSneerScore`, and `tensionScore`.
- **12-State Emotion & Micro-Expression Classification (`classifyUserFacialEmotion`, `estimateEmotionConfidence`, `extractActiveFacialExpressions`)**:
  - Classifies 12 `DetectedUserEmotion` states (`neutral`, `happy`, `amused`, `frowning`, `concerned`, `surprised`, `focused`, `skeptical`, `stressed`, `angry`, `disgusted`, `sad`) with normalized confidence in `[0.45, 0.99]`.
  - Ranks up to 4 active facial expressions per frame (`Genuine Smile`, `Polite Smile`, `Smile`, `Asymmetric Smirk`, `Raised Eyebrow`, `Wide Eyes`, `Jaw Drop`, `Nose Wrinkle`, `Lip Press`, `Lip Pucker`, `Puffed Cheeks`, `Frown`, `Brow Furrow`, `Brow Lift`, `Eye Squint`, `Gaze Aversion`, `Rapid Blinking`, with `Eye Contact` / `Looking Away` baseline fallbacks).
- **Heuristic Lie / Deception-Cue Analysis (`evaluateDeceptionCues`)**:
  - Tracks rolling blinks per minute (`blinkRatePerMin`, capped at `65 bpm`) using a hysteresis eye-closure detector (`eyeBlink >= 0.48` close, `<= 0.25` open, `140 ms` debounce) over a 20-second sliding window with 6-second calibration and a self-adapting resting baseline (`8-24 bpm`).
  - Combines six weighted behavioral cue channels (`gazeCue` `0.27`, `lipCue` `0.25`, `asymCue` `0.22`, `blinkCue` `0.20`, `tensionCue` `0.18` including `Masked Smile`, and `contemptCue` `0.14`) with a multi-cue synergy bonus (`+0.09` for 2 concurrent cues, `+0.18` for 3+) and a genuine Duchenne smile calm discount (`-0.18`).
  - Applies asymmetric exponential smoothing (`alpha = 0.30` rising on bursts, `0.14` decaying) into a `0-100` score across three levels: `Steady` (`low`, `< 34`), `Guarded` (`elevated`, `34-61`), and `Lie Cues` (`high`, `>= 62`). This is an interactive on-device behavioral-cue heuristic, not a scientific or clinical polygraph.
- **Debug Overlay & Privacy Gating (`WebcamPipWidget`)**: Overlay boxes (brown head box, green eye boxes with iris dots, and yellow-orange gradient mouth box `#facc15 -> #f97316` with outer/inner lip contour loops and mouth-corner anchor dots) plus emotion, expression, and `Steady / Guarded / Lie Cues` telemetry readouts render only when **Camera Debug Mode** (`webcamDebugOverlay`) is enabled on local/debug sessions. Outside debug mode, the preview remains clean while local tracking continues in memory. Stopping webcam tracking immediately stops all `MediaStreamTrack`s so the hardware camera LED turns off.

## Built-In Personas (`src/config/personas.ts`)

![Sarah and Mark in MacBook 13" Browser View (1080p)](images/sarah-and-mark-macbook13-1080p.png)

| Persona | Role | Default Mood | ZONOS3 Voice | Tempo | Studio Theme |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Sarah** (`sarah`) | Warm Conversational Companion | `warm` | `savannah` | `0.80x` | Warm key (`#fff4ea`), cool blue rim (`#b7d4ff`), bob hair, blue eyes |
| **Mark** (`mark`) | Grounded Conversational Partner | `warm` | `wyatt` | `1.00x` | Crisp key (`#eef4ff`), blue rim (`#8cbcff`), sleek hair, steel-blue eyes |
| **Anna** (`anna`) | Quick-Witted Conversational Companion | `warm` | `savannah` | `1.00x` | Warm key (`#fff3e8`), emerald rim (`#c4e0cf`), copper-red waves, deep green eyes |
| **Kiara** (`kiara`) | Soulful Conversational Companion | `warm` | `savannah` | `1.00x` | Warm key (`#fff2e2`), amber rim (`#d9b58f`), natural dark curls, dark brown eyes |

`buildActiveSystemPrompt()` prepends strict in-character grounding rules to every LLM request so models always speak in first person as Sarah, Mark, Anna, or Kiara, follow spoken-dialogue rules (1-3 short sentences, no markdown/lists/URLs/emojis, leading `[mood:*]` tag), and never self-identify as underlying model families.
