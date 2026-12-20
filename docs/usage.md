# Usage Guide

This guide walks through running **Face to Face** in the browser on desktop and laptop screens (such as a MacBook 13"), switching between **Sarah**, **Mark**, and **Anna**, managing live voice calls, and using the transcript, voice shaper, webcam presence, and local skills.

![Face to Face: Sarah and Mark in MacBook 13" Browser View (1080p)](images/sarah-and-mark-macbook13-1080p.png)

## 1. Launch Locally in the Browser

Node.js (with Vite) is used only to host local development:

```bash
make run      # automatically runs `make setup` first if needed, then launches Vite on http://localhost:5173
```

Open `http://localhost:5173` in Chrome 113+ or Microsoft Edge 113+ with WebGPU enabled.

## 2. Choose a Persona: Sarah, Mark, or Anna

Use the segmented **Sarah | Mark | Anna** switcher on the left side of the bottom call dock to switch personas at any time. Each persona has a distinct photoreal studio portrait, lighting theme, system prompt, and ZONOS3-Mini voice profile.

### Sarah (Warm Conversational Companion)

- **Default Mood:** `Warm`
- **Voice Profile:** `savannah` at `0.80x` speaking tempo with custom ZONOS3 Voice Shaper tuning

![Sarah in Chrome on MacBook 13" (1080p)](images/sarah-macbook13-1080p.png)

### Mark (Grounded Conversational Partner)

- **Default Mood:** `Warm`
- **Voice Profile:** `wyatt` at `1.00x` native speaking tempo with warm gravelly mid-baritone ZONOS3 Voice Shaper tuning

![Mark in Chrome on MacBook 13" (1080p)](images/mark-macbook13-1080p.png)

### Anna (Quick-Witted Conversational Companion)

- **Default Mood:** `Warm`
- **Voice Profile:** `savannah` at `1.00x` native speaking tempo with Welsh-accented ZONOS3 Voice Shaper tuning and candid, quick-witted persona

## 3. Start and End a Call

1. Click **Start Call** (green button in the bottom dock) and grant microphone permission when prompted.
2. On first launch, the **Preparing AI Pipeline** overlay loads the local models sequentially to avoid GPU memory spikes:
   - `01` **WebLLM** (or your configured local Ollama / LM Studio model)
   - `02` **Whisper** speech recognition (WebGPU default, automatic WASM fallback)
   - `03` **ZONOS3-Mini** 44.1 kHz neural voice synthesis (WebGPU workers)
   - `04` **Silero VAD & Microphone** (hardware AEC, noise suppression, and AGC)
3. After the initial download, weights are cached in Browser Cache Storage so subsequent calls load offline with zero network requests.
4. Click **End Call** to stop the microphone and immediately unload all local models and WebGPU workers to free GPU memory.

## 4. Speaking, Push-to-Talk, and Instant Barge-In

- **Hands-Free VAD (default):** Speak naturally whenever the top-left HUD shows `Listening`. Silero VAD detects speech start and end automatically.
- **Mid-Sentence Barge-In:** Start talking while Sarah or Mark is speaking or thinking. Audio fades out cleanly in ~20 ms, in-flight LLM and TTS generation cancels, the interrupted turn is labeled `Interrupted` in the transcript, and listening resumes immediately.
- **Push-to-Talk (PTT):** Click the **Hands-Free VAD** pill in the bottom dock to switch to Push-to-Talk mode in noisy rooms or without headphones.
- **Mute:** Click the microphone icon to mute or unmute audio capture without ending the call.

## 5. Live Transcript and Typed Prompts

Click **Transcript** in the top-right corner to open the live conversation drawer:

- View streaming user and assistant bubbles with parsed mood/gesture chips (`Warm`, `Curious`, `Thoughtful`, `Nod`, `Smile`).
- Inspect local skill audit badges (`auto`, `approved`, `denied`, `blocked`) and guardrail alerts.
- Type messages directly in the bottom input box to chat without a microphone (for example, in quiet environments or while testing).
- Click **Clear** to reset the transcript and conversation history.

## 6. Optional Local Webcam Presence

Click the **Camera** icon in the bottom dock to opt in to strictly local face tracking (MediaPipe `FaceLandmarker` on CPU WASM at ~14 FPS):

- A `Local Only` preview appears in the bottom-left corner.
- Moving your head gently guides the persona's gaze and eye contact, and smiling softly mirrors a warm smile.
- Toggle the Camera icon off to immediately stop all webcam tracks and shut off the hardware camera indicator light.

## 7. Pipeline Settings & ZONOS3 Voice Shaper

Click the **Settings** (gear) icon in the bottom dock to open **Pipeline Settings** (all sections below **Local AI Pipeline** are collapsible when running locally; public hosted deployments default to showing **System Diagnostics & Cache** only):

- **Language Model (LLM):** Switch between built-in WebLLM WebGPU models (`SmolLM2`, `Llama 3.2`, `Qwen 3.5`, `Gemma 4`, plus optional abliterated Hugging Face MLC presets when enabled, including `Akatukisatuki/gemma-4-E2B-it-abliterated-q4f16_1-MLC` on desktop/macOS) or, when hosted locally on `localhost` / `127.0.0.1`, local **Ollama** / **LM Studio** endpoints (hidden and disabled on non-local hosts). On iOS, the dropdown automatically filters to MLC models compatible with the `2.0 GB` VRAM cap (`Llama-3.2-1B-Instruct-q4f16_1-MLC` when abliterated is enabled; `SmolLM2-360M`, `Llama-3.2-1B`, and `Qwen3.5-0.8B` when disabled).
- **Speech Recognition (STT):** Switch between `whisper-base.en`, `whisper-tiny.en` (`webgpu` / `wasm`), or Browser Web Speech fallback. On iOS, Silero VAD and local Whisper are disabled and Browser Web Speech Recognition is used by default.
- **Voice Synthesis & ZONOS3 Voice Shaper:** Pick from 11 voices, adjust tempo, toggle Studio Vocal Mastering, or shape identity (`WHO`, `Accent Atlas`, `Texture`, `Room`) and performance (`Delivery`, `Mood`, `Studio Presets`, `Roll a Voice`). On iOS, ZONOS3-Mini WebGPU runs by default using Exclusive WebGPU Swap Mode (taking turns in GPU memory with WebLLM from local browser cache so peak GPU memory stays safely below WebKit tab limits).
- **VAD & Barge-In:** Tune `positiveSpeechThreshold`, `redemptionMs`, and barge-in toggles.
- **Agentic Skills & Guardrails:** Toggle individual local skills (`clock_datetime`, `safe_calculator`, `memory_recall`, `memory_save`, `reminder_timer`, `session_utility`), write-approval prompts, prompt-injection defense, PII/secret redaction, custom rules, and (when running locally) the **Abliterated WebLLM Models** toggle (disabled by default, marked `HIGH RISK`).
- **Camera & Eye Tracking:** Toggle debug mode to show eye and head tracking boxes inside the draggable, corner-pinnable, resizable webcam preview widget.
- **System Diagnostics & Cache:** Inspect WebGPU adapter info, `COOP / COEP Isolation` status, storage quota, and clear cached model weights.

## 8. Reading the On-Device Status Bar

The bottom metadata strip displays live local execution status:

| Indicator | Meaning |
| :--- | :--- |
| `100% On-Device` | Confirms strictly local browser execution with no cloud calls |
| `FPS` | Live Three.js studio avatar frame rate (target `~60 FPS`) |
| `Interrupts` | Shown after one or more mid-sentence barge-ins during the session |
