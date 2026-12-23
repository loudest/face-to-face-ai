# Usage Guide

This guide walks through running **Face to Face** in the browser on desktop and mobile screens, selecting between **Sarah**, **Mark**, **Anna**, and **Kiara**, managing live voice calls, and using the transcript, voice shaper, webcam presence, and local skills.

![Face to Face: Sarah and Mark in MacBook 13" Browser View (1080p)](images/sarah-and-mark-macbook13-1080p.png)

## 1. Launch Locally in the Browser

Node.js (with Vite) is used only to host local development:

```bash
make run      # automatically runs `make setup` first if needed, then launches Vite on http://localhost:5173
```

Open `http://localhost:5173` in Chrome 113+ or Microsoft Edge 113+ with WebGPU enabled.

## 2. Choose an Avatar: Sarah, Mark, Anna, or Kiara

On page load, Face to Face displays the portrait **Avatar Selection Lobby**. Tap or click any persona card to start a live call with that persona. Each persona has a distinct photoreal studio portrait, lighting theme, system prompt, and ZONOS3-Mini voice profile.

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

### Kiara (Soulful Conversational Companion)

- **Default Mood:** `Warm`
- **Voice Profile:** `savannah` at `1.00x` native speaking tempo with smooth, velvety alto ZONOS3 Voice Shaper tuning

## 3. Start and End a Call

1. Tap an avatar portrait card on the landing screen (and grant microphone permission when prompted).
2. On first launch, the **Preparing Local AI** overlay loads the local models sequentially inside a single unified **Local AI (LLM, Speech & TTS)** progress card to avoid GPU memory spikes.
3. After the initial download, weights are cached in Browser Cache Storage so subsequent calls load offline with zero network requests.
4. Click **End Call** (or the top-left back arrow) to stop the microphone, unload all local models and WebGPU workers to free GPU memory, clear LLM conversation history and transcript state, and return to the avatar lobby.

## 4. Speaking, Push-to-Talk, Barge-In, and iOS Speaker / Earpiece

- **Hands-Free VAD (default):** Speak naturally whenever the top-left HUD shows `Listening`. Silero VAD detects speech start and end automatically.
- **Mid-Sentence Barge-In:** Start talking while the active persona is speaking or thinking. Audio fades out cleanly in ~20 ms, in-flight LLM and TTS generation cancels, the interrupted turn is labeled `Interrupted` in the transcript, and listening resumes immediately.
- **Push-to-Talk / Input Mode & Mute:** Use the consolidated **Voice / Input** pill in the bottom dock: tap the microphone half to mute or unmute audio capture, and tap the mode half (`VAD`, `Push-to-Talk`, `Web Speech Live`, or `Text`) to switch input modes.
- **iOS Speakerphone / Earpiece Toggle:** On iPhone and iPad, a dedicated **Speaker / Earpiece** icon button appears in the bottom call dock right between the consolidated **Voice / Input** pill and the **Camera** button, letting you switch hardware audio output before or during a call:
  - **Speakerphone (default):** Highlighted blue speaker icon (`Volume2`). Routes audio to the bottom loudspeaker (or full-bandwidth Bluetooth A2DP) via the iOS `playback` audio session at full `1.0x` output gain, and displays `Speaker` in the bottom status strip.
  - **Earpiece:** Highlighted amber ear icon (`Ear`). Switches the iOS audio session to `play-and-record` so playback routes to the top phone receiver when no headset is connected, applies comfortable ear-level headroom (`0.85x` master gain), and displays `Earpiece` in the bottom status strip.
  - Your chosen output route persists automatically in browser `localStorage` across reloads.

## 5. Live Transcript and Typed Prompts

Click **Transcript** in the top-right corner to open the live conversation drawer:

- View streaming user and assistant bubbles with parsed mood/gesture chips (`Warm`, `Curious`, `Thoughtful`, `Nod`, `Smile`).
- Inspect local skill audit badges (`auto`, `approved`, `denied`, `blocked`) and guardrail alerts.
- Type messages directly in the bottom input box to chat without a microphone (for example, in quiet environments or while testing).
- Click **Clear** to reset the transcript and conversation history.

## 6. Optional Local Webcam Presence: Lip Detection, Emotions & Lie Tracking

Click the **Camera** icon in the bottom dock to opt in to strictly local face, eye, lip, emotion, expression, and behavioral deception-cue tracking powered by MediaPipe `FaceLandmarker` at ~15 FPS (frames are processed entirely in browser memory and never leave your device):

- **Clean Preview & Widget Controls:** A draggable, corner-pinnable (bottom-left or bottom-right magnetic snap), resizable camera preview (`124px` to `520px`, persisted width, double-click the corner resize handle to reset) appears on stage. Outside **Camera Debug Mode**, all tracking boxes and telemetry readouts remain hidden so the preview stays clean while tracking continues locally in the background.
- **Lip & Mouth Detection:** Tracks 20 outer lip and 20 inner lip Face Mesh landmarks to detect lip compression (`mouthPress`, `mouthRoll`, `mouthShrug`), lip pucker, asymmetric smirks, frowns, and jaw opening. In **Camera Debug Mode**, the preview draws a smoothed yellow-orange gradient bounding box around the mouth, live outer and inner lip contour loops, and mouth-corner anchor dots alongside the green eye boxes (with iris center dots) and brown head box.
- **Emotion & Facial Expression Tracking:** Classifies 12 facial emotions (`neutral`, `happy`, `amused`, `frowning`, `concerned`, `surprised`, `focused`, `skeptical`, `stressed`, `angry`, `disgusted`, `sad`) with normalized confidence (`45%-99%`) and ranks active micro-expressions (`Genuine Smile`, `Polite Smile`, `Asymmetric Smirk`, `Raised Eyebrow`, `Wide Eyes`, `Jaw Drop`, `Nose Wrinkle`, `Lip Press`, `Lip Pucker`, `Puffed Cheeks`, `Frown`, `Brow Furrow`, `Brow Lift`, `Eye Squint`, `Gaze Aversion`, `Rapid Blinking`). Moving your head/eyes guides avatar eye contact, while detected emotions trigger reciprocal smiling, empathetic concern, eyebrow raises, and optional conversational awareness.
- **Lie / Deception-Cue Tracking (Beta):** Combines concurrent behavioral micro-cues (gaze aversion and head turns, lip compression/roll, rolling 20-second blink-rate spikes against an adapting resting baseline, asymmetric smirks / facial asymmetry, masked non-Duchenne smiles, micro-tension, and nose sneers) into a smoothed `0-100%` cue meter with three levels: `Steady` (`0-33%`, green), `Guarded` (`34-61%`, amber), and `Lie Cues` (`62-100%`, rose). This is an interactive on-device behavioral-cue heuristic, not a scientific or clinical polygraph.
- **Camera Debug Mode & Settings Toggles:** On local development sessions, open **Pipeline Settings -> Camera & Eye Tracking** to independently toggle **Emotion & Expression Tracking**, **Lie / Deception Cue Detection (Beta)**, and **Camera Debug Mode (Tracking Overlay & Telemetry)** (which reveals the eye, lip/mouth, and head boxes, live emotion/expression chips, and `Steady / Guarded / Lie Cues` score with rolling `bpm` blink rate).
- **Instant Hardware Shutoff:** Toggle the Camera icon off at any time to stop all `MediaStreamTrack`s immediately and turn off the hardware camera indicator light.

## 7. Pipeline Settings & ZONOS3 Voice Shaper

Click the **Settings** (gear) icon in the bottom dock to open **Pipeline Settings** (all sections below **Local AI** are collapsible when running locally; public hosted deployments default to showing **System Diagnostics & Cache** only):

- **Language Model (LLM):** Switch between built-in WebLLM WebGPU models (`SmolLM2`, `Llama 3.2`, `Qwen 3.5`, `Gemma 4`, plus optional abliterated Hugging Face MLC presets when enabled, including `Akatukisatuki/gemma-4-E2B-it-abliterated-q4f16_1-MLC` on desktop/macOS) or, when hosted locally on `localhost` / `127.0.0.1`, local **Ollama** / **LM Studio** endpoints (hidden and disabled on non-local hosts). On iOS, the dropdown automatically filters to MLC models compatible with the `2.0 GB` VRAM cap (`Llama-3.2-1B-Instruct-q4f16_1-MLC` when abliterated is enabled; `SmolLM2-360M`, `Llama-3.2-1B`, and `Qwen3.5-0.8B` when disabled).
- **Speech Recognition (STT):** Switch between `whisper-base.en`, `whisper-tiny.en` (`webgpu` / `wasm`), or Browser Web Speech fallback. On iOS, Silero VAD and local Whisper are disabled and Browser Web Speech Recognition is used by default.
- **Voice Synthesis & ZONOS3 Voice Shaper:** Pick from 11 voices, adjust tempo, toggle Studio Vocal Mastering, or shape identity (`WHO`, `Accent Atlas`, `Texture`, `Room`) and performance (`Delivery`, `Mood`, `Studio Presets`, `Roll a Voice`). On iOS, ZONOS3-Mini WebGPU runs by default using Exclusive WebGPU Swap Mode with low-latency real-time prefix streaming (0.24s first slice, 0.42s steady-state slices, 6-frame mobile codec cadence, and 2-deep GPU lookahead) so the avatar begins talking and lip-syncing immediately while keeping peak GPU memory safely below WebKit tab limits.
- **VAD & Barge-In:** Tune `positiveSpeechThreshold`, `redemptionMs`, and barge-in toggles.
- **Agentic Skills & Guardrails:** Toggle individual local skills (`clock_datetime`, `safe_calculator`, `memory_recall`, `memory_save`, `reminder_timer`, `session_utility`), write-approval prompts, prompt-injection defense, PII/secret redaction, custom rules, and (when running locally) the **Abliterated WebLLM Models** toggle (disabled by default, marked `HIGH RISK`).
- **Camera & Eye Tracking:** Toggle **Emotion & Expression Tracking**, **Lie / Deception Cue Detection (Beta)**, and **Camera Debug Mode (Tracking Overlay & Telemetry)** (green eye boxes, yellow/orange lip and mouth tracking box, brown head box, and live telemetry readout inside the draggable, corner-pinnable, resizable webcam preview widget).
- **System Diagnostics & Cache:** Inspect WebGPU adapter info, `COOP / COEP Isolation` status, storage quota, and clear cached model weights.

## 8. Reading the On-Device Status Bar

The bottom metadata strip displays live local execution status:

| Indicator | Meaning |
| :--- | :--- |
| `100% On-Device` | Confirms strictly local browser execution with no cloud calls |
| `FPS` | Live Three.js studio avatar frame rate (target `~60 FPS`) |
| `Speaker` / `Earpiece` | Shown on iOS devices; blue `Speaker` indicates loudspeaker output and amber `Earpiece` indicates top phone receiver output |
| `Interrupts` | Shown after one or more mid-sentence barge-ins during the session |
