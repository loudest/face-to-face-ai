# Voice Synthesis & Audio Pipeline

Face to Face generates 44.1 kHz neural speech entirely inside the browser via **ZONOS3-Mini** on WebGPU, post-processes streamed PCM with WSOLA tempo control and pause tightening, and plays audio gaplessly through a 7-stage Web Audio studio vocal mastering chain.

## In-Browser ZONOS3-Mini WebGPU Engine

Implemented in `src/providers/tts/ZonosWebGPUTTSProvider.ts` and the vendored MIT-licensed Zyphra WGSL runtime in `src/providers/tts/zonos3-web/`:

- **Model**: `Zyphra/ZONOS3-Mini` (pinned immutable Hugging Face commit `8843977b1f3340c2bd8d7082692809ad5189e33c`), a sparse MoE (~100M active parameters/token) 44.1 kHz speech model with hand-written WGSL shaders (`zonos3-web/gpu/kernels/*.wgsl`).
- **Dual-Worker Architecture**: `Zonos3WebClient` (`zonos3-web/client.ts`) spawns two dedicated module Web Workers connected over a `MessageChannel`:
  - `zonos3-web/worker.ts`: Backbone token generation and steering (`steer.gguf`).
  - `zonos3-web/codec-worker.ts`: ZAC-1 neural audio codec decoding to 44.1 kHz Float32 PCM.
- **Caching**: ~920 MB of quantized backbone shards, ZAC-1 codec shards, pre-encoded voice embeddings (`.codes.npy` / `.embedding.npy`), and `steer.gguf` are cached in Browser Cache Storage under `zonos3-web-models-v6`. Older `zonos3-*` cache versions are pruned automatically. Optional `?models=` overrides are strictly validated by `assertSafeZonosModelsBaseUrl()` to allow only same-origin relative paths or HTTPS Hugging Face hosts without embedded credentials.
- **Worker RPC Interface**: `ZonosWebGPUTTSProvider` calls internal worker endpoints via `Zonos3WebClient.localFetch()`:
  - `GET /v2/speakers`: discovers pre-encoded speaker IDs and labels.
  - `GET /v2/controls`: retrieves valid mechanistic steering directions and whether each direction operates in `raw` speaker-embedding space or hidden space.
  - `POST /v2/generate`: streams little-endian 44.1 kHz Float32 PCM (`format: 'pcm'`, `stream_decode: 'prefix'`, `language: 'en_us'`, `temperature: 0.75`, `topk: 80`, `top_p: 0.69`, `repetition_penalty: 2.4`). Automatically switches `speaker_mode` to `'embedding'` when raw speaker controls are active, or `'reference'` otherwise.
- **Memory Release**: Calling `dispose()` (triggered on **End Call**) aborts active streams and terminates both WebGPU workers to release VRAM immediately.

### Built-In Voices

Defined in `MLX_AUDIO_PRESETS` (`src/config/personas.ts`):

| Voice ID | Profile | Default Assignment |
| :--- | :--- | :--- |
| `savannah` | American Female | **Sarah** (`0.80x`), **Anna** (`1.00x`), **Kiara** (`1.00x`) |
| `thaddeus` | Deep Announcer Male | Optional |
| `wyatt` | American Male | **Mark** (`1.00x`) |
| `imogen` | British Female | Optional |
| `jett` | Energetic Male | Optional |
| `willow` | Soft ASMR Female | Optional |
| `rupert` | British Male | Optional |
| `cillian` | Irish Male | Optional |
| `sakura` | Expressive Female | Optional |
| `morgana` | Dramatic Female | Optional |
| `none` | Unconditional Default | Optional |

## ZONOS3 Voice Shaper & Mechanistic Steering

Configured in `src/config/zonos3Controls.ts` and rendered by `src/components/ZonosVoiceShaper.tsx`, each persona stores its own `ZonosVoiceDesign` inside `PipelineSettings.zonosDesignByPersona`.

### Steering Modes

- **`shape` (default)**: Applies all controls, including raw speaker-embedding moves (**WHO**, **Accent**, **Texture**, **Room**) plus AttnRes hidden-space moves (**Delivery**, **Mood**).
- **`keep` ("Keep as is")**: Omits raw speaker-embedding moves so the base speaker identity stays locked while **Delivery** and **Mood** still steer performance.

### Control Groups & Direction Keys (`computeZonosControls`)

| Group | Controls & Clamped Ranges | Underlying Steering Keys |
| :--- | :--- | :--- |
| **WHO** (raw) | `gender` (-3..3), `age` (-3..3), `pitch` (-3..3), `intonation` (-3..3) | `identity.gender`, `identity.age`, `pitch.pitch`, `pitch.pitch_range` |
| **Accent Atlas** (raw + hidden) | 7 English accents (`american`, `scottish`, `irish`, `welsh`, `british`, `indian`, `australian`, 0..2) and 8 World L1 accents (`fra`, `deu`, `spa`, `por`, `pol`, `hin`, `vie`, `mandarin`) | `accents_en.*`, `accents_l1.*`, `mandarin.cmn` + `mandarin_hidden.cmn` (1/3 weight) |
| **Texture** (raw) | `deep`, `bright`, `husky`, `raspy`, `soft`, `authority` (0..6 each) | `texture.deep`, `texture.shrill`, `texture.husky`, `texture.raspy`, `texture.soft`, `texture.authoritative` |
| **Room** (raw) | `room` (-4..6) | `room.clean` |
| **Delivery** (L9 hidden) | `projection` (-3..4), `pace` (-3..3), `chatty` (-5..5), `hesitation` (-8..20), `liveliness` (-16..16) | `delivery.whisper` (neg) / `delivery.loud` (pos), `delivery.tempo`, `delivery.conversational`, `disfluency.disfluent`, `expressive.expressive` |
| **Mood** (L9 hidden) | 2D `valence` (-6..6) & `arousal` (-6..6), plus 6 presets: `angry`, `happy`, `scared`, `confused`, `calm` (`emotions.serene`), `sad` | `mood.valence`, `mood.arousal`, `emotions.*` |

Additional shaper features:
- **6 Studio Presets**: `Chatty podcaster`, `Late-night radio`, `BBC newsreader`, `Soft-spoken Irish`, `Young Australian`, and `Scottish narrator`.
- **Roll a Voice (`rollZonosVoiceDesign`)**: Generates a fresh character inside safe ranges (WHO + 1-2 texture axes + optional room and English accent) while keeping Delivery and Mood neutral.
- **Identity Similarity Estimator (`estimateZonosIdentity`)**: Uses piecewise speaker-drift curves to classify edits as `Same person` (>= 0.82), `Close` (0.72-0.82), or `New person` (< 0.72).
- **Safety Cap**: `ZonosWebGPUTTSProvider` enforces at most 64 controls per request and clamps every dose to `[-25, 25]`.
- **Default Persona Profiles**:
  - **Sarah**: `savannah` with `gender: -0.8`, `age: -1.1`, `pitch: -0.5`, `intonation: 0.9`, `accentId: 'australian'` (`1.45`), `authority: 1.7`, `room: 3.8`, `projection: 1.4`, `pace: 1.4`, `hesitation: -2`, `liveliness: 5`.
  - **Mark**: `wyatt` at `1.00x` native tempo with Spanish-accented deep warm mid-baritone steering (`gender: -0.9`, `age: 0.5`, `pitch: -0.2`, `intonation: 1.1`, `accentId: 'spa'` at `1.35`, `deep: 4`, `bright: 2`, `husky: 1.6`, `raspy: 1`, `soft: 1.4`, `authority: 3.6`, `room: 3.4`, `projection: 0.2`, `pace: 0`, `chatty: 3.2`, `hesitation: 1.5`, `liveliness: 4`, `valence: 1.6`, `arousal: 0.6`, `moodPreset: 'happy'` at `1.5`).
  - **Anna**: `savannah` at `1.00x` native tempo with Welsh-accented bright, poised steering (`gender: 0.6`, `age: -1.9`, `pitch: -2`, `intonation: 0.3`, `accentId: 'welsh'` at `0.85`, `deep: 1.6`, `bright: 4.8`, `soft: 1.8`, `authority: 2.4`, `room: 4`, `projection: 0`, `pace: 1.3`, `chatty: 3.3`, `hesitation: -4`, `liveliness: 0`, neutral mood).
  - **Kiara**: `savannah` at `1.00x` native tempo with warm velvety alto steering (`gender: 0.55`, `age: -1.4`, `pitch: -1.4`, `intonation: 0.65`, `accentId: 'us'` at `0.6`, `deep: 2.2`, `bright: 2.8`, `husky: 1.6`, `soft: 2.0`, `authority: 1.8`, `room: 3.0`, `projection: 0.5`, `pace: 0.6`, `chatty: 2.8`, `hesitation: -3.2`, `liveliness: 0.8`, `valence: 0.6`, `arousal: 0.2`).

## Streaming PCM Post-Processing & WSOLA

Inside `ZonosWebGPUTTSProvider.consumeSeamlessFloat32Stream()`, incoming 44.1 kHz Float32 slices pass through:

1. **Leading Onset Trimming**: Holds audio until RMS crosses `0.008` (preserving an `18 ms` onset cushion) so dead leading silence is trimmed cleanly.
2. **Continuous DC Blocking & Soft Clipping**: High-pass DC filter (`y[n] = x[n] - x[n-1] + 0.996 * y[n-1]`) followed by `tanh` soft clipping above `0.78` with a `0.92` ceiling.
3. **Continuous Slice Emission with Zero Interior Fades**: On desktop, emits the first slice after `1.0s` and subsequent slices every `1.4s` (15-frame prefix decode chunks). On **iOS / constrained mobile browsers**, `getZonosStreamSliceConfig(true)` switches to real-time low-latency streaming (`0.24s` first slice, `0.42s` steady-state slices, `0.22s` max leading-silence hold), pairs with single-sentence `MOBILE_ZONOS_SPEECH_CHUNKING_CONFIG` chunks (`<= 220` chars), disables LACI rollback holdback on concise mobile chunks so 2-deep WebGPU lookahead stays active, sets `silence_prefill_frames: 1`, and caps ZONOS3 prefix codec dispatches to `6` frames (~400 ms) so the avatar begins talking and lip-syncing in real time. Holds back `16 ms` for clean EOF trailing trim, with zero fade-in or fade-out on interior slices (only microscopic `3 ms` turn-start / `4 ms` turn-end anti-click ramps). When using the optional On-Device Web Speech fallback on iOS, `WebSpeechTTSProvider` aligns real-time viseme animation to native `SpeechSynthesisUtterance.onboundary` word events.
4. **Emotion Tempo Modulation**: `ConversationOrchestrator` scales the persona's base speed by `EMOTION_TEMPO_FACTOR` (`neutral: 1.0`, `warm: 0.97`, `curious: 1.02`, `amused: 1.05`, `thoughtful: 0.93`), clamped to `[0.75, 1.3]`.
5. **Seam-Free Overlap-Carry WSOLA (`src/audio/WsolaTimeStretch.ts`)**:
   - `timeStretchSpeechPcm()` uses a ~32 ms window (`16 ms` half-window, 50% raised-cosine overlap-add) with a +/-12 ms pitch-period search radius (covering fundamentals down to ~83 Hz) and coarse-to-fine normalized cross-correlation across `[0.6, 1.5]x` speed.
   - Across streamed slices when `speed != 1.0` (such as Sarah's `0.80x` default), `ZonosWebGPUTTSProvider` carries `64 ms` of raw input overlap into the next slice, trims the `24 ms` WSOLA end-taper, and crossfades `16 ms` of steady-state audio so there is zero amplitude dip or fade-out/fade-in at slice boundaries.
6. **Long Pause Compression (`compressLongSpeechPauses`)**:
   - Detects internal silence runs longer than `0.22s` (using an adaptive noise floor on 10 ms RMS frames) and smoothly crossfades (`22 ms`) across the cut so autoregressive dead pauses tighten to a natural breath without clicks.
7. **Acoustic Lip-Sync Alignment**: Calls `buildAcousticAlignedVisemeCues()` and `buildWordTimings()` per emitted slice before pushing it to `GaplessAudioPlayer`.

## Gapless Playback & Broadcast Studio Mastering (`GaplessAudioPlayer`)

Implemented in `src/audio/GaplessAudioPlayer.ts`:

### 7-Stage Studio Vocal Mastering Chain

Enabled by default (`studioAudioMastering: true`) and smoothly crossfaded (`20 ms` time constant) against a dry bypass path when toggled in settings:

```text
turnGain -> inputBus -> [AnalyserNode (fftSize=512)]
               |
               +--> bypassGain ------------------------------------------> masterGain -> destination
               |
               +--> 1. High-Pass (75 Hz, Q=0.7)
                    2. Low-Shelf Warmth (185 Hz, +1.8 dB)
                    3. Peaking De-Box (410 Hz, Q=1.2, -1.6 dB)
                    4. Peaking Presence (3.1 kHz, Q=1.1, +1.5 dB)
                    5. High-Shelf Air (7.8 kHz, +2.2 dB)
                    6. Soft-Knee Compressor (-19 dB, knee 18, ratio 2.3:1, 8 ms / 160 ms)
                    7. Dry (94%) + Synthetic 130 ms Stereo Early-Reflection Convolver (6.8% wet)
                    --> masteredGain ------------------------------------> masterGain -> destination
```

### Scheduling, Autoplay Unlock & Click-Free Barge-In

- **Gapless Scheduling**: Schedules consecutive `AudioBufferSourceNode` buffers back-to-back on `AudioContext.currentTime` with a `12 ms` initial lead-in and natural trailing breath pause (`0-250 ms`, default `42 ms` after sentence-ending punctuation and `16 ms` mid-sentence).
- **Autoplay & CoreAudio Recovery**: `unlockFromUserGesture()` runs synchronously inside button clicks/submits (including a 1-sample silent buffer to prime WebKit/CoreAudio). If the `AudioContext` is suspended (for example after `getUserMedia` switches a Bluetooth route), chunks queue in `pendingChunks` until `resumeIfNeeded()` or a user gesture unlocks playback, raising an audio-unlock prompt if blocked.
- **20 ms Anti-Click Stop**: `stop()` ramps the active `turnGain` exponentially to `0.0001` over `20 ms`, clears pending timers/chunks, and disconnects/stops old sources `26 ms` later.

### iOS Speakerphone / Earpiece Audio Output Routing

On iOS 17+ WebKit (iPhone and iPad Safari / Chrome), Face to Face exposes a persisted `iosAudioOutputRoute` setting (`'speaker' | 'earpiece'`, defaulting to `'speaker'`) controlled by the **Speaker / Earpiece** toggle button in `CallControlBar`:

- **Audio Session Mapping (`WebSpeechTTSProvider.ts`)**: `getPlaybackAudioSessionTypeForIosRoute()` and `setBrowserAudioSessionType()` map `'speaker'` to `navigator.audioSession.type = 'playback'` (routing playback through the bottom loudspeaker or full-bandwidth Bluetooth A2DP) and `'earpiece'` to `'play-and-record'` (routing playback to the top phone earpiece receiver when no headset is connected).
- **Live Mid-Call Switching (`ConversationOrchestrator.setIosAudioOutputRoute`)**: Updates `GaplessAudioPlayer.setAudioOutputRoute()`, suspends the gesture-unlocked `AudioContext` via `suspendForAudioRouteSwitch()` (without closing it, preserving iOS autoplay authorization), issues an `'auto'` transition kick before applying `'playback'` to clear sticky iOS `play-and-record` routing, waits `80 ms` for CoreAudio to hand off the route, and resumes playback via `resumeIfNeeded()`.
- **Capture-to-Playback Turn Handoff (`preparePlaybackAudioRoute`)**: When transitioning from microphone capture back to loudspeaker playback (`'playback'`), suspends the `AudioContext` and waits `260 ms` so iOS CoreAudio / Bluetooth can release HFP SCO / `VoiceProcessingIO` and re-engage full-quality A2DP or loudspeaker output. When `'earpiece'` is selected, `'play-and-record'` stays active across playback and idle listening so output remains on the top receiver.
- **Earpiece Output Headroom (`GaplessAudioPlayer.setAudioOutputRoute`)**: Smoothly ramps `masterGain` (`25 ms` time constant) between `1.0` in speakerphone mode and `0.85` in earpiece mode for comfortable ear-level listening without distortion.
- **Web Speech TTS Alignment**: When the optional `WebSpeechTTSProvider` fallback speaks on iOS, `speakDirectly()` applies `getPlaybackAudioSessionTypeForIosRoute(options.audioOutputRoute)` before utterance playback and restores `'auto'` (speakerphone) or retains `'play-and-record'` (earpiece) on completion.
