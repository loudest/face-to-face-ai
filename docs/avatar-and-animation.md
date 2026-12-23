# Avatar Rendering & Lip-Sync

The visual stage runs a 60 FPS Three.js rendering loop (`src/avatar/AvatarController.ts`) supporting photographic 2.5D shader portraits, a sculpted procedural 3D rig, and user-supplied external GLB/VRM avatars, all driven by acoustic-aligned Oculus visemes and procedural micro-expressions.

## Studio Stage Setup (`AvatarController`)

- **Camera**: `THREE.PerspectiveCamera` with `28` deg portrait FOV positioned at `(0, 0.04, 1.18)` looking at `(0, 0.01, 0)`.
- **Renderer**: WebGL with antialiasing, alpha transparency, `SRGBColorSpace`, `ACESFilmicToneMapping` (`exposure: 1.08`), `PCFSoftShadowMap`, and pixel ratio capped at `2`.
- **3-Point Portrait Lighting**:
  - Soft hemisphere fill (`0xf6f0ea` sky / `0x1d202b` ground, intensity `0.72`).
  - Key `DirectionalLight` (`(-0.95, 1.15, 1.65)`, `1024x1024` shadow map), tinted per persona (`visualTheme.keyLightColor`).
  - Fill `DirectionalLight` (`(1.25, 0.35, 1.2)`, cool blue tint `0xdbe8ff`).
  - Rim `SpotLight` (`(0.85, 0.95, -1.25)`), tinted per persona (`visualTheme.rimLightColor`).
- **Speaking Preview**: `startSpeakingPreview(durationSec)` drives real viseme cues on the avatar without requiring audio playback.

## Avatar Rendering Modes

| Mode | Implementation | Description |
| :--- | :--- | :--- |
| **`photoreal`** (default) | `src/avatar/PhotorealHumanAvatar.ts` | Sub-pixel calibrated 2.5D photographic shader portrait rig for Sarah, Mark, Anna, and Kiara |
| **`procedural`** | `src/avatar/ProceduralPersonaMesh.ts` | Built-in sculpted Three.js portrait head with real morph targets and canvas-generated iris textures |
| **`glb` / `vrm`** | `GLTFLoader` + `@pixiv/three-vrm` | External user-uploaded 3D avatars with automatic detection of Oculus visemes, ARKit 52 blendshapes, VRM 0.x/1.0 presets, and head/neck/chest/eye bones |

Custom uploaded avatars are persisted per persona in IndexedDB (`face-to-face-avatars-v1`, object store `avatars`) via `src/core/CacheInspector.ts` so they reload offline.

### Photoreal 2.5D Shader Portrait (`PhotorealHumanAvatar.ts`)

Each built-in persona ships six co-registered 1024x1024 studio keyframes in `public/avatars/{sarah,mark,anna,kiara}/`:
- `neutral.jpg`, `blink.jpg`, `smile.jpg`, `viseme_aa.jpg`, `viseme_ee.jpg`, `viseme_oh.jpg`

`PERSONA_PORTRAIT_CONFIGS` stores template-matched OpenGL UV coordinates (`leftEye`, `rightEye`, `mouth`, `faceCenter`, `chinY`, `shoulderY`) and per-viseme lip displacements (`dropAa`, `dropOh`, `dropEe`, `upperDrop*`, `roundOh`). The custom GLSL vertex shader creates:
- An anatomical head-and-neck mask that keeps the face and crown cohesive while anchoring the collar and shoulders.
- Subtle 2.5D depth relief (`faceRelief` + `torsoMask`) for photographic parallax during head turns and nods.
- Organic chest/shoulder breathing lift (`uBreath`) and neck-pivot yaw/pitch/roll rotation with subtle directional shading modulation (`vLighting`).

### Procedural Sculpted Rig (`ProceduralPersonaMesh.ts`)

Builds a sculpted head/torso/neck mesh with `PROCEDURAL_MORPH_NAMES` covering all 15 Oculus visemes plus 21 ARKit facial channels (`jawOpen`, `mouthSmileLeft/Right`, `mouthFrownLeft/Right`, `mouthPucker`, `mouthFunnel`, `mouthClose`, `cheekSquintLeft/Right`, `eyeBlinkLeft/Right`, `eyeSquintLeft/Right`, `eyeWideLeft/Right`, `browInnerUp`, `browOuterUpLeft/Right`, `browDownLeft/Right`) and procedurally painted iris catchlight textures (`createIrisTexture`).

## Acoustic-Aligned Phoneme-to-Viseme Lip-Sync

Implemented across `src/avatar/PhonemeVisemeMapper.ts` and `GaplessAudioPlayer.samplePlaybackFrame()`:

1. **15 Oculus Visemes**: `viseme_sil`, `viseme_PP`, `viseme_FF`, `viseme_TH`, `viseme_DD`, `viseme_kk`, `viseme_CH`, `viseme_SS`, `viseme_nn`, `viseme_RR`, `viseme_aa`, `viseme_E`, `viseme_I`, `viseme_O`, `viseme_U`.
2. **Blendshape Retargeting**:
   - `OCULUS_TO_ARKIT_MAP`: maps each Oculus viseme to ARKit 52 morph weights (`jawOpen`, `mouthClose`, `mouthFunnel`, `mouthPucker`, `mouthStretch*`, `mouthRollLower`, `tongueOut`, etc.) when an external GLB lacks `viseme_*` targets.
   - `OCULUS_TO_VRM_MAP`: maps Oculus visemes to VRM preset channels (`aa`, `ee`, `ih`, `oh`, `ou`).
3. **IPA & Grapheme Analysis**: Includes IPA digraph (`IPA_DIGRAPHS`) and single-phoneme (`IPA_SINGLE`) duration/intensity tables plus text-to-viseme and acoustic speech-island alignment (`buildAcousticAlignedVisemeCues`).
4. **Zero-Lag Acoustic Lip Envelope (`extractAcousticLipEnvelope`)**:
   - Computes 10 ms hop / 25 ms window DC-removed RMS and zero-crossing frequency (`zcHz`) to derive normalized `openness` and high-frequency `sibilance` envelopes.
   - During 60 FPS playback sampling, `GaplessAudioPlayer.samplePlaybackFrame()` applies a **20 ms anticipatory lookahead** to compensate for audio output latency and render smoothing.
   - Closes cleanly to `viseme_sil` whenever `openness < 0.035` (eliminating lingering open-mouth tails during pauses).
   - Separates vowel/consonant shape selection from real-time acoustic openness, allowing bilabial `viseme_PP` (P/B/M) closure only when acoustics corroborate a consonant energy dip (`openness < 0.52`).

## Expressions, Gestures & Procedural Realism

- **Emotion Profiles (`EMOTION_PROFILES`)**: Smoothly interpolates facial expression weights across `neutral`, `warm`, `curious`, `amused`, and `thoughtful` in response to `[mood:*]` tags parsed by `CueTagParser`.
- **Gesture Triggers**: Supports `[gesture:nod]`, `[gesture:tilt]`, `[gesture:smile]`, and `[gesture:blink]`, plus active-listening nods timed to user microphone RMS.
- **Idle & Thinking Life**:
  - Natural randomized blinking with occasional double-blinks.
  - Micro eye saccades and gentle breathing motion during silence.
  - Subtle thinking gaze shift while `ConversationState === 'THINKING'` before first audio arrives.
- **Webcam Presence, Emotion & Deception-Cue Mirroring**: When optional local webcam tracking is enabled, `updateVisualPresence()` feeds `stepAnimation()` to guide eye contact and head tracking toward the user's `headX`/`headY`/`eyeX`/`eyeY` and drive live facial micro-expressions:
  - **Reciprocal Smiling (`happy`, `amused`)**: Boosts `mouthSmile*`, `cheekSquint*`, `eyeSquint*` eye crinkle, and subtle outer-brow lift (with a playful head roll when `amused`).
  - **Empathetic Concern (`frowning`, `concerned`, `stressed`, `sad`, `angry`, `disgusted`)**: Relaxes the resting smile, blends empathetic `mouthFrown*`, `browInnerUp`, and `browDown*`, and adds an attentive head tilt and pitch.
  - **Perceptive Skepticism & High Deception Cues (`skeptical` or `deceptionCues.level === 'high'`)**: Triggers an asymmetric eyebrow raise (`browOuterUpRight`), subtle attentive eye squint, and a slight perceptive head roll.
  - **Surprise, Focus & Micro-Brow Mirroring**: Mirrors `surprised` wide eyes and brow lift, `focused` brow furrow and squint, and continuous subtle user brow-lift motion.
