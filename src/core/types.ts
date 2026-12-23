import type {
  GuardrailConfig,
  GuardrailViolation,
  ToolInvocationAudit,
} from '../agent/types';

export type ConversationState =
  | 'UNINITIALIZED'
  | 'LOADING_MODELS'
  | 'IDLE'
  | 'LISTENING'
  | 'TRANSCRIBING'
  | 'THINKING'
  | 'SPEAKING';

export type EmotionState =
  | 'neutral'
  | 'warm'
  | 'curious'
  | 'amused'
  | 'thoughtful';

export type GestureType = 'nod' | 'tilt' | 'smile' | 'blink';

export type OculusViseme =
  | 'viseme_sil'
  | 'viseme_PP'
  | 'viseme_FF'
  | 'viseme_TH'
  | 'viseme_DD'
  | 'viseme_kk'
  | 'viseme_CH'
  | 'viseme_SS'
  | 'viseme_nn'
  | 'viseme_RR'
  | 'viseme_aa'
  | 'viseme_E'
  | 'viseme_I'
  | 'viseme_O'
  | 'viseme_U';

export interface VisemeCue {
  viseme: OculusViseme;
  startTime: number;
  endTime: number;
  weight: number;
  phoneme?: string;
}

export interface WordTiming {
  word: string;
  startTime: number;
  endTime: number;
}

export interface SynthesizedAudioChunk {
  turnId: number;
  chunkIndex: number;
  text: string;
  pcm: Float32Array;
  sampleRate: number;
  durationSec: number;
  phonemes?: string;
  visemes: VisemeCue[];
  words: WordTiming[];
  /** Suggested natural breath pause in seconds after this chunk finishes. */
  trailingPauseSec?: number;
  synthesizedAtMs: number;
}

export type ModelKey = 'llm' | 'stt' | 'tts' | 'vad' | 'vision';

export type ModelStatus =
  | 'idle'
  | 'checking'
  | 'downloading'
  | 'initializing'
  | 'ready'
  | 'fallback'
  | 'error';

export interface ModelLoadProgress {
  modelKey: ModelKey;
  label: string;
  modelId: string;
  status: ModelStatus;
  progress: number; // 0 to 1
  message: string;
  cached?: boolean;
  device?: 'webgpu' | 'wasm' | 'browser' | 'local-api';
  error?: string;
}

export interface TurnTelemetry {
  turnId: number;
  bargeInCount: number;
}

export interface TranscriptEntry {
  id: string;
  turnId: number;
  role: 'user' | 'assistant' | 'system';
  text: string;
  timestamp: number;
  interrupted?: boolean;
  mood?: EmotionState;
  gestures?: GestureType[];
  isStreaming?: boolean;
  toolAudits?: ToolInvocationAudit[];
  guardrailAlerts?: GuardrailViolation[];
}

export type DetectedUserEmotion =
  | 'neutral'
  | 'happy'
  | 'amused'
  | 'frowning'
  | 'concerned'
  | 'surprised'
  | 'focused'
  | 'skeptical'
  | 'stressed'
  | 'angry'
  | 'disgusted'
  | 'sad';

export type DeceptionCueLevel = 'low' | 'elevated' | 'high';

export interface DeceptionCueReading {
  /** Heuristic behavioral deception/stress cue score in [0, 100]. */
  score: number;
  /** Categorized cue intensity: low (Steady), elevated (Guarded), high (Lie Cues). */
  level: DeceptionCueLevel;
  /** Concise status label displayed in the camera widget. */
  label: 'Steady' | 'Guarded' | 'Lie Cues';
  /** Active behavioral micro-cues contributing to the score (e.g. Gaze Aversion, Lip Press). */
  signals: string[];
  /** Current rolling blink rate (blinks per minute) estimated locally from eyeBlink blendshapes. */
  blinkRatePerMin: number;
  /** Whether enough frames have elapsed to build a rolling behavioral baseline. */
  calibrated: boolean;
}

export interface NormalizedBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface NormalizedPoint {
  x: number;
  y: number;
}

export interface WebcamTrackingDebugBoxes {
  headBox: NormalizedBox;
  leftEyeBox: NormalizedBox;
  rightEyeBox: NormalizedBox;
  mouthBox?: NormalizedBox;
  leftIris?: NormalizedPoint;
  rightIris?: NormalizedPoint;
  lipOuterContour?: NormalizedPoint[];
  lipInnerContour?: NormalizedPoint[];
}

export interface VisualPresenceData {
  faceDetected: boolean;
  /** Normalized horizontal user head offset in [-1, 1] (negative = user left, positive = user right). */
  headX: number;
  /** Normalized vertical user head offset in [-1, 1] (negative = down, positive = up). */
  headY: number;
  /** Normalized horizontal user eye/iris center offset in [-1, 1] for direct eye-contact tracking. */
  eyeX?: number;
  /** Normalized vertical user eye/iris center offset in [-1, 1] for direct eye-contact tracking. */
  eyeY?: number;
  /** User head yaw in radians (approximate). */
  headYaw: number;
  /** User head pitch in radians (approximate). */
  headPitch: number;
  /** Normalized smile intensity in [0, 1]. */
  smileScore: number;
  /** Normalized frown intensity in [0, 1]. */
  frownScore?: number;
  /** Normalized eyebrow raise intensity in [0, 1]. */
  browLiftScore?: number;
  /** Normalized eyebrow furrow / knit intensity in [0, 1]. */
  browFurrowScore?: number;
  /** Normalized eye/cheek squint intensity in [0, 1]. */
  squintScore?: number;
  /** Normalized surprise / eye-widen intensity in [0, 1]. */
  surpriseScore?: number;
  /** Normalized lip press / inward lip roll tension in [0, 1]. */
  lipCompressionScore?: number;
  /** Normalized eye gaze aversion (looking away / darting eyes) in [0, 1]. */
  gazeAversionScore?: number;
  /** Normalized left-vs-right facial asymmetry (smirk / uneven brow) in [0, 1]. */
  asymmetryScore?: number;
  /** Normalized nose wrinkle / sneer intensity in [0, 1]. */
  noseSneerScore?: number;
  /** Normalized combined mouth/jaw/brow micro-tension in [0, 1]. */
  tensionScore?: number;
  /** Normalized unilateral smirk intensity in [0, 1]. */
  smirkScore?: number;
  /** Normalized one-sided brow raise asymmetry in [0, 1]. */
  browAsymmetryScore?: number;
  /** Normalized mouth pucker intensity in [0, 1]. */
  mouthPuckerScore?: number;
  /** Normalized cheek puff intensity in [0, 1]. */
  cheekPuffScore?: number;
  /** Normalized jaw open intensity in [0, 1]. */
  jawOpenScore?: number;
  /** Current rolling blinks-per-minute estimate computed locally. */
  blinkRatePerMin?: number;
  /** Estimated confidence [0, 1] for the classified facial emotion. */
  emotionConfidence?: number;
  /** Ranked active facial expressions and micro-expressions currently visible. */
  activeExpressions?: string[];
  /** Classified real-time facial emotion reading for empathetic avatar micro-expressions. */
  detectedEmotion?: DetectedUserEmotion;
  /** Experimental on-device deception/stress micro-cue telemetry (not a scientific polygraph). */
  deceptionCues?: DeceptionCueReading | null;
  /** Normalized MediaPipe tracking boxes for optional camera debug mode overlay. */
  debugBoxes?: WebcamTrackingDebugBoxes | null;
  /** Optional diagnostic string surfaced only in Camera Debug Mode if tracking encounters an issue. */
  debugNote?: string | null;
  timestamp: number;
}

export type LLMModelId =
  | 'SmolLM2-360M-Instruct-q4f16_1-MLC'
  | 'SmolLM2-360M-Instruct-q4f32_1-MLC'
  | 'gemma-4-E2B-it-q4f16_1-MLC'
  | 'gemma-4-E2B-it-q4f32_1-MLC'
  | 'gemma-4-E4B-it-q4f16_1-MLC'
  | 'Qwen3.5-0.8B-q4f16_1-MLC'
  | 'Qwen3.5-0.8B-q4f32_1-MLC'
  | 'Qwen3.5-2B-q4f16_1-MLC'
  | 'Qwen3.5-2B-q4f32_1-MLC'
  | 'Qwen3.5-4B-q4f16_1-MLC'
  | 'Llama-3.2-1B-Instruct-q4f16_1-MLC'
  | 'Llama-3.2-3B-Instruct-q4f16_1-MLC';

export type WhisperModelId =
  | 'onnx-community/whisper-tiny.en'
  | 'onnx-community/whisper-base.en';

export type LocalLLMEngine = 'webllm' | 'ollama' | 'lmstudio';
export type STTEngineType = 'whisper' | 'webspeech';
export type TTSEngineType = 'zonos-webgpu' | 'webspeech';
export type KokoroDtypeOption = 'auto' | 'fp32' | 'fp16' | 'q8';
export type ComputeDevice = 'wasm' | 'webgpu';
export type VoiceInputMode = 'vad' | 'ptt' | 'webspeech-live' | 'text';
export type IosAudioOutputRoute = 'speaker' | 'earpiece';

export type ZonosVoiceMode = 'shape' | 'keep';
export type ZonosMoodPresetId = 'angry' | 'happy' | 'scared' | 'confused' | 'calm' | 'sad';

export interface ZonosVoiceDesign {
  mode: ZonosVoiceMode;
  gender: number;
  age: number;
  pitch: number;
  intonation: number;
  accentId: string | null;
  accentStrength: number;
  deep: number;
  bright: number;
  husky: number;
  raspy: number;
  soft: number;
  authority: number;
  room: number;
  projection: number;
  pace: number;
  chatty: number;
  hesitation: number;
  liveliness: number;
  valence: number;
  arousal: number;
  moodPreset: ZonosMoodPresetId | null;
  moodDose: number;
}

export interface CustomGemma4ModelConfig {
  /** Use a custom/abliterated MLC Gemma 4 checkpoint when a Gemma 4 WebLLM tier is selected. */
  enabled: boolean;
  /** Hugging Face repo ID (e.g. "huihui-ai/Huihui-gemma-4-E2B-it-abliterated" or an MLC-compiled fork) or full HTTPS URL. */
  modelUrl: string;
  /** Optional custom WebGPU .wasm model_lib URL; blank reuses the selected Gemma 4 tier's verified WASM library. */
  modelLibUrl: string;
}

export interface PipelineSettings {
  llmEngine: LocalLLMEngine;
  llmModelId: LLMModelId;
  /** Optional custom/abliterated MLC WebGPU override applied when a Gemma 4 WebLLM tier is selected. */
  customGemma4Model?: CustomGemma4ModelConfig;
  ollamaBaseUrl: string;
  ollamaModel: string;
  lmStudioBaseUrl: string;
  lmStudioModel: string;
  systemPrompt: string;
  sttEngine: STTEngineType;
  whisperModelId: WhisperModelId;
  sttDevice: ComputeDevice;
  ttsEngine: TTSEngineType;
  ttsSpeed: number;
  mlxAudioBaseUrl: string;
  mlxAudioModel: string;
  mlxAudioVoice: string;
  /** Optional natural-language Voice Design prompt (reserved). */
  mlxAudioInstruct?: string;
  /** Per-persona ZONOS3-Mini voice shaping & mechanistic steering settings. */
  zonosDesignByPersona: Record<string, ZonosVoiceDesign>;
  studioAudioMastering: boolean;
  /** Preferred iOS hardware audio output route: loudspeaker ('speaker') or phone receiver ('earpiece'). */
  iosAudioOutputRoute?: IosAudioOutputRoute;
  inputMode: VoiceInputMode;
  vadPositiveThreshold: number;
  vadRedemptionMs: number;
  bargeInEnabled: boolean;
  webcamPresenceEnabled: boolean;
  webcamDebugOverlay: boolean;
  webcamEmotionTrackingEnabled: boolean;
  webcamLieDetectionEnabled: boolean;
  activePersonaId: string;
  guardrails: GuardrailConfig;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ParsedCueEvent {
  type: 'mood' | 'gesture';
  mood?: EmotionState;
  gesture?: GestureType;
}

export interface HardwareDiagnosticsReport {
  webgpuSupported: boolean;
  webgpuAdapterName: string;
  webgpuShaderF16: boolean;
  webgpuMaxBufferMb: number | null;
  webglSupported: boolean;
  webgl2Supported: boolean;
  webglRendererName: string;
  wasmSupported: boolean;
  workerSupported: boolean;
  webllmSupported: boolean;
  webllmUnsupportedReason: string | null;
  webglUnsupportedReason: string | null;
  crossOriginIsolated: boolean;
  sharedArrayBufferSupported: boolean;
  audioContextSupported: boolean;
  mediaDevicesSupported: boolean;
  webSpeechSTTSupported: boolean;
  webSpeechTTSSupported: boolean;
  hardwareConcurrency: number;
  deviceMemoryGb: number | null;
  isChromiumRecommended: boolean;
  warnings: string[];
}

export interface MobileCompatibilityReport {
  isMobile: boolean;
  supported: boolean;
  webllmSupported: boolean;
  webglSupported: boolean;
  headline: string;
  reasons: string[];
  recommendations: string[];
}

export interface CacheStorageSummary {
  supported: boolean;
  usageBytes: number;
  quotaBytes: number;
  caches: {
    webllm: boolean;
    transformers: boolean;
    zonos: boolean;
    kokoro: boolean;
    supertonic: boolean;
    customAvatarsCount: number;
  };
  cacheNames: string[];
}

export interface AvatarVisualTheme {
  skinTone: string;
  skinShadow: string;
  lipColor: string;
  hairColor: string;
  hairHighlight: string;
  hairStyle: 'bob' | 'sleek';
  eyeColor: string;
  eyebrowColor: string;
  outfitColor: string;
  outfitAccent: string;
  keyLightColor: string;
  rimLightColor: string;
  backdropTop: string;
  backdropBottom: string;
  ambientGlow: string;
}

export interface PersonaPreset {
  id: string;
  name: string;
  roleTitle: string;
  tagline: string;
  defaultMood: EmotionState;
  mlxModel: string;
  mlxVoice: string;
  speakingRate: number;
  systemPrompt: string;
  greetingText: string;
  visualTheme: AvatarVisualTheme;
  customAvatarUrl?: string;
}

export interface AudioPlaybackFrame {
  isPlaying: boolean;
  turnId: number | null;
  chunkIndex: number | null;
  elapsedSec: number;
  rms: number;
  activeViseme: OculusViseme;
  visemeWeights: Partial<Record<OculusViseme, number>>;
}

export interface LLMModelDescriptor {
  id: LLMModelId;
  label: string;
  tier: 'lightweight' | 'quality';
  approxVramGb: number;
  approxDownloadMb: number;
  description: string;
}
