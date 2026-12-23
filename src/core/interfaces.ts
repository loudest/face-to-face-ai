import type {
  AudioPlaybackFrame,
  ChatMessage,
  ComputeDevice,
  ConversationState,
  CustomGemma4ModelConfig,
  EmotionState,
  GestureType,
  IosAudioOutputRoute,
  KokoroDtypeOption,
  LLMModelId,
  ModelLoadProgress,
  SynthesizedAudioChunk,
  TTSEngineType,
  VisualPresenceData,
  VoiceInputMode,
  WhisperModelId,
} from './types';

export interface VADCallbacks {
  onSpeechStart: () => void;
  onSpeechEnd: (audio16k: Float32Array) => void;
  onVADMisfire?: () => void;
  onAudioLevel?: (rms: number) => void;
  onError?: (error: Error) => void;
}

export interface VADInitConfig {
  mode: VoiceInputMode;
  positiveSpeechThreshold?: number;
  negativeSpeechThreshold?: number;
  redemptionMs?: number;
  minSpeechMs?: number;
}

/**
 * Swappable Voice Activity Detection + Microphone Capture provider.
 */
export interface IVADProvider {
  readonly name: string;
  readonly isActive: boolean;
  readonly isMuted: boolean;
  readonly mode: VoiceInputMode;
  init(config: VADInitConfig, callbacks: VADCallbacks): Promise<void>;
  start(): Promise<void>;
  pause(): void;
  setMuted(muted: boolean): void;
  setMode(mode: VoiceInputMode): Promise<void>;
  /** Used in Push-to-Talk mode to manually begin capturing audio. */
  startPushToTalk(): void;
  /** Used in Push-to-Talk mode to finalize capture and emit onSpeechEnd. */
  stopPushToTalk(): void;
  /**
   * Temporarily releases hardware microphone capture tracks during on-device speech
   * playback on iOS WebKit so AVAudioSession PlayAndRecord does not block speechSynthesis.
   */
  suspendMicrophoneForSpeech?(): Promise<void>;
  /** Re-acquires microphone capture tracks after on-device speech playback finishes on iOS. */
  resumeMicrophoneAfterSpeech?(): Promise<void>;
  updateThresholds(positiveThreshold: number, redemptionMs: number): Promise<void>;
  dispose(): Promise<void>;
}

export interface STTInitConfig {
  modelId: WhisperModelId;
  device: ComputeDevice;
  onProgress?: (progress: ModelLoadProgress) => void;
}

export interface STTResult {
  turnId: number;
  text: string;
  durationMs: number;
  language?: string;
}

/**
 * Swappable Speech-to-Text provider (local Whisper Worker or Web Speech fallback).
 */
export interface ISTTProvider {
  readonly name: string;
  readonly kind: 'whisper' | 'webspeech';
  readonly isReady: boolean;
  init(config: STTInitConfig): Promise<void>;
  transcribe(
    audio16k: Float32Array,
    turnId: number,
    signal: AbortSignal,
  ): Promise<STTResult>;
  /** Optional streaming/live capture hook for Web Speech API mode. */
  startLiveRecognition?(
    onSpeechStart: () => void,
    onFinalTranscript: (text: string, durationMs: number) => void,
    onInterimTranscript?: (text: string) => void,
    onError?: (err: Error) => void,
  ): void;
  stopLiveRecognition?(): void;
  /** Optional single-utterance Push-to-Talk capture hook for Web Speech API (used on iOS where Silero VAD is disabled). */
  startPushToTalkRecognition?(
    onSpeechStart: () => void,
    onFinalTranscript: (text: string, durationMs: number) => void,
    onInterimTranscript?: (text: string) => void,
    onError?: (err: Error) => void,
  ): void;
  stopPushToTalkRecognition?(): void;
  cancel(turnId: number): void;
  dispose(): Promise<void>;
}

export interface LLMInitConfig {
  modelId: LLMModelId;
  customGemma4Model?: CustomGemma4ModelConfig;
  onProgress?: (progress: ModelLoadProgress) => void;
}

export interface LLMGenerateOptions {
  turnId: number;
  messages: ChatMessage[];
  temperature?: number;
  maxTokens?: number;
  signal: AbortSignal;
  onToken: (token: string, turnId: number) => void;
}

export interface LLMGenerateResult {
  turnId: number;
  fullText: string;
  ttftMs: number | null;
  totalMs: number;
  tokensGenerated: number;
  aborted: boolean;
}

/**
 * Swappable local Language Model provider (WebLLM WebGPU Worker).
 */
export interface ILLMProvider {
  readonly name: string;
  readonly isReady: boolean;
  readonly loadedModelId: LLMModelId | null;
  init(config: LLMInitConfig): Promise<void>;
  generateStream(options: LLMGenerateOptions): Promise<LLMGenerateResult>;
  interrupt(): Promise<void>;
  resetChat(): Promise<void>;
  dispose(): Promise<void>;
}

export interface TTSInitConfig {
  device: ComputeDevice;
  dtype?: KokoroDtypeOption;
  onProgress?: (progress: ModelLoadProgress) => void;
}

export interface TTSSynthesizeOptions {
  turnId: number;
  chunkIndex: number;
  text: string;
  voice: string;
  personaId?: string;
  speed?: number;
  emotion?: EmotionState;
  audioOutputRoute?: IosAudioOutputRoute;
  signal: AbortSignal;
  /** Optional streaming callback invoked as incremental PCM slices arrive for low TTFA. */
  onAudioChunk?: (chunk: SynthesizedAudioChunk) => void;
}

/** Legacy provider kinds kept in the type union for compatibility. */
export type LegacyTTSEngineKind = 'mlx-audio' | 'kokoro' | 'supertonic' | 'local-api';

/**
 * Text-to-Speech provider contract.
 * Desktop defaults to in-browser ZONOS3-Mini WebGPU; constrained mobile/iOS browsers
 * default to zero-VRAM on-device Web Speech synthesis to stay safely below Jetsam limits.
 */
export interface ITTSProvider {
  readonly name: string;
  readonly kind: TTSEngineType | LegacyTTSEngineKind;
  readonly isReady: boolean;
  init(config: TTSInitConfig): Promise<void>;
  synthesizeChunk(options: TTSSynthesizeOptions): Promise<SynthesizedAudioChunk | null>;
  /** Direct speech playback hook for engines (like Web Speech API) that cannot export PCM buffers. */
  speakDirectly?(
    options: TTSSynthesizeOptions,
    callbacks: {
      onStart: () => void;
      onVisemeFrame: (frame: AudioPlaybackFrame) => void;
      onEnd: () => void;
    },
  ): Promise<void>;
  /** Synchronously unlocks browser speech playback inside a user tap/click gesture (required on iOS WebKit). */
  unlockFromUserGesture?(): void;
  cancelTurn(turnId: number): void;
  listVoices(): string[];
  dispose(): Promise<void>;
}

export interface AvatarLoadOptions {
  personaId: string;
  modelUrl?: string;
  modelBlob?: Blob;
}

/**
 * Swappable 3D Avatar and Facial Animation controller.
 */
export interface IAvatarController {
  mount(container: HTMLElement): void;
  unmount(): void;
  applyPersona(personaId: string, customModelBlob?: Blob | null): Promise<void>;
  loadExternalModel(source: string | Blob, fileName?: string): Promise<{
    format: 'glb' | 'vrm';
    morphTargetCount: number;
    hasArkit: boolean;
    hasOculusVisemes: boolean;
  }>;
  useBuiltInAvatar(personaId: string): void;
  usePhotorealAvatar(personaId: string): void;
  startSpeakingPreview(durationSec?: number): void;
  setConversationState(state: ConversationState): void;
  setEmotion(emotion: EmotionState): void;
  triggerGesture(gesture: GestureType): void;
  updatePlaybackFrame(frame: AudioPlaybackFrame): void;
  updateMicLevel(rms: number): void;
  updateVisualPresence(data: VisualPresenceData | null): void;
  getFps(): number;
  getAvatarInfo(): {
    mode: 'photoreal' | 'procedural' | 'glb' | 'vrm';
    label: string;
    morphTargetCount: number;
  };
}

export interface IVisionPresenceProvider {
  readonly isRunning: boolean;
  start(
    videoElement: HTMLVideoElement,
    onPresence: (data: VisualPresenceData) => void,
    onProgress?: (progress: ModelLoadProgress) => void,
  ): Promise<void>;
  stop(): void;
  dispose(): Promise<void>;
}
