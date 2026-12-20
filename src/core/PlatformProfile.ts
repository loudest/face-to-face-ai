import type {
  ComputeDevice,
  LLMModelId,
  PipelineSettings,
  STTEngineType,
  TTSEngineType,
  VoiceInputMode,
  WhisperModelId,
} from './types';

export interface NavigatorLike {
  userAgent?: string;
  platform?: string;
  maxTouchPoints?: number;
  deviceMemory?: number;
}

export const MOBILE_DEFAULT_LLM_MODEL_ID: LLMModelId = 'SmolLM2-360M-Instruct-q4f16_1-MLC';
/**
 * Maximum approximate WebGPU VRAM budget for MLC WebLLM models shown on iOS.
 * Larger 2B+ / 3B+ / 4B+ models routinely trigger iOS WebKit jetsam OOM crashes.
 */
export const IOS_MAX_WEBLLM_VRAM_GB = 2.0;

export function isWebLLMModelCompatibleWithIOS(approxVramGb: number): boolean {
  return approxVramGb <= IOS_MAX_WEBLLM_VRAM_GB;
}
export const MOBILE_COMPAT_LLM_MODEL_ID: LLMModelId = 'SmolLM2-360M-Instruct-q4f32_1-MLC';
export const MOBILE_DEFAULT_WHISPER_MODEL_ID: WhisperModelId = 'onnx-community/whisper-tiny.en';
export const MOBILE_DEFAULT_STT_DEVICE: ComputeDevice = 'wasm';
export const MOBILE_DEFAULT_TTS_ENGINE: TTSEngineType = 'zonos-webgpu';
export const IOS_DEFAULT_STT_ENGINE: STTEngineType = 'webspeech';
export const IOS_DEFAULT_INPUT_MODE: VoiceInputMode = 'ptt';
export const MOBILE_WEBLLM_CONTEXT_WINDOW_SIZE = 1536;
export const MOBILE_LARGE_WEBLLM_CONTEXT_WINDOW_SIZE = 1024;

/**
 * Detects iOS / iPadOS browsers (Safari, Chrome CriOS, Firefox FxiOS, Edge EdgiOS, WKWebView),
 * all of which run on Apple WebKit with strict per-tab Jetsam memory ceilings.
 */
export function isIOSDevice(nav?: NavigatorLike | null): boolean {
  const target: NavigatorLike | undefined =
    nav === undefined
      ? typeof navigator !== 'undefined'
        ? (navigator as NavigatorLike)
        : undefined
      : (nav ?? undefined);
  if (!target) return false;

  const ua = target.userAgent ?? '';
  if (/iPhone|iPad|iPod|CriOS|FxiOS|EdgiOS/i.test(ua)) {
    return true;
  }

  // Stripped iOS WKWebView / in-app WebKit user agents ("AppleWebKit/... Mobile/...")
  if (/AppleWebKit/i.test(ua) && /Mobile\//i.test(ua) && !/Android/i.test(ua)) {
    return true;
  }

  // iPadOS 13+ and iPhone "Request Desktop Website" report Macintosh + multi-touch
  const platform = target.platform ?? '';
  const touchPoints = target.maxTouchPoints ?? 0;
  if (/MacIntel|Macintosh/i.test(platform || ua) && touchPoints > 1) {
    return true;
  }

  return false;
}

/**
 * Detects desktop macOS browsers (excluding iPadOS/iPhone "Request Desktop Website",
 * which are handled by isIOSDevice()).
 */
export function isMacOSDevice(nav?: NavigatorLike | null): boolean {
  const target: NavigatorLike | undefined =
    nav === undefined
      ? typeof navigator !== 'undefined'
        ? (navigator as NavigatorLike)
        : undefined
      : (nav ?? undefined);
  if (!target) return false;
  if (isIOSDevice(target)) return false;

  const platform = target.platform ?? '';
  const ua = target.userAgent ?? '';
  return /MacIntel|Macintosh|Mac OS X|macOS/i.test(platform) || /Macintosh|Mac OS X/i.test(ua);
}

/**
 * Returns true on mobile browsers with tight process/WebGPU memory limits where
 * desktop-sized multi-gigabyte models and parallel shard downloads trigger OS OOM kills.
 */
export function isConstrainedMobileBrowser(nav?: NavigatorLike | null): boolean {
  const target: NavigatorLike | undefined =
    nav === undefined
      ? typeof navigator !== 'undefined'
        ? (navigator as NavigatorLike)
        : undefined
      : (nav ?? undefined);
  if (!target) return false;

  if (isIOSDevice(target)) {
    return true;
  }

  const ua = target.userAgent ?? '';
  if (/Android|Mobile|Silk|Kindle|Opera Mini|IEMobile/i.test(ua)) {
    return true;
  }

  if (typeof target.deviceMemory === 'number' && target.deviceMemory > 0 && target.deviceMemory <= 4) {
    return true;
  }

  return false;
}

/**
 * Checks whether WebLLM's OPFS ArtifactOPFSCache backend can run in this browser.
 * OPFS streams downloaded weight shards chunk-by-chunk directly to disk instead of
 * buffering full binary responses inside WebKit's Cache Storage memory layer.
 * Matches WebLLM's OPFSStore.isAvailable() check because iOS WebKit exposes OPFS
 * via navigator.storage.getDirectory() + worker createSyncAccessHandle() even when
 * main-thread FileSystemFileHandle.prototype.createWritable is absent.
 */
export function supportsOpfsStreamingCache(): boolean {
  if (typeof navigator === 'undefined') return false;
  const storage = navigator.storage;
  if (!storage || typeof storage.getDirectory !== 'function') {
    return false;
  }
  // @mlc-ai/web-llm's OPFSStore.writeRecord() calls handle.createWritable(),
  // which is absent on iOS 17/18 WebKit (added in Safari/iOS 26). Reject early
  // when FileSystemFileHandle exists without createWritable so we do not spawn
  // a doomed OPFS worker and leak memory before falling back to Cache Storage.
  if (
    typeof FileSystemFileHandle !== 'undefined' &&
    typeof FileSystemFileHandle.prototype?.createWritable !== 'function'
  ) {
    return false;
  }
  return true;
}

/**
 * On iOS WebKit browsers, holding WebLLM (380 MB - 1.1 GB) and ZONOS3-Mini WebGPU (~950 MB)
 * resident in GPU VRAM simultaneously exceeds per-tab Jetsam limits (~1.5 - 2.0 GB).
 * Exclusive WebGPU Swap Mode keeps only ONE WebGPU engine loaded at a time (unloading WebLLM
 * before loading ZONOS3-Mini and vice versa from local OPFS/Cache Storage), capping peak GPU
 * memory at ~1.0 GB so ZONOS3-Mini runs cleanly on iOS alongside both compact and 1B models.
 */
export function usesExclusiveWebGpuSwap(nav?: NavigatorLike | null): boolean {
  return isIOSDevice(nav);
}

/**
 * Silero VAD (getUserMedia + ONNX AudioWorklet) is disabled on iOS because WebKit's
 * AudioSession conflicts with simultaneous capture/playback and adds WASM heap pressure.
 * iOS users get Push-to-Talk (Web Speech), Live Web Speech Dictation, and Text Chat alternatives.
 */
export function isSileroVadDisabled(nav?: NavigatorLike | null): boolean {
  return isIOSDevice(nav);
}

/**
 * Local Whisper WASM is disabled on iOS; Web Speech Recognition is used as the default
 * to keep WebKit tab memory safely below Jetsam limits for WebLLM + WebGL avatar rendering.
 */
export function isLocalWhisperDisabled(nav?: NavigatorLike | null): boolean {
  return isIOSDevice(nav);
}

/**
 * Normalizes a requested VoiceInputMode for the current platform so iOS never enters
 * Silero VAD mode (falling back cleanly to Push-to-Talk Web Speech).
 */
export function normalizeVoiceInputModeForPlatform(
  mode: VoiceInputMode,
  nav?: NavigatorLike | null,
): VoiceInputMode {
  if (isSileroVadDisabled(nav) && mode === 'vad') {
    return IOS_DEFAULT_INPUT_MODE;
  }
  return mode;
}

/**
 * Mobile/iOS-safe pipeline defaults that fit comfortably inside mobile WebKit/Chromium
 * memory ceilings while keeping 100% local on-device execution.
 * - On iOS: disables Local Whisper (uses Web Speech Recognition default), disables Silero VAD
 *   (defaults to Push-to-Talk with Web Speech / Live Dictation / Text Chat alternatives),
 *   and defaults to ZONOS3-Mini WebGPU TTS in Exclusive WebGPU Swap Mode so only one GPU
 *   model is resident at a time.
 * - On other constrained mobile devices: selects compact SmolLM2-360M, Whisper tiny.en WASM,
 *   and ZONOS3-Mini WebGPU TTS.
 */
export function getMobileSafeSettingsPatch(nav?: NavigatorLike | null): Partial<
  Pick<
    PipelineSettings,
    | 'llmModelId'
    | 'sttEngine'
    | 'whisperModelId'
    | 'sttDevice'
    | 'ttsEngine'
    | 'inputMode'
    | 'bargeInEnabled'
  >
> &
  Pick<PipelineSettings, 'llmModelId' | 'whisperModelId' | 'sttDevice' | 'ttsEngine'> {
  if (isIOSDevice(nav)) {
    return {
      llmModelId: MOBILE_DEFAULT_LLM_MODEL_ID,
      sttEngine: IOS_DEFAULT_STT_ENGINE,
      whisperModelId: MOBILE_DEFAULT_WHISPER_MODEL_ID,
      sttDevice: MOBILE_DEFAULT_STT_DEVICE,
      ttsEngine: MOBILE_DEFAULT_TTS_ENGINE,
      inputMode: IOS_DEFAULT_INPUT_MODE,
      bargeInEnabled: false,
    };
  }
  return {
    llmModelId: MOBILE_DEFAULT_LLM_MODEL_ID,
    whisperModelId: MOBILE_DEFAULT_WHISPER_MODEL_ID,
    sttDevice: MOBILE_DEFAULT_STT_DEVICE,
    ttsEngine: MOBILE_DEFAULT_TTS_ENGINE,
  };
}
