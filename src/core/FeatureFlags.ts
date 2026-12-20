import type { LLMModelId, PipelineSettings, VoiceInputMode } from './types';
import {
  IOS_DEFAULT_INPUT_MODE,
  IOS_DEFAULT_STT_ENGINE,
  MOBILE_DEFAULT_LLM_MODEL_ID,
  isConstrainedMobileBrowser,
  isIOSDevice,
  isMacOSDevice,
  type NavigatorLike,
} from './PlatformProfile';

const LOCAL_EXACT_HOSTS = new Set(['localhost', '127.0.0.1', '::1', '[::1]']);
const TRUSTED_EXACT_HOSTS = new Set(['localhost', '127.0.0.1']);
const TRUSTED_DOMAIN = 'roasti.ng';

/**
 * Default WebLLM model on non-trusted hosts (liability-gated mode) when WebLLM + WebGL
 * are supported on desktop/macOS. Automatically falls back to q4f32_1 if shader-f16 is absent.
 * On constrained mobile/iOS browsers, falls back to MOBILE_DEFAULT_LLM_MODEL_ID to avoid OOMs.
 */
export const RESTRICTED_HOST_DEFAULT_LLM_MODEL_ID: LLMModelId = 'gemma-4-E2B-it-q4f16_1-MLC';
export const RESTRICTED_HOST_DESKTOP_INPUT_MODE: VoiceInputMode = 'webspeech-live';

export interface HostFeatureFlags {
  /** True only when served locally on localhost, 127.0.0.1, or ::1. */
  localHosted: boolean;
  /** True only on localhost, 127.0.0.1, roasti.ng, or *.roasti.ng subdomains. */
  trustedHost: boolean;
  /**
   * Enables local HTTP LLM endpoint options (Ollama and LM Studio) alongside WebLLM.
   * Enabled ONLY when hosted locally; hidden and disabled on all remote domains.
   */
  localLlmEndpoints: boolean;
  /** Enables the Abliterated WebLLM Models option (off by default even when allowed). */
  abliteratedModels: boolean;
  /**
   * Enables interactive pipeline configuration sections in Settings
   * (Local LLM Brain / LLM selection, STT, TTS, Silero VAD & Barge-In,
   * Agentic Skills & Guardrails, and Camera & Eye Tracking).
   * When false, Settings shows only System Diagnostics & Clear Cache (plus pipeline status)
   * and locks the pipeline to Gemma 4 (WebLLM), non-Whisper Web Speech STT, and avatar default TTS.
   */
  pipelineSettings: boolean;
}

function resolveNormalizedHostname(hostname?: string | null): string | null {
  const rawHost =
    hostname !== undefined
      ? hostname
      : typeof globalThis !== 'undefined' &&
          'location' in globalThis &&
          typeof (globalThis as { location?: { hostname?: unknown } }).location?.hostname ===
            'string'
        ? (globalThis as { location: { hostname: string } }).location.hostname
        : null;

  if (!rawHost) return null;
  const normalized = rawHost.trim().toLowerCase().replace(/\.+$/, '');
  return normalized || null;
}

/**
 * Returns true ONLY when the app is hosted locally (`localhost`, `127.0.0.1`, or `::1`).
 * Fails closed (`false`) on every remote host and whenever `location.hostname` is unavailable.
 */
export function isLocalHosted(hostname?: string | null): boolean {
  const normalized = resolveNormalizedHostname(hostname);
  if (!normalized) return false;
  return LOCAL_EXACT_HOSTS.has(normalized);
}

/**
 * Feature flag controlling local HTTP LLM endpoints (Ollama and LM Studio).
 * Disabled and hidden in Settings whenever the app is not hosted locally.
 */
export function isLocalLlmEndpointsFeatureEnabled(hostname?: string | null): boolean {
  return isLocalHosted(hostname);
}

/**
 * Returns true ONLY when the app is served from:
 * - `localhost`
 * - `127.0.0.1`
 * - `roasti.ng` or any `*.roasti.ng` subdomain (e.g. `face-to-face.roasti.ng`)
 *
 * Fails closed (`false`) on every other hostname (such as `*.workers.dev`,
 * `loude.st`, third-party mirrors/forks, or lookalike hosts like `evil-roasti.ng`) and
 * whenever `location.hostname` is unavailable.
 */
export function isTrustedHost(hostname?: string | null): boolean {
  const normalized = resolveNormalizedHostname(hostname);
  if (!normalized) return false;

  if (TRUSTED_EXACT_HOSTS.has(normalized)) {
    return true;
  }

  return normalized === TRUSTED_DOMAIN || normalized.endsWith(`.${TRUSTED_DOMAIN}`);
}

/**
 * Liability-protection feature flag for abliterated WebLLM models.
 */
export function isAbliteratedFeatureEnabled(hostname?: string | null): boolean {
  return isTrustedHost(hostname);
}

/**
 * Feature flag controlling LLM selection and advanced pipeline settings sections
 * (Local LLM Brain, STT, TTS, VAD, Agentic Skills & Guardrails, Camera & Eye Tracking).
 * Disabled on any host outside localhost, 127.0.0.1, or the roasti.ng domain,
 * defaulting Settings to System Diagnostics and Clear Cache only.
 */
export function isPipelineSettingsFeatureEnabled(hostname?: string | null): boolean {
  return isTrustedHost(hostname);
}

export function getHostFeatureFlags(hostname?: string | null): HostFeatureFlags {
  const localHosted = isLocalHosted(hostname);
  const trustedHost = isTrustedHost(hostname);
  return {
    localHosted,
    trustedHost,
    localLlmEndpoints: localHosted,
    abliteratedModels: trustedHost,
    pipelineSettings: trustedHost,
  };
}

/**
 * Default WebLLM model on liability-gated (non-trusted) hosts:
 * - Desktop/macOS: Google Gemma 4 E2B (FP16, auto-falling back to FP32 without shader-f16)
 * - Constrained mobile/iOS: compact SmolLM2-360M to stay below iOS WebKit Jetsam memory limits
 */
export function getRestrictedHostDefaultLlmModelId(nav?: NavigatorLike | null): LLMModelId {
  return isConstrainedMobileBrowser(nav)
    ? MOBILE_DEFAULT_LLM_MODEL_ID
    : RESTRICTED_HOST_DEFAULT_LLM_MODEL_ID;
}

/**
 * Normalizes voice input mode on restricted hosts:
 * - macOS uses local Whisper + Silero VAD by default (`'vad'`, `'ptt'`, or `'text'`).
 * - iOS and non-macOS restricted hosts use non-Whisper Web Speech capture (`'ptt'`, `'webspeech-live'`, or `'text'`).
 */
export function normalizeRestrictedHostInputMode(
  mode: VoiceInputMode | undefined,
  nav?: NavigatorLike | null,
): VoiceInputMode {
  if (isMacOSDevice(nav)) {
    if (mode === 'vad' || mode === 'ptt' || mode === 'text') {
      return mode;
    }
    return 'vad';
  }
  if (mode === 'ptt' || mode === 'webspeech-live' || mode === 'text') {
    return mode;
  }
  return isIOSDevice(nav) ? IOS_DEFAULT_INPUT_MODE : RESTRICTED_HOST_DESKTOP_INPUT_MODE;
}

/**
 * Returns the locked pipeline defaults for non-trusted hosts when WebLLM and WebGL are supported:
 * - LLM: WebLLM with Gemma 4 (desktop) / mobile-safe WebLLM (iOS/mobile), abliterated disabled
 * - STT: Local Whisper on macOS; non-Whisper Browser Web Speech Recognition on iOS / other hosts
 * - TTS: ZONOS3-Mini WebGPU (avatar default voice/tempo/design; uses iOS Exclusive WebGPU Swap Mode on iOS)
 */
export function getRestrictedHostCoreSettingsPatch(
  nav?: NavigatorLike | null,
): Pick<
  PipelineSettings,
  | 'llmEngine'
  | 'llmModelId'
  | 'customGemma4Model'
  | 'sttEngine'
  | 'ttsEngine'
  | 'inputMode'
  | 'bargeInEnabled'
> {
  const onMacOS = isMacOSDevice(nav);
  return {
    llmEngine: 'webllm',
    llmModelId: getRestrictedHostDefaultLlmModelId(nav),
    customGemma4Model: { enabled: false, modelUrl: '', modelLibUrl: '' },
    sttEngine: onMacOS ? 'whisper' : IOS_DEFAULT_STT_ENGINE,
    ttsEngine: 'zonos-webgpu',
    inputMode: onMacOS
      ? 'vad'
      : isIOSDevice(nav)
        ? IOS_DEFAULT_INPUT_MODE
        : RESTRICTED_HOST_DESKTOP_INPUT_MODE,
    bargeInEnabled: onMacOS,
  };
}
