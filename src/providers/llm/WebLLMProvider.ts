import type {
  AppConfig,
  ChatOptions,
  InitProgressReport,
  MLCEngineInterface,
  ModelRecord,
} from '@mlc-ai/web-llm';
import type {
  ILLMProvider,
  LLMGenerateOptions,
  LLMGenerateResult,
  LLMInitConfig,
} from '../../core/interfaces';
import type { CustomGemma4ModelConfig, LLMModelDescriptor, LLMModelId } from '../../core/types';
import {
  MOBILE_DEFAULT_LLM_MODEL_ID,
  MOBILE_LARGE_WEBLLM_CONTEXT_WINDOW_SIZE,
  MOBILE_WEBLLM_CONTEXT_WINDOW_SIZE,
  isConstrainedMobileBrowser,
  isWebLLMModelCompatibleWithIOS,
  supportsOpfsStreamingCache,
} from '../../core/PlatformProfile';
import { importWithChunkRecovery } from '../../core/ChunkRecovery';
import { isAbliteratedFeatureEnabled } from '../../core/FeatureFlags';

type WebLLMCacheBackend = NonNullable<AppConfig['cacheBackend']>;
type WebLLMOpfsAccessMode = NonNullable<AppConfig['opfsAccessMode']>;

/**
 * Additional verified Apache-2.0 MLC WebGPU builds not yet in WebLLM's built-in prebuiltAppConfig.
 * Official prebuilt entries always take precedence if upstream adds them later.
 */
const GEMMA4_E4B_PINNED_COMMIT = 'ce4e1715eb64792de3491ffda16146bdf683e09c';

export const EXTRA_WEBLLM_MODEL_RECORDS: ModelRecord[] = [
  {
    model: `https://huggingface.co/FelixMartinez/gemma-4-E4B-it-q4f16_1-MLC/resolve/${GEMMA4_E4B_PINNED_COMMIT}`,
    model_id: 'gemma-4-E4B-it-q4f16_1-MLC',
    model_lib: `https://huggingface.co/FelixMartinez/gemma-4-E4B-it-q4f16_1-MLC/resolve/${GEMMA4_E4B_PINNED_COMMIT}/gemma-4-E4B-it-q4f16_1_cs512-webgpu.wasm`,
    model_manifest: 'mlc-model-manifest.json',
    buffer_size_required_bytes: 335544320,
    vram_required_MB: 5200,
    low_resource_required: false,
    required_features: ['shader-f16'],
    overrides: {
      context_window_size: 4096,
    },
  },
];

export interface WebLLMCacheSelection {
  cacheBackend: WebLLMCacheBackend;
  opfsAccessMode?: WebLLMOpfsAccessMode;
}

export const ABLITERATED_GEMMA4_E2B_REFERENCE_REPO =
  'huihui-ai/Huihui-gemma-4-E2B-it-abliterated';
export const ABLITERATED_GEMMA4_E2B_REFERENCE_URL =
  'https://huggingface.co/huihui-ai/Huihui-gemma-4-E2B-it-abliterated';
export const ABLITERATED_GEMMA4_E2B_OLLAMA_MODEL = 'huihui_ai/gemma-4-abliterated:e2b';

export const ABLITERATED_MLC_PRESETS_BY_TIER: Partial<
  Record<LLMModelId, { repo: string; label: string }>
> = {
  'Llama-3.2-1B-Instruct-q4f16_1-MLC': {
    repo: 'Sandoche/Llama-3.2-1B-Instruct-abliterated-q4f16_1-MLC',
    label: 'Llama 3.2 1B Abliterated',
  },
  'Qwen3.5-2B-q4f16_1-MLC': {
    repo: 'RaiseRuntimeError/Huihui-Qwen3.5-2B-abliterated-q4f16_1-MLC',
    label: 'Huihui Qwen 3.5 2B Abliterated',
  },
  'gemma-4-E2B-it-q4f16_1-MLC': {
    repo: 'Akatukisatuki/gemma-4-E2B-it-abliterated-q4f16_1-MLC',
    label: 'Google Gemma 4 E2B Abliterated',
  },
  'Qwen3.5-4B-q4f16_1-MLC': {
    repo: 'kamekichi1231/Huihui-Qwen3.5-4B-abliterated-q4f16_1-MLC',
    label: 'Huihui Qwen 3.5 4B Abliterated',
  },
};

/**
 * Returns the WebLLM models visible for the active platform and abliterated guardrail mode:
 * - When `abliteratedEnabled` is true: shows only tiers with a verified Hugging Face
 *   abliterated MLC checkpoint (further capped to iOS-safe VRAM sizes on iOS).
 * - When `abliteratedEnabled` is false: shows standard official (non-abliterated) WebLLM
 *   models compatible with the active platform (all tiers on desktop/macOS, <= 2.0 GB on iOS).
 */
export function getVisibleWebLLMModels(
  models: readonly LLMModelDescriptor[],
  options: {
    abliteratedEnabled: boolean;
    isIOS: boolean;
    abliteratedFeatureAllowed?: boolean;
  },
): LLMModelDescriptor[] {
  const featureAllowed = options.abliteratedFeatureAllowed ?? isAbliteratedFeatureEnabled();
  const effectiveAbliterated = featureAllowed && Boolean(options.abliteratedEnabled);
  return models.filter((m) => {
    if (effectiveAbliterated && !ABLITERATED_MLC_PRESETS_BY_TIER[m.id]) {
      return false;
    }
    return options.isIOS ? isWebLLMModelCompatibleWithIOS(m.approxVramGb) : true;
  });
}

/**
 * Reconciles a persisted or draft WebLLM model + abliterated configuration against
 * the current platform (iOS vs macOS/desktop) and host feature flag so disallowed
 * hosts, incompatible >2 GB models on iOS, or mismatched abliterated repo URLs
 * never reach WebLLM initialization.
 */
export function reconcileWebLLMSettingsForPlatform(
  models: readonly LLMModelDescriptor[],
  input: {
    llmModelId: LLMModelId;
    customGemma4Model?: CustomGemma4ModelConfig;
  },
  options: {
    isIOS: boolean;
    abliteratedFeatureAllowed?: boolean;
  },
): {
  llmModelId: LLMModelId;
  customGemma4Model: CustomGemma4ModelConfig;
} {
  const featureAllowed = options.abliteratedFeatureAllowed ?? isAbliteratedFeatureEnabled();
  const abliteratedEnabled = featureAllowed && Boolean(input.customGemma4Model?.enabled);
  const visible = getVisibleWebLLMModels(models, {
    abliteratedEnabled,
    isIOS: options.isIOS,
    abliteratedFeatureAllowed: featureAllowed,
  });

  const preferredFallbackId =
    !abliteratedEnabled && options.isIOS && visible.some((m) => m.id === MOBILE_DEFAULT_LLM_MODEL_ID)
      ? MOBILE_DEFAULT_LLM_MODEL_ID
      : (visible[0]?.id ?? input.llmModelId);

  const resolvedModelId = visible.some((m) => m.id === input.llmModelId)
    ? input.llmModelId
    : preferredFallbackId;

  if (abliteratedEnabled) {
    const preset = ABLITERATED_MLC_PRESETS_BY_TIER[resolvedModelId];
    return {
      llmModelId: resolvedModelId,
      customGemma4Model: {
        enabled: true,
        modelUrl: preset?.repo ?? (input.customGemma4Model?.modelUrl ?? '').trim(),
        modelLibUrl: '',
      },
    };
  }

  return {
    llmModelId: resolvedModelId,
    customGemma4Model: {
      enabled: false,
      modelUrl: '',
      modelLibUrl: '',
    },
  };
}

/**
 * Determines whether an error thrown during OPFS-backed WebLLM initialization is an
 * OPFS storage/permission failure that warrants retrying with Browser Cache Storage.
 * Network/HTTP 404 errors, WebGPU/shader errors, and aborts must NOT trigger a fallback
 * retry (which would hide the real error behind a second WebKit Cache Storage error).
 */
export function shouldFallbackFromOpfsToCache(err: unknown): boolean {
  const name = err instanceof Error ? err.name : '';
  const msg = err instanceof Error ? err.message : String(err ?? '');
  const combined = `${name} ${msg}`;

  if (
    /Unable to fetch|received status|Response is not OK|Failed to fetch|NetworkError|AbortError|ShaderF16|DeviceLost|WebGPU|ArtifactManifestError|IntegrityError/i.test(
      combined,
    )
  ) {
    return false;
  }

  return /SecurityError|NotAllowedError|QuotaExceededError|NoModificationAllowedError|InvalidStateError|OPFSStore|OPFS|createWritable|createSyncAccessHandle|getDirectory/i.test(
    combined,
  );
}

export function isGemma4ModelId(modelId: string): boolean {
  return /gemma[-_ ]?4/i.test(modelId);
}

function isLoopbackHostname(hostname: string): boolean {
  const lower = hostname.toLowerCase().replace(/^\[|\]$/g, '');
  return lower === 'localhost' || lower === '127.0.0.1' || lower === '::1';
}

function shortStableHash(input: string): string {
  let h = 2166136261;
  for (let i = 0; i < input.length; i += 1) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(36);
}

/**
 * Normalizes a user-supplied custom Abliterated Gemma 4 MLC model repository or URL.
 * Accepts:
 * - Hugging Face repo shorthand: "owner/gemma-4-E2B-it-abliterated-q4f16_1-MLC" or "hf://owner/repo"
 * - Full Hugging Face URLs (including /tree/<ref> or /resolve/<commit>)
 * - Any HTTPS URL (or loopback http://localhost / http://127.0.0.1 URL for self-hosted MLC weights)
 */
export function normalizeCustomGemma4ModelUrl(
  rawInput: string,
): { url: string; displayId: string } | { error: string } {
  const trimmed = rawInput.trim();
  if (!trimmed) {
    return {
      error: `Enter a Hugging Face repo ID (e.g. ${ABLITERATED_GEMMA4_E2B_REFERENCE_REPO} MLC build) or HTTPS URL.`,
    };
  }

  let candidate = trimmed;
  if (/^hf:\/\//i.test(candidate)) {
    candidate = `https://huggingface.co/${candidate.slice(5).replace(/^\/+/, '')}`;
  } else if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(candidate)) {
    // Allow Hugging Face owner/repo shorthand (with optional /resolve/<ref> or /tree/<ref>)
    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+(\/.*)?$/.test(candidate)) {
      return {
        error:
          'Invalid model identifier. Use Hugging Face "owner/repo" shorthand or a full https:// URL.',
      };
    }
    candidate = `https://huggingface.co/${candidate}`;
  }

  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    return { error: 'Invalid custom Gemma 4 model URL.' };
  }

  if (parsed.username || parsed.password) {
    return { error: 'Custom model URLs must not contain embedded credentials.' };
  }

  if (parsed.protocol !== 'https:' && !(parsed.protocol === 'http:' && isLoopbackHostname(parsed.hostname))) {
    return { error: 'Custom model URL must use https:// (or http://localhost for local hosting).' };
  }

  // Convert Hugging Face browser /tree/<ref> links into /resolve/<ref> automatically
  if (parsed.hostname.toLowerCase() === 'huggingface.co') {
    parsed.pathname = parsed.pathname.replace(/^(\/[^/]+\/[^/]+)\/tree\/([^/]+)(\/.*)?$/, '$1/resolve/$2$3');
  }

  const normalizedUrl = `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, '');
  const hfMatch =
    parsed.hostname.toLowerCase() === 'huggingface.co'
      ? parsed.pathname.match(/^\/([^/]+\/[^/]+)/)
      : null;
  const displayId = hfMatch
    ? hfMatch[1]
    : `${parsed.host}${parsed.pathname.replace(/\/+$/, '')}`;

  return { url: normalizedUrl, displayId };
}

/**
 * Normalizes an optional custom WebGPU `.wasm` model_lib URL for a custom Gemma 4 model.
 * Leaving this blank reuses the selected Gemma 4 tier's verified WebGPU WASM library.
 */
export function normalizeCustomGemma4ModelLibUrl(
  rawInput?: string,
): { url?: string } | { error: string } {
  const trimmed = (rawInput ?? '').trim();
  if (!trimmed) {
    return { url: undefined };
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { error: 'Invalid custom WebGPU WASM library URL.' };
  }

  if (parsed.username || parsed.password) {
    return { error: 'Custom WASM library URLs must not contain embedded credentials.' };
  }

  if (parsed.protocol !== 'https:' && !(parsed.protocol === 'http:' && isLoopbackHostname(parsed.hostname))) {
    return {
      error: 'Custom WASM library URL must use https:// (or http://localhost for local hosting).',
    };
  }

  if (parsed.hostname.toLowerCase() === 'huggingface.co') {
    parsed.pathname = parsed.pathname.replace(/^(\/[^/]+\/[^/]+)\/blob\//, '$1/resolve/');
  }

  return { url: parsed.toString() };
}

/**
 * Builds a WebLLM ModelRecord for a custom/abliterated MLC checkpoint based on the
 * selected tier record, inheriting its WebGPU WASM library and VRAM/context defaults
 * while assigning a unique cache-safe model_id.
 */
export function buildCustomGemma4ModelRecord(
  baseRecord: ModelRecord,
  config?: CustomGemma4ModelConfig,
  options?: { includeManifest?: boolean },
): { record: ModelRecord; displayId: string } | null {
  if (!config?.enabled || !config.modelUrl.trim()) {
    return null;
  }

  const normalizedModel = normalizeCustomGemma4ModelUrl(config.modelUrl);
  if ('error' in normalizedModel) {
    throw new Error(normalizedModel.error);
  }

  const normalizedLib = normalizeCustomGemma4ModelLibUrl(config.modelLibUrl);
  if ('error' in normalizedLib) {
    throw new Error(normalizedLib.error);
  }

  const effectiveLib = normalizedLib.url ?? baseRecord.model_lib;
  const cacheKeyHash = shortStableHash(`${normalizedModel.url}|${effectiveLib ?? ''}`);
  const customRecord: ModelRecord = {
    ...baseRecord,
    model: normalizedModel.url,
    model_id: `${baseRecord.model_id}-custom-${cacheKeyHash}`,
    model_lib: effectiveLib,
  };

  if (!options?.includeManifest) {
    delete customRecord.model_manifest;
  }

  return {
    record: customRecord,
    displayId: normalizedModel.displayId,
  };
}

function toWebLLMBaseUrl(modelUrl: string): string {
  let cleaned = modelUrl.endsWith('/') ? modelUrl : `${modelUrl}/`;
  if (!/.+\/resolve\/.+\//.test(cleaned)) {
    cleaned += 'resolve/main/';
  }
  return cleaned;
}

async function probeCustomMlcRepo(
  modelUrl: string,
  displayId: string,
  manifestName: string | undefined,
): Promise<{ includeManifest: boolean }> {
  if (typeof fetch === 'undefined') {
    return { includeManifest: false };
  }
  const baseUrl = toWebLLMBaseUrl(modelUrl);
  const headCheck = async (fileName: string): Promise<{ ok: boolean; status: number | null }> => {
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), 5000) : null;
    try {
      const resp = await fetch(new URL(fileName, baseUrl).href, {
        method: 'HEAD',
        mode: 'cors',
        ...(controller ? { signal: controller.signal } : {}),
      });
      return { ok: resp.ok, status: resp.status };
    } catch {
      return { ok: false, status: null };
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  };

  const [chatConfigProbe, tensorCacheProbe, ndarrayCacheProbe, manifestProbe] = await Promise.all([
    headCheck('mlc-chat-config.json'),
    headCheck('tensor-cache.json'),
    headCheck('ndarray-cache.json'),
    manifestName ? headCheck(manifestName) : Promise.resolve({ ok: false, status: null }),
  ]);

  if (!chatConfigProbe.ok && !manifestProbe.ok && chatConfigProbe.status !== null) {
    throw new Error(
      `Custom MLC repo "${displayId}" is missing mlc-chat-config.json (HTTP ${chatConfigProbe.status}). ` +
        `WebLLM requires an MLC-converted WebGPU checkpoint (q4f16_1/q4f32_1), or switch Inference Backend to Ollama/LM Studio.`,
    );
  }

  if (
    !tensorCacheProbe.ok &&
    !ndarrayCacheProbe.ok &&
    tensorCacheProbe.status !== null &&
    ndarrayCacheProbe.status !== null
  ) {
    throw new Error(
      `Custom MLC repo "${displayId}" is missing its weight manifest (tensor-cache.json returned HTTP ${tensorCacheProbe.status}, ndarray-cache.json returned HTTP ${ndarrayCacheProbe.status}).`,
    );
  }

  return { includeManifest: manifestProbe.ok };
}

/**
 * Selects OPFS streaming cache on constrained mobile/iOS browsers (when supported) so
 * downloaded model shards stream directly to disk in small chunks rather than buffering
 * entire multi-megabyte responses inside WebKit Cache Storage memory.
 */
export function selectWebLLMCacheConfig(
  mobileMode: boolean = isConstrainedMobileBrowser(),
  opfsSupported: boolean = supportsOpfsStreamingCache(),
): WebLLMCacheSelection {
  if (mobileMode && opfsSupported) {
    return {
      cacheBackend: 'opfs',
      opfsAccessMode: 'auto',
    };
  }
  return {
    cacheBackend: 'cache',
  };
}

/**
 * Caps KV cache context length on mobile/iOS devices to avoid WebGPU unified memory OOMs.
 * Uses a tighter 1024-token KV cache for larger (>=1B / Qwen3.5 / abliterated) models
 * (matching cs1k prefill_chunk_size = 1024) and 1536 tokens for compact SmolLM2-360M.
 * Explicitly clears sliding_window_size (-1) so WebLLM never throws WindowSizeConfigurationError.
 */
export function buildWebLLMMobileChatOptions(
  mobileMode: boolean = isConstrainedMobileBrowser(),
  modelId?: string,
): ChatOptions | undefined {
  if (!mobileMode) return undefined;
  const isLargerMobileModel = Boolean(modelId && !/^SmolLM2-360M/i.test(modelId));
  return {
    context_window_size: isLargerMobileModel
      ? MOBILE_LARGE_WEBLLM_CONTEXT_WINDOW_SIZE
      : MOBILE_WEBLLM_CONTEXT_WINDOW_SIZE,
    sliding_window_size: -1,
  };
}

export function buildWebLLMAppConfig(
  prebuilt: AppConfig,
  options?: {
    mobileMode?: boolean;
    opfsSupported?: boolean;
    cacheBackend?: WebLLMCacheBackend;
    extraModelRecords?: ModelRecord[];
  },
): AppConfig {
  const existingIds = new Set(prebuilt.model_list.map((m) => m.model_id));
  const mergedExtras = [...EXTRA_WEBLLM_MODEL_RECORDS, ...(options?.extraModelRecords ?? [])];
  const extras: ModelRecord[] = [];
  for (const record of mergedExtras) {
    if (!existingIds.has(record.model_id)) {
      existingIds.add(record.model_id);
      extras.push(record);
    }
  }
  const cacheSelection = options?.cacheBackend
    ? {
        cacheBackend: options.cacheBackend,
        ...(options.cacheBackend === 'opfs' ? { opfsAccessMode: 'auto' as const } : {}),
      }
    : selectWebLLMCacheConfig(options?.mobileMode, options?.opfsSupported);

  return {
    ...prebuilt,
    ...cacheSelection,
    model_list: [...prebuilt.model_list, ...extras],
  };
}

async function resolveCompatibleModelId(
  requestedId: LLMModelId,
  appConfig: AppConfig,
  options?: { allowQuantFallback?: boolean },
): Promise<{ modelId: LLMModelId; shaderF16Supported: boolean | null }> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    return { modelId: requestedId, shaderF16Supported: null };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      return { modelId: requestedId, shaderF16Supported: null };
    }
    const shaderF16Supported = adapter.features.has('shader-f16');
    if (
      options?.allowQuantFallback !== false &&
      !shaderF16Supported &&
      /-q4f16_1-MLC$/i.test(requestedId)
    ) {
      const compatId = requestedId.replace(/-q4f16_1-MLC$/i, '-q4f32_1-MLC') as LLMModelId;
      if (appConfig.model_list.some((m) => m.model_id === compatId)) {
        return { modelId: compatId, shaderF16Supported };
      }
    }
    return { modelId: requestedId, shaderF16Supported };
  } catch {
    // Let WebLLM report adapter errors normally
    return { modelId: requestedId, shaderF16Supported: null };
  }
}

/**
 * Local in-browser LLM running via @mlc-ai/web-llm inside a dedicated WebGPU Web Worker.
 * Supports low-latency token streaming and immediate interruptGenerate() for barge-in.
 */
export class WebLLMProvider implements ILLMProvider {
  public readonly name = 'WebLLM (WebGPU Worker)';

  private worker: Worker | null = null;
  private engine: MLCEngineInterface | null = null;
  private _isReady = false;
  private _loadedModelId: LLMModelId | null = null;
  private _loadedModelSignature: string | null = null;

  public get isReady(): boolean {
    return this._isReady;
  }

  public get loadedModelId(): LLMModelId | null {
    return this._loadedModelId;
  }

  private spawnWorker(): Worker {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    const worker = new Worker(
      new URL('../../workers/llm.worker.ts', import.meta.url),
      { type: 'module' },
    );
    this.worker = worker;
    return worker;
  }

  private buildConfigSignature(config: LLMInitConfig, abliteratedAllowed: boolean): string {
    const custom =
      abliteratedAllowed && config.customGemma4Model?.enabled
        ? `${config.customGemma4Model.modelUrl.trim()}|${(config.customGemma4Model.modelLibUrl ?? '').trim()}`
        : '';
    return `${config.modelId}::${custom}`;
  }

  public async init(config: LLMInitConfig): Promise<void> {
    const abliteratedAllowed = isAbliteratedFeatureEnabled();
    const configSignature = this.buildConfigSignature(config, abliteratedAllowed);
    const customRequested = Boolean(
      abliteratedAllowed &&
        config.customGemma4Model?.enabled &&
        config.customGemma4Model.modelUrl.trim(),
    );
    const initialDisplayId = customRequested
      ? (() => {
          const parsed = normalizeCustomGemma4ModelUrl(config.customGemma4Model!.modelUrl);
          return 'error' in parsed ? config.modelId : parsed.displayId;
        })()
      : config.modelId;

    if (this.engine && this._loadedModelSignature === configSignature && this._isReady) {
      config.onProgress?.({
        modelKey: 'llm',
        label: 'WebLLM Conversational Brain',
        modelId: initialDisplayId,
        status: 'ready',
        progress: 1,
        message: `${initialDisplayId} ready on WebGPU`,
        cached: true,
        device: 'webgpu',
      });
      return;
    }

    const mobileMode = isConstrainedMobileBrowser();
    if (this.engine) {
      await this.dispose();
      if (mobileMode) {
        // Give WebKit's GPU process a brief settle window to reclaim freed Metal buffers
        await new Promise<void>((r) => setTimeout(r, 150));
      }
    }

    this._isReady = false;

    config.onProgress?.({
      modelKey: 'llm',
      label: 'WebLLM Conversational Brain',
      modelId: initialDisplayId,
      status: 'initializing',
      progress: 0.02,
      message: customRequested
        ? `Launching WebGPU worker for custom MLC model (${initialDisplayId})...`
        : `Launching WebGPU worker for ${config.modelId}...`,
      device: 'webgpu',
    });

    try {
      const { CreateWebWorkerMLCEngine, prebuiltAppConfig } = await importWithChunkRecovery(
        () => import('@mlc-ai/web-llm'),
      );
      const baseConfig = buildWebLLMAppConfig(prebuiltAppConfig, { mobileMode });
      const { modelId: resolvedBaseModelId, shaderF16Supported } = await resolveCompatibleModelId(
        config.modelId,
        baseConfig,
        { allowQuantFallback: !customRequested },
      );

      let engineModelId: string = resolvedBaseModelId;
      let progressModelId: string = resolvedBaseModelId;
      const customRecords: ModelRecord[] = [];

      if (customRequested && config.customGemma4Model) {
        const baseRecord = baseConfig.model_list.find((m) => m.model_id === resolvedBaseModelId);
        if (!baseRecord) {
          throw new Error(
            `Base WebLLM record "${resolvedBaseModelId}" not found for custom MLC checkpoint override.`,
          );
        }
        if (
          shaderF16Supported === false &&
          baseRecord.required_features?.includes('shader-f16')
        ) {
          throw new Error(
            `Selected abliterated q4f16_1 checkpoint (${initialDisplayId}) requires WebGPU shader-f16 support, which this GPU does not advertise. Disable Abliterated mode to use an FP32-compatible model.`,
          );
        }
        const normalizedPreview = normalizeCustomGemma4ModelUrl(config.customGemma4Model.modelUrl);
        if ('error' in normalizedPreview) {
          throw new Error(normalizedPreview.error);
        }
        const { includeManifest } = await probeCustomMlcRepo(
          normalizedPreview.url,
          normalizedPreview.displayId,
          baseRecord.model_manifest,
        );
        const customBuilt = buildCustomGemma4ModelRecord(baseRecord, config.customGemma4Model, {
          includeManifest,
        });
        if (customBuilt) {
          customRecords.push(customBuilt.record);
          engineModelId = customBuilt.record.model_id;
          progressModelId = customBuilt.displayId;
        }
      }

      const primaryConfig = buildWebLLMAppConfig(prebuiltAppConfig, {
        mobileMode,
        extraModelRecords: customRecords,
      });
      const chatOpts = buildWebLLMMobileChatOptions(mobileMode, resolvedBaseModelId);
      const effectiveMobileContextWindow =
        chatOpts?.context_window_size ?? MOBILE_WEBLLM_CONTEXT_WINDOW_SIZE;

      const loadWithConfig = async (appConfig: AppConfig): Promise<MLCEngineInterface> => {
        const worker = this.spawnWorker();
        return await new Promise<MLCEngineInterface>((resolve, reject) => {
          let settled = false;
          const onWorkerError = (ev: ErrorEvent) => {
            if (settled) return;
            settled = true;
            reject(new Error(ev.message || 'WebLLM worker terminated unexpectedly.'));
          };
          worker.addEventListener('error', onWorkerError, { once: true });

          CreateWebWorkerMLCEngine(
            worker,
            engineModelId,
            {
              appConfig,
              initProgressCallback: (report: InitProgressReport) => {
                const isCachedHint = /loading model from cache/i.test(report.text);
                config.onProgress?.({
                  modelKey: 'llm',
                  label: 'WebLLM Conversational Brain',
                  modelId: progressModelId,
                  status:
                    report.progress >= 1
                      ? 'ready'
                      : isCachedHint
                        ? 'initializing'
                        : 'downloading',
                  progress: Math.min(0.99, Math.max(0.02, report.progress)),
                  message: report.text,
                  cached: isCachedHint,
                  device: 'webgpu',
                });
              },
            },
            chatOpts,
          )
            .then((engine) => {
              worker.removeEventListener('error', onWorkerError);
              if (settled) return;
              settled = true;
              resolve(engine);
            })
            .catch((err) => {
              worker.removeEventListener('error', onWorkerError);
              if (settled) return;
              settled = true;
              reject(err);
            });
        });
      };

      try {
        this.engine = await loadWithConfig(primaryConfig);
      } catch (primaryErr) {
        // Only fall back to Browser Cache Storage on genuine OPFS storage/permission errors
        // (such as Private Browsing SecurityError), never on HTTP 404 or WebGPU failures.
        if (primaryConfig.cacheBackend === 'opfs' && shouldFallbackFromOpfsToCache(primaryErr)) {
          if (this.worker) {
            this.worker.terminate();
            this.worker = null;
          }
          if (mobileMode) {
            await new Promise<void>((r) => setTimeout(r, 150));
          }
          config.onProgress?.({
            modelKey: 'llm',
            label: 'WebLLM Conversational Brain',
            modelId: progressModelId,
            status: 'initializing',
            progress: 0.04,
            message: 'OPFS storage unavailable; retrying with browser Cache Storage...',
            cached: false,
            device: 'webgpu',
          });
          const fallbackConfig = buildWebLLMAppConfig(prebuiltAppConfig, {
            mobileMode,
            cacheBackend: 'cache',
            extraModelRecords: customRecords,
          });
          this.engine = await loadWithConfig(fallbackConfig);
        } else {
          throw primaryErr;
        }
      }

      this._isReady = true;
      this._loadedModelId = resolvedBaseModelId;
      this._loadedModelSignature = configSignature;

      config.onProgress?.({
        modelKey: 'llm',
        label: 'WebLLM Conversational Brain',
        modelId: progressModelId,
        status: 'ready',
        progress: 1,
        message: mobileMode
          ? `Ready on WebGPU (${effectiveMobileContextWindow} ctx mobile mode)`
          : customRequested
            ? `Custom MLC model ready on WebGPU`
            : 'Ready on WebGPU',
        device: 'webgpu',
      });
    } catch (err) {
      const errorMsg = err instanceof Error ? err.message : String(err);
      config.onProgress?.({
        modelKey: 'llm',
        label: 'WebLLM Conversational Brain',
        modelId: initialDisplayId,
        status: 'error',
        progress: 0,
        message: errorMsg,
        error: errorMsg,
        device: 'webgpu',
      });
      await this.dispose();
      throw err;
    }
  }

  public async generateStream(options: LLMGenerateOptions): Promise<LLMGenerateResult> {
    if (!this.engine || !this._isReady) {
      throw new Error('WebLLM engine is not initialized.');
    }

    const t0 = performance.now();
    let ttftMs: number | null = null;
    let fullText = '';
    let tokensGenerated = 0;
    let aborted = false;

    const onAbort = () => {
      aborted = true;
      void this.interrupt();
    };
    options.signal.addEventListener('abort', onAbort, { once: true });

    try {
      const modelId = this._loadedModelId ?? '';
      const isQwen3Hybrid = /^Qwen3(?:\.5)?-/i.test(modelId);
      const isGemma4 = isGemma4ModelId(modelId);
      const isTinySmol = /^SmolLM2-360M/i.test(modelId);
      const mobileMode = isConstrainedMobileBrowser();
      // Give thinking-capable models enough token budget to finish any internal thought
      // block and still emit their spoken answer, while keeping mobile memory tight and
      // preventing tiny 360M models from rambling or looping.
      const effectiveMaxTokens = isTinySmol
        ? Math.min(options.maxTokens ?? 120, 140)
        : mobileMode
          ? isGemma4 || isQwen3Hybrid
            ? Math.min(options.maxTokens ?? 512, 512)
            : Math.min(options.maxTokens ?? 220, 220)
          : isGemma4
            ? Math.max(options.maxTokens ?? 512, 1536)
            : isQwen3Hybrid
              ? Math.max(options.maxTokens ?? 512, 1024)
              : Math.max(options.maxTokens ?? 512, 512);

      const stream = await this.engine.chat.completions.create({
        stream: true,
        messages: options.messages.map((m) => ({
          role: m.role,
          content: m.content,
        })),
        temperature: isTinySmol ? Math.min(options.temperature ?? 0.55, 0.6) : (options.temperature ?? 0.68),
        max_tokens: effectiveMaxTokens,
        top_p: 0.9,
        ...(isTinySmol
          ? {
              frequency_penalty: 0.45,
              presence_penalty: 0.35,
              repetition_penalty: 1.18,
            }
          : {}),
        ...(isQwen3Hybrid ? { extra_body: { enable_thinking: false } } : {}),
      });

      for await (const chunk of stream) {
        if (options.signal.aborted || aborted) {
          aborted = true;
          break;
        }
        const delta = chunk.choices[0]?.delta?.content ?? '';
        if (delta) {
          if (ttftMs === null) {
            ttftMs = Math.round(performance.now() - t0);
          }
          tokensGenerated += 1;
          fullText += delta;
          options.onToken(delta, options.turnId);
        }
      }
    } catch (err) {
      if (options.signal.aborted || aborted) {
        aborted = true;
      } else {
        throw err;
      }
    } finally {
      options.signal.removeEventListener('abort', onAbort);
    }

    return {
      turnId: options.turnId,
      fullText,
      ttftMs,
      totalMs: Math.round(performance.now() - t0),
      tokensGenerated,
      aborted,
    };
  }

  public async interrupt(): Promise<void> {
    if (!this.engine) return;
    try {
      await this.engine.interruptGenerate();
    } catch {
      // Ignore if no active generation is in flight
    }
  }

  public async resetChat(): Promise<void> {
    if (!this.engine) return;
    try {
      await this.engine.resetChat();
    } catch {
      // Ignore reset errors
    }
  }

  public async dispose(): Promise<void> {
    this._isReady = false;
    this._loadedModelId = null;
    this._loadedModelSignature = null;
    if (this.engine) {
      await this.interrupt();
      await this.resetChat();
      try {
        await this.engine.unload();
      } catch {
        // Ignore unload errors
      }
      this.engine = null;
    }
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
  }
}
