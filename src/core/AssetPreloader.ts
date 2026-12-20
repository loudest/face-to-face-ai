import {
  AVATAR_ASSET_VERSION,
  PERSONA_PORTRAIT_CONFIGS,
  getPersonaAvatarUrls,
} from '../avatar/PhotorealHumanAvatar';
import { PERSONA_PRESETS, normalizePersonaId } from '../config/personas';
import { isConstrainedMobileBrowser } from './PlatformProfile';

export const STATIC_ML_PRELOAD_URLS: readonly string[] = [
  '/vad/silero_vad_v5.onnx',
  '/vad/vad.worklet.bundle.min.js',
  '/ort/ort-wasm-threaded.js',
  '/ort/ort-wasm-threaded.worker.js',
  '/ort-tf/ort-wasm-simd-threaded.jsep.mjs',
  '/ort/ort-wasm-simd-threaded.wasm',
  '/ort-tf/ort-wasm-simd-threaded.jsep.wasm',
];

export interface PreloadPlan {
  immediateImages: string[];
  deferredImages: string[];
  runtimeAssets: string[];
}

export interface AssetPreloadOptions {
  signal?: AbortSignal;
  includeRuntimeAssets?: boolean;
  imageLoader?: (url: string, signal?: AbortSignal) => Promise<void>;
  assetFetcher?: (url: string, signal?: AbortSignal) => Promise<void>;
  scheduleIdle?: (cb: () => void) => () => void;
}

interface NetworkInfoLike {
  saveData?: boolean;
  effectiveType?: string;
}

const preloadedUrls = new Set<string>();

export function resetAssetPreloadCacheForTesting(): void {
  preloadedUrls.clear();
}

export function shouldSkipHeavyRuntimePreload(): boolean {
  if (isConstrainedMobileBrowser()) return true;
  if (typeof navigator === 'undefined') return false;
  const conn = (navigator as Navigator & { connection?: NetworkInfoLike }).connection;
  if (!conn) return false;
  if (conn.saveData) return true;
  if (conn.effectiveType === 'slow-2g' || conn.effectiveType === '2g') return true;
  return false;
}

/**
 * Builds an ordered page-asset preload plan prioritized around the active persona:
 * 1. Immediate images: all 6 keyframes for the active persona (+ neutral portraits for others on desktop)
 * 2. Deferred images: remaining blink/smile/viseme keyframes for inactive personas (skipped on constrained mobile/iOS)
 * 3. Runtime assets: static local VAD & ONNX WASM assets served same-origin (skipped on constrained mobile/iOS or slow connections)
 */
export function buildPageAssetPreloadPlan(
  activePersonaId: string,
  options?: { includeRuntimeAssets?: boolean; mobileMode?: boolean },
): PreloadPlan {
  const activeId = normalizePersonaId(activePersonaId);
  const mobileMode = options?.mobileMode ?? isConstrainedMobileBrowser();
  const orderedIds = [
    activeId,
    ...PERSONA_PRESETS.map((p) => p.id).filter((id) => id !== activeId),
  ];

  const immediateSet = new Set<string>();
  const deferredSet = new Set<string>();

  for (const url of getPersonaAvatarUrls(activeId)) {
    immediateSet.add(url);
  }

  if (!mobileMode) {
    for (const id of orderedIds) {
      if (id === activeId) continue;
      const cfg = PERSONA_PORTRAIT_CONFIGS[id];
      if (cfg) {
        immediateSet.add(`${cfg.basePath}/neutral.jpg?v=${AVATAR_ASSET_VERSION}`);
      }
      for (const url of getPersonaAvatarUrls(id)) {
        if (!immediateSet.has(url)) {
          deferredSet.add(url);
        }
      }
    }
  }

  const includeRuntime =
    options?.includeRuntimeAssets ?? (!mobileMode && !shouldSkipHeavyRuntimePreload());
  return {
    immediateImages: Array.from(immediateSet),
    deferredImages: Array.from(deferredSet),
    runtimeAssets: includeRuntime ? [...STATIC_ML_PRELOAD_URLS] : [],
  };
}

function defaultLoadImage(url: string, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted || typeof Image === 'undefined') {
    return Promise.resolve();
  }
  return new Promise<void>((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.decoding = 'async';

    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', onAbort);
      resolve();
    };
    const onAbort = () => done();
    signal?.addEventListener('abort', onAbort, { once: true });

    img.onload = () => {
      if (!isConstrainedMobileBrowser() && typeof img.decode === 'function') {
        void img.decode().catch(() => {}).finally(done);
      } else {
        done();
      }
    };
    img.onerror = done;
    img.src = url;
  });
}

async function defaultFetchRuntimeAsset(url: string, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted || typeof fetch !== 'function') return;
  try {
    const init: RequestInit & { priority?: 'low' | 'high' | 'auto' } = {
      method: 'GET',
      credentials: 'same-origin',
      cache: 'force-cache',
      signal,
      priority: 'low',
    };
    const resp = await fetch(url, init);
    if (resp.ok) {
      // Drain body cleanly so the browser commits the full response to HTTP cache
      await resp.arrayBuffer();
    }
  } catch {
    // Non-fatal: runtime loaders will fetch on demand if preloading was aborted or offline
  }
}

function defaultScheduleIdle(cb: () => void): () => void {
  if (typeof window !== 'undefined' && 'requestIdleCallback' in window) {
    const idleWin = window as Window & {
      requestIdleCallback: (fn: () => void, opts?: { timeout: number }) => number;
      cancelIdleCallback: (id: number) => void;
    };
    const id = idleWin.requestIdleCallback(cb, { timeout: 1500 });
    return () => idleWin.cancelIdleCallback(id);
  }
  const timer = globalThis.setTimeout(cb, 250);
  return () => globalThis.clearTimeout(timer);
}

async function runPool(
  urls: string[],
  concurrency: number,
  worker: (url: string) => Promise<void>,
  signal?: AbortSignal,
): Promise<void> {
  const pending = urls.filter((u) => !preloadedUrls.has(u));
  if (pending.length === 0) return;

  let cursor = 0;
  const workers = Array.from({ length: Math.min(concurrency, pending.length) }, async () => {
    while (cursor < pending.length) {
      if (signal?.aborted) return;
      const url = pending[cursor++];
      await worker(url);
      if (!signal?.aborted) {
        preloadedUrls.add(url);
      }
    }
  });
  await Promise.all(workers);
}

/**
 * Starts phased background preloading of avatar keyframes and local static ML assets
 * without blocking initial render or GPU/WebGL startup.
 */
export function preloadPageAssets(
  activePersonaId: string,
  options: AssetPreloadOptions = {},
): Promise<void> {
  const signal = options.signal;
  if (signal?.aborted) return Promise.resolve();

  const mobileMode = isConstrainedMobileBrowser();
  const plan = buildPageAssetPreloadPlan(activePersonaId, {
    includeRuntimeAssets: options.includeRuntimeAssets,
    mobileMode: options.includeRuntimeAssets === undefined ? mobileMode : false,
  });
  const loadImage = options.imageLoader ?? defaultLoadImage;
  const fetchAsset = options.assetFetcher ?? defaultFetchRuntimeAsset;
  const scheduleIdle = options.scheduleIdle ?? defaultScheduleIdle;

  return (async () => {
    // Phase 1: Active persona keyframes (+ inactive persona neutral portraits on desktop)
    await runPool(plan.immediateImages, mobileMode ? 2 : 4, (url) => loadImage(url, signal), signal);
    if (signal?.aborted) return;
    if (plan.deferredImages.length === 0 && plan.runtimeAssets.length === 0) return;

    // Wait for browser idle before fetching secondary expression frames and WASM/ONNX assets
    await new Promise<void>((resolve) => {
      if (signal?.aborted) {
        resolve();
        return;
      }
      let cancelIdle: (() => void) | null = null;
      const onAbort = () => {
        cancelIdle?.();
        resolve();
      };
      signal?.addEventListener('abort', onAbort, { once: true });
      cancelIdle = scheduleIdle(() => {
        signal?.removeEventListener('abort', onAbort);
        resolve();
      });
    });
    if (signal?.aborted) return;

    // Phase 2: Remaining expression/viseme keyframes for inactive personas
    await runPool(plan.deferredImages, 3, (url) => loadImage(url, signal), signal);
    if (signal?.aborted) return;

    // Phase 3: Same-origin VAD and ONNX Runtime assets warmed into HTTP cache
    await runPool(plan.runtimeAssets, 2, (url) => fetchAsset(url, signal), signal);
  })();
}
