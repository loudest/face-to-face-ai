// Sharded model download (Cache Storage backed) and upload into GPU buffers.
import { isConstrainedMobileBrowser } from '../../../../core/PlatformProfile';
import type { Gpu } from './device';

export interface TensorInfo {
  dtype: 'f32' | 'f16' | 'bf16' | 'q8' | 'q4';
  shape: number[];
  shard: number;
  offset: number;
  nbytes: number;
  scales_offset?: number;
  scales_nbytes?: number;
  host?: boolean;
}

export interface Manifest {
  format: string;
  model: string;
  meta: Record<string, unknown>;
  shards: string[];
  tensors: Record<string, TensorInfo>;
}

export interface GpuTensor {
  buf: GPUBuffer;
  scales?: GPUBuffer;
  /** 'h8': a codec matrix repacked to k-major f16 for the gemm_h8 kernels (src/gpu/h8.ts). */
  dtype: TensorInfo['dtype'] | 'h8';
  shape: number[];
}

export interface Model {
  meta: Record<string, unknown>;
  t: Map<string, GpuTensor>;
  host: Map<string, Float32Array>;
  get(name: string): GpuTensor;
  has(name: string): boolean;
}

/** One model's progress: tensor bytes in so far (cached or not) of `total`, and how many came over the network. */
export type Progress = (p: { model: string; loaded: number; total: number; fetched: number }) => void;

/** Models that load together (init: backbone + zac; a clip voice: encoder + teacher), as one readout. */
export interface LoadProgress {
  models: string[];
  loaded: number;
  total: number;
  /** Bytes that came over the network (the rest came from Cache Storage): a page's download rate. */
  fetched: number;
}

export const CACHE_NAME = 'zonos3-web-models-v6';
export const ZONOS3_WEB_PINNED_COMMIT = '8843977b1f3340c2bd8d7082692809ad5189e33c';
export const DEFAULT_ZONOS3_WEB_BASE_URL =
  `https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/${ZONOS3_WEB_PINNED_COMMIT}/web/`;

const MAX_ZONOS_SHARD_BYTES = 512 * 1024 * 1024;
const MAX_ZONOS_AUX_BYTES = 128 * 1024 * 1024;
const MAX_ZONOS_JSON_BYTES = 16 * 1024 * 1024;

/**
 * Validates that a ZONOS3-Mini model base URL points only to a same-origin relative path
 * (no protocol-relative `//` or `..` traversal) or an HTTPS Hugging Face origin without
 * embedded credentials. Prevents arbitrary-origin model hijacking via `?models=` or config.
 */
export function assertSafeZonosModelsBaseUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    throw new Error('ZONOS3 model base URL cannot be empty.');
  }
  if (trimmed.startsWith('/')) {
    if (trimmed.startsWith('//') || trimmed.includes('..') || /[\r\n\0]/.test(trimmed)) {
      throw new Error('Invalid relative ZONOS3 model base path.');
    }
    return trimmed.endsWith('/') ? trimmed : `${trimmed}/`;
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error('Invalid ZONOS3 model base URL.');
  }
  if (parsed.protocol !== 'https:') {
    throw new Error('ZONOS3 model base URL must use HTTPS.');
  }
  if (parsed.username || parsed.password) {
    throw new Error('ZONOS3 model base URL must not contain embedded credentials.');
  }
  const host = parsed.hostname.toLowerCase();
  const allowedHost =
    host === 'huggingface.co' || host.endsWith('.huggingface.co') || host.endsWith('.hf.co');
  if (!allowedHost) {
    throw new Error(`Untrusted ZONOS3 model host "${host}". Only huggingface.co is permitted.`);
  }
  const normalized = parsed.href;
  return normalized.endsWith('/') ? normalized : `${normalized}/`;
}

/** Deletes stale model caches once per context. */
let pruned: Promise<void> | null = null;

/** `?models=` when validated as safe, else the pinned Hugging Face ZONOS3-Mini web export directory. */
export function modelsBaseUrl(): string {
  const loc = typeof location === 'undefined' ? undefined : location;
  const q = loc ? new URLSearchParams(loc.search).get('models') : null;
  if (q) {
    try {
      return assertSafeZonosModelsBaseUrl(q);
    } catch {
      return DEFAULT_ZONOS3_WEB_BASE_URL;
    }
  }
  return DEFAULT_ZONOS3_WEB_BASE_URL;
}

async function openModelCache(useCache: boolean): Promise<Cache | null> {
  if (!useCache || typeof caches === 'undefined') return null;
  await (pruned ??= caches.keys()
    .then(ks => Promise.all(
      ks
        .filter(k => (k.startsWith('zonos3-web-models-') || k.startsWith('zonos3-models-')) && k !== CACHE_NAME)
        .map(k => caches.delete(k)),
    ))
    .then(() => {}));
  return caches.open(CACHE_NAME);
}

/** `cache: false` reads straight from the network (e.g. weights bundled in a browser extension, where a Cache Storage
 *  copy would only duplicate files already on disk). */
async function cachedFetch(url: string, onBytes: (n: number, network: boolean) => void, useCache = true): Promise<ArrayBuffer> {
  const cache = await openModelCache(useCache);
  const hit = cache ? await cache.match(url) : undefined;
  if (hit) {
    const buf = await hit.arrayBuffer();
    onBytes(buf.byteLength, false);
    return buf;
  }
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`failed to fetch ${url}: ${res.status}`);
  const len = Number(res.headers.get('content-length') ?? 0);
  if (Number.isFinite(len) && len > MAX_ZONOS_SHARD_BYTES) {
    throw new Error(`refusing oversized shard ${url} (${len} bytes)`);
  }
  const reader = res.body.getReader();
  let out: Uint8Array;
  let got = 0;

  if (len > 0 && Number.isFinite(len)) {
    // Pre-allocate once when Content-Length is known so we never keep a duplicate chunks[] array in RAM.
    out = new Uint8Array(len);
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.byteLength > MAX_ZONOS_SHARD_BYTES) {
        await reader.cancel().catch(() => {});
        throw new Error(`refusing oversized shard stream ${url}`);
      }
      if (got + value.byteLength > out.byteLength) {
        const grown = new Uint8Array(got + value.byteLength);
        grown.set(out.subarray(0, got), 0);
        out = grown;
      }
      out.set(value, got);
      got += value.byteLength;
      onBytes(value.byteLength, true);
    }
    if (got !== len) throw new Error(`failed to fetch ${url}: truncated (${got}/${len})`);
  } else {
    const chunks: Uint8Array[] = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.byteLength > MAX_ZONOS_SHARD_BYTES) {
        await reader.cancel().catch(() => {});
        throw new Error(`refusing oversized shard stream ${url}`);
      }
      chunks.push(value);
      got += value.byteLength;
      onBytes(value.byteLength, true);
    }
    out = new Uint8Array(got);
    let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.byteLength; }
    chunks.length = 0;
  }

  // Cache Storage is a best-effort copy: a full quota (or a storage error) must not fail the model load.
  // Pass `out` directly (no `out.slice()` third copy) so peak shard RAM stays minimal on mobile WebKit.
  if (cache) {
    try {
      const cacheView = new Uint8Array(out.buffer as ArrayBuffer, out.byteOffset, out.byteLength);
      await cache.put(url, new Response(cacheView, { headers: { 'content-type': 'application/octet-stream' } }));
    } catch (e) {
      console.warn(`zonos3-web: not caching ${url}:`, e);
    }
  }
  return out.buffer as ArrayBuffer;
}

export async function cachedFetchBytes(url: string, useCache = true): Promise<ArrayBuffer | null> {
  const cache = await openModelCache(useCache);
  const hit = cache ? await cache.match(url) : undefined;
  if (hit) return hit.arrayBuffer();
  const res = await fetch(url);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`failed to fetch ${url}: ${res.status}`);
  const cl = Number(res.headers.get('content-length') ?? 0);
  if (Number.isFinite(cl) && cl > MAX_ZONOS_AUX_BYTES) {
    throw new Error(`refusing oversized asset ${url}`);
  }
  const buf = await res.arrayBuffer();
  if (buf.byteLength > MAX_ZONOS_AUX_BYTES) {
    throw new Error(`refusing oversized asset ${url}`);
  }
  if (cache) {
    try {
      await cache.put(url, new Response(buf.slice(0), { headers: { 'content-type': 'application/octet-stream' } }));
    } catch {
      // Best-effort offline cache
    }
  }
  return buf;
}

export async function cachedFetchText(url: string, useCache = true): Promise<string | null> {
  const buf = await cachedFetchBytes(url, useCache);
  if (!buf) return null;
  return new TextDecoder().decode(buf);
}

export async function fetchJson<T>(url: string, useCache = true): Promise<T> {
  const cache = await openModelCache(useCache);
  const hit = cache ? await cache.match(url) : undefined;
  if (hit) return hit.json() as Promise<T>;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`failed to fetch ${url}: ${res.status}`);
  const text = await res.text();
  if (text.length > MAX_ZONOS_JSON_BYTES) {
    throw new Error(`refusing oversized JSON document ${url}`);
  }
  if (cache) {
    try {
      await cache.put(url, new Response(text, { headers: { 'content-type': 'application/json' } }));
    } catch {
      // Best-effort offline cache
    }
  }
  return JSON.parse(text) as T;
}

/** Bytes a model's tensors take (its shards hold them plus alignment padding): the unit of every progress readout. */
function modelBytes(man: Manifest): number {
  let n = 0;
  for (const ti of Object.values(man.tensors)) n += ti.nbytes + (ti.scales_nbytes ?? 0);
  return n;
}

/** Manifests read once per worker: a readout reads them before its models load, so its total is set from the start. */
const manifests = new Map<string, Promise<Manifest>>();

function fetchManifest(dir: string, name: string): Promise<Manifest> {
  let m = manifests.get(dir);
  if (!m) {
    m = fetchJson<Manifest>(dir + 'manifest.json').then(man => {
      if (man.format !== 'zonos3-web-v1') throw new Error(`bad manifest format for ${name}`);
      return man;
    });
    m.catch(() => manifests.delete(dir));   // a failed read is retried by the next load
    manifests.set(dir, m);
  }
  return m;
}

/**
 * One readout for models that load together: pass the returned callback to each of their loadModel calls. Their
 * manifests are read first, so `total` is the whole set's from the first readout; readouts come at most every 100 ms,
 * plus the last one.
 */
export async function batchProgress(baseUrl: string, names: string[], report?: (p: LoadProgress) => void): Promise<Progress | undefined> {
  if (!report) return undefined;
  const totals = await Promise.all(names.map(n => fetchManifest(new URL(n + '/', baseUrl).href, n).then(modelBytes)));
  const total = totals.reduce((a, b) => a + b, 0);
  const loaded = new Map<string, number>();
  const fetched = new Map<string, number>();
  let last = -Infinity;
  return p => {
    loaded.set(p.model, p.loaded);
    fetched.set(p.model, p.fetched);
    let l = 0;
    let f = 0;
    for (const v of loaded.values()) l += v;
    for (const v of fetched.values()) f += v;
    const now = performance.now();
    if (l < total && now - last < 100) return;
    last = now;
    report({ models: names, loaded: l, total, fetched: f });
  };
}

export async function loadModel(gpu: Gpu, baseUrl: string, name: string, onProgress?: Progress, useCache = true): Promise<Model> {
  const dir = new URL(name + '/', baseUrl).href;
  const man = await fetchManifest(dir, name);
  const byShard: [string, TensorInfo][][] = man.shards.map(() => []);
  for (const [tn, ti] of Object.entries(man.tensors)) byShard[ti.shard].push([tn, ti]);
  const total = modelBytes(man);
  // Done shards plus the bytes of the one in flight (raw shard bytes include padding: capped at its tensor bytes).
  let loaded = 0;
  let shardBytes = 0;
  let shardGot = 0;
  let fetched = 0;
  const report = () => onProgress?.({ model: name, loaded: Math.min(loaded + Math.min(shardGot, shardBytes), total), total, fetched });
  report();
  const t = new Map<string, GpuTensor>();
  const host = new Map<string, Float32Array>();
  const dev = gpu.device;
  const mobileMode = isConstrainedMobileBrowser();
  const upload = (data: ArrayBuffer, off: number, n: number, label: string) => {
    const size = Math.max(16, Math.ceil(n / 16) * 16);
    const b = dev.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      mappedAtCreation: true,
      label,
    });
    // Direct copy into mapped creation range avoids WebKit/Metal queueing 64 MB of extra writeBuffer staging copies.
    new Uint8Array(b.getMappedRange(), 0, n).set(new Uint8Array(data, off, n));
    b.unmap();
    return b;
  };
  for (let s = 0; s < man.shards.length; s++) {
    shardBytes = byShard[s].reduce((a, [, ti]) => a + ti.nbytes + (ti.scales_nbytes ?? 0), 0);
    shardGot = 0;
    let data: ArrayBuffer | null = await cachedFetch(dir + man.shards[s], (n, network) => {
      shardGot += n;
      if (network) fetched += n;
      report();
    }, useCache);
    loaded += shardBytes;
    shardGot = 0;
    for (const [tn, ti] of byShard[s]) {
      if (ti.host) {
        host.set(tn, new Float32Array(data.slice(ti.offset, ti.offset + ti.nbytes)));
        continue;
      }
      const g: GpuTensor = { buf: upload(data, ti.offset, ti.nbytes, tn), dtype: ti.dtype, shape: ti.shape };
      if (ti.dtype === 'q8' || ti.dtype === 'q4') g.scales = upload(data, ti.scales_offset!, ti.scales_nbytes!, tn + '.scales');
      t.set(tn, g);
    }
    // Explicitly release the shard ArrayBuffer and yield briefly on mobile so JavaScriptCore GC
    // reclaims each 64-96 MB CPU buffer before reading the next shard from Cache Storage.
    byShard[s].length = 0;
    data = null;
    await dev.queue.onSubmittedWorkDone();
    if (mobileMode) {
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    report();
  }
  return {
    meta: man.meta,
    t,
    host,
    get(n: string) {
      const v = t.get(n);
      if (!v) throw new Error(`${name}: missing tensor '${n}'`);
      return v;
    },
    has(n: string) { return t.has(n); },
  };
}
