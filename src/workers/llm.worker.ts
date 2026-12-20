import { WebWorkerMLCEngineHandler } from '@mlc-ai/web-llm';
import { isConstrainedMobileBrowser } from '../core/PlatformProfile';

/**
 * Older MLC-LLM repositories (e.g. Sandoche/Llama-3.2-1B-Instruct-abliterated-q4f16_1-MLC)
 * only publish `ndarray-cache.json`, while newer @mlc-ai/web-llm versions request
 * `tensor-cache.json`. Returns the sibling `ndarray-cache.json` URL when `url` targets
 * `tensor-cache.json`, or null otherwise.
 */
export function toLegacyNdarrayCacheUrl(url: string): string | null {
  try {
    const parsed = new URL(url, 'https://localhost');
    if (!parsed.pathname.endsWith('/tensor-cache.json')) {
      return null;
    }
    parsed.pathname = `${parsed.pathname.slice(0, -'/tensor-cache.json'.length)}/ndarray-cache.json`;
    return parsed.href;
  } catch {
    return null;
  }
}

function extractRequestUrl(input: RequestInfo | URL): string {
  if (typeof input === 'string') return input;
  if (input instanceof URL) return input.href;
  return input.url;
}

function isHeavyArtifactUrl(url: string): boolean {
  return /(?:params_shard_|\.(?:bin|wasm)(?:$|[?#]))/i.test(url);
}

/**
 * Installs WebLLM worker fetch/Cache shims:
 * 1. Always (desktop + iOS): falls back from 404 `tensor-cache.json` to legacy
 *    `ndarray-cache.json` across both `fetch` (OPFS/IndexedDB) and `Cache.prototype.add`
 *    (Browser Cache Storage), preventing WebKit `TypeError: Response is not OK` errors
 *    on valid legacy MLC checkpoints.
 * 2. On iOS/mobile WebKit browsers: serializes large binary shard/WASM downloads to
 *    1 in-flight stream at a time with brief GC yields to prevent Jetsam OOM tab kills.
 */
export function installWebLLMWorkerShims(
  scope: {
    fetch?: typeof globalThis.fetch;
    Cache?: typeof Cache;
    setTimeout?: typeof globalThis.setTimeout;
  } = globalThis,
  mobileMode: boolean = isConstrainedMobileBrowser(),
): void {
  const scheduleTimeout = scope.setTimeout?.bind(scope) ?? globalThis.setTimeout.bind(globalThis);

  let tail: Promise<void> = Promise.resolve();
  const acquireSlot = async (): Promise<() => void> => {
    let releaseSelf!: () => void;
    const next = new Promise<void>((resolve) => {
      releaseSelf = resolve;
    });
    const prev = tail;
    tail = prev.then(() => next);
    await prev;

    let released = false;
    return () => {
      if (released) return;
      released = true;
      scheduleTimeout(releaseSelf, 20);
    };
  };

  if (typeof scope.fetch === 'function') {
    const nativeFetch = scope.fetch.bind(scope);
    scope.fetch = async (
      input: RequestInfo | URL,
      init?: RequestInit,
    ): Promise<Response> => {
      const url = extractRequestUrl(input);
      const legacyUrl = toLegacyNdarrayCacheUrl(url);

      if (legacyUrl) {
        const primaryResp = await nativeFetch(input, init);
        if (primaryResp.status !== 404) {
          return primaryResp;
        }
        const fallbackInit: RequestInit | undefined =
          init ??
          (typeof Request !== 'undefined' && input instanceof Request
            ? { signal: input.signal, mode: input.mode, credentials: input.credentials }
            : undefined);
        const legacyResp = await nativeFetch(legacyUrl, fallbackInit);
        return legacyResp.ok ? legacyResp : primaryResp;
      }

      if (!mobileMode || !isHeavyArtifactUrl(url)) {
        return nativeFetch(input, init);
      }

      const release = await acquireSlot();
      try {
        const response = await nativeFetch(input, init);
        if (!response.ok || !response.body || typeof ReadableStream === 'undefined') {
          release();
          return response;
        }

        const reader = response.body.getReader();
        const gatedStream = new ReadableStream<Uint8Array>({
          async pull(controller) {
            try {
              const { done, value } = await reader.read();
              if (done) {
                controller.close();
                release();
              } else {
                controller.enqueue(value);
              }
            } catch (err) {
              controller.error(err);
              release();
            }
          },
          cancel(reason) {
            release();
            return reader.cancel(reason);
          },
        });

        return new Response(gatedStream, {
          status: response.status,
          statusText: response.statusText,
          headers: response.headers,
        });
      } catch (err) {
        release();
        throw err;
      }
    };
  }

  if (typeof scope.Cache !== 'undefined' && typeof scope.Cache.prototype?.add === 'function') {
    const nativeCacheAdd = scope.Cache.prototype.add;
    scope.Cache.prototype.add = async function (
      this: Cache,
      request: RequestInfo | URL,
    ): Promise<void> {
      const url = extractRequestUrl(request);
      const legacyUrl = toLegacyNdarrayCacheUrl(url);

      if (legacyUrl && typeof scope.fetch === 'function') {
        const resp = await scope.fetch(request);
        if (!resp.ok) {
          throw new TypeError(`Response is not OK (${resp.status}) for ${url}`);
        }
        // Materialize a clean non-redirected 200 JSON Response so WebKit Cache.put
        // always accepts entries loaded via the ndarray-cache.json fallback.
        const bodyBytes = await resp.arrayBuffer();
        const cleanResponse = new Response(bodyBytes, {
          status: 200,
          statusText: 'OK',
          headers: {
            'Content-Type': resp.headers.get('Content-Type') || 'application/json',
          },
        });
        await this.put(request, cleanResponse);
        return;
      }

      if (!mobileMode || !isHeavyArtifactUrl(url)) {
        return nativeCacheAdd.call(this, request);
      }

      const release = await acquireSlot();
      try {
        await nativeCacheAdd.call(this, request);
      } finally {
        release();
      }
    };
  }
}

// Guard worker runtime bootstrapping so pure helpers can be imported cleanly in Vitest.
if (
  typeof self !== 'undefined' &&
  typeof (self as { document?: unknown }).document === 'undefined' &&
  typeof (self as { postMessage?: unknown }).postMessage === 'function'
) {
  installWebLLMWorkerShims();
  const handler = new WebWorkerMLCEngineHandler();
  self.onmessage = (msg: MessageEvent) => {
    handler.onmessage(msg);
  };
}
