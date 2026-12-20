// Main-thread facade of the in-browser ZONOS3-Mini WebGPU engine.
// Lazily spawns the engine worker and codec worker on init() and terminates both on dispose()
// so End Call immediately releases all WebGPU VRAM and buffers.
import { DEFAULT_ZONOS3_WEB_BASE_URL, type LoadProgress } from './gpu/weights';
import type { InMsg, OutMsg } from './worker';

export type Progress = LoadProgress;
export type EngineStatus = { phase: 'voices' | 'weights' | 'compiling'; message: string };

interface Pending {
  resolve: (r: Response) => void;
  reject: (e: unknown) => void;
  controller?: ReadableStreamDefaultController<Uint8Array>;
}

export interface InitOptions {
  /** Base URL for the ZONOS3-Mini web export directory (defaults to pinned Hugging Face commit). */
  base?: string;
  /** Keep downloaded shards in Browser Cache Storage (default true). */
  cache?: boolean;
  /** Optional status phase notifications (voices, weights, shader compilation). */
  onStatus?: (status: EngineStatus) => void;
  /** Optional fatal GPU device-lost handler after init. */
  onFatal?: (message: string) => void;
}

export class Zonos3WebClient {
  private worker: Worker | null = null;
  private codecWorker: Worker | null = null;
  private pending = new Map<number, Pending>();
  private nextId = 1;
  private ready = false;
  private initPromise: Promise<void> | null = null;
  private initResolve: (() => void) | null = null;
  private initReject: ((e: Error) => void) | null = null;
  private disposeResolve: (() => void) | null = null;
  private onProgress: ((p: Progress) => void) | null = null;
  private onStatus: ((s: EngineStatus) => void) | null = null;
  private onFatal: ((m: string) => void) | null = null;

  public get isReady(): boolean {
    return this.ready;
  }

  private send(m: InMsg, transfer: Transferable[] = []): void {
    this.worker?.postMessage(m, transfer);
  }

  public init(progress: (p: Progress) => void, opts: InitOptions = {}): Promise<void> {
    this.onProgress = progress;
    this.onStatus = opts.onStatus ?? null;
    this.onFatal = opts.onFatal ?? null;

    this.initPromise ??= (async () => {
      if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
        throw new Error('WebGPU is not available in this browser. Enable hardware acceleration in Chrome or Edge.');
      }
      if (typeof Worker === 'undefined') {
        throw new Error('Web Workers are not available in this environment.');
      }

      const base = opts.base ?? DEFAULT_ZONOS3_WEB_BASE_URL;
      const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      const codecWorker = new Worker(new URL('./codec-worker.ts', import.meta.url), { type: 'module' });
      this.worker = worker;
      this.codecWorker = codecWorker;

      const started = Promise.withResolvers<void>();
      this.initResolve = started.resolve;
      this.initReject = started.reject;

      worker.onmessage = (ev: MessageEvent<OutMsg>) => {
        const m = ev.data;
        switch (m.type) {
          case 'progress': {
            const { type: _, ...p } = m;
            if (!this.ready) this.onProgress?.(p);
            break;
          }
          case 'status':
            this.onStatus?.({ phase: m.phase, message: m.message });
            break;
          case 'ready':
            this.ready = true;
            this.initResolve?.();
            break;
          case 'disposed':
            this.disposeResolve?.();
            this.disposeResolve = null;
            break;
          case 'fatal':
            if (!this.ready) this.initReject?.(new Error(m.message));
            else this.onFatal?.(m.message);
            break;
          case 'res': {
            const p = this.pending.get(m.id);
            if (!p) break;
            const body = new ReadableStream<Uint8Array>({
              start: (c) => {
                p.controller = c;
              },
            });
            p.resolve(new Response(body, { status: m.status, headers: m.headers }));
            break;
          }
          case 'chunk':
            this.pending.get(m.id)?.controller?.enqueue(new Uint8Array(m.data));
            break;
          case 'end':
            this.pending.get(m.id)?.controller?.close();
            this.pending.delete(m.id);
            break;
        }
      };

      worker.onerror = (ev) => {
        const msg = ev.message || 'ZONOS3-Mini engine worker failed to start';
        if (!this.ready) this.initReject?.(new Error(msg));
        else this.onFatal?.(msg);
      };

      codecWorker.onerror = (ev) => {
        const msg = 'ZONOS3-Mini codec worker failed: ' + (ev.message || 'did not start');
        if (!this.ready) this.initReject?.(new Error(msg));
        else this.onFatal?.(msg);
      };

      const ch = new MessageChannel();
      codecWorker.postMessage({ type: 'port' }, [ch.port2]);
      // Default voices ship pre-encoded .codes.npy and .embedding.npy, so skip downloading raw preview clips
      this.send({ type: 'init', base, cache: opts.cache ?? true, voicesPcm: {}, codecPort: ch.port1 }, [ch.port1]);

      await started.promise;
    })().catch((e) => {
      this.dispose();
      throw e;
    });

    return this.initPromise;
  }

  public async localFetch(input: string, init?: RequestInit): Promise<Response> {
    if (!this.worker || !this.ready) {
      throw new Error('ZONOS3-Mini WebGPU engine is not initialized.');
    }

    const origin = typeof location !== 'undefined' ? location.href : 'http://localhost/';
    const url = new URL(input, origin);
    const path = url.pathname + url.search;
    const method = (init?.method ?? 'GET').toUpperCase();
    const headers: Record<string, string> = {};
    new Headers(init?.headers).forEach((v, k) => {
      headers[k.toLowerCase()] = v;
    });

    let body: ArrayBuffer | null = null;
    if (init?.body !== undefined && init.body !== null) {
      body = await new Response(init.body).arrayBuffer();
    }
    if (body && body.byteLength === 0) body = null;

    const signal = init?.signal ?? null;
    const id = this.nextId++;
    const { promise, resolve, reject } = Promise.withResolvers<Response>();
    const p: Pending = { resolve, reject };
    this.pending.set(id, p);

    if (signal) {
      const onAbort = () => {
        this.send({ type: 'abort', id });
        const err = new DOMException('The operation was aborted.', 'AbortError');
        if (p.controller) {
          try {
            p.controller.error(err);
          } catch {
            // Already closed
          }
        } else {
          reject(err);
        }
        this.pending.delete(id);
      };
      if (signal.aborted) {
        onAbort();
        return promise;
      }
      signal.addEventListener('abort', onAbort, { once: true });
    }

    const transfer: Transferable[] = [];
    if (body) transfer.push(body);
    this.send({ type: 'req', id, method, path, headers, body }, transfer);
    return promise;
  }

  /**
   * Cleanly destroys the worker's WebGPU device before terminating workers so iOS WebKit / Metal
   * immediately reclaims the ~900 MB GPU heap before another WebGPU engine (e.g. WebLLM) loads.
   */
  public async disposeAsync(): Promise<void> {
    const err = new DOMException('ZONOS3-Mini engine disposed.', 'AbortError');
    for (const p of this.pending.values()) {
      if (p.controller) {
        try {
          p.controller.error(err);
        } catch {
          // Already closed
        }
      } else {
        p.reject(err);
      }
    }
    this.pending.clear();

    const activeWorker = this.worker;
    if (activeWorker) {
      await new Promise<void>((resolve) => {
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          this.disposeResolve = null;
          clearTimeout(timer);
          resolve();
        };
        const timer = setTimeout(finish, 250);
        this.disposeResolve = finish;
        try {
          activeWorker.postMessage({ type: 'dispose' });
        } catch {
          finish();
        }
      });
    }

    this.dispose();
  }

  public dispose(): void {
    const err = new DOMException('ZONOS3-Mini engine disposed.', 'AbortError');
    for (const p of this.pending.values()) {
      if (p.controller) {
        try {
          p.controller.error(err);
        } catch {
          // Already closed
        }
      } else {
        p.reject(err);
      }
    }
    this.pending.clear();

    if (this.worker) {
      try {
        this.worker.postMessage({ type: 'dispose' });
      } catch {
        // Ignore postMessage failure on dead worker
      }
      this.worker.terminate();
      this.worker = null;
    }
    if (this.codecWorker) {
      this.codecWorker.terminate();
      this.codecWorker = null;
    }

    this.ready = false;
    this.initPromise = null;
    this.initResolve = null;
    this.initReject = null;
  }
}
