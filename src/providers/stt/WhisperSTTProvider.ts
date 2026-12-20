import type { ISTTProvider, STTInitConfig, STTResult } from '../../core/interfaces';
import type { ModelLoadProgress } from '../../core/types';
import { isLocalWhisperDisabled } from '../../core/PlatformProfile';

type STTWorkerResponse =
  | { type: 'progress'; modelId: string; device: 'wasm' | 'webgpu'; progress: number; message: string }
  | { type: 'ready'; modelId: string; device: 'wasm' | 'webgpu'; cached?: boolean }
  | { type: 'result'; turnId: number; text: string; durationMs: number }
  | { type: 'cancelled'; turnId: number }
  | { type: 'disposed' }
  | { type: 'error'; turnId?: number; error: string };

interface PendingTurn {
  resolve: (result: STTResult) => void;
  reject: (error: Error) => void;
}

/**
 * Local Whisper STT running inside a dedicated Web Worker via @huggingface/transformers.
 */
export class WhisperSTTProvider implements ISTTProvider {
  public readonly name = 'Whisper (Transformers.js Worker)';
  public readonly kind = 'whisper' as const;

  private worker: Worker | null = null;
  private _isReady = false;
  private initPromise: {
    resolve: () => void;
    reject: (err: Error) => void;
    onProgress?: (p: ModelLoadProgress) => void;
    modelId: string;
    device: 'wasm' | 'webgpu';
  } | null = null;
  private pendingTurns = new Map<number, PendingTurn>();
  private disposeResolver: (() => void) | null = null;

  public get isReady(): boolean {
    return this._isReady;
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(
        new URL('../../workers/stt.worker.ts', import.meta.url),
        { type: 'module' },
      );
      this.worker.onmessage = (event: MessageEvent<STTWorkerResponse>) => {
        this.handleWorkerMessage(event.data);
      };
      this.worker.onerror = (event: ErrorEvent) => {
        const err = new Error(event.message || 'Whisper STT worker crashed.');
        this.initPromise?.reject(err);
        this.initPromise = null;
        for (const [, pending] of this.pendingTurns) {
          pending.reject(err);
        }
        this.pendingTurns.clear();
      };
    }
    return this.worker;
  }

  private handleWorkerMessage(msg: STTWorkerResponse): void {
    switch (msg.type) {
      case 'progress': {
        this.initPromise?.onProgress?.({
          modelKey: 'stt',
          label: 'Whisper Speech Recognition',
          modelId: msg.modelId,
          status: msg.progress < 0.9 ? 'downloading' : 'initializing',
          progress: msg.progress,
          message: msg.message,
          device: msg.device,
        });
        break;
      }

      case 'ready': {
        this._isReady = true;
        this.initPromise?.onProgress?.({
          modelKey: 'stt',
          label: 'Whisper Speech Recognition',
          modelId: msg.modelId,
          status: 'ready',
          progress: 1,
          message: `Ready on ${msg.device.toUpperCase()}`,
          cached: msg.cached,
          device: msg.device,
        });
        this.initPromise?.resolve();
        this.initPromise = null;
        break;
      }

      case 'result': {
        const pending = this.pendingTurns.get(msg.turnId);
        if (pending) {
          this.pendingTurns.delete(msg.turnId);
          pending.resolve({
            turnId: msg.turnId,
            text: msg.text,
            durationMs: msg.durationMs,
            language: 'en',
          });
        }
        break;
      }

      case 'cancelled': {
        const pending = this.pendingTurns.get(msg.turnId);
        if (pending) {
          this.pendingTurns.delete(msg.turnId);
          pending.resolve({
            turnId: msg.turnId,
            text: '',
            durationMs: 0,
          });
        }
        break;
      }

      case 'disposed': {
        this.disposeResolver?.();
        this.disposeResolver = null;
        break;
      }

      case 'error': {
        if (typeof msg.turnId === 'number') {
          const pending = this.pendingTurns.get(msg.turnId);
          if (pending) {
            this.pendingTurns.delete(msg.turnId);
            pending.reject(new Error(msg.error));
          }
        } else if (this.initPromise) {
          this.initPromise.onProgress?.({
            modelKey: 'stt',
            label: 'Whisper Speech Recognition',
            modelId: this.initPromise.modelId,
            status: 'error',
            progress: 0,
            message: msg.error,
            error: msg.error,
            device: this.initPromise.device,
          });
          this.initPromise.reject(new Error(msg.error));
          this.initPromise = null;
        }
        break;
      }
    }
  }

  public async init(config: STTInitConfig): Promise<void> {
    if (isLocalWhisperDisabled()) {
      this._isReady = false;
      const errMsg = 'Local Whisper is disabled on iOS; use Web Speech Recognition instead.';
      config.onProgress?.({
        modelKey: 'stt',
        label: 'Whisper Speech Recognition',
        modelId: config.modelId,
        status: 'error',
        progress: 0,
        message: errMsg,
        error: errMsg,
        device: 'browser',
      });
      throw new Error(errMsg);
    }

    this._isReady = false;
    const worker = this.ensureWorker();

    config.onProgress?.({
      modelKey: 'stt',
      label: 'Whisper Speech Recognition',
      modelId: config.modelId,
      status: 'initializing',
      progress: 0.04,
      message: `Starting Whisper worker (${config.device.toUpperCase()})...`,
      device: config.device,
    });

    await new Promise<void>((resolve, reject) => {
      this.initPromise = {
        resolve,
        reject,
        onProgress: config.onProgress,
        modelId: config.modelId,
        device: config.device,
      };
      worker.postMessage({
        type: 'init',
        modelId: config.modelId,
        device: config.device,
      });
    });
  }

  public transcribe(
    audio16k: Float32Array,
    turnId: number,
    signal: AbortSignal,
  ): Promise<STTResult> {
    if (!this.worker || !this._isReady) {
      return Promise.reject(new Error('Whisper STT is not initialized.'));
    }
    if (signal.aborted) {
      return Promise.resolve({ turnId, text: '', durationMs: 0 });
    }

    // Clone buffer before zero-copy transfer so caller retains intact memory if needed
    const transferableCopy = new Float32Array(audio16k.length);
    transferableCopy.set(audio16k);

    return new Promise<STTResult>((resolve, reject) => {
      const onAbort = () => {
        this.cancel(turnId);
        const pending = this.pendingTurns.get(turnId);
        if (pending) {
          this.pendingTurns.delete(turnId);
          pending.resolve({ turnId, text: '', durationMs: 0 });
        }
      };

      signal.addEventListener('abort', onAbort, { once: true });

      this.pendingTurns.set(turnId, {
        resolve: (res) => {
          signal.removeEventListener('abort', onAbort);
          resolve(res);
        },
        reject: (err) => {
          signal.removeEventListener('abort', onAbort);
          reject(err);
        },
      });

      this.worker!.postMessage(
        {
          type: 'transcribe',
          turnId,
          audio: transferableCopy,
        },
        [transferableCopy.buffer],
      );
    });
  }

  public cancel(turnId: number): void {
    this.worker?.postMessage({ type: 'cancel', turnId });
    const pending = this.pendingTurns.get(turnId);
    if (pending) {
      this.pendingTurns.delete(turnId);
      pending.resolve({ turnId, text: '', durationMs: 0 });
    }
  }

  public async dispose(): Promise<void> {
    this._isReady = false;
    for (const [turnId, pending] of this.pendingTurns) {
      pending.resolve({ turnId, text: '', durationMs: 0 });
    }
    this.pendingTurns.clear();
    if (this.worker) {
      const worker = this.worker;
      // Gracefully release ONNX/WebGPU GPUDevice buffers inside the worker BEFORE
      // terminating it so repeated End Call / Start Call reloads do not leak VRAM.
      await new Promise<void>((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          this.disposeResolver = null;
          resolve();
        };
        this.disposeResolver = finish;
        const timer = globalThis.setTimeout(finish, 1500);
        this.disposeResolver = () => {
          globalThis.clearTimeout(timer);
          finish();
        };
        try {
          worker.postMessage({ type: 'dispose' });
        } catch {
          globalThis.clearTimeout(timer);
          finish();
        }
      });
      worker.terminate();
      if (this.worker === worker) {
        this.worker = null;
      }
    }
  }
}
