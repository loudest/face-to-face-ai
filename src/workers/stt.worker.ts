import { env, pipeline, type AutomaticSpeechRecognitionPipeline } from '@huggingface/transformers';
import type { ComputeDevice, WhisperModelId } from '../core/types';
import { isConstrainedMobileBrowser } from '../core/PlatformProfile';

// Keep all model downloads cached locally in Browser Cache API and serve ONNX WASM from same-origin /ort-tf/
env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.wasmPaths = '/ort-tf/';
  // Default to 1 thread until initWhisper knows whether device is webgpu or wasm.
  env.backends.onnx.wasm.numThreads = 1;
}
if (env.backends?.onnx) {
  env.backends.onnx.logLevel = 'error';
}

type STTWorkerRequest =
  | { type: 'init'; modelId: WhisperModelId; device: ComputeDevice }
  | { type: 'transcribe'; turnId: number; audio: Float32Array }
  | { type: 'cancel'; turnId: number }
  | { type: 'dispose' };

let transcriber: AutomaticSpeechRecognitionPipeline | null = null;
let loadedModelId: WhisperModelId | null = null;
let loadedDevice: ComputeDevice | null = null;
const cancelledTurns = new Set<number>();

interface ProgressPayload {
  status?: string;
  file?: string;
  progress?: number;
  loaded?: number;
  total?: number;
}

async function initWhisper(modelId: WhisperModelId, device: ComputeDevice): Promise<void> {
  if (transcriber && loadedModelId === modelId && loadedDevice === device) {
    self.postMessage({ type: 'ready', modelId, device, cached: true });
    return;
  }

  if (transcriber) {
    try {
      await transcriber.dispose();
    } catch {
      // Ignore disposal failure
    }
    transcriber = null;
  }

  const mobileMode = isConstrainedMobileBrowser();
  if (env.backends?.onnx?.wasm) {
    // WebGPU runs encoder/decoder on GPU, and iOS/mobile WebKit has strict per-tab
    // Jetsam limits where spawning 3-4 WASM pthread workers multiplies heap overhead.
    env.backends.onnx.wasm.numThreads =
      device === 'webgpu' || mobileMode
        ? 1
        : typeof SharedArrayBuffer !== 'undefined'
          ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 4) - 1))
          : 1;
  }

  const fileProgress = new Map<string, number>();

  const loadForDevice = async (targetDevice: ComputeDevice) => {
    const dtype =
      targetDevice === 'webgpu'
        ? ({ encoder_model: 'fp32', decoder_model_merged: 'q4' } as const)
        : ('q8' as const);

    return pipeline('automatic-speech-recognition', modelId, {
      device: targetDevice,
      dtype,
      session_options: {
        // 3 = Error only in ONNX Runtime C++ OrtLoggingLevel (silences benign EP warnings)
        logSeverityLevel: 3,
      },
      progress_callback: (info: ProgressPayload) => {
        if (info.file && typeof info.progress === 'number') {
          fileProgress.set(info.file, info.progress / 100);
        }
        const values = Array.from(fileProgress.values());
        const overall =
          values.length > 0
            ? values.reduce((a, b) => a + b, 0) / values.length
            : info.status === 'ready'
              ? 1
              : 0.05;

        self.postMessage({
          type: 'progress',
          modelId,
          device: targetDevice,
          progress: Math.min(0.99, overall),
          message:
            info.status === 'done'
              ? `Loaded ${info.file ?? 'weights'}`
              : info.file
                ? `Fetching ${info.file} (${Math.round(info.progress ?? 0)}%)`
                : `Initializing Whisper (${targetDevice.toUpperCase()})...`,
        });
      },
    });
  };

  let effectiveDevice: ComputeDevice = device;
  let loaded: unknown;
  try {
    loaded = await loadForDevice(device);
  } catch (err) {
    if (device !== 'webgpu') {
      throw err;
    }
    // Recover gracefully to single/multi-threaded WASM if WebGPU device allocation fails or runs OOM
    effectiveDevice = 'wasm';
    if (env.backends?.onnx?.wasm) {
      env.backends.onnx.wasm.numThreads =
        !mobileMode && typeof SharedArrayBuffer !== 'undefined'
          ? Math.min(2, Math.max(1, (navigator.hardwareConcurrency || 2) - 1))
          : 1;
    }
    self.postMessage({
      type: 'progress',
      modelId,
      device: 'wasm',
      progress: 0.1,
      message: 'WebGPU unavailable or out of VRAM; falling back to Whisper WASM...',
    });
    loaded = await loadForDevice('wasm');
  }

  transcriber = loaded as AutomaticSpeechRecognitionPipeline;
  loadedModelId = modelId;
  loadedDevice = effectiveDevice;

  // Run tiny silent warmup pass so first live utterance has low STT latency
  try {
    const warmupSilence = new Float32Array(16000 * 0.25);
    await transcriber(warmupSilence);
  } catch {
    // Warmup failure is non-fatal
  }

  self.postMessage({ type: 'ready', modelId, device: effectiveDevice });
}

self.onmessage = async (event: MessageEvent<STTWorkerRequest>) => {
  const msg = event.data;

  try {
    switch (msg.type) {
      case 'init': {
        await initWhisper(msg.modelId, msg.device);
        break;
      }

      case 'cancel': {
        cancelledTurns.add(msg.turnId);
        // Keep cancelledTurns bounded
        if (cancelledTurns.size > 64) {
          const oldest = cancelledTurns.values().next().value;
          if (typeof oldest === 'number') cancelledTurns.delete(oldest);
        }
        break;
      }

      case 'transcribe': {
        if (cancelledTurns.has(msg.turnId)) {
          self.postMessage({ type: 'cancelled', turnId: msg.turnId });
          return;
        }
        if (!transcriber) {
          self.postMessage({
            type: 'error',
            turnId: msg.turnId,
            error: 'Whisper STT model is not initialized.',
          });
          return;
        }

        const t0 = performance.now();
        const result = await transcriber(msg.audio, {
          chunk_length_s: 30,
          stride_length_s: 5,
          return_timestamps: false,
        });
        const durationMs = Math.round(performance.now() - t0);

        if (cancelledTurns.has(msg.turnId)) {
          self.postMessage({ type: 'cancelled', turnId: msg.turnId });
          return;
        }

        const rawText = Array.isArray(result)
          ? result.map((r) => r.text).join(' ')
          : result.text;

        const cleaned = (rawText ?? '')
          .replace(/\[BLANK_AUDIO\]/gi, '')
          .replace(/\(blank audio\)/gi, '')
          .replace(/\s+/g, ' ')
          .trim();

        self.postMessage({
          type: 'result',
          turnId: msg.turnId,
          text: cleaned,
          durationMs,
        });
        break;
      }

      case 'dispose': {
        if (transcriber) {
          await transcriber.dispose();
          transcriber = null;
        }
        loadedModelId = null;
        loadedDevice = null;
        self.postMessage({ type: 'disposed' });
        break;
      }
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      turnId: 'turnId' in msg ? msg.turnId : undefined,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
