import type {
  ITTSProvider,
  TTSInitConfig,
  TTSSynthesizeOptions,
} from '../../core/interfaces';
import type { SynthesizedAudioChunk } from '../../core/types';
import {
  buildAcousticAlignedVisemeCues,
  buildWordTimings,
  detectSpeechBounds,
} from '../../avatar/PhonemeVisemeMapper';
import {
  compressLongSpeechPauses,
  timeStretchSpeechPcm,
} from '../../audio/WsolaTimeStretch';
import {
  Zonos3WebClient,
  type EngineStatus,
  type InitOptions,
  type Progress,
} from './zonos3-web/client';
import {
  DEFAULT_ZONOS3_WEB_BASE_URL,
  assertSafeZonosModelsBaseUrl,
} from './zonos3-web/gpu/weights';
import { isConstrainedMobileBrowser } from '../../core/PlatformProfile';

export const ZONOS3_WEBGPU_MODEL_ID = 'Zyphra/ZONOS3-Mini';
export const ZONOS3_SAMPLE_RATE = 44100;
const MAX_STEERING_DOSE = 25.0;

export interface ZonosStreamSliceConfig {
  firstEmitSec: number;
  nextEmitSec: number;
  maxLeadingSilenceHoldSec: number;
}

/**
 * Returns real-time PCM slice durations for ZONOS3-Mini streaming.
 * On iOS/mobile browsers, uses short 0.24s first-slice and 0.42s steady-state slices so
 * prefix-decoded audio and 60 FPS avatar lip-sync start speaking in real time rather than
 * buffering 1.0-1.4s bursts.
 */
export function getZonosStreamSliceConfig(mobileStreaming: boolean): ZonosStreamSliceConfig {
  if (mobileStreaming) {
    return {
      firstEmitSec: 0.24,
      nextEmitSec: 0.42,
      maxLeadingSilenceHoldSec: 0.22,
    };
  }
  return {
    firstEmitSec: 1.0,
    nextEmitSec: 1.4,
    maxLeadingSilenceHoldSec: 0.4,
  };
}
/**
 * When steer.gguf does not define a steer_release ramp-down schedule, cap the cumulative
 * L1 dose of constant hidden-space Full AttnRes controls so stacked expressive/mood/delivery
 * vectors cannot accumulate into pitch or loudness runaway on multi-sentence replies.
 * Raw speaker-embedding identity/accent/texture controls are never scaled by this cap.
 */
const MAX_CONSTANT_HIDDEN_STEERING_L1 = 8.5;

export interface Zonos3WebClientLike {
  readonly isReady: boolean;
  init(progress: (p: Progress) => void, opts?: InitOptions): Promise<void>;
  localFetch(input: string, init?: RequestInit): Promise<Response>;
  dispose(): void;
  disposeAsync?(): Promise<void>;
}

export interface ZonosWebGPUTTSConfig {
  voice: string;
  zonosControls?: Record<string, number>;
  modelsBaseUrl?: string;
  client?: Zonos3WebClientLike;
}

interface SpeakerEntry {
  id: string;
  label: string;
}

interface ControlsDocument {
  directions?: Record<string, { space?: string }>;
  steer_release?: {
    onset_seconds?: number;
    ramp_seconds?: number;
    hold?: number;
    exempt?: string[];
  } | null;
  laci_languages?: string[];
}

/**
 * 100% in-browser ZONOS3-Mini WebGPU TTS provider.
 * Runs Zyphra's hand-written WGSL WebGPU backbone + ZAC-1 codec inside dedicated Web Workers,
 * caching ~920 MB of quantized weights, voice embeddings, and steer.gguf in Browser Cache Storage.
 */
export class ZonosWebGPUTTSProvider implements ITTSProvider {
  public readonly name = 'ZONOS3-Mini (In-Browser WebGPU)';
  public readonly kind = 'zonos-webgpu' as const;

  private client: Zonos3WebClientLike;
  private readonly ownsClient: boolean;
  private defaultVoice: string;
  private zonosControls: Record<string, number>;
  private modelsBaseUrl: string;
  private _isReady = false;
  private _loadedFromCache = false;
  private voiceLookup = new Map<string, string>();
  private availableVoices: string[] = [];
  private knownControlIds = new Set<string>();
  private rawControlIds = new Set<string>();
  private hiddenControlIds = new Set<string>();
  private hasSteerRelease = false;
  private laciLanguages = new Set<string>();
  private activeControllers = new Map<number, Set<AbortController>>();

  constructor(config: ZonosWebGPUTTSConfig) {
    this.ownsClient = !config.client;
    this.client = config.client ?? new Zonos3WebClient();
    this.defaultVoice = config.voice.trim() || 'savannah';
    this.zonosControls = { ...(config.zonosControls ?? {}) };
    this.modelsBaseUrl = config.modelsBaseUrl
      ? assertSafeZonosModelsBaseUrl(config.modelsBaseUrl)
      : DEFAULT_ZONOS3_WEB_BASE_URL;
  }

  public get isReady(): boolean {
    return this._isReady;
  }

  public get activeModel(): string {
    return ZONOS3_WEBGPU_MODEL_ID;
  }

  public configure(config: Partial<Omit<ZonosWebGPUTTSConfig, 'client'>>): void {
    if (typeof config.voice === 'string') {
      this.defaultVoice = config.voice.trim() || 'savannah';
    }
    if (config.zonosControls !== undefined) {
      this.zonosControls = { ...(config.zonosControls ?? {}) };
    }
    if (typeof config.modelsBaseUrl === 'string' && config.modelsBaseUrl.trim()) {
      this.modelsBaseUrl = assertSafeZonosModelsBaseUrl(config.modelsBaseUrl);
    }
  }

  public async init(config: TTSInitConfig): Promise<void> {
    if (this._isReady && this.client.isReady) {
      config.onProgress?.({
        modelKey: 'tts',
        label: this.name,
        modelId: `${ZONOS3_WEBGPU_MODEL_ID} / ${this.defaultVoice}`,
        status: 'ready',
        progress: 1,
        message: `Ready on WebGPU (${this.defaultVoice})`,
        cached: true,
        device: 'webgpu',
      });
      return;
    }

    this._isReady = false;
    this._loadedFromCache = true;

    config.onProgress?.({
      modelKey: 'tts',
      label: this.name,
      modelId: `${ZONOS3_WEBGPU_MODEL_ID} (${this.defaultVoice})`,
      status: 'checking',
      progress: 0.03,
      message: 'Initializing ZONOS3-Mini WebGPU worker...',
      device: 'webgpu',
    });

    try {
      await this.client.init(
        (p: Progress) => {
          if (p.fetched > 0) {
            this._loadedFromCache = false;
          }
          const frac = p.total > 0 ? Math.min(1, Math.max(0, p.loaded / p.total)) : 0;
          const loadedMb = (p.loaded / (1024 * 1024)).toFixed(0);
          const totalMb = (p.total / (1024 * 1024)).toFixed(0);
          const fromNetwork = p.fetched > 0;
          config.onProgress?.({
            modelKey: 'tts',
            label: this.name,
            modelId: `${ZONOS3_WEBGPU_MODEL_ID} (${this.defaultVoice})`,
            status: fromNetwork ? 'downloading' : 'initializing',
            progress: Math.min(0.86, 0.04 + frac * 0.82),
            message:
              p.total > 0
                ? fromNetwork
                  ? `Downloading ZONOS3-Mini WebGPU weights (${loadedMb} / ${totalMb} MB)...`
                  : `Loading ZONOS3-Mini from browser cache (${loadedMb} / ${totalMb} MB)...`
                : 'Preparing ZONOS3-Mini WebGPU shards...',
            cached: !fromNetwork,
            device: 'webgpu',
          });
        },
        {
          base: this.modelsBaseUrl,
          cache: true,
          onStatus: (status: EngineStatus) => {
            const pct =
              status.phase === 'voices' ? 0.04 : status.phase === 'weights' ? 0.06 : 0.91;
            config.onProgress?.({
              modelKey: 'tts',
              label: this.name,
              modelId: `${ZONOS3_WEBGPU_MODEL_ID} (${this.defaultVoice})`,
              status: 'initializing',
              progress: pct,
              message: status.message,
              cached: this._loadedFromCache,
              device: 'webgpu',
            });
          },
          onFatal: (message: string) => {
            this._isReady = false;
            config.onProgress?.({
              modelKey: 'tts',
              label: this.name,
              modelId: ZONOS3_WEBGPU_MODEL_ID,
              status: 'error',
              progress: 0,
              message,
              error: message,
              device: 'webgpu',
            });
          },
        },
      );

      await this.loadSpeakerAndControlCatalog();

      this._isReady = true;
      config.onProgress?.({
        modelKey: 'tts',
        label: this.name,
        modelId: `${ZONOS3_WEBGPU_MODEL_ID} / ${this.defaultVoice}`,
        status: 'ready',
        progress: 1,
        message: this._loadedFromCache
          ? `Ready on WebGPU from browser cache (${this.defaultVoice})`
          : `Ready on WebGPU (${this.defaultVoice})`,
        cached: true,
        device: 'webgpu',
      });
    } catch (err) {
      this._isReady = false;
      const msg = err instanceof Error ? err.message : String(err);
      config.onProgress?.({
        modelKey: 'tts',
        label: this.name,
        modelId: ZONOS3_WEBGPU_MODEL_ID,
        status: 'error',
        progress: 0,
        message: msg,
        error: msg,
        device: 'webgpu',
      });
      throw err;
    }
  }

  private async loadSpeakerAndControlCatalog(): Promise<void> {
    this.voiceLookup.clear();
    this.availableVoices = [];
    this.knownControlIds.clear();
    this.rawControlIds.clear();
    this.hiddenControlIds.clear();
    this.hasSteerRelease = false;
    this.laciLanguages.clear();

    const spkRes = await this.client.localFetch('/v2/speakers', { method: 'GET' });
    if (spkRes.ok) {
      const data = (await spkRes.json()) as { speakers?: SpeakerEntry[] };
      for (const s of data.speakers ?? []) {
        if (!s?.id) continue;
        this.voiceLookup.set(s.id.toLowerCase(), s.id);
        const labelLower = (s.label ?? '').trim().toLowerCase();
        if (labelLower) {
          this.voiceLookup.set(labelLower, s.id);
          const firstWord = labelLower.split(/[\s_-]+/)[0];
          if (firstWord && !this.voiceLookup.has(firstWord)) {
            this.voiceLookup.set(firstWord, s.id);
            this.availableVoices.push(firstWord);
          }
        }
      }
    }

    const ctlRes = await this.client.localFetch('/v2/controls', { method: 'GET' });
    if (ctlRes.ok) {
      const doc = (await ctlRes.json()) as ControlsDocument;
      for (const [id, info] of Object.entries(doc.directions ?? {})) {
        this.knownControlIds.add(id);
        if (info?.space === 'raw') {
          this.rawControlIds.add(id);
        } else if (info?.space === 'attnres_source') {
          this.hiddenControlIds.add(id);
        }
      }
      this.hasSteerRelease = Boolean(doc.steer_release);
      if (Array.isArray(doc.laci_languages)) {
        for (const lang of doc.laci_languages) {
          if (typeof lang === 'string' && lang.trim()) {
            this.laciLanguages.add(lang.trim().toLowerCase());
          }
        }
      }
    }
  }

  private resolveSpeakerId(requestedVoice: string): string | null {
    const clean = requestedVoice.trim().toLowerCase();
    if (!clean) return this.voiceLookup.get('savannah') ?? this.voiceLookup.values().next().value ?? null;
    const direct = this.voiceLookup.get(clean);
    if (direct) return direct;
    const first = clean.split(/[\s_-]+/)[0];
    if (first) {
      const byFirst = this.voiceLookup.get(first);
      if (byFirst) return byFirst;
    }
    return this.voiceLookup.get('savannah') ?? this.voiceLookup.values().next().value ?? null;
  }

  private buildSanitizedControls(): {
    controls: Record<string, number>;
    hasRawControls: boolean;
    hiddenDoseSum: number;
  } {
    const out: Record<string, number> = {};
    let hasRawControls = false;
    let hiddenDoseSum = 0;
    let hiddenControlCount = 0;
    let count = 0;

    for (const [id, rawVal] of Object.entries(this.zonosControls)) {
      if (count >= 64) break;
      if (this.knownControlIds.size > 0 && !this.knownControlIds.has(id)) continue;
      const v = Number(rawVal);
      if (!Number.isFinite(v) || Math.abs(v) < 1e-4) continue;
      const clamped = Math.max(-MAX_STEERING_DOSE, Math.min(MAX_STEERING_DOSE, v));
      out[id] = clamped;
      count += 1;
      if (this.rawControlIds.has(id)) {
        hasRawControls = true;
      } else if (this.hiddenControlIds.has(id)) {
        hiddenDoseSum += Math.abs(clamped);
        hiddenControlCount += 1;
      }
    }

    // Without a bundle steer_release decay schedule, prevent stacked multi-axis hidden-space
    // AttnRes vectors (3+ active directions) from saturating the GDN recurrent state.
    if (
      !this.hasSteerRelease &&
      hiddenControlCount >= 3 &&
      hiddenDoseSum > MAX_CONSTANT_HIDDEN_STEERING_L1
    ) {
      const scale = MAX_CONSTANT_HIDDEN_STEERING_L1 / hiddenDoseSum;
      let scaledSum = 0;
      for (const id of Object.keys(out)) {
        if (!this.hiddenControlIds.has(id)) continue;
        const nextVal = Math.round(out[id] * scale * 10000) / 10000;
        if (Math.abs(nextVal) < 1e-4) {
          delete out[id];
        } else {
          out[id] = nextVal;
          scaledSum += Math.abs(nextVal);
        }
      }
      hiddenDoseSum = scaledSum;
    }

    return { controls: out, hasRawControls, hiddenDoseSum };
  }

  public async synthesizeChunk(
    options: TTSSynthesizeOptions,
  ): Promise<SynthesizedAudioChunk | null> {
    if (!this._isReady || options.signal.aborted) {
      return null;
    }

    const cleanedText = sanitizeSpeakableText(options.text);
    if (!cleanedText) {
      return null;
    }

    const localAbort = new AbortController();
    let set = this.activeControllers.get(options.turnId);
    if (!set) {
      set = new Set();
      this.activeControllers.set(options.turnId, set);
    }
    set.add(localAbort);

    const onExternalAbort = () => localAbort.abort('barge-in');
    options.signal.addEventListener('abort', onExternalAbort, { once: true });

    try {
      const voiceToUse =
        options.voice && !options.voice.startsWith('blend:')
          ? options.voice.trim()
          : this.defaultVoice;
      const speakerId = this.resolveSpeakerId(voiceToUse);
      const requestedSpeed = Math.min(1.4, Math.max(0.65, options.speed ?? 1.0));
      const { controls, hasRawControls, hiddenDoseSum } = this.buildSanitizedControls();
      const useStreaming = Boolean(options.onAudioChunk);
      const mobileStreaming = useStreaming && isConstrainedMobileBrowser();
      const hasControls = Object.keys(controls).length > 0;

      // Progressive recovery attempts when stochastic sampling or heavy voice steering
      // produces silent/empty frames or early EOS before any audio has been emitted:
      // 0) Configured voice & steering
      // 1) Steadier sampling + 50% dampened steering (when steering is active)
      // 2) Clean reference voice without steering (when steering is active)
      const attempts: Array<{
        controls: Record<string, number>;
        speakerMode: 'embedding' | 'reference';
        temperature: number;
        topk: number;
        topP: number;
        repetitionPenalty: number;
      }> = [
        {
          controls,
          speakerMode: hasRawControls ? 'embedding' : 'reference',
          temperature: 0.75,
          topk: 80,
          topP: 0.69,
          repetitionPenalty: 2.4,
        },
        {
          controls: hasControls ? scaleControls(controls, 0.5) : {},
          speakerMode: hasRawControls ? 'embedding' : 'reference',
          temperature: 0.65,
          topk: 60,
          topP: 0.75,
          repetitionPenalty: 2.0,
        },
      ];
      if (hasControls) {
        attempts.push({
          controls: {},
          speakerMode: 'reference',
          temperature: 0.65,
          topk: 60,
          topP: 0.75,
          repetitionPenalty: 2.0,
        });
      }

      const synthOptions: TTSSynthesizeOptions =
        cleanedText === options.text ? options : { ...options, text: cleanedText };

      let lastErr: unknown = null;
      for (let attemptIdx = 0; attemptIdx < attempts.length; attemptIdx += 1) {
        if (options.signal.aborted || localAbort.signal.aborted) {
          return null;
        }
        const cfg = attempts[attemptIdx];
        const payload: Record<string, unknown> = {
          text: cleanedText,
          language: 'en_us',
          speaker_mode: cfg.speakerMode,
          stream: useStreaming,
          format: 'pcm',
          stream_decode: 'prefix',
          temperature: cfg.temperature,
          topk: cfg.topk,
          top_p: cfg.topP,
          repetition_penalty: cfg.repetitionPenalty,
        };
        if (speakerId) {
          payload.speaker_embedding_id = speakerId;
        }
        if (Object.keys(cfg.controls).length > 0) {
          payload.controls = cfg.controls;
          if (this.hasSteerRelease && hiddenDoseSum > 0) {
            // Apply full delivery/mood steering at utterance onset, then smoothly relax
            // to a stable hold so long phrases never escalate in pitch or shouting.
            payload.steer_onset_seconds = 2.5;
            payload.steer_ramp_seconds = 2.5;
            payload.steer_hold = hiddenDoseSum > 8 ? 0.35 : 0.5;
          }
        }
        // On iOS/mobile streaming with concise sentence chunks, skip LACI so Metal WebGPU
        // keeps 2-deep frame lookahead enabled and prefix decoding emits immediately from
        // frame 1 without LACI's rollback holdback window. Also shorten silence prefill to 1 frame.
        if (mobileStreaming) {
          payload.silence_prefill_frames = 1;
        }
        if (this.laciLanguages.has('en_us') && !(mobileStreaming && cleanedText.length <= 260)) {
          payload.laci = true;
        }

        try {
          const resp = await this.client.localFetch('/v2/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            signal: localAbort.signal,
          });

          if (!resp.ok) {
            const errText = await resp.text().catch(() => '');
            const err = new Error(
              `ZONOS3-Mini WebGPU (${resp.status}): ${errText.slice(0, 180) || resp.statusText || 'request failed'}`,
            );
            // Retry HTTP 500 generation failures (e.g. early EOS inside prefill), fail fast on 4xx
            if (resp.status >= 500 && attemptIdx < attempts.length - 1) {
              lastErr = err;
              continue;
            }
            throw err;
          }

          const headerRate = Number(resp.headers.get('x-audio-sample-rate') ?? ZONOS3_SAMPLE_RATE);
          const sampleRate =
            Number.isFinite(headerRate) && headerRate > 8000 ? headerRate : ZONOS3_SAMPLE_RATE;

          if (useStreaming && resp.body) {
            await this.consumeSeamlessFloat32Stream(
              resp.body,
              synthOptions,
              requestedSpeed,
              sampleRate,
              localAbort.signal,
            );
            return null;
          }

          const arrayBuffer = await resp.arrayBuffer();
          if (options.signal.aborted || localAbort.signal.aborted) {
            return null;
          }

          const sampleCount = Math.floor(arrayBuffer.byteLength / 4);
          if (sampleCount < 32) {
            throw new RetryableSilentAudioError('ZONOS3-Mini WebGPU returned empty audio.');
          }

          const view = new DataView(arrayBuffer, 0, sampleCount * 4);
          const raw = new Float32Array(sampleCount);
          let nonFiniteSamples = 0;
          for (let i = 0; i < sampleCount; i += 1) {
            const s = view.getFloat32(i * 4, true);
            if (Number.isFinite(s)) {
              raw[i] = s;
            } else {
              raw[i] = 0;
              nonFiniteSamples += 1;
            }
          }

          const bounds = detectSpeechBounds(raw, sampleRate);
          const startSample = Math.max(0, Math.floor((bounds.startSec - 0.006) * sampleRate));
          const endSample = Math.min(raw.length, Math.ceil((bounds.endSec + 0.028) * sampleRate));
          const rawPcm = new Float32Array(Math.max(1, endSample - startSample));
          rawPcm.set(raw.subarray(startSample, endSample));

          let mean = 0;
          for (let i = 0; i < rawPcm.length; i += 1) mean += rawPcm[i];
          mean /= Math.max(1, rawPcm.length);

          let peak = 0;
          for (let i = 0; i < rawPcm.length; i += 1) {
            const v = rawPcm[i] - mean;
            rawPcm[i] = v;
            const abs = Math.abs(v);
            if (abs > peak) peak = abs;
          }
          if (peak < 0.0005) {
            throw new RetryableSilentAudioError(
              nonFiniteSamples > 0
                ? 'ZONOS3-Mini WebGPU returned non-finite audio.'
                : 'ZONOS3-Mini WebGPU returned silent audio.',
            );
          }
          if (peak > 0.01) {
            const gain = Math.min(1.6, 0.85 / peak);
            for (let i = 0; i < rawPcm.length; i += 1) rawPcm[i] *= gain;
          }

          const needsStretch = Math.abs(requestedSpeed - 1.0) >= 0.015;
          const stretchedPcm = needsStretch
            ? timeStretchSpeechPcm(rawPcm, sampleRate, requestedSpeed)
            : rawPcm;
          const pcm = compressLongSpeechPauses(stretchedPcm, sampleRate, 0.22);

          const fadeIn =
            synthOptions.chunkIndex === 0
              ? Math.min(Math.floor(sampleRate * 0.003), Math.floor(pcm.length / 8))
              : 0;
          const fadeOut = Math.min(Math.floor(sampleRate * 0.004), Math.floor(pcm.length / 8));
          for (let i = 0; i < fadeIn; i += 1) {
            pcm[i] *= 0.5 * (1 - Math.cos((Math.PI * i) / fadeIn));
          }
          for (let i = 0; i < fadeOut; i += 1) {
            const idx = pcm.length - 1 - i;
            pcm[idx] *= 0.5 * (1 - Math.cos((Math.PI * i) / fadeOut));
          }

          const finalBounds = detectSpeechBounds(pcm, sampleRate);
          const speechStart = finalBounds.startSec;
          const speechEnd = Math.min(
            pcm.length / sampleRate,
            Math.max(speechStart + 0.05, finalBounds.endSec),
          );

          const fullChunk: SynthesizedAudioChunk = {
            turnId: synthOptions.turnId,
            chunkIndex: synthOptions.chunkIndex,
            text: synthOptions.text,
            pcm,
            sampleRate,
            durationSec: pcm.length / sampleRate,
            visemes: buildAcousticAlignedVisemeCues(
              synthOptions.text,
              pcm,
              sampleRate,
              speechStart,
              speechEnd,
            ),
            words: buildWordTimings(synthOptions.text, speechStart, speechEnd),
            trailingPauseSec: /[.!?]["']?$/.test(synthOptions.text.trim()) ? 0.045 : 0.018,
            synthesizedAtMs: performance.now(),
          };
          if (synthOptions.onAudioChunk) {
            synthOptions.onAudioChunk(fullChunk);
            return null;
          }
          return fullChunk;
        } catch (attemptErr) {
          if (options.signal.aborted || localAbort.signal.aborted) {
            return null;
          }
          if (attemptErr instanceof RetryableSilentAudioError && attemptIdx < attempts.length - 1) {
            lastErr = attemptErr;
            continue;
          }
          throw attemptErr;
        }
      }

      if (lastErr) {
        throw lastErr;
      }
      return null;
    } catch (err) {
      if (options.signal.aborted || localAbort.signal.aborted) {
        return null;
      }
      throw err;
    } finally {
      options.signal.removeEventListener('abort', onExternalAbort);
      set.delete(localAbort);
    }
  }

  /**
   * Streams 44.1 kHz little-endian Float32 PCM chunks from ZONOS3-Mini WebGPU directly into
   * GaplessAudioPlayer with continuous DC blocking, WSOLA tempo stretching, and click-free fades.
   */
  private async consumeSeamlessFloat32Stream(
    bodyStream: ReadableStream<Uint8Array>,
    options: TTSSynthesizeOptions,
    requestedSpeed: number,
    sampleRate: number,
    localSignal: AbortSignal,
  ): Promise<void> {
    const needsStretch = Math.abs(requestedSpeed - 1.0) >= 0.015;
    const FIXED_STREAM_GAIN = 1.0;
    const SOFT_CLIP_CEILING = 0.92;
    const sliceCfg = getZonosStreamSliceConfig(isConstrainedMobileBrowser());
    const firstEmitSamples = Math.round(sampleRate * sliceCfg.firstEmitSec);
    const nextEmitSamples = Math.round(sampleRate * sliceCfg.nextEmitSec);
    const maxLeadingSilenceHoldSamples = Math.round(
      sampleRate * sliceCfg.maxLeadingSilenceHoldSec,
    );
    const onsetCushionSamples = Math.round(sampleRate * 0.018);
    const onsetRmsWindow = Math.round(sampleRate * 0.01);
    const onsetRmsThreshold = 0.008;
    // Overlap-carry WSOLA parameters: carry 64ms raw input into the next slice, trim the
    // 24ms WSOLA end-taper, and crossfade 16ms of steady-state audio so speed != 1.0 never
    // dips, fades out/in, or double-plays at streamed slice boundaries.
    const wsolaRawOverlapSamples = Math.round(sampleRate * 0.064);
    const wsolaTrimTailSamples = Math.round(sampleRate * 0.024);
    const wsolaXfadeSamples = Math.round(sampleRate * 0.016);
    const eofHoldbackSamples = Math.round(sampleRate * 0.016);

    const words = options.text.trim().split(/\s+/).filter(Boolean);
    let wordCursor = 0;

    let leftoverBytes = new Uint8Array(0);
    let totalRawSamples = 0;
    let nonFiniteSamples = 0;
    let maxStreamPeak = 0;
    let hasStartedVoice = false;
    let leadingHold: Float32Array[] = [];
    let leadingHoldLen = 0;
    let pending: Float32Array[] = [];
    let pendingLen = 0;
    let emittedSlices = 0;

    let dcPrevX = 0;
    let dcPrevY = 0;
    let prevRawOverlap: Float32Array | null = null;
    let prevStretchedTail: Float32Array | null = null;

    const drainChunks = (chunks: Float32Array[], totalLen: number): Float32Array => {
      const merged = new Float32Array(totalLen);
      let off = 0;
      for (const c of chunks) {
        merged.set(c, off);
        off += c.length;
      }
      return merged;
    };

    const takeWordSlice = (durationSec: number, isFinal: boolean): string => {
      if (words.length === 0 || wordCursor >= words.length) {
        return options.text;
      }
      if (isFinal) {
        const rest = words.slice(wordCursor).join(' ');
        wordCursor = words.length;
        return rest || options.text;
      }
      const approxWords = Math.max(1, Math.round(durationSec * 2.7 * requestedSpeed));
      const remaining = words.length - wordCursor;
      const takeCount = Math.min(Math.max(1, remaining - 1), approxWords);
      const slice = words.slice(wordCursor, wordCursor + takeCount).join(' ');
      wordCursor += takeCount;
      return slice || options.text;
    };

    const applyContinuousGainAndDcBlock = (raw: Float32Array): Float32Array => {
      const out = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i += 1) {
        const x = raw[i];
        const y = x - dcPrevX + 0.996 * dcPrevY;
        dcPrevX = x;
        dcPrevY = y;
        const gained = y * FIXED_STREAM_GAIN;
        out[i] =
          Math.abs(gained) > 0.78
            ? SOFT_CLIP_CEILING * Math.tanh(gained / SOFT_CLIP_CEILING)
            : gained;
      }
      return out;
    };

    const emitSlice = (rawSlice: Float32Array, isFirst: boolean, isFinal: boolean): void => {
      if (rawSlice.length === 0 || options.signal.aborted || localSignal.aborted) {
        return;
      }

      let processed = applyContinuousGainAndDcBlock(rawSlice);

      if (isFinal && processed.length > sampleRate * 0.15) {
        const endTrim = findTrailingSpeechSample(processed, sampleRate, 0.015);
        const keepEnd = Math.min(processed.length, endTrim + Math.round(sampleRate * 0.032));
        if (keepEnd >= Math.min(processed.length, sampleRate * 0.04)) {
          processed = processed.subarray(0, keepEnd);
        }
      }

      if (needsStretch) {
        let stretchInput = processed;
        const hadPrevOverlap = prevRawOverlap !== null;
        if (prevRawOverlap) {
          const combined = new Float32Array(prevRawOverlap.length + processed.length);
          combined.set(prevRawOverlap, 0);
          combined.set(processed, prevRawOverlap.length);
          stretchInput = combined;
        }

        const nextRawOverlap =
          !isFinal && processed.length >= wsolaRawOverlapSamples
            ? processed.slice(processed.length - wsolaRawOverlapSamples)
            : null;

        let stretched = timeStretchSpeechPcm(stretchInput, sampleRate, requestedSpeed);

        if (hadPrevOverlap && prevRawOverlap) {
          const stretchedOverlapLen = Math.round(prevRawOverlap.length / requestedSpeed);
          const alignOffset = Math.max(
            0,
            Math.min(
              Math.max(0, stretched.length - wsolaXfadeSamples - 1),
              stretchedOverlapLen - wsolaTrimTailSamples - wsolaXfadeSamples,
            ),
          );
          stretched = stretched.slice(alignOffset);
        }

        if (prevStretchedTail && stretched.length > 0) {
          const overlap = Math.min(wsolaXfadeSamples, prevStretchedTail.length, stretched.length);
          for (let i = 0; i < overlap; i += 1) {
            const w = 0.5 * (1 - Math.cos((Math.PI * i) / overlap));
            stretched[i] = prevStretchedTail[i] * (1 - w) + stretched[i] * w;
          }
          prevStretchedTail = null;
        }

        if (
          !isFinal &&
          nextRawOverlap &&
          stretched.length > wsolaTrimTailSamples + wsolaXfadeSamples + 64
        ) {
          const cleanEnd = stretched.length - wsolaTrimTailSamples;
          const emitEnd = cleanEnd - wsolaXfadeSamples;
          prevStretchedTail = stretched.slice(emitEnd, cleanEnd);
          prevRawOverlap = nextRawOverlap;
          processed = stretched.subarray(0, emitEnd);
        } else {
          prevRawOverlap = null;
          prevStretchedTail = null;
          processed = stretched;
        }
      }

      const pcm =
        processed.length >= sampleRate * 0.35
          ? compressLongSpeechPauses(processed, sampleRate, 0.22)
          : processed;

      // Only apply microscopic anti-click edges at the start of the turn and end of the
      // utterance so interior slices and continuation chunks never fade out and back in.
      if (isFirst && options.chunkIndex === 0) {
        const fadeIn = Math.min(Math.floor(sampleRate * 0.003), Math.floor(pcm.length / 8));
        for (let i = 0; i < fadeIn; i += 1) {
          pcm[i] *= 0.5 * (1 - Math.cos((Math.PI * i) / fadeIn));
        }
      }
      if (isFinal) {
        const fadeOut = Math.min(Math.floor(sampleRate * 0.004), Math.floor(pcm.length / 8));
        for (let i = 0; i < fadeOut; i += 1) {
          const idx = pcm.length - 1 - i;
          pcm[idx] *= 0.5 * (1 - Math.cos((Math.PI * i) / fadeOut));
        }
      }

      const durationSec = pcm.length / sampleRate;
      const sliceText = takeWordSlice(durationSec, isFinal);
      const speechBounds = detectSpeechBounds(pcm, sampleRate);
      const speechStart = isFirst ? speechBounds.startSec : 0;
      const speechEnd = isFinal
        ? Math.min(durationSec, Math.max(speechStart + 0.04, speechBounds.endSec))
        : durationSec;

      emittedSlices += 1;
      options.onAudioChunk?.({
        turnId: options.turnId,
        chunkIndex: options.chunkIndex,
        text: sliceText,
        pcm,
        sampleRate,
        durationSec,
        visemes: buildAcousticAlignedVisemeCues(
          sliceText,
          pcm,
          sampleRate,
          speechStart,
          speechEnd,
        ),
        words: buildWordTimings(sliceText, speechStart, speechEnd),
        trailingPauseSec: isFinal
          ? /[.!?]["']?$/.test(options.text.trim())
            ? 0.042
            : 0.016
          : 0,
        synthesizedAtMs: performance.now(),
      });
    };

    const flushPendingIfReady = (): void => {
      const targetSamples = emittedSlices === 0 ? firstEmitSamples : nextEmitSamples;
      if (pendingLen < targetSamples + eofHoldbackSamples) {
        return;
      }
      const merged = drainChunks(pending, pendingLen);
      const emitCount = merged.length - eofHoldbackSamples;
      const toEmit = merged.subarray(0, emitCount);
      const holdback = merged.slice(emitCount);
      pending = [holdback];
      pendingLen = holdback.length;
      emitSlice(toEmit, emittedSlices === 0, false);
    };

    const reader = bodyStream.getReader();
    try {
      while (true) {
        if (options.signal.aborted || localSignal.aborted) {
          await reader.cancel().catch(() => undefined);
          return;
        }
        const { value, done } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;

        let combined = value;
        if (leftoverBytes.byteLength > 0) {
          combined = new Uint8Array(leftoverBytes.byteLength + value.byteLength);
          combined.set(leftoverBytes, 0);
          combined.set(value, leftoverBytes.byteLength);
          leftoverBytes = new Uint8Array(0);
        }

        const rem = combined.byteLength % 4;
        const usableBytes = combined.byteLength - rem;
        if (rem > 0) {
          leftoverBytes = combined.slice(usableBytes);
        }
        if (usableBytes < 4) continue;

        const sampleCount = usableBytes / 4;
        const view = new DataView(combined.buffer, combined.byteOffset, usableBytes);
        const floats = new Float32Array(sampleCount);
        for (let i = 0; i < sampleCount; i += 1) {
          const s = view.getFloat32(i * 4, true);
          if (Number.isFinite(s)) {
            floats[i] = s;
          } else {
            floats[i] = 0;
            nonFiniteSamples += 1;
          }
          const abs = Math.abs(floats[i]);
          if (abs > maxStreamPeak) maxStreamPeak = abs;
        }
        totalRawSamples += sampleCount;

        if (!hasStartedVoice) {
          leadingHold.push(floats);
          leadingHoldLen += sampleCount;
          const mergedLead = drainChunks(leadingHold, leadingHoldLen);
          const onsetIdx = findLeadingOnsetSample(mergedLead, onsetRmsWindow, onsetRmsThreshold);
          if (onsetIdx >= 0) {
            hasStartedVoice = true;
            const trimStart = Math.max(0, onsetIdx - onsetCushionSamples);
            const voiced = mergedLead.slice(trimStart);
            leadingHold = [];
            leadingHoldLen = 0;
            if (voiced.length > 0) {
              pending.push(voiced);
              pendingLen += voiced.length;
            }
          } else if (leadingHoldLen > maxLeadingSilenceHoldSamples) {
            const keepTail = mergedLead.slice(mergedLead.length - onsetCushionSamples);
            leadingHold = [keepTail];
            leadingHoldLen = keepTail.length;
          }
        } else {
          pending.push(floats);
          pendingLen += sampleCount;
        }

        if (hasStartedVoice) {
          flushPendingIfReady();
        }
      }
    } finally {
      reader.releaseLock();
    }

    if (options.signal.aborted || localSignal.aborted) {
      return;
    }

    if (totalRawSamples < 32) {
      throw new RetryableSilentAudioError('ZONOS3-Mini WebGPU returned empty audio.');
    }
    if (maxStreamPeak < 0.0005) {
      throw new RetryableSilentAudioError(
        nonFiniteSamples > 0
          ? 'ZONOS3-Mini WebGPU returned non-finite audio.'
          : 'ZONOS3-Mini WebGPU returned silent audio.',
      );
    }

    if (!hasStartedVoice && leadingHoldLen > 0) {
      const merged = drainChunks(leadingHold, leadingHoldLen);
      emitSlice(merged, true, true);
      return;
    }

    if (pendingLen > 0) {
      const merged = drainChunks(pending, pendingLen);
      emitSlice(merged, emittedSlices === 0, true);
    }
  }

  public cancelTurn(turnId: number): void {
    const set = this.activeControllers.get(turnId);
    if (!set) return;
    for (const ctrl of set) {
      ctrl.abort('turn-cancelled');
    }
    set.clear();
    this.activeControllers.delete(turnId);
  }

  public cancelAllTurns(): void {
    for (const set of this.activeControllers.values()) {
      for (const ctrl of set) {
        ctrl.abort('turn-cancelled');
      }
      set.clear();
    }
    this.activeControllers.clear();
  }

  public listVoices(): string[] {
    if (this.availableVoices.length > 0) {
      return [...this.availableVoices];
    }
    return [this.defaultVoice];
  }

  public async dispose(): Promise<void> {
    this.cancelAllTurns();
    this._isReady = false;
    this._loadedFromCache = false;
    this.voiceLookup.clear();
    this.availableVoices = [];
    this.knownControlIds.clear();
    this.rawControlIds.clear();
    this.hiddenControlIds.clear();
    this.hasSteerRelease = false;
    this.laciLanguages.clear();
    if (this.ownsClient) {
      if (this.client.disposeAsync) {
        await this.client.disposeAsync();
      } else {
        this.client.dispose();
      }
    }
  }
}

class RetryableSilentAudioError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RetryableSilentAudioError';
  }
}

function sanitizeSpeakableText(raw: string): string {
  const cleaned = raw
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[`*_~]+/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned || !/[\p{L}\p{N}]/u.test(cleaned)) {
    return '';
  }
  return cleaned;
}

function scaleControls(controls: Record<string, number>, factor: number): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(controls)) {
    const scaled = Math.round(v * factor * 10000) / 10000;
    if (Math.abs(scaled) >= 1e-4) {
      out[k] = scaled;
    }
  }
  return out;
}

function findLeadingOnsetSample(
  pcm: Float32Array,
  windowSize: number,
  rmsThreshold: number,
): number {
  const step = Math.max(1, Math.floor(windowSize / 2));
  for (let i = 0; i + windowSize <= pcm.length; i += step) {
    let sumSq = 0;
    for (let j = 0; j < windowSize; j += 1) {
      const v = pcm[i + j];
      sumSq += v * v;
    }
    if (Math.sqrt(sumSq / windowSize) >= rmsThreshold) {
      return i;
    }
  }
  return -1;
}

function findTrailingSpeechSample(
  pcm: Float32Array,
  sampleRate: number,
  rmsThreshold: number,
): number {
  const windowSize = Math.max(32, Math.floor(sampleRate * 0.01));
  const step = Math.max(1, Math.floor(windowSize / 2));
  for (let end = pcm.length; end >= windowSize; end -= step) {
    const start = end - windowSize;
    let sumSq = 0;
    for (let j = start; j < end; j += 1) {
      const v = pcm[j];
      sumSq += v * v;
    }
    if (Math.sqrt(sumSq / windowSize) >= rmsThreshold) {
      return end;
    }
  }
  return pcm.length;
}
