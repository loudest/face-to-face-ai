import type { MicVAD, RealTimeVADOptions } from '@ricky0123/vad-web';
import type { IVADProvider, VADCallbacks, VADInitConfig } from '../../core/interfaces';
import type { VoiceInputMode } from '../../core/types';
import { importWithChunkRecovery } from '../../core/ChunkRecovery';

/**
 * Hands-free Silero VAD (@ricky0123/vad-web) + Push-to-Talk 16kHz PCM provider.
 * Always requests hardware echo cancellation, noise suppression, and auto gain control
 * so speaker playback does not falsely trigger barge-in.
 */
export class SileroVADProvider implements IVADProvider {
  public readonly name = 'Silero VAD (WebAudio + ONNX)';

  private micStream: MediaStream | null = null;
  private micVad: MicVAD | null = null;
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private pttProcessor: ScriptProcessorNode | null = null;
  private pttBuffers: Float32Array[] = [];
  private pttRecording = false;
  private levelRafId: number | null = null;
  private levelData: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(512 * 4));

  private callbacks: VADCallbacks | null = null;
  private config: VADInitConfig = {
    mode: 'vad',
    positiveSpeechThreshold: 0.65,
    negativeSpeechThreshold: 0.42,
    redemptionMs: 550,
    minSpeechMs: 240,
  };

  private _isActive = false;
  private _isMuted = false;
  private _mode: VoiceInputMode = 'vad';
  private _suspendedForSpeech = false;

  public get isActive(): boolean {
    return this._isActive;
  }

  public get isMuted(): boolean {
    return this._isMuted;
  }

  public get mode(): VoiceInputMode {
    return this._mode;
  }

  public async init(config: VADInitConfig, callbacks: VADCallbacks): Promise<void> {
    await this.dispose();
    this.config = {
      ...this.config,
      ...config,
    };
    this._mode = config.mode;
    this.callbacks = callbacks;

    // Ensure iOS 17+ AudioSession is capture-compatible before calling getUserMedia()
    if (typeof navigator !== 'undefined') {
      const nav = navigator as Navigator & { audioSession?: { type: string } };
      try {
        if (nav.audioSession && nav.audioSession.type !== 'play-and-record') {
          nav.audioSession.type = 'play-and-record';
        }
      } catch {
        // Ignore unsupported audioSession transitions
      }
    }

    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
      video: false,
    });

    this.setupAudioMeter(this.micStream);

    if (this._mode === 'vad') {
      await this.initSileroVad();
    }
  }

  private setupAudioMeter(stream: MediaStream): void {
    const Ctx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.audioCtx = new Ctx();
    this.sourceNode = this.audioCtx.createMediaStreamSource(stream);
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = 512;
    this.analyser.smoothingTimeConstant = 0.7;
    this.levelData = new Float32Array(new ArrayBuffer(this.analyser.fftSize * 4));
    this.sourceNode.connect(this.analyser);
  }

  private async initSileroVad(): Promise<void> {
    if (!this.micStream) return;
    if (this.micVad) {
      try {
        await this.micVad.destroy();
      } catch {
        // Ignore if VAD was never started
      }
      this.micVad = null;
    }

    const micStream = this.micStream;
    const posThresh = this.config.positiveSpeechThreshold ?? 0.65;
    const negThresh =
      this.config.negativeSpeechThreshold ?? Math.max(0.25, posThresh - 0.22);
    const redemptionMs = Math.max(128, this.config.redemptionMs ?? 550);
    const minSpeechMs = Math.max(96, this.config.minSpeechMs ?? 240);

    // Silero v5 uses 512-sample frames at 16kHz (~32ms per frame)
    const frameMs = 32;
    const redemptionFrames = Math.max(4, Math.round(redemptionMs / frameMs));
    const minSpeechFrames = Math.max(3, Math.round(minSpeechMs / frameMs));

    // Provide both legacy (vad-web 0.0.22) and modern (vad-web 0.0.31+) options so
    // type-checking and runtime work cleanly across both package versions.
    const vadOptions = {
      stream: micStream,
      getStream: async () => micStream,
      pauseStream: async () => {
        // SileroVADProvider owns micStream lifecycle and stops tracks in dispose().
      },
      resumeStream: async () => micStream,
      startOnLoad: false,
      model: 'v5',
      baseAssetPath: '/vad/',
      onnxWASMBasePath: '/ort/',
      // Keep Silero VAD on single-threaded SIMD WASM (<0.5ms per 512-sample frame).
      // Multi-threaded ORT spawns Emscripten Blob pthread workers via fn.toString(),
      // which breaks under Vite/esbuild production minification (ReferenceError in worker).
      ortConfig: (ort: { env: { logLevel?: string; wasm: { numThreads?: number; proxy?: boolean } } }) => {
        ort.env.logLevel = 'error';
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
      },
      positiveSpeechThreshold: posThresh,
      negativeSpeechThreshold: negThresh,
      redemptionFrames,
      minSpeechFrames,
      preSpeechPadFrames: 6,
      redemptionMs,
      minSpeechMs,
      preSpeechPadMs: 192,
      onSpeechStart: () => {
        if (this._isMuted || !this._isActive || this._mode !== 'vad') return;
        this.callbacks?.onSpeechStart();
      },
      onSpeechEnd: (audio: Float32Array) => {
        if (this._isMuted || !this._isActive || this._mode !== 'vad') return;
        this.callbacks?.onSpeechEnd(audio);
      },
      onVADMisfire: () => {
        if (this._isMuted || !this._isActive || this._mode !== 'vad') return;
        this.callbacks?.onVADMisfire?.();
      },
    } as Partial<RealTimeVADOptions>;

    const { MicVAD: MicVADClass } = await importWithChunkRecovery(
      () => import('@ricky0123/vad-web'),
    );
    this.micVad = await MicVADClass.new(vadOptions);
  }

  public async start(): Promise<void> {
    this._isActive = true;
    if (this.audioCtx && this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }
    this.startLevelLoop();

    if (this._mode === 'vad') {
      if (!this.micVad) {
        await this.initSileroVad();
      }
      if (!this._isMuted) {
        this.micVad?.start();
      }
    }
  }

  public pause(): void {
    this._isActive = false;
    this.stopLevelLoop();
    this.stopPttCapture(false);
    try {
      this.micVad?.pause();
    } catch {
      // Ignore if already paused
    }
  }

  /**
   * Stops live microphone tracks and tears down Web Audio capture so iOS WebKit releases
   * AVAudioSession's PlayAndRecord lock, allowing window.speechSynthesis to play audibly.
   */
  public async suspendMicrophoneForSpeech(): Promise<void> {
    if (this._suspendedForSpeech) return;
    this._suspendedForSpeech = true;
    this.stopLevelLoop();
    this.stopPttCapture(false);

    if (this.micVad) {
      try {
        await this.micVad.destroy();
      } catch {
        // Ignore teardown errors
      }
      this.micVad = null;
    }
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      this.sourceNode = null;
    }
    if (this.audioCtx) {
      try {
        await this.audioCtx.close();
      } catch {
        // Ignore close errors
      }
      this.audioCtx = null;
      this.analyser = null;
    }
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) {
        track.stop();
      }
      this.micStream = null;
    }
  }

  /**
   * Re-acquires microphone capture tracks and restarts Silero VAD after iOS speech finishes.
   */
  public async resumeMicrophoneAfterSpeech(): Promise<void> {
    if (!this._suspendedForSpeech) return;
    this._suspendedForSpeech = false;
    if (!this._isActive) return;

    // Ensure iOS 17+ AudioSession is capture-compatible before calling getUserMedia()
    if (typeof navigator !== 'undefined') {
      const nav = navigator as Navigator & { audioSession?: { type: string } };
      try {
        if (nav.audioSession && nav.audioSession.type !== 'play-and-record') {
          nav.audioSession.type = 'play-and-record';
        }
      } catch {
        // Ignore unsupported audioSession transitions
      }
    }

    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
      video: false,
    });
    for (const track of this.micStream.getAudioTracks()) {
      track.enabled = !this._isMuted;
    }
    this.setupAudioMeter(this.micStream);
    if (this.audioCtx && this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }
    this.startLevelLoop();

    if (this._mode === 'vad') {
      await this.initSileroVad();
      if (this._isActive && !this._isMuted && !this._suspendedForSpeech) {
        this.micVad?.start();
      }
    }
  }

  public setMuted(muted: boolean): void {
    this._isMuted = muted;
    if (this.micStream) {
      for (const track of this.micStream.getAudioTracks()) {
        track.enabled = !muted;
      }
    }
    if (muted) {
      this.stopPttCapture(false);
      try {
        this.micVad?.pause();
      } catch {
        // Ignore
      }
    } else if (this._isActive && this._mode === 'vad') {
      this.micVad?.start();
    }
  }

  public async setMode(mode: VoiceInputMode): Promise<void> {
    if (this._mode === mode) return;
    this._mode = mode;

    if (mode !== 'vad') {
      this.stopPttCapture(false);
      try {
        this.micVad?.pause();
      } catch {
        // Ignore
      }
    } else {
      this.stopPttCapture(false);
      if (this.micStream && !this.micVad) {
        await this.initSileroVad();
      }
      if (this._isActive && !this._isMuted) {
        this.micVad?.start();
      }
    }
  }

  public startPushToTalk(): void {
    if (this._mode !== 'ptt' || !this._isActive || this._isMuted) return;
    if (!this.audioCtx || !this.sourceNode || this.pttRecording) return;

    if (this.audioCtx.state === 'suspended') {
      void this.audioCtx.resume();
    }

    this.pttBuffers = [];
    this.pttRecording = true;

    // Capture raw mono PCM from the hardware-processed microphone stream
    const processor = this.audioCtx.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = (event: AudioProcessingEvent) => {
      if (!this.pttRecording) return;
      const input = event.inputBuffer.getChannelData(0);
      this.pttBuffers.push(new Float32Array(input));
    };

    // Route through silent gain so ScriptProcessor fires without audible loopback
    const silentGain = this.audioCtx.createGain();
    silentGain.gain.value = 0;

    this.sourceNode.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(this.audioCtx.destination);
    this.pttProcessor = processor;

    this.callbacks?.onSpeechStart();
  }

  public stopPushToTalk(): void {
    this.stopPttCapture(true);
  }

  private stopPttCapture(emitAudio: boolean): void {
    if (!this.pttRecording) return;
    this.pttRecording = false;

    if (this.pttProcessor) {
      try {
        this.sourceNode?.disconnect(this.pttProcessor);
        this.pttProcessor.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      this.pttProcessor = null;
    }

    if (!emitAudio || this.pttBuffers.length === 0 || !this.audioCtx) {
      this.pttBuffers = [];
      return;
    }

    const totalLen = this.pttBuffers.reduce((acc, b) => acc + b.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const chunk of this.pttBuffers) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    this.pttBuffers = [];

    const resampled = resampleTo16kHz(merged, this.audioCtx.sampleRate);
    // Ignore accidental micro-clicks shorter than 180ms
    if (resampled.length < 16000 * 0.18) {
      this.callbacks?.onVADMisfire?.();
      return;
    }
    this.callbacks?.onSpeechEnd(resampled);
  }

  public async updateThresholds(
    positiveThreshold: number,
    redemptionMs: number,
  ): Promise<void> {
    this.config.positiveSpeechThreshold = positiveThreshold;
    this.config.negativeSpeechThreshold = Math.max(0.22, positiveThreshold - 0.22);
    this.config.redemptionMs = redemptionMs;

    if (this._mode === 'vad' && this.micStream) {
      const wasActive = this._isActive && !this._isMuted;
      await this.initSileroVad();
      if (wasActive) {
        this.micVad?.start();
      }
    }
  }

  private startLevelLoop(): void {
    if (this.levelRafId !== null) return;
    const tick = () => {
      if (!this._isActive) {
        this.levelRafId = null;
        return;
      }
      if (this.analyser && !this._isMuted) {
        this.analyser.getFloatTimeDomainData(this.levelData);
        let sumSq = 0;
        for (let i = 0; i < this.levelData.length; i += 1) {
          const s = this.levelData[i];
          sumSq += s * s;
        }
        const rms = Math.sqrt(sumSq / this.levelData.length);
        this.callbacks?.onAudioLevel?.(rms);
      } else {
        this.callbacks?.onAudioLevel?.(0);
      }
      this.levelRafId = requestAnimationFrame(tick);
    };
    this.levelRafId = requestAnimationFrame(tick);
  }

  private stopLevelLoop(): void {
    if (this.levelRafId !== null) {
      cancelAnimationFrame(this.levelRafId);
      this.levelRafId = null;
    }
    this.callbacks?.onAudioLevel?.(0);
  }

  public async dispose(): Promise<void> {
    this._suspendedForSpeech = false;
    this.pause();
    if (this.micVad) {
      try {
        await this.micVad.destroy();
      } catch {
        // Ignore
      }
      this.micVad = null;
    }
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore
      }
      this.sourceNode = null;
    }
    if (this.audioCtx) {
      try {
        await this.audioCtx.close();
      } catch {
        // Ignore
      }
      this.audioCtx = null;
      this.analyser = null;
    }
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) {
        track.stop();
      }
      this.micStream = null;
    }
  }
}

function resampleTo16kHz(samples: Float32Array, sourceSampleRate: number): Float32Array {
  const targetRate = 16000;
  if (sourceSampleRate === targetRate || samples.length === 0) {
    return samples;
  }
  const ratio = sourceSampleRate / targetRate;
  const targetLength = Math.max(1, Math.round(samples.length / ratio));
  const result = new Float32Array(targetLength);
  for (let i = 0; i < targetLength; i += 1) {
    const srcIdx = i * ratio;
    const i0 = Math.floor(srcIdx);
    const i1 = Math.min(samples.length - 1, i0 + 1);
    const frac = srcIdx - i0;
    result[i] = samples[i0] * (1 - frac) + samples[i1] * frac;
  }
  return result;
}
