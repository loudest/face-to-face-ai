import type {
  AudioPlaybackFrame,
  IosAudioOutputRoute,
  OculusViseme,
  SynthesizedAudioChunk,
} from '../core/types';
import {
  extractAcousticLipEnvelope,
  sampleAcousticLipEnvelope,
  sampleVisemesAtTime,
  type AcousticLipEnvelope,
} from '../avatar/PhonemeVisemeMapper';

interface ScheduledChunkEntry {
  chunk: SynthesizedAudioChunk;
  source: AudioBufferSourceNode;
  startTime: number;
  endTime: number;
  acousticEnvelope: AcousticLipEnvelope;
}

export interface GaplessAudioPlayerCallbacks {
  onFirstAudioPlay?: (turnId: number, timestampMs: number) => void;
  onChunkStart?: (chunk: SynthesizedAudioChunk) => void;
  onTurnPlaybackComplete?: (turnId: number) => void;
  onAudioBlocked?: (blocked: boolean) => void;
}

/**
 * Generates a subtle synthetic 130 ms close-mic studio early-reflection impulse response
 * so neural TTS feels physically present in a quiet room rather than sterile digital mono.
 */
function createStudioRoomImpulse(ctx: AudioContext): AudioBuffer {
  const sampleRate = ctx.sampleRate;
  const length = Math.floor(sampleRate * 0.13);
  const buffer = ctx.createBuffer(2, length, sampleRate);

  for (let ch = 0; ch < 2; ch += 1) {
    const data = buffer.getChannelData(ch);
    // Deterministic subtle stereo decorrelation using prime phase offsets
    let seed = ch === 0 ? 1337 : 4219;
    const nextRand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed / 2147483647) * 2 - 1;
    };

    let lp = 0;
    for (let i = 0; i < length; i += 1) {
      const t = i / length;
      // Exponential decay with soft early-reflection attack
      const env = Math.pow(1 - t, 3.2) * Math.min(1, i / (sampleRate * 0.008));
      const white = nextRand();
      // Warm low-pass damping so room tail never sounds metallic or sibilant
      lp = lp * 0.72 + white * 0.28;
      data[i] = lp * env * 0.45;
    }
  }

  return buffer;
}

/**
 * Web Audio API gapless chunk scheduler with:
 * - Real-time Broadcast Studio Vocal Mastering Chain (EQ + Warmth + Air + Compressor + Subtle Room Ambience)
 * - Natural inter-clause breath spacing
 * - Real-time AnalyserNode RMS extraction for 60 FPS lip-sync
 * - Instant 20ms click-free barge-in fade-out
 */
export class GaplessAudioPlayer {
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private inputBus: GainNode | null = null;
  private bypassGain: GainNode | null = null;
  private masteredGain: GainNode | null = null;
  private masterGain: GainNode | null = null;
  private turnGain: GainNode | null = null;
  private studioMasteringEnabled = true;
  private audioOutputRoute: IosAudioOutputRoute = 'speaker';

  private scheduled: ScheduledChunkEntry[] = [];
  private pendingChunks: SynthesizedAudioChunk[] = [];
  private startEventTimers: number[] = [];
  private nextScheduleTime = 0;
  private activeTurnId: number | null = null;
  private firstPlayEmittedForTurn: number | null = null;
  private streamFinalizedForTurn: number | null = null;
  private resumeInFlight: Promise<boolean> | null = null;
  private audioBlocked = false;
  private gestureListenersAttached = false;
  private stateChangeHandler: (() => void) | null = null;
  private callbacks: GaplessAudioPlayerCallbacks;

  private readonly handleUserGestureUnlock = (): void => {
    if (!this.audioCtx) return;
    if (this.audioCtx.state !== 'running' || this.pendingChunks.length > 0) {
      this.unlockFromUserGesture();
    }
  };

  constructor(callbacks: GaplessAudioPlayerCallbacks = {}) {
    this.callbacks = callbacks;
  }

  private setAudioBlocked(blocked: boolean): void {
    if (this.audioBlocked === blocked) return;
    this.audioBlocked = blocked;
    this.callbacks.onAudioBlocked?.(blocked);
  }

  private attachGestureUnlockListeners(): void {
    if (this.gestureListenersAttached || typeof window === 'undefined') return;
    if (typeof window.addEventListener !== 'function') return;
    window.addEventListener('pointerdown', this.handleUserGestureUnlock, {
      capture: true,
      passive: true,
    });
    window.addEventListener('keydown', this.handleUserGestureUnlock, {
      capture: true,
      passive: true,
    });
    window.addEventListener('touchstart', this.handleUserGestureUnlock, {
      capture: true,
      passive: true,
    });
    this.gestureListenersAttached = true;
  }

  private detachGestureUnlockListeners(): void {
    if (!this.gestureListenersAttached || typeof window === 'undefined') return;
    if (typeof window.removeEventListener === 'function') {
      window.removeEventListener('pointerdown', this.handleUserGestureUnlock, true);
      window.removeEventListener('keydown', this.handleUserGestureUnlock, true);
      window.removeEventListener('touchstart', this.handleUserGestureUnlock, true);
    }
    this.gestureListenersAttached = false;
  }

  public setStudioMastering(enabled: boolean): void {
    this.studioMasteringEnabled = enabled;
    if (this.audioCtx && this.bypassGain && this.masteredGain) {
      const now = this.audioCtx.currentTime;
      this.masteredGain.gain.setTargetAtTime(enabled ? 1.0 : 0.0, now, 0.02);
      this.bypassGain.gain.setTargetAtTime(enabled ? 0.0 : 1.0, now, 0.02);
    }
  }

  public setAudioOutputRoute(route: IosAudioOutputRoute): void {
    this.audioOutputRoute = route;
    const targetGain = route === 'earpiece' ? 0.85 : 1.0;
    if (this.audioCtx && this.masterGain) {
      const now = this.audioCtx.currentTime;
      this.masterGain.gain.setTargetAtTime(targetGain, now, 0.025);
    }
  }

  public ensureContext(autoResume = true): AudioContext | null {
    if (typeof window === 'undefined') {
      return null;
    }
    if (!this.audioCtx || this.audioCtx.state === 'closed') {
      this.detachContextStateListener();
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!Ctx) return null;
      const ctx = new Ctx();
      this.audioCtx = ctx;

      this.inputBus = ctx.createGain();
      this.inputBus.gain.value = 1.0;

      // Analyser kept connected on pre-reverb bus for optional metering
      this.analyser = ctx.createAnalyser();
      this.analyser.fftSize = 512;
      this.analyser.smoothingTimeConstant = 0.55;
      this.inputBus.connect(this.analyser);

      // Output master gain (slightly attenuated in earpiece mode for comfortable ear-level listening)
      this.masterGain = ctx.createGain();
      this.masterGain.gain.value = this.audioOutputRoute === 'earpiece' ? 0.85 : 1.0;
      this.masterGain.connect(ctx.destination);

      // Dry bypass path
      this.bypassGain = ctx.createGain();
      this.bypassGain.gain.value = this.studioMasteringEnabled ? 0.0 : 1.0;
      this.inputBus.connect(this.bypassGain);
      this.bypassGain.connect(this.masterGain);

      // Studio Broadcast Vocal Mastering Chain:
      // 1. 75Hz High-Pass rumble cleanup
      const highPass = ctx.createBiquadFilter();
      highPass.type = 'highpass';
      highPass.frequency.value = 75;
      highPass.Q.value = 0.7;

      // 2. Warm close-mic proximity shelf (185Hz +1.8 dB)
      const warmth = ctx.createBiquadFilter();
      warmth.type = 'lowshelf';
      warmth.frequency.value = 185;
      warmth.gain.value = 1.8;

      // 3. De-boxiness cut (410Hz -1.6 dB) to remove synthetic vocoder resonance
      const deBox = ctx.createBiquadFilter();
      deBox.type = 'peaking';
      deBox.frequency.value = 410;
      deBox.Q.value = 1.2;
      deBox.gain.value = -1.6;

      // 4. Natural vocal presence clarity (3.1kHz +1.5 dB)
      const presence = ctx.createBiquadFilter();
      presence.type = 'peaking';
      presence.frequency.value = 3100;
      presence.Q.value = 1.1;
      presence.gain.value = 1.5;

      // 5. Silky breath air exciter (7.8kHz +2.2 dB)
      const airShelf = ctx.createBiquadFilter();
      airShelf.type = 'highshelf';
      airShelf.frequency.value = 7800;
      airShelf.gain.value = 2.2;

      // 6. Soft-knee studio broadcast vocal compressor
      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.value = -19;
      compressor.knee.value = 18;
      compressor.ratio.value = 2.3;
      compressor.attack.value = 0.008;
      compressor.release.value = 0.16;

      // 7. Subtle room early-reflection stereo ambience (6.5% wet)
      const convolver = ctx.createConvolver();
      convolver.buffer = createStudioRoomImpulse(ctx);
      const dryMix = ctx.createGain();
      dryMix.gain.value = 0.94;
      const wetMix = ctx.createGain();
      wetMix.gain.value = 0.068;

      this.masteredGain = ctx.createGain();
      this.masteredGain.gain.value = this.studioMasteringEnabled ? 1.0 : 0.0;

      this.inputBus.connect(highPass);
      highPass.connect(warmth);
      warmth.connect(deBox);
      deBox.connect(presence);
      presence.connect(airShelf);
      airShelf.connect(compressor);

      compressor.connect(dryMix);
      compressor.connect(convolver);
      convolver.connect(wetMix);

      dryMix.connect(this.masteredGain);
      wetMix.connect(this.masteredGain);
      this.masteredGain.connect(this.masterGain);

      this.createFreshTurnGain();

      const onStateChange = () => {
        if (this.audioCtx === ctx && ctx.state === 'running') {
          this.setAudioBlocked(false);
          this.flushPendingChunks();
        }
      };
      this.stateChangeHandler = onStateChange;
      ctx.addEventListener?.('statechange', onStateChange);
    }

    this.attachGestureUnlockListeners();

    if (this.audioCtx.state !== 'running') {
      if (autoResume) {
        void this.resumeIfNeeded();
      }
    } else {
      this.setAudioBlocked(false);
    }

    return this.audioCtx;
  }

  private detachContextStateListener(): void {
    if (this.audioCtx && this.stateChangeHandler) {
      this.audioCtx.removeEventListener?.('statechange', this.stateChangeHandler);
    }
    this.stateChangeHandler = null;
  }

  /**
   * Must be called synchronously inside a user click/keypress/submit handler
   * BEFORE any async model bootstrap awaits so browser autoplay policies keep
   * AudioContext running even when model loading takes several seconds.
   */
  public unlockFromUserGesture(): void {
    // Do NOT force navigator.audioSession.type = 'playback' here: on iOS 17+ WebKit,
    // an output-only 'playback' session causes subsequent getUserMedia() or SpeechRecognition
    // calls to throw "AudioSession category is not compatible with audio capture."
    const ctx = this.ensureContext(false);
    if (!ctx) return;

    if (ctx.state !== 'running') {
      try {
        const resumePromise = ctx.resume();
        void Promise.resolve(resumePromise)
          .then(() => {
            if (this.audioCtx === ctx && ctx.state === 'running') {
              this.setAudioBlocked(false);
              this.flushPendingChunks();
            }
          })
          .catch(() => {
            // Browser kept context suspended; gesture listener will retry on next click
          });
      } catch {
        // Ignore synchronous resume errors
      }
    } else {
      this.setAudioBlocked(false);
      this.flushPendingChunks();
    }

    // Play a 1-sample silent buffer synchronously inside the gesture stack to
    // prime Safari/WebKit and macOS CoreAudio hardware output immediately.
    try {
      const silent = ctx.createBuffer(1, 1, Math.max(8000, ctx.sampleRate || 24000));
      const src = ctx.createBufferSource();
      src.buffer = silent;
      src.connect(ctx.destination);
      src.start(0);
    } catch {
      // Ignore if AudioContext cannot start silent unlock buffer yet
    }
  }

  /**
   * Suspends the existing gesture-unlocked AudioContext (without closing it, preserving
   * iOS WebKit autoplay authorization) so iOS CoreAudio can release PlayAndRecord /
   * Bluetooth HFP (VoiceProcessingIO) and switch back to full-quality A2DP / media speaker
   * playback before resumeIfNeeded() resumes output.
   */
  public async suspendForAudioRouteSwitch(): Promise<void> {
    const ctx = this.audioCtx;
    if (!ctx || ctx.state !== 'running' || typeof ctx.suspend !== 'function') {
      return;
    }
    try {
      await Promise.race([
        Promise.resolve(ctx.suspend()),
        new Promise<void>((resolve) => globalThis.setTimeout(resolve, 250)),
      ]);
    } catch {
      // Ignore suspend errors on browsers that restrict AudioContext state transitions
    }
  }

  /**
   * Actively resumes a suspended or macOS-interrupted AudioContext (for example
   * right after getUserMedia switches CoreAudio/Bluetooth hardware routes) and
   * flushes any queued speech chunks once the hardware clock is running.
   */
  public async resumeIfNeeded(): Promise<boolean> {
    const ctx = this.audioCtx && this.audioCtx.state !== 'closed' ? this.audioCtx : this.ensureContext();
    if (!ctx) return false;
    if (ctx.state === 'running') {
      this.setAudioBlocked(false);
      this.flushPendingChunks();
      return true;
    }

    if (!this.resumeInFlight) {
      this.resumeInFlight = new Promise<boolean>((resolve) => {
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          const isRunning = this.audioCtx === ctx && ctx.state === 'running';
          if (isRunning) {
            this.setAudioBlocked(false);
            this.flushPendingChunks();
          }
          resolve(isRunning);
        };

        // Timeout guard: when autoplay policy blocks resume(), browsers may leave
        // the returned Promise pending indefinitely until the next user gesture.
        const timerId = globalThis.setTimeout(finish, 450);

        try {
          Promise.resolve(ctx.resume())
            .then(() => {
              globalThis.clearTimeout(timerId);
              finish();
            })
            .catch(() => {
              globalThis.clearTimeout(timerId);
              finish();
            });
        } catch {
          globalThis.clearTimeout(timerId);
          finish();
        }
      }).finally(() => {
        this.resumeInFlight = null;
      });
    }

    return this.resumeInFlight;
  }

  private createFreshTurnGain(): GainNode | null {
    if (!this.audioCtx || !this.inputBus) return null;
    const ctx = this.audioCtx;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(1.0, ctx.currentTime);
    gain.connect(this.inputBus);
    this.turnGain = gain;
    return gain;
  }

  public startTurn(turnId: number): void {
    this.stop();
    this.ensureContext();
    this.activeTurnId = turnId;
    this.firstPlayEmittedForTurn = null;
    this.streamFinalizedForTurn = null;
    this.nextScheduleTime = 0;
    this.createFreshTurnGain();
  }

  public enqueueChunk(chunk: SynthesizedAudioChunk): void {
    if (this.activeTurnId !== null && chunk.turnId !== this.activeTurnId) {
      return;
    }

    const ctx = this.ensureContext();
    if (!ctx) return;
    if (!this.turnGain) {
      this.createFreshTurnGain();
    }
    if (!this.turnGain) return;
    if (this.activeTurnId === null) {
      this.activeTurnId = chunk.turnId;
    }

    // Never schedule AudioBufferSourceNode.start() onto a suspended or interrupted
    // AudioContext whose currentTime is frozen. Hold chunks in order until running.
    if (ctx.state !== 'running') {
      this.pendingChunks.push(chunk);
      void this.resumeIfNeeded().then((running) => {
        if (!running && this.pendingChunks.length > 0 && this.activeTurnId === chunk.turnId) {
          this.setAudioBlocked(true);
        }
      });
      return;
    }

    if (this.pendingChunks.length > 0) {
      this.flushPendingChunks();
    }

    this.scheduleChunkOnRunningContext(ctx, chunk);
  }

  private flushPendingChunks(): void {
    const ctx = this.audioCtx;
    if (!ctx || ctx.state !== 'running' || this.pendingChunks.length === 0) {
      return;
    }
    const queued = this.pendingChunks;
    this.pendingChunks = [];
    for (const chunk of queued) {
      if (this.activeTurnId !== null && chunk.turnId !== this.activeTurnId) {
        continue;
      }
      this.scheduleChunkOnRunningContext(ctx, chunk);
    }
  }

  private scheduleChunkOnRunningContext(
    ctx: AudioContext,
    chunk: SynthesizedAudioChunk,
  ): void {
    if (!this.turnGain) {
      this.createFreshTurnGain();
    }
    if (!this.turnGain) return;

    const buffer = ctx.createBuffer(1, chunk.pcm.length, chunk.sampleRate);
    buffer.getChannelData(0).set(chunk.pcm);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.turnGain);

    const now = ctx.currentTime;
    const leadIn = 0.012;
    const startTime =
      this.nextScheduleTime >= now ? this.nextScheduleTime : now + leadIn;
    const endTime = startTime + buffer.duration;
    // Schedule slices back-to-back with zero gap unless an explicit trailing pause is requested
    const naturalGap = Math.max(0, Math.min(0.25, chunk.trailingPauseSec ?? 0));
    this.nextScheduleTime = endTime + naturalGap;

    const acousticEnvelope = extractAcousticLipEnvelope(chunk.pcm, chunk.sampleRate);

    const entry: ScheduledChunkEntry = {
      chunk,
      source,
      startTime,
      endTime,
      acousticEnvelope,
    };

    this.scheduled.push(entry);

    const delayMs = Math.max(0, (startTime - now) * 1000);
    const shouldEmitFirstPlay = this.firstPlayEmittedForTurn !== chunk.turnId;
    if (shouldEmitFirstPlay) {
      this.firstPlayEmittedForTurn = chunk.turnId;
    }

    const emitStartEvents = () => {
      if (this.activeTurnId !== chunk.turnId) return;
      if (shouldEmitFirstPlay) {
        this.callbacks.onFirstAudioPlay?.(chunk.turnId, performance.now());
      }
      this.callbacks.onChunkStart?.(chunk);
    };

    if (delayMs > 4 && typeof window !== 'undefined' && typeof window.setTimeout === 'function') {
      const timerId = window.setTimeout(emitStartEvents, delayMs);
      this.startEventTimers.push(timerId);
    } else {
      emitStartEvents();
    }

    source.onended = () => {
      const idx = this.scheduled.indexOf(entry);
      if (idx !== -1) {
        this.scheduled.splice(idx, 1);
      }
      this.checkTurnCompletion(chunk.turnId);
    };

    source.start(startTime);
  }

  public markTurnStreamEnded(turnId: number): void {
    if (this.activeTurnId !== turnId) return;
    this.streamFinalizedForTurn = turnId;
    this.checkTurnCompletion(turnId);
  }

  private checkTurnCompletion(turnId: number): void {
    if (
      this.activeTurnId === turnId &&
      this.streamFinalizedForTurn === turnId &&
      this.scheduled.length === 0 &&
      this.pendingChunks.length === 0
    ) {
      const completedTurn = turnId;
      this.activeTurnId = null;
      this.nextScheduleTime = 0;
      this.callbacks.onTurnPlaybackComplete?.(completedTurn);
    }
  }

  /**
   * Immediately halts all active and scheduled audio playback with a 20ms anti-click fade.
   */
  public stop(): void {
    const ctx = this.audioCtx;
    const oldGain = this.turnGain;
    const oldEntries = this.scheduled;

    this.scheduled = [];
    this.pendingChunks = [];
    for (const timerId of this.startEventTimers) {
      globalThis.clearTimeout(timerId);
    }
    this.startEventTimers = [];
    this.nextScheduleTime = 0;
    this.activeTurnId = null;
    this.firstPlayEmittedForTurn = null;
    this.streamFinalizedForTurn = null;
    this.turnGain = null;

    // Detach onended callbacks synchronously so fading/stopped nodes can never
    // trigger stale completion callbacks for a cancelled turn or previous persona.
    for (const entry of oldEntries) {
      entry.source.onended = null;
    }

    if (ctx && oldGain) {
      const now = ctx.currentTime;
      try {
        oldGain.gain.cancelScheduledValues(now);
        oldGain.gain.setValueAtTime(Math.max(0.001, oldGain.gain.value), now);
        oldGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.02);
      } catch {
        oldGain.gain.value = 0;
      }

      globalThis.setTimeout(() => {
        for (const entry of oldEntries) {
          try {
            entry.source.stop();
            entry.source.disconnect();
          } catch {
            // Source already stopped
          }
        }
        try {
          oldGain.disconnect();
        } catch {
          // Already disconnected
        }
      }, 26);
    } else {
      for (const entry of oldEntries) {
        try {
          entry.source.stop();
          entry.source.disconnect();
        } catch {
          // Ignore
        }
      }
    }
  }

  /**
   * Clears all scheduled buffers, pending chunks, turn markers, and blocked-audio
   * state so a newly selected persona starts streaming from a clean schedule.
   */
  public resetStreamState(): void {
    this.stop();
    this.setAudioBlocked(false);
  }

  public isPlaying(): boolean {
    if (!this.audioCtx || this.scheduled.length === 0) return false;
    const now = this.audioCtx.currentTime;
    return this.scheduled.some((item) => now >= item.startTime - 0.05 && now <= item.endTime);
  }

  public samplePlaybackFrame(): AudioPlaybackFrame {
    if (!this.audioCtx || !this.analyser || this.scheduled.length === 0) {
      return {
        isPlaying: false,
        turnId: null,
        chunkIndex: null,
        elapsedSec: 0,
        rms: 0,
        activeViseme: 'viseme_sil',
        visemeWeights: {},
      };
    }

    const now = this.audioCtx.currentTime;
    const current = this.scheduled.find(
      (entry) => now >= entry.startTime && now <= entry.endTime,
    );

    if (!current) {
      return {
        isPlaying: false,
        turnId: this.activeTurnId,
        chunkIndex: null,
        elapsedSec: 0,
        rms: 0,
        activeViseme: 'viseme_sil',
        visemeWeights: {},
      };
    }

    const elapsedSec = Math.max(0, now - current.startTime);
    // 20ms anticipatory lookahead compensates for audio output latency + 1 RAF + smoothing
    // so lip openings hit acoustic vowel peaks and close cleanly as pauses begin.
    const lookaheadSec = Math.min(current.chunk.durationSec, elapsedSec + 0.02);
    const { openness, sibilance } = sampleAcousticLipEnvelope(
      current.acousticEnvelope,
      lookaheadSec,
    );

    // Clean closure during real acoustic pauses / breaths (zero lingering tail)
    if (openness < 0.035) {
      return {
        isPlaying: true,
        turnId: current.chunk.turnId,
        chunkIndex: current.chunk.chunkIndex,
        elapsedSec,
        rms: 0,
        activeViseme: 'viseme_sil',
        visemeWeights: {},
      };
    }

    const { weights } = sampleVisemesAtTime(
      current.chunk.visemes,
      lookaheadSec,
    );

    // Separate vowel/consonant shape selection from true real-time PCM lip openness
    let maxOpenCue = 0;
    let dominantOpenViseme: OculusViseme = sibilance > 0.42 ? 'viseme_E' : 'viseme_aa';
    for (const [k, v] of Object.entries(weights) as [OculusViseme, number][]) {
      if (k === 'viseme_PP' || k === 'viseme_sil') continue;
      if (v > maxOpenCue) {
        maxOpenCue = v;
        dominantOpenViseme = k;
      }
    }

    const ppWeight = weights.viseme_PP ?? 0;
    const modulatedWeights: Partial<Record<OculusViseme, number>> = {};

    // Allow bilabial P/B/M closure only when acoustics corroborate a consonant dip (not mid-vowel)
    if (ppWeight > 0.45 && openness < 0.52) {
      const closeFactor = Math.min(1, ppWeight);
      modulatedWeights.viseme_PP = closeFactor;
      const suppress = 1 - closeFactor * 0.85;
      if (maxOpenCue > 0.05) {
        const norm = Math.max(0.35, maxOpenCue);
        for (const [k, v] of Object.entries(weights) as [OculusViseme, number][]) {
          if (k === 'viseme_PP' || k === 'viseme_sil') continue;
          modulatedWeights[k] = Math.min(1, (v / norm) * openness * suppress);
        }
      }
      return {
        isPlaying: true,
        turnId: current.chunk.turnId,
        chunkIndex: current.chunk.chunkIndex,
        elapsedSec,
        rms: Math.min(0.42, openness * 0.42),
        activeViseme: 'viseme_PP',
        visemeWeights: modulatedWeights,
      };
    }

    if (maxOpenCue > 0.08) {
      const norm = Math.max(0.35, maxOpenCue);
      for (const [k, v] of Object.entries(weights) as [OculusViseme, number][]) {
        if (k === 'viseme_PP' || k === 'viseme_sil') continue;
        modulatedWeights[k] = Math.min(1, (v / norm) * openness);
      }
      if (ppWeight > 0.15 && openness < 0.65) {
        modulatedWeights.viseme_PP = ppWeight * (1 - openness * 0.6);
      }
    } else {
      // Audible voice outside a text cue (e.g. stretched vowel or breathy filler): open naturally
      const fallbackViseme: OculusViseme = sibilance > 0.42 ? 'viseme_E' : 'viseme_aa';
      modulatedWeights[fallbackViseme] = Math.min(1, openness * (sibilance > 0.42 ? 0.82 : 0.92));
      dominantOpenViseme = fallbackViseme;
    }

    return {
      isPlaying: true,
      turnId: current.chunk.turnId,
      chunkIndex: current.chunk.chunkIndex,
      elapsedSec,
      rms: Math.min(0.42, openness * 0.42),
      activeViseme: dominantOpenViseme,
      visemeWeights: modulatedWeights,
    };
  }

  public dispose(): void {
    this.stop();
    this.detachGestureUnlockListeners();
    this.detachContextStateListener();
    this.setAudioBlocked(false);
    if (this.audioCtx) {
      void this.audioCtx.close();
      this.audioCtx = null;
      this.analyser = null;
      this.inputBus = null;
      this.bypassGain = null;
      this.masteredGain = null;
      this.masterGain = null;
    }
  }
}
