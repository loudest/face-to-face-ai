import type {
  ITTSProvider,
  TTSInitConfig,
  TTSSynthesizeOptions,
} from '../../core/interfaces';
import type {
  AudioPlaybackFrame,
  IosAudioOutputRoute,
  SynthesizedAudioChunk,
} from '../../core/types';
import {
  buildVisemeCuesFromText,
  sampleVisemesAtTime,
} from '../../avatar/PhonemeVisemeMapper';

export interface SpeechVoiceLike {
  name: string;
  lang: string;
  localService?: boolean;
  default?: boolean;
}

const MAX_WEBSPEECH_SEGMENT_CHARS = 165;

const PERSONA_VOICE_PREFERENCES: Record<
  string,
  { patterns: RegExp[]; preferredLangs: string[]; pitch: number }
> = {
  sarah: {
    patterns: [
      /\b(ava|zoe|samantha|nicky|allison|susan|victoria)\b/i,
      /siri.*(female|voice 4|voice 1)/i,
      /google us english/i,
    ],
    preferredLangs: ['en-us', 'en-ca', 'en'],
    pitch: 1.02,
  },
  mark: {
    patterns: [
      /\b(daniel|aaron|arthur|alex|nathan|evan|oliver|gordon|tom|malcolm|fred)\b/i,
      /siri.*(male|voice 2|voice 3)/i,
      /google uk english male/i,
    ],
    preferredLangs: ['en-us', 'en-gb', 'en'],
    pitch: 0.94,
  },
  anna: {
    patterns: [
      /\b(serena|martha|kate|moira|karen|tessa|fiona|stephanie|samantha)\b/i,
      /google uk english female/i,
      /siri.*(female|voice 1|voice 4)/i,
    ],
    preferredLangs: ['en-gb', 'en-ie', 'en-au', 'en-us', 'en'],
    pitch: 1.04,
  },
  kiara: {
    patterns: [
      /\b(samantha|ava|zoe|allison|nicky|victoria|susan|tessa|moira)\b/i,
      /google us english/i,
      /siri.*(female|voice 4|voice 1)/i,
    ],
    preferredLangs: ['en-us', 'en-gb', 'en'],
    pitch: 0.98,
  },
};

/**
 * Maps the user's preferred iOS hardware audio output route to the corresponding
 * iOS WebKit navigator.audioSession.type category:
 * - 'speaker'  -> 'playback' (bottom loudspeaker / full-bandwidth A2DP)
 * - 'earpiece' -> 'play-and-record' (top phone earpiece receiver when no headset is connected)
 */
export function getPlaybackAudioSessionTypeForIosRoute(
  route?: IosAudioOutputRoute,
): 'playback' | 'play-and-record' {
  return route === 'earpiece' ? 'play-and-record' : 'playback';
}

/**
 * Sets navigator.audioSession.type on iOS 17+ WebKit (Safari & Chrome CriOS) so media
 * playback routes cleanly to the selected hardware output (speakerphone or earpiece).
 */
export function setBrowserAudioSessionType(
  type: 'playback' | 'play-and-record' | 'auto',
): void {
  if (typeof navigator === 'undefined') return;
  const nav = navigator as Navigator & { audioSession?: { type: string } };
  if (!nav.audioSession) return;
  try {
    if (nav.audioSession.type !== type) {
      nav.audioSession.type = type;
    }
  } catch {
    // Ignore unsupported audioSession transitions
  }
}

function resolvePersonaKey(personaId?: string, voice?: string): 'sarah' | 'mark' | 'anna' | 'kiara' {
  const pid = (personaId ?? '').trim().toLowerCase();
  if (pid === 'mark' || pid === 'anna' || pid === 'sarah' || pid === 'kiara') {
    return pid;
  }
  const v = (voice ?? '').trim().toLowerCase();
  if (v === 'wyatt' || v === 'thaddeus' || v === 'jett' || v === 'rupert' || v === 'cillian') {
    return 'mark';
  }
  return 'sarah';
}

/**
 * Splits text into short iOS-WebKit-safe segments (<= maxChars) on sentence/clause/word
 * boundaries so iOS SpeechSynthesis never silently drops long utterances.
 */
export function splitTextForWebSpeech(
  text: string,
  maxChars = MAX_WEBSPEECH_SEGMENT_CHARS,
): string[] {
  const normalized = text.replace(/\s+/g, ' ').trim();
  if (!normalized) return [];
  if (normalized.length <= maxChars) return [normalized];

  const sentencePieces = normalized.match(/[^.!?]+[.!?]+(?:\s+|$)|[^.!?]+$/g) ?? [normalized];
  const segments: string[] = [];

  for (const rawPiece of sentencePieces) {
    let remaining = rawPiece.trim();
    while (remaining.length > maxChars) {
      let splitAt = -1;
      for (let i = Math.min(maxChars, remaining.length - 1); i >= 32; i -= 1) {
        const ch = remaining[i];
        if (ch === ',' || ch === ';' || ch === ':') {
          splitAt = i + 1;
          break;
        }
      }
      if (splitAt === -1) {
        const spaceIdx = remaining.lastIndexOf(' ', maxChars);
        splitAt = spaceIdx > 20 ? spaceIdx : maxChars;
      }
      const head = remaining.slice(0, splitAt).trim();
      if (head) segments.push(head);
      remaining = remaining.slice(splitAt).trim();
    }
    if (remaining) segments.push(remaining);
  }

  return segments.filter((s) => /[A-Za-z0-9]/.test(s));
}

/**
 * Picks the best available on-device OS speech synthesis voice matching the active
 * persona (Sarah, Mark, Anna), strongly preferring localService voices so iOS WebKit
 * never stalls on un-downloaded remote voice stubs.
 */
export function selectWebSpeechVoice<T extends SpeechVoiceLike>(
  voices: readonly T[],
  options: { voice?: string; personaId?: string },
): T | null {
  if (!voices.length) return null;

  const requested = (options.voice ?? '').trim().toLowerCase();
  if (requested) {
    const exactMatch = voices.find((v) => v.name.toLowerCase() === requested);
    if (exactMatch) return exactMatch;
  }

  const personaKey = resolvePersonaKey(options.personaId, options.voice);
  const prefs = PERSONA_VOICE_PREFERENCES[personaKey];
  const englishVoices = voices.filter((v) => /^en\b/i.test(v.lang));
  const pool = englishVoices.length > 0 ? englishVoices : voices;

  const scoreQuality = (v: T): number => {
    let score = 0;
    // Prefer guaranteed local on-device voices first so iOS never blocks on missing downloads
    if (v.localService !== false) score += 8;
    if (/premium|enhanced|natural|neural|siri/i.test(v.name)) score += 4;
    const langLower = v.lang.toLowerCase();
    const langIdx = prefs.preferredLangs.findIndex((prefix) => langLower.startsWith(prefix));
    if (langIdx >= 0) {
      score += Math.max(1, prefs.preferredLangs.length - langIdx);
    }
    return score;
  };

  for (const pattern of prefs.patterns) {
    const matches = pool.filter((v) => pattern.test(v.name));
    if (matches.length > 0) {
      matches.sort((a, b) => scoreQuality(b) - scoreQuality(a));
      return matches[0];
    }
  }

  if (requested) {
    const partial = pool.find((v) => v.name.toLowerCase().includes(requested));
    if (partial) return partial;
  }

  const sorted = [...pool].sort((a, b) => scoreQuality(b) - scoreQuality(a));
  return sorted[0] ?? null;
}

/**
 * Zero-VRAM on-device Text-to-Speech provider backed by the browser / OS
 * SpeechSynthesis engine (Apple AVSpeechSynthesizer on iOS Safari & Chrome).
 * Drives real-time grapheme-to-viseme lip-sync frames and stays completely
 * under iOS WKWebView Jetsam memory ceilings.
 */
export class WebSpeechTTSProvider implements ITTSProvider {
  public readonly name = 'On-Device Web Speech (Mobile Safe)';
  public readonly kind = 'webspeech' as const;

  private _isReady = false;
  private cancelledTurns = new Set<number>();
  private activeRafId: number | null = null;
  private activeUtterance: SpeechSynthesisUtterance | null = null;
  private primerUtterance: SpeechSynthesisUtterance | null = null;
  private avoidExplicitVoice = false;
  private voicesChangedHandler: (() => void) | null = null;

  public get isReady(): boolean {
    return this._isReady;
  }

  /**
   * Synchronously unlocks window.speechSynthesis inside a direct user tap/click handler.
   * Re-primes on every fresh gesture when idle because iOS WKWebView invalidates gesture
   * tokens after getUserMedia audio-session switches or long async model waits.
   */
  public unlockFromUserGesture(): void {
    if (typeof window === 'undefined' || !window.speechSynthesis) return;
    if (typeof SpeechSynthesisUtterance === 'undefined') return;
    try {
      const synth = window.speechSynthesis;
      synth.getVoices();
      if (synth.paused) {
        synth.resume();
      }
      if (!synth.speaking && !synth.pending) {
        const primer = new SpeechSynthesisUtterance('');
        primer.volume = 0;
        primer.rate = 10;
        primer.lang = 'en-US';
        this.primerUtterance = primer;
        primer.onend = () => {
          if (this.primerUtterance === primer) {
            this.primerUtterance = null;
          }
        };
        primer.onerror = () => {
          if (this.primerUtterance === primer) {
            this.primerUtterance = null;
          }
        };
        synth.speak(primer);
      }
    } catch {
      // Ignore if browser restricts speechSynthesis before user interaction
    }
  }

  public async init(config: TTSInitConfig): Promise<void> {
    if (typeof window === 'undefined' || !window.speechSynthesis) {
      config.onProgress?.({
        modelKey: 'tts',
        label: this.name,
        modelId: 'browser-speech-synthesis',
        status: 'error',
        progress: 0,
        message: 'Browser speechSynthesis is unavailable.',
        device: 'browser',
        error: 'speechSynthesis unsupported',
      });
      throw new Error('Browser SpeechSynthesis API is not available.');
    }

    const synth = window.speechSynthesis;
    synth.getVoices();
    if (!this.voicesChangedHandler && typeof synth.addEventListener === 'function') {
      this.voicesChangedHandler = () => {
        synth.getVoices();
      };
      synth.addEventListener('voiceschanged', this.voicesChangedHandler);
    }

    this._isReady = true;

    config.onProgress?.({
      modelKey: 'tts',
      label: this.name,
      modelId: 'on-device-speech-synthesis',
      status: 'ready',
      progress: 1,
      message: 'Ready on device (0 MB VRAM, mobile safe)',
      cached: true,
      device: 'browser',
    });
  }

  public async synthesizeChunk(
    _options: TTSSynthesizeOptions,
  ): Promise<SynthesizedAudioChunk | null> {
    // Web Speech API cannot export PCM buffers; orchestrator uses speakDirectly() instead
    return null;
  }

  public async speakDirectly(
    options: TTSSynthesizeOptions,
    callbacks: {
      onStart: () => void;
      onVisemeFrame: (frame: AudioPlaybackFrame) => void;
      onEnd: () => void;
    },
  ): Promise<void> {
    const segments = splitTextForWebSpeech(options.text, MAX_WEBSPEECH_SEGMENT_CHARS);
    if (
      !this._isReady ||
      typeof window === 'undefined' ||
      !window.speechSynthesis ||
      typeof SpeechSynthesisUtterance === 'undefined' ||
      options.signal.aborted ||
      this.cancelledTurns.has(options.turnId) ||
      segments.length === 0
    ) {
      return;
    }

    const targetSession = getPlaybackAudioSessionTypeForIosRoute(options.audioOutputRoute);
    setBrowserAudioSessionType(targetSession);

    let emittedStart = false;
    try {
      for (let i = 0; i < segments.length; i += 1) {
        if (options.signal.aborted || this.cancelledTurns.has(options.turnId)) {
          break;
        }
        const ok = await this.speakSingleSegment(
          segments[i],
          options,
          {
            onStart: () => {
              if (!emittedStart) {
                emittedStart = true;
                callbacks.onStart();
              }
            },
            onVisemeFrame: callbacks.onVisemeFrame,
          },
          !this.avoidExplicitVoice,
        );
        // If iOS silently dropped an explicit voice object, retry once with the default system voice
        if (!ok && !this.avoidExplicitVoice && !options.signal.aborted && !this.cancelledTurns.has(options.turnId)) {
          this.avoidExplicitVoice = true;
          await this.speakSingleSegment(
            segments[i],
            options,
            {
              onStart: () => {
                if (!emittedStart) {
                  emittedStart = true;
                  callbacks.onStart();
                }
              },
              onVisemeFrame: callbacks.onVisemeFrame,
            },
            false,
          );
        }
      }
    } finally {
      // Restore auto audioSession in speaker mode (so subsequent capture works), or keep
      // play-and-record active when the user explicitly selected earpiece mode.
      setBrowserAudioSessionType(
        options.audioOutputRoute === 'earpiece' ? 'play-and-record' : 'auto',
      );
      callbacks.onVisemeFrame({
        isPlaying: false,
        turnId: null,
        chunkIndex: null,
        elapsedSec: 0,
        rms: 0,
        activeViseme: 'viseme_sil',
        visemeWeights: {},
      });
      callbacks.onEnd();
    }
  }

  private speakSingleSegment(
    segmentText: string,
    options: TTSSynthesizeOptions,
    callbacks: {
      onStart: () => void;
      onVisemeFrame: (frame: AudioPlaybackFrame) => void;
    },
    useExplicitVoice: boolean,
  ): Promise<boolean> {
    return new Promise<boolean>((resolve) => {
      const synth = window.speechSynthesis;
      const personaKey = resolvePersonaKey(options.personaId, options.voice);
      const prefs = PERSONA_VOICE_PREFERENCES[personaKey];
      const utterance = new SpeechSynthesisUtterance(segmentText);
      const rate = Math.min(1.5, Math.max(0.7, options.speed ?? 1.0));
      utterance.rate = rate;
      utterance.pitch = prefs.pitch;
      utterance.lang = personaKey === 'anna' ? 'en-GB' : 'en-US';

      if (useExplicitVoice) {
        const voices = synth.getVoices();
        const preferred = selectWebSpeechVoice(voices, {
          voice: options.voice,
          personaId: options.personaId,
        });
        if (preferred) {
          utterance.voice = preferred;
          if (preferred.lang) {
            utterance.lang = preferred.lang;
          }
        }
      }

      // Pin utterance on the instance so WebKit JSC never garbage-collects it mid-speech
      this.activeUtterance = utterance;

      const estimatedSec = Math.max(0.6, segmentText.length / 14.5 / rate);
      const visemes = buildVisemeCuesFromText(segmentText, 0, estimatedSec);
      let startTimeMs = 0;
      let boundaryTimeOffsetSec = 0;
      let started = false;
      let finished = false;
      let startProbeTimer: number | null = null;
      let stallGuardTimer: number | null = null;
      let maxDurationTimer: number | null = null;

      const clearTimers = () => {
        if (startProbeTimer !== null) {
          window.clearTimeout(startProbeTimer);
          startProbeTimer = null;
        }
        if (stallGuardTimer !== null) {
          window.clearTimeout(stallGuardTimer);
          stallGuardTimer = null;
        }
        if (maxDurationTimer !== null) {
          window.clearTimeout(maxDurationTimer);
          maxDurationTimer = null;
        }
      };

      const stopAnimation = () => {
        if (this.activeRafId !== null) {
          cancelAnimationFrame(this.activeRafId);
          this.activeRafId = null;
        }
      };

      const finish = (didStart: boolean) => {
        if (finished) return;
        finished = true;
        clearTimers();
        options.signal.removeEventListener('abort', onAbort);
        stopAnimation();
        if (this.activeUtterance === utterance) {
          this.activeUtterance = null;
        }
        resolve(didStart);
      };

      const onAbort = () => {
        try {
          synth.cancel();
        } catch {
          // Ignore cancel failures
        }
        finish(started);
      };
      options.signal.addEventListener('abort', onAbort, { once: true });

      const beginVisemeAnimation = () => {
        if (started || finished) return;
        started = true;
        startTimeMs = performance.now();
        callbacks.onStart();

        const loop = () => {
          if (finished || options.signal.aborted || this.cancelledTurns.has(options.turnId)) {
            return;
          }
          const rawElapsedSec = (performance.now() - startTimeMs) / 1000;
          const elapsedSec = Math.max(0, Math.min(estimatedSec, rawElapsedSec + boundaryTimeOffsetSec));
          const sampled = sampleVisemesAtTime(visemes, elapsedSec);
          const syntheticRms = sampled.activeViseme === 'viseme_sil' ? 0.02 : 0.16;

          callbacks.onVisemeFrame({
            isPlaying: true,
            turnId: options.turnId,
            chunkIndex: options.chunkIndex,
            elapsedSec,
            rms: syntheticRms,
            activeViseme: sampled.activeViseme,
            visemeWeights: sampled.weights,
          });

          this.activeRafId = requestAnimationFrame(loop);
        };

        this.activeRafId = requestAnimationFrame(loop);
      };

      utterance.onstart = beginVisemeAnimation;
      utterance.onboundary = (ev) => {
        if (finished) return;
        if (!started) {
          beginVisemeAnimation();
        }
        if (typeof ev.charIndex === 'number' && segmentText.length > 0) {
          const targetSec = Math.max(
            0,
            Math.min(estimatedSec, (ev.charIndex / segmentText.length) * estimatedSec),
          );
          const rawElapsedSec = (performance.now() - startTimeMs) / 1000;
          boundaryTimeOffsetSec = targetSec - rawElapsedSec;
        }
      };
      utterance.onend = () => finish(true);
      utterance.onerror = () => finish(started);

      // Probe #1 (180ms): iOS WebKit sometimes starts speaking without firing onstart
      startProbeTimer = window.setTimeout(() => {
        if (finished || started) return;
        if (synth.speaking) {
          beginVisemeAnimation();
        } else if (synth.paused) {
          try {
            synth.resume();
          } catch {
            // Ignore resume failure
          }
        }
      }, 180);

      // Probe #2 (1300ms): if speech still never started and queue is empty/stalled,
      // bail out quickly instead of trapping the UI on "Thinking..." for minutes.
      stallGuardTimer = window.setTimeout(() => {
        if (finished || started) return;
        if (synth.speaking) {
          beginVisemeAnimation();
          return;
        }
        if (synth.paused) {
          try {
            synth.resume();
          } catch {
            // Ignore
          }
        }
        if (!synth.speaking && !synth.pending) {
          finish(false);
        } else {
          // Give one extra beat for pending iOS voice spin-up, then release cleanly
          stallGuardTimer = window.setTimeout(() => {
            if (finished || started) return;
            if (synth.speaking) {
              beginVisemeAnimation();
            } else {
              try {
                synth.cancel();
              } catch {
                // Ignore
              }
              finish(false);
            }
          }, 1200);
        }
      }, 1300);

      // Bounded per-segment ceiling so dropped onend events never stall the conversation state
      const maxWaitMs = Math.min(18000, Math.max(4500, Math.round(estimatedSec * 2200 + 2500)));
      maxDurationTimer = window.setTimeout(() => finish(started), maxWaitMs);

      try {
        if (synth.paused) {
          synth.resume();
        }
        synth.speak(utterance);
      } catch {
        finish(false);
      }
    });
  }

  public cancelTurn(turnId: number): void {
    this.cancelledTurns.add(turnId);
    if (this.cancelledTurns.size > 64) {
      const oldest = this.cancelledTurns.values().next().value;
      if (typeof oldest === 'number') {
        this.cancelledTurns.delete(oldest);
      }
    }
    this.activeUtterance = null;
    if (this.activeRafId !== null) {
      cancelAnimationFrame(this.activeRafId);
      this.activeRafId = null;
    }
    if (typeof window !== 'undefined' && window.speechSynthesis) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore cancel errors
      }
    }
  }

  public listVoices(): string[] {
    if (typeof window === 'undefined' || !window.speechSynthesis) return [];
    return window.speechSynthesis.getVoices().map((v) => v.name);
  }

  public async dispose(): Promise<void> {
    this._isReady = false;
    this.activeUtterance = null;
    this.primerUtterance = null;
    if (this.activeRafId !== null) {
      cancelAnimationFrame(this.activeRafId);
      this.activeRafId = null;
    }
    if (typeof window !== 'undefined' && window.speechSynthesis) {
      if (
        this.voicesChangedHandler &&
        typeof window.speechSynthesis.removeEventListener === 'function'
      ) {
        window.speechSynthesis.removeEventListener('voiceschanged', this.voicesChangedHandler);
      }
      this.voicesChangedHandler = null;
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore cancel errors
      }
    }
  }
}
