import type { ISTTProvider, STTInitConfig, STTResult } from '../../core/interfaces';
import { isIOSDevice } from '../../core/PlatformProfile';
import { setBrowserAudioSessionType } from '../tts/WebSpeechTTSProvider';

/**
 * Browser Web Speech API Speech Recognition provider.
 * Default STT engine on iOS (where local Whisper WASM and Silero VAD are disabled)
 * and lightweight fallback on desktop browsers.
 * Supports both continuous dictation (`startLiveRecognition`) and single-utterance
 * Push-to-Talk (`startPushToTalkRecognition`) without requiring getUserMedia / Silero VAD.
 */
export class WebSpeechSTTProvider implements ISTTProvider {
  public readonly name = 'Browser Web Speech Recognition';
  public readonly kind = 'webspeech' as const;

  private _isReady = false;
  private _speechApiSupported = false;
  private recognition: SpeechRecognition | null = null;
  private active = false;
  private pttRecognition: SpeechRecognition | null = null;
  private pttActive = false;

  public get isReady(): boolean {
    return this._isReady;
  }

  public get speechApiSupported(): boolean {
    return this._speechApiSupported;
  }

  public async init(config: STTInitConfig): Promise<void> {
    const Ctor =
      typeof window !== 'undefined'
        ? window.SpeechRecognition || window.webkitSpeechRecognition
        : undefined;
    const ios = isIOSDevice();

    if (!Ctor) {
      this._speechApiSupported = false;
      if (ios) {
        // On iOS WebViews where webkitSpeechRecognition is not exposed, stay ready so
        // the user can still load the avatar + LLM + TTS and converse via Text Chat.
        this._isReady = true;
        config.onProgress?.({
          modelKey: 'stt',
          label: 'Web Speech Recognition',
          modelId: 'browser-web-speech',
          status: 'fallback',
          progress: 1,
          message: 'Voice dictation unavailable in this iOS browser; Text Chat is ready',
          cached: true,
          device: 'browser',
        });
        return;
      }

      config.onProgress?.({
        modelKey: 'stt',
        label: 'Web Speech Recognition',
        modelId: 'browser-web-speech',
        status: 'error',
        progress: 0,
        message: 'Web Speech API is not supported in this browser.',
        device: 'browser',
        error: 'Web Speech API unsupported',
      });
      throw new Error('Browser Web Speech API (SpeechRecognition) is not supported.');
    }

    this._speechApiSupported = true;
    this._isReady = true;
    config.onProgress?.({
      modelKey: 'stt',
      label: 'Web Speech Recognition',
      modelId: 'browser-web-speech',
      status: ios ? 'ready' : 'fallback',
      progress: 1,
      message: ios
        ? 'Default on-device iOS speech recognition ready'
        : 'Browser Web Speech fallback enabled',
      cached: true,
      device: 'browser',
    });
  }

  public async transcribe(
    _audio16k: Float32Array,
    turnId: number,
    _signal: AbortSignal,
  ): Promise<STTResult> {
    // Web Speech API operates on live speech recognition rather than raw PCM buffers
    return {
      turnId,
      text: '',
      durationMs: 0,
      language: 'en-US',
    };
  }

  public startLiveRecognition(
    onSpeechStart: () => void,
    onFinalTranscript: (text: string, durationMs: number) => void,
    onInterimTranscript?: (text: string) => void,
    onError?: (err: Error) => void,
  ): void {
    const Ctor =
      typeof window !== 'undefined'
        ? window.SpeechRecognition || window.webkitSpeechRecognition
        : undefined;
    if (!Ctor) {
      onError?.(
        new Error(
          'Web Speech Recognition is unavailable in this browser. Use Text Chat in the Transcript drawer.',
        ),
      );
      return;
    }

    this.stopPushToTalkRecognition();
    this.stopLiveRecognition();
    setBrowserAudioSessionType('play-and-record');
    this.active = true;

    let speechStartMs = performance.now();

    const startInstance = () => {
      if (!this.active) return;
      const rec = new Ctor();
      rec.continuous = !isIOSDevice();
      rec.interimResults = true;
      rec.lang = 'en-US';
      rec.maxAlternatives = 1;

      rec.onspeechstart = () => {
        speechStartMs = performance.now();
        onSpeechStart();
      };

      rec.onresult = (event: SpeechRecognitionEvent) => {
        let interim = '';
        let finalText = '';
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const result = event.results[i];
          const transcript = result[0]?.transcript ?? '';
          if (result.isFinal) {
            finalText += transcript;
          } else {
            interim += transcript;
          }
        }
        if (interim.trim()) {
          onInterimTranscript?.(interim.trim());
        }
        if (finalText.trim()) {
          const elapsed = Math.round(performance.now() - speechStartMs);
          onFinalTranscript(finalText.trim(), elapsed);
          speechStartMs = performance.now();
        }
      };

      rec.onerror = (event: SpeechRecognitionErrorEvent) => {
        if (event.error === 'no-speech' || event.error === 'aborted') return;
        if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
          this.active = false;
          if (isIOSDevice()) {
            setBrowserAudioSessionType('auto');
          }
        }
        onError?.(new Error(`Web Speech STT error: ${event.error}`));
      };

      rec.onend = () => {
        if (this.active) {
          window.setTimeout(() => {
            if (this.active) startInstance();
          }, 220);
        }
      };

      this.recognition = rec;
      try {
        rec.start();
      } catch {
        // Ignore rapid restart race
      }
    };

    startInstance();
  }

  public stopLiveRecognition(): void {
    this.active = false;
    if (this.recognition) {
      try {
        this.recognition.onend = null;
        this.recognition.abort();
      } catch {
        // Ignore
      }
      this.recognition = null;
    }
  }

  /**
   * Single-utterance Push-to-Talk dictation via Web Speech Recognition.
   * Captures cleanly while the user holds the button (without requiring Silero VAD or
   * keeping an open getUserMedia capture track during assistant speech).
   */
  public startPushToTalkRecognition(
    onSpeechStart: () => void,
    onFinalTranscript: (text: string, durationMs: number) => void,
    onInterimTranscript?: (text: string) => void,
    onError?: (err: Error) => void,
  ): void {
    const Ctor =
      typeof window !== 'undefined'
        ? window.SpeechRecognition || window.webkitSpeechRecognition
        : undefined;
    if (!Ctor) {
      onError?.(
        new Error(
          'Web Speech Recognition is unavailable in this browser. Use Text Chat in the Transcript drawer.',
        ),
      );
      return;
    }

    this.stopLiveRecognition();
    this.stopPushToTalkRecognition();
    setBrowserAudioSessionType('play-and-record');

    const rec = new Ctor();
    rec.continuous = false;
    rec.interimResults = true;
    rec.lang = 'en-US';
    rec.maxAlternatives = 1;

    this.pttActive = true;
    this.pttRecognition = rec;
    const startedAtMs = performance.now();
    let latestTranscript = '';
    let submitted = false;

    const emitFinalIfNeeded = () => {
      if (submitted) return;
      const text = latestTranscript.trim();
      if (!text) return;
      submitted = true;
      onInterimTranscript?.('');
      onFinalTranscript(text, Math.round(performance.now() - startedAtMs));
    };

    rec.onspeechstart = () => {
      onSpeechStart();
    };

    rec.onresult = (event: SpeechRecognitionEvent) => {
      let combined = '';
      let sawFinal = false;
      for (let i = 0; i < event.results.length; i += 1) {
        const result = event.results[i];
        combined += result[0]?.transcript ?? '';
        if (result.isFinal) {
          sawFinal = true;
        }
      }
      const trimmed = combined.trim();
      if (trimmed) {
        latestTranscript = trimmed;
        onInterimTranscript?.(trimmed);
      }
      if (sawFinal) {
        emitFinalIfNeeded();
      }
    };

    rec.onerror = (event: SpeechRecognitionErrorEvent) => {
      this.pttActive = false;
      if (this.pttRecognition === rec) {
        this.pttRecognition = null;
      }
      onInterimTranscript?.('');
      if (event.error === 'no-speech' || event.error === 'aborted') {
        if (isIOSDevice()) {
          setBrowserAudioSessionType('auto');
        }
        return;
      }
      if (isIOSDevice()) {
        setBrowserAudioSessionType('auto');
      }
      onError?.(new Error(`Web Speech PTT error: ${event.error}`));
    };

    rec.onend = () => {
      this.pttActive = false;
      if (this.pttRecognition === rec) {
        this.pttRecognition = null;
      }
      emitFinalIfNeeded();
      if (!submitted) {
        onInterimTranscript?.('');
        if (isIOSDevice()) {
          setBrowserAudioSessionType('auto');
        }
      }
    };

    try {
      rec.start();
    } catch (err) {
      this.pttActive = false;
      this.pttRecognition = null;
      onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  }

  public stopPushToTalkRecognition(): void {
    if (!this.pttRecognition) {
      this.pttActive = false;
      return;
    }
    const rec = this.pttRecognition;
    if (this.pttActive) {
      this.pttActive = false;
      try {
        // stop() allows iOS SpeechRecognition to emit its final onresult cleanly
        rec.stop();
      } catch {
        try {
          rec.abort();
        } catch {
          // Ignore
        }
      }
    } else {
      try {
        rec.abort();
      } catch {
        // Ignore
      }
      this.pttRecognition = null;
    }
  }

  public cancel(_turnId: number): void {
    // Live recognition resets cleanly between turns
  }

  public async dispose(): Promise<void> {
    this.stopLiveRecognition();
    if (this.pttRecognition) {
      try {
        this.pttRecognition.onend = null;
        this.pttRecognition.abort();
      } catch {
        // Ignore
      }
      this.pttRecognition = null;
    }
    this.pttActive = false;
    this._isReady = false;
  }
}
