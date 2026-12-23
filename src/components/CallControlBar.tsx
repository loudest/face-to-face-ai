import React from 'react';
import {
  Camera,
  CameraOff,
  Ear,
  Hand,
  Loader2,
  MessageSquare,
  Mic,
  MicOff,
  Phone,
  PhoneOff,
  Radio,
  Settings,
  ShieldCheck,
  Volume2,
} from 'lucide-react';
import type {
  ConversationState,
  IosAudioOutputRoute,
  TurnTelemetry,
  VoiceInputMode,
} from '../core/types';

interface CallControlBarProps {
  state: ConversationState;
  isPreparingPipeline?: boolean;
  callActive: boolean;
  isMuted: boolean;
  micLevel: number;
  inputMode: VoiceInputMode;
  vadDisabledOnDevice?: boolean;
  webSpeechCaptureActive?: boolean;
  startCallDisabled?: boolean;
  showAudioOutputToggle?: boolean;
  audioOutputRoute?: IosAudioOutputRoute;
  pttPressed: boolean;
  webcamEnabled: boolean;
  settingsOpen: boolean;
  telemetry: TurnTelemetry;
  fps: number;
  onToggleCall: () => void;
  onToggleMute: () => void;
  onToggleInputMode: () => void;
  onToggleAudioOutputRoute?: () => void;
  onPttDown: () => void;
  onPttUp: () => void;
  onToggleWebcam: () => void;
  onToggleSettings: () => void;
}

export const CallControlBar: React.FC<CallControlBarProps> = ({
  state,
  isPreparingPipeline = false,
  callActive,
  isMuted,
  micLevel,
  inputMode,
  vadDisabledOnDevice = false,
  webSpeechCaptureActive = false,
  startCallDisabled = false,
  showAudioOutputToggle = false,
  audioOutputRoute = 'speaker',
  pttPressed,
  webcamEnabled,
  settingsOpen,
  telemetry,
  fps,
  onToggleCall,
  onToggleMute,
  onToggleInputMode,
  onToggleAudioOutputRoute,
  onPttDown,
  onPttUp,
  onToggleWebcam,
  onToggleSettings,
}) => {
  const isLoadingModels = state === 'LOADING_MODELS' || isPreparingPipeline;
  const micGlowSize = callActive && !isMuted ? Math.min(14, Math.round(micLevel * 110)) : 0;

  return (
    <div className="call-dock-wrap">
      <nav className="call-dock" aria-label="Call controls">
        <div
          className={`call-dock-actions ${showAudioOutputToggle ? 'has-audio-route-btn' : ''}`}
        >
          <button
            type="button"
            className={`call-primary-btn ${callActive && !isLoadingModels ? 'end' : 'start'}`}
            disabled={isLoadingModels || (!callActive && startCallDisabled)}
            onClick={onToggleCall}
            title={
              !callActive && startCallDisabled
                ? 'This browser/device does not support required WebLLM (WebGPU) and WebGL features'
                : isLoadingModels
                  ? 'Preparing Local AI...'
                  : callActive
                    ? 'End call and unload all local pipeline models'
                    : 'Load or reload local pipeline models and start call'
            }
          >
            {isLoadingModels ? (
              <Loader2 size={16} className="pipeline-prep-spin" />
            ) : callActive ? (
              <PhoneOff size={16} />
            ) : (
              <Phone size={16} />
            )}
            <span>{isLoadingModels ? 'Preparing...' : callActive ? 'End Call' : 'Start Call'}</span>
          </button>

          <div
            className={`dock-voice-input-pill ${isMuted ? 'is-muted' : ''} ${
              inputMode === 'vad' || inputMode === 'webspeech-live' ? 'is-live' : ''
            }`}
            role="group"
            aria-label="Voice and input mode controls"
            style={{
              boxShadow:
                micGlowSize > 1 ? `0 0 0 ${micGlowSize}px rgba(52, 211, 153, 0.22)` : undefined,
            }}
          >
            <button
              type="button"
              className={`dock-voice-mute-btn ${isMuted ? 'muted' : ''}`}
              disabled={!callActive}
              onClick={onToggleMute}
              aria-label={isMuted ? 'Unmute microphone' : 'Mute microphone'}
              title={isMuted ? 'Unmute microphone' : 'Mute microphone'}
            >
              {isMuted ? <MicOff size={16} /> : <Mic size={16} />}
            </button>

            <span className="dock-voice-pill-sep" aria-hidden="true" />

            <button
              type="button"
              className={`dock-voice-mode-btn ${
                inputMode === 'vad' || inputMode === 'webspeech-live' ? 'active' : ''
              }`}
              onClick={onToggleInputMode}
              aria-label={`Switch input mode (current: ${
                inputMode === 'vad'
                  ? 'Hands-Free VAD'
                  : inputMode === 'webspeech-live'
                    ? 'Web Speech Live'
                    : inputMode === 'text'
                      ? 'Text Chat'
                      : 'Push-to-Talk'
              })`}
              title={
                vadDisabledOnDevice
                  ? 'Silero VAD is disabled on iOS. Tap to cycle alternatives: Push-to-Talk (Web Speech), Live Web Speech Dictation, or Text Chat'
                  : webSpeechCaptureActive
                    ? 'Using Browser Web Speech Recognition. Click to cycle: Live Web Speech Dictation, Push-to-Talk, or Text Chat'
                    : 'Switch between Hands-Free Silero VAD and Push-to-Talk'
              }
            >
              {inputMode === 'vad' ? (
                <Radio size={14} />
              ) : inputMode === 'text' ? (
                <MessageSquare size={14} />
              ) : inputMode === 'ptt' ? (
                <Hand size={14} />
              ) : null}
              <span className="dock-mode-label-full">
                {inputMode === 'vad'
                  ? 'Hands-Free VAD'
                  : inputMode === 'webspeech-live'
                    ? 'Web Speech Live'
                    : inputMode === 'text'
                      ? 'Text Chat'
                      : vadDisabledOnDevice
                        ? 'Push-to-Talk (iOS)'
                        : 'Push-to-Talk'}
              </span>
              <span className="dock-mode-label-short">
                {inputMode === 'vad'
                  ? 'VAD'
                  : inputMode === 'webspeech-live'
                    ? 'Voice'
                    : inputMode === 'text'
                      ? 'Text'
                      : 'PTT'}
              </span>
            </button>
          </div>

          <div className="dock-divider" />

          {showAudioOutputToggle && (
            <button
              type="button"
              className={`dock-icon-btn dock-audio-route-btn ${
                audioOutputRoute === 'speaker' ? 'is-speaker active' : 'is-earpiece'
              }`}
              onClick={onToggleAudioOutputRoute}
              aria-pressed={audioOutputRoute === 'speaker'}
              aria-label={
                audioOutputRoute === 'speaker'
                  ? 'Audio output: Speakerphone. Switch to earpiece'
                  : 'Audio output: Earpiece. Switch to speakerphone'
              }
              title={
                audioOutputRoute === 'speaker'
                  ? 'Speakerphone active (tap to switch to earpiece)'
                  : 'Earpiece active (tap to switch to speakerphone)'
              }
            >
              {audioOutputRoute === 'speaker' ? <Volume2 size={18} /> : <Ear size={18} />}
            </button>
          )}

          <button
            type="button"
            className={`dock-icon-btn ${webcamEnabled ? 'active' : ''}`}
            onClick={onToggleWebcam}
            aria-label={webcamEnabled ? 'Disable local webcam' : 'Enable local webcam'}
            title={
              webcamEnabled
                ? 'Disable local webcam eye-contact tracking'
                : 'Enable local webcam eye-contact & smile mirroring (100% local)'
            }
          >
            {webcamEnabled ? <Camera size={18} /> : <CameraOff size={18} />}
          </button>

          <button
            type="button"
            className={`dock-icon-btn ${settingsOpen ? 'active' : ''}`}
            onClick={onToggleSettings}
            aria-label="Open pipeline settings"
            title="Open local pipeline & model settings"
          >
            <Settings size={18} />
          </button>
        </div>

        {callActive && inputMode === 'ptt' && (
          <button
            type="button"
            className={`ptt-hold-btn ${pttPressed ? 'recording' : ''}`}
            disabled={isMuted}
            onPointerDown={onPttDown}
            onPointerUp={onPttUp}
            onPointerLeave={pttPressed ? onPttUp : undefined}
            title="Hold button or Spacebar to speak"
          >
            <Mic size={14} />
            <span>{pttPressed ? 'Listening...' : 'Hold to Talk'}</span>
          </button>
        )}
      </nav>
      <div className="dock-meta-row">
        <div
          className="privacy-footnote"
          title="Zero audio, video, or text leaves your device"
        >
          <ShieldCheck size={11} />
          <span>100% On-Device</span>
        </div>

        <span className="dock-meta-sep" aria-hidden="true">
          |
        </span>

        <div className="telemetry-strip" title="Real-time on-device status">
          <span className="telemetry-item">
            <strong>{fps}</strong> FPS
          </span>
          {showAudioOutputToggle && (
            <span
              className={`telemetry-item dock-audio-route-meta ${
                audioOutputRoute === 'earpiece' ? 'is-earpiece' : 'is-speaker'
              }`}
            >
              <strong>{audioOutputRoute === 'speaker' ? 'Speaker' : 'Earpiece'}</strong>
            </span>
          )}
          {telemetry.bargeInCount > 0 && (
            <span className="telemetry-item" style={{ color: '#fda4af' }}>
              Interrupts <strong>{telemetry.bargeInCount}</strong>
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
