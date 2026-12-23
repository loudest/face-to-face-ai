import React, { useEffect, useRef } from 'react';
import type {
  ConversationState,
  ModelKey,
  ModelLoadProgress,
  PersonaPreset,
  VisualPresenceData,
} from '../core/types';
import type { PendingToolApproval } from '../agent/types';
import type { TriggeredReminderAlert } from '../core/Orchestrator';
import { Bell, Check, ShieldAlert, Volume2, X } from 'lucide-react';
import { PipelinePrepOverlay } from './PipelinePrepOverlay';
import { WebcamPipWidget } from './WebcamPipWidget';

interface AvatarStageProps {
  persona: PersonaPreset;
  state: ConversationState;
  isPreparingPipeline: boolean;
  includeVadInPrep: boolean;
  modelProgress: Record<ModelKey, ModelLoadProgress>;
  interimUserText: string;
  audioBlocked?: boolean;
  onUnlockAudio?: () => void;
  lastError: string | null;
  onDismissError: () => void;
  pendingApproval: PendingToolApproval | null;
  onResolveApproval: (approvalId: string, approved: boolean) => void;
  triggeredReminder: TriggeredReminderAlert | null;
  onDismissReminder: () => void;
  onMountCanvas: (el: HTMLDivElement | null) => void;
  webcamEnabled: boolean;
  webcamDebugOverlay: boolean;
  webcamEmotionTrackingEnabled: boolean;
  webcamLieDetectionEnabled: boolean;
  webcamVideoRef: React.RefObject<HTMLVideoElement | null>;
  visualPresence: VisualPresenceData | null;
}

function getStateStatusLine(state: ConversationState, personaName: string): string | null {
  switch (state) {
    case 'LOADING_MODELS':
      return 'Preparing local neural pipeline...';
    case 'TRANSCRIBING':
      return 'Transcribing locally with Whisper...';
    case 'THINKING':
      return `${personaName} is thinking...`;
    case 'LISTENING':
      return 'Listening (speak naturally or interrupt anytime)';
    default:
      return null;
  }
}

export const AvatarStage: React.FC<AvatarStageProps> = ({
  persona,
  state,
  isPreparingPipeline,
  includeVadInPrep,
  modelProgress,
  interimUserText,
  audioBlocked = false,
  onUnlockAudio,
  lastError,
  onDismissError,
  pendingApproval,
  onResolveApproval,
  triggeredReminder,
  onDismissReminder,
  onMountCanvas,
  webcamEnabled,
  webcamDebugOverlay,
  webcamEmotionTrackingEnabled,
  webcamLieDetectionEnabled,
  webcamVideoRef,
  visualPresence,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    onMountCanvas(hostRef.current);
    return () => onMountCanvas(null);
  }, [onMountCanvas]);

  const { backdropTop, backdropBottom, ambientGlow, keyLightColor, rimLightColor } =
    persona.visualTheme;
  const statusLine = isPreparingPipeline ? null : getStateStatusLine(state, persona.name);

  return (
    <div
      className={`avatar-stage ${isPreparingPipeline ? 'is-preparing' : ''}`}
      style={{
        background: `radial-gradient(ellipse at 50% 24%, ${backdropTop} 0%, ${backdropBottom} 80%)`,
      }}
    >
      <div
        className="avatar-stage-glow"
        style={{
          background: ambientGlow,
          opacity: isPreparingPipeline
            ? 0.92
            : state === 'SPEAKING'
              ? 1
              : state === 'LISTENING'
                ? 0.8
                : 0.55,
          transform: isPreparingPipeline
            ? 'translate(-50%, -50%) scale(1.18)'
            : state === 'SPEAKING'
              ? 'translate(-50%, -50%) scale(1.08)'
              : 'translate(-50%, -50%) scale(0.96)',
        }}
      />

      <div ref={hostRef} className="avatar-canvas-host" />
      <div className="avatar-stage-vignette" />

      {/* Shallow depth-of-field bokeh veil during initial AI pipeline preparation */}
      <div
        className={`stage-dof-bokeh ${isPreparingPipeline ? 'active' : ''}`}
        aria-hidden="true"
      >
        <span
          className="stage-dof-orb stage-dof-orb-1"
          style={{
            background: `radial-gradient(circle, ${keyLightColor} 0%, transparent 68%)`,
          }}
        />
        <span
          className="stage-dof-orb stage-dof-orb-2"
          style={{
            background: `radial-gradient(circle, ${rimLightColor} 0%, transparent 70%)`,
          }}
        />
        <span
          className="stage-dof-orb stage-dof-orb-3"
          style={{
            background: `radial-gradient(circle, ${ambientGlow} 0%, transparent 72%)`,
          }}
        />
      </div>

      <PipelinePrepOverlay
        visible={isPreparingPipeline}
        persona={persona}
        modelProgress={modelProgress}
        includeVadStep={includeVadInPrep}
      />

      <div className="stage-caption-bar">
        {triggeredReminder && (
          <div className="reminder-toast" role="status">
            <Bell size={14} color="#fde68a" />
            <span>
              <strong>Reminder:</strong> {triggeredReminder.label}
            </span>
            <button
              type="button"
              onClick={onDismissReminder}
              style={{
                background: 'transparent',
                border: 'none',
                color: '#fef3c7',
                cursor: 'pointer',
                fontWeight: 600,
              }}
            >
              Dismiss
            </button>
          </div>
        )}

        {pendingApproval && (
          <div className="approval-card" role="dialog" aria-label="Skill approval request">
            <div className="approval-card-header">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                <ShieldAlert size={15} color="#fbbf24" />
                <strong>
                  {persona.name} wants to run {pendingApproval.skillName}
                </strong>
              </span>
              <span className={`risk-badge ${pendingApproval.riskLevel}`}>
                {pendingApproval.riskLevel.toUpperCase()}
              </span>
            </div>
            <div className="approval-card-args">
              {Object.keys(pendingApproval.args).length > 0
                ? Object.entries(pendingApproval.args)
                    .map(([k, v]) => `${k}: ${String(v)}`)
                    .join(' | ')
                : pendingApproval.description}
            </div>
            <div className="approval-card-actions">
              <button
                type="button"
                className="glass-button"
                style={{ padding: '6px 12px', fontSize: '12px', color: '#fda4af' }}
                onClick={() => onResolveApproval(pendingApproval.approvalId, false)}
              >
                <X size={13} />
                <span>Deny</span>
              </button>
              <button
                type="button"
                className="primary-action-btn"
                style={{ padding: '6px 14px', fontSize: '12px' }}
                onClick={() => onResolveApproval(pendingApproval.approvalId, true)}
              >
                <Check size={13} />
                <span>Approve</span>
              </button>
            </div>
          </div>
        )}

        {audioBlocked && (
          <div className="reminder-toast" role="alert">
            <Volume2 size={14} color="#fde68a" />
            <span>Audio output was paused by browser autoplay policy.</span>
            <button
              type="button"
              className="primary-action-btn"
              style={{ padding: '4px 10px', fontSize: '12px' }}
              onClick={onUnlockAudio}
            >
              Resume Audio
            </button>
          </div>
        )}

        {lastError && (
          <div className="error-toast" role="alert">
            <span>{lastError}</span>
            <button
              type="button"
              onClick={onDismissError}
              style={{
                background: 'transparent',
                border: 'none',
                color: '#ffe4e6',
                cursor: 'pointer',
                fontWeight: 600,
              }}
            >
              Dismiss
            </button>
          </div>
        )}

        {interimUserText && (
          <div className="live-caption-pill">"{interimUserText}"</div>
        )}

        {!interimUserText && statusLine && (
          <div className="live-caption-pill" style={{ color: '#c8d1e4', fontSize: '12.5px' }}>
            {statusLine}
          </div>
        )}
      </div>

      {/* Draggable PiP webcam preview with emotion, expressions, lie-cue meter, and debug overlay */}
      <WebcamPipWidget
        webcamEnabled={webcamEnabled}
        debugMode={webcamDebugOverlay}
        emotionTrackingEnabled={webcamEmotionTrackingEnabled}
        lieDetectionEnabled={webcamLieDetectionEnabled}
        webcamVideoRef={webcamVideoRef}
        visualPresence={visualPresence}
      />
    </div>
  );
};
