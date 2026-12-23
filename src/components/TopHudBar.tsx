import React from 'react';
import { ArrowLeft, MessageSquareText } from 'lucide-react';
import type {
  ConversationState,
  EmotionState,
  PersonaPreset,
} from '../core/types';

interface TopHudBarProps {
  persona: PersonaPreset;
  state: ConversationState;
  isPreparingPipeline?: boolean;
  emotion: EmotionState;
  transcriptOpen: boolean;
  onToggleTranscript: () => void;
  onBackToLobby?: () => void;
}

function stateToDotClass(state: ConversationState): string {
  switch (state) {
    case 'LOADING_MODELS':
      return 'loading';
    case 'LISTENING':
      return 'listening';
    case 'TRANSCRIBING':
    case 'THINKING':
      return 'thinking';
    case 'SPEAKING':
      return 'speaking';
    default:
      return 'idle';
  }
}

function stateToLabel(state: ConversationState): string {
  switch (state) {
    case 'UNINITIALIZED':
      return 'Models Unloaded';
    case 'LOADING_MODELS':
      return 'Preparing AI Pipeline';
    case 'IDLE':
      return 'Ready';
    case 'LISTENING':
      return 'Listening';
    case 'TRANSCRIBING':
      return 'Transcribing';
    case 'THINKING':
      return 'Thinking';
    case 'SPEAKING':
      return 'Speaking';
  }
}

export const TopHudBar: React.FC<TopHudBarProps> = ({
  persona,
  state,
  isPreparingPipeline = false,
  emotion,
  transcriptOpen,
  onToggleTranscript,
  onBackToLobby,
}) => {
  const effectiveState: ConversationState = isPreparingPipeline ? 'LOADING_MODELS' : state;
  return (
    <header className="top-hud">
      <div className="top-hud-group top-hud-left">
        {onBackToLobby && (
          <button
            type="button"
            className="glass-button top-hud-back-btn"
            onClick={onBackToLobby}
            disabled={isPreparingPipeline}
            aria-label="Back to avatar selection"
            title="Return to avatar selection"
          >
            <ArrowLeft size={15} />
          </button>
        )}
        <div className="glass-pill top-hud-status-pill">
          <span className={`status-dot ${stateToDotClass(effectiveState)}`} />
          <strong className="top-hud-persona-name">{persona.name}</strong>
          <span className="top-hud-sep" aria-hidden="true">|</span>
          <span className="top-hud-status-label">{stateToLabel(effectiveState)}</span>
          <span className="cue-chip top-hud-emotion-chip" style={{ textTransform: 'capitalize' }}>
            {emotion}
          </span>
        </div>
      </div>

      <div className="top-hud-group top-hud-right">
        <button
          type="button"
          className={`glass-button top-hud-transcript-btn ${transcriptOpen ? 'active' : ''}`}
          onClick={onToggleTranscript}
          title="Toggle live transcript drawer"
        >
          <MessageSquareText size={14} />
          <span>Transcript</span>
        </button>
      </div>
    </header>
  );
};
