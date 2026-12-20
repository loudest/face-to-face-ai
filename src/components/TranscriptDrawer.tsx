import React, { useEffect, useRef, useState } from 'react';
import { MessageSquareText, Send, ShieldAlert, Trash2, Wrench, X } from 'lucide-react';
import type { ConversationState, PersonaPreset, TranscriptEntry } from '../core/types';

interface TranscriptDrawerProps {
  open: boolean;
  persona: PersonaPreset;
  state: ConversationState;
  entries: TranscriptEntry[];
  onSendText: (text: string) => void;
  onClear: () => void;
  onClose: () => void;
}

export const TranscriptDrawer: React.FC<TranscriptDrawerProps> = ({
  open,
  persona,
  state,
  entries,
  onSendText,
  onClear,
  onClose,
}) => {
  const [draft, setDraft] = useState('');
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [entries, open]);

  if (!open) return null;

  const canSend = state !== 'LOADING_MODELS';

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = draft.trim();
    if (!cleaned || !canSend) return;
    setDraft('');
    onSendText(cleaned);
  };

  return (
    <aside className="side-drawer" aria-label="Live conversation transcript">
      <div className="drawer-header">
        <h3>
          <MessageSquareText size={15} />
          Live Transcript
        </h3>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <button
            type="button"
            className="glass-button"
            style={{ padding: '5px 9px', fontSize: '11.5px' }}
            onClick={onClear}
            title="Clear transcript and reset LLM conversation history"
          >
            <Trash2 size={12} />
            Clear
          </button>
          <button
            type="button"
            className="dock-icon-btn"
            style={{ width: '30px', height: '30px' }}
            onClick={onClose}
            aria-label="Close transcript"
          >
            <X size={14} />
          </button>
        </div>
      </div>

      <div ref={scrollRef} className="drawer-body">
        {entries.length === 0 ? (
          <div
            style={{
              margin: 'auto 0',
              textAlign: 'center',
              color: 'var(--text-muted)',
              fontSize: '13px',
              padding: '24px 12px',
              lineHeight: 1.55,
            }}
          >
            Start a call to talk face-to-face with {persona.name}, or type a quick message below
            to test streaming LLM, mlx-audio voice, and 3D lip-sync locally.
          </div>
        ) : (
          entries.map((entry) => (
            <div key={entry.id} className={`transcript-msg ${entry.role}`}>
              <div className="transcript-bubble">
                {entry.text || (entry.isStreaming ? '...' : '')}
              </div>

              {entry.toolAudits && entry.toolAudits.length > 0 && (
                <div className="audit-list">
                  {entry.toolAudits.map((audit) => (
                    <div
                      key={audit.id}
                      className={`audit-chip ${audit.status}`}
                      title={audit.summary}
                    >
                      <Wrench size={11} />
                      <span>
                        <strong>{audit.skillName}</strong> ({audit.status})
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {entry.guardrailAlerts && entry.guardrailAlerts.length > 0 && (
                <div className="audit-list">
                  {entry.guardrailAlerts.map((alert, i) => (
                    <div
                      key={`${alert.code}-${i}`}
                      className={`guardrail-chip ${alert.severity}`}
                      title={alert.message}
                    >
                      <ShieldAlert size={11} />
                      <span>{alert.message}</span>
                    </div>
                  ))}
                </div>
              )}

              {entry.role !== 'system' && (
                <div className="transcript-meta">
                  <span>{entry.role === 'user' ? 'You' : persona.name}</span>
                  {entry.mood && <span className="cue-chip">{entry.mood}</span>}
                  {entry.gestures?.map((g, i) => (
                    <span key={`${g}-${i}`} className="cue-chip">
                      {g}
                    </span>
                  ))}
                  {entry.interrupted && (
                    <span className="interrupted-chip">Interrupted</span>
                  )}
                </div>
              )}
            </div>
          ))
        )}
      </div>

      <form className="transcript-composer" onSubmit={handleSubmit}>
        <input
          type="text"
          className="transcript-input"
          placeholder={
            canSend
              ? `Message ${persona.name} locally...`
              : 'Loading local pipeline...'
          }
          value={draft}
          disabled={!canSend}
          onChange={(e) => setDraft(e.target.value)}
        />
        <button
          type="submit"
          className="dock-icon-btn active"
          style={{ width: '36px', height: '36px' }}
          disabled={!canSend || !draft.trim()}
          aria-label="Send message"
        >
          <Send size={15} />
        </button>
      </form>
    </aside>
  );
};
