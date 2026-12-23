import React from 'react';
import { Phone, Settings, ShieldCheck } from 'lucide-react';
import type { PersonaPreset } from '../core/types';
import { getPersonaNeutralPortraitUrl } from '../avatar/PhotorealHumanAvatar';

interface AvatarSelectorScreenProps {
  personas: PersonaPreset[];
  disabled?: boolean;
  settingsOpen: boolean;
  onSelectAvatar: (personaId: string) => void;
  onToggleSettings: () => void;
}

export const AvatarSelectorScreen: React.FC<AvatarSelectorScreenProps> = ({
  personas,
  disabled = false,
  settingsOpen,
  onSelectAvatar,
  onToggleSettings,
}) => {
  return (
    <section className="avatar-lobby" aria-label="Select an avatar to start a call">
      <div className="avatar-lobby-bg" aria-hidden="true" />

      <header className="avatar-lobby-header">
        <div className="avatar-lobby-brand">
          <div className="avatar-lobby-badge">
            <ShieldCheck size={12} />
            <span>100% On-Device</span>
          </div>
          <h1 className="avatar-lobby-title">Face to Face</h1>
          <p className="avatar-lobby-subtitle">Select an avatar to start a live call</p>
        </div>

        <button
          type="button"
          className={`dock-icon-btn avatar-lobby-settings-btn ${settingsOpen ? 'active' : ''}`}
          onClick={onToggleSettings}
          aria-label="Open pipeline settings"
          title="Open local pipeline & model settings"
        >
          <Settings size={18} />
        </button>
      </header>

      <div className="avatar-lobby-grid-scroll">
        <div className="avatar-lobby-grid" role="list">
          {personas.map((persona) => {
            const portraitUrl = getPersonaNeutralPortraitUrl(persona.id);
            return (
              <button
                key={persona.id}
                type="button"
                role="listitem"
                className="avatar-lobby-card"
                disabled={disabled}
                onClick={() => onSelectAvatar(persona.id)}
                aria-label={`Start call with ${persona.name}, ${persona.roleTitle}`}
                style={
                  {
                    '--card-glow': persona.visualTheme.ambientGlow,
                    '--card-rim': persona.visualTheme.rimLightColor,
                  } as React.CSSProperties
                }
              >
                <div className="avatar-lobby-card-media">
                  <img
                    src={portraitUrl}
                    alt={`${persona.name} portrait`}
                    className="avatar-lobby-card-img"
                    decoding="async"
                    draggable={false}
                  />
                  <div className="avatar-lobby-card-scrim" aria-hidden="true" />
                </div>

                <div className="avatar-lobby-card-footer">
                  <div className="avatar-lobby-card-info">
                    <span className="avatar-lobby-card-name">{persona.name}</span>
                    <span className="avatar-lobby-card-role">{persona.roleTitle}</span>
                  </div>
                  <span className="avatar-lobby-call-pill" aria-hidden="true">
                    <Phone size={13} />
                    <span>Call</span>
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      <footer className="avatar-lobby-footer">
        <div className="privacy-footnote" title="Zero audio, video, or text leaves your device">
          <ShieldCheck size={11} />
          <span>Private browser-local AI pipeline (zero external cloud APIs)</span>
        </div>
      </footer>
    </section>
  );
};
