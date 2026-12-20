import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  ChevronDown,
  ChevronRight,
  Dices,
  Home,
  Maximize2,
  Mic,
  Phone,
  Play,
  Radio,
  RotateCcw,
  Sliders,
  Sparkles,
  X,
} from 'lucide-react';
import type { ZonosMoodPresetId, ZonosVoiceDesign } from '../core/types';
import {
  ZONOS_ACCENT_OPTIONS,
  ZONOS_DELIVERY_SLIDERS,
  ZONOS_MOOD_PRESETS,
  ZONOS_STUDIO_PRESETS,
  ZONOS_TEXTURE_AXES,
  areZonosVoiceDesignsEqual,
  countActiveZonosControls,
  createDefaultZonosVoiceDesign,
  estimateZonosIdentity,
  rollZonosVoiceDesign,
} from '../config/zonos3Controls';

interface ZonosVoiceShaperProps {
  personaName: string;
  voiceName: string;
  design: ZonosVoiceDesign;
  defaultDesign?: ZonosVoiceDesign;
  onChange: (next: ZonosVoiceDesign) => void;
  onAuditionVoice: () => void;
}

const SHAPER_EXPANDED_STORAGE_KEY = 'face-to-face-zonos-shaper-inline-v1';

function loadInlineExpanded(): boolean {
  try {
    const val = localStorage.getItem(SHAPER_EXPANDED_STORAGE_KEY);
    return val === null ? true : val === '1';
  } catch {
    return true;
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function roundStep(v: number, step: number): number {
  const scaled = Math.round(v / step) * step;
  return Math.round(scaled * 100) / 100;
}

function formatSigned(v: number, digits = 1): string {
  const fixed = Math.abs(v) < 0.005 ? (0).toFixed(digits) : v.toFixed(digits);
  if (v > 0.005) return `+${fixed}`;
  return fixed;
}

function describeGender(gender: number): string {
  if (gender <= -1.2) return 'masculine';
  if (gender <= -0.35) return 'leaning masculine';
  if (gender >= 1.2) return 'feminine';
  if (gender >= 0.35) return 'leaning feminine';
  return 'neutral';
}

/* -------------------------------------------------------------------------- */
/* WHO Panel: 2D Gender x Age Pad + Vertical Pitch Fader + Intonation Slider  */
/* -------------------------------------------------------------------------- */
const WhoPanel: React.FC<{
  voiceLabel: string;
  design: ZonosVoiceDesign;
  disabled: boolean;
  identityLabel: string;
  onPatch: (patch: Partial<ZonosVoiceDesign>) => void;
}> = ({ voiceLabel, design, disabled, identityLabel, onPatch }) => {
  const padRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const updateFromClient = (clientX: number, clientY: number) => {
    if (disabled || !padRef.current) return;
    const rect = padRef.current.getBoundingClientRect();
    const nx = clamp((clientX - rect.left) / rect.width, 0, 1);
    const ny = clamp((clientY - rect.top) / rect.height, 0, 1);
    const gender = roundStep(-3 + nx * 6, 0.1);
    const age = roundStep(3 - ny * 6, 0.1);
    onPatch({ gender, age });
  };

  const dotLeftPct = ((design.gender + 3) / 6) * 100;
  const dotTopPct = ((3 - design.age) / 6) * 100;
  const approxYears = Math.round(clamp(42 + design.age * 8.7, 18, 82));
  const pitchSafePctLow = ((-2 + 3) / 6) * 100;
  const pitchSafePctHigh = ((2 + 3) / 6) * 100;
  const intonationSafeLow = ((-2 + 3) / 6) * 100;
  const intonationSafeHigh = ((2 + 3) / 6) * 100;

  return (
    <div className={`zonos-panel zonos-who-panel ${disabled ? 'is-dimmed' : ''}`}>
      <div className="zonos-panel-head">
        <span className="zonos-panel-title">
          <span className="zonos-dot" />
          WHO
        </span>
        <span className="zonos-panel-hint">drag the dot · scroll for pitch</span>
      </div>

      <div className="zonos-who-main">
        <div className="zonos-who-y-axis" aria-hidden="true">
          <span className="zonos-axis-vertical-title">AGE (YEARS)</span>
          <div className="zonos-who-y-ticks">
            <span>80</span>
            <span>70</span>
            <span>60</span>
            <span>50</span>
            <span>40</span>
            <span>30</span>
            <span>20</span>
          </div>
        </div>

        <div className="zonos-who-pad-wrap">
          <div
            ref={padRef}
            className="zonos-2d-pad zonos-who-pad"
            role="application"
            aria-label="Gender and Age voice pad"
            onPointerDown={(e) => {
              if (disabled) return;
              draggingRef.current = true;
              e.currentTarget.setPointerCapture(e.pointerId);
              updateFromClient(e.clientX, e.clientY);
            }}
            onPointerMove={(e) => {
              if (!draggingRef.current || disabled) return;
              updateFromClient(e.clientX, e.clientY);
            }}
            onPointerUp={(e) => {
              draggingRef.current = false;
              if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                e.currentTarget.releasePointerCapture(e.pointerId);
              }
            }}
            onDoubleClick={() => {
              if (!disabled) onPatch({ gender: 0, age: 0 });
            }}
            onWheel={(e) => {
              if (disabled) return;
              e.preventDefault();
              const delta = e.deltaY < 0 ? 0.15 : -0.15;
              onPatch({ pitch: roundStep(clamp(design.pitch + delta, -3, 3), 0.1) });
            }}
          >
            <div className="zonos-pad-grid" />
            <div
              className="zonos-safe-box"
              style={{ left: '16.67%', top: '16.67%', width: '66.66%', height: '66.66%' }}
            />
            <div className="zonos-pad-crosshair-x" />
            <div className="zonos-pad-crosshair-y" />

            <div
              className="zonos-pad-dot-wrap"
              style={{ left: `${dotLeftPct}%`, top: `${dotTopPct}%` }}
            >
              <span className="zonos-pad-dot-label">{voiceLabel}</span>
              <span className="zonos-pad-dot" />
            </div>
          </div>

          <div className="zonos-who-x-labels">
            <span>&larr; MASCULINE</span>
            <span>NEUTRAL</span>
            <span>FEMININE &rarr;</span>
          </div>
        </div>

        <div className="zonos-pitch-col">
          <div className="zonos-pitch-track-wrap">
            <div
              className="zonos-vertical-safe"
              style={{
                bottom: `${pitchSafePctLow}%`,
                height: `${pitchSafePctHigh - pitchSafePctLow}%`,
              }}
            />
            <input
              type="range"
              aria-label="Voice pitch"
              className="zonos-vertical-range"
              min={-3}
              max={3}
              step={0.1}
              disabled={disabled}
              value={design.pitch}
              onChange={(e) => onPatch({ pitch: Number(e.target.value) })}
            />
          </div>
          <span className="zonos-pitch-caption">Pitch</span>
          <span className="zonos-pitch-value">{formatSigned(design.pitch)}</span>
        </div>
      </div>

      <div className="zonos-who-footer">
        <div className="zonos-who-meta">
          <strong>{identityLabel}</strong>
          <span>
            ~{approxYears} years · {describeGender(design.gender)}
          </span>
        </div>
        <div className="zonos-inline-slider-row">
          <span className="zonos-slider-name">Intonation</span>
          <div className="zonos-track-shell">
            <div
              className="zonos-track-safe"
              style={{
                left: `${intonationSafeLow}%`,
                width: `${intonationSafeHigh - intonationSafeLow}%`,
              }}
            />
            <input
              type="range"
              aria-label="Voice intonation"
              className="zonos-studio-range"
              min={-3}
              max={3}
              step={0.1}
              disabled={disabled}
              value={design.intonation}
              onChange={(e) => onPatch({ intonation: Number(e.target.value) })}
            />
          </div>
          <span className="zonos-slider-val">{formatSigned(design.intonation)}</span>
        </div>
      </div>
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* ACCENT Panel: Interactive English Regional Atlas + Other Languages Grid    */
/* -------------------------------------------------------------------------- */
const AccentPanel: React.FC<{
  design: ZonosVoiceDesign;
  disabled: boolean;
  onPatch: (patch: Partial<ZonosVoiceDesign>) => void;
}> = ({ design, disabled, onPatch }) => {
  const activeAccent = useMemo(
    () => ZONOS_ACCENT_OPTIONS.find((a) => a.id === design.accentId) ?? null,
    [design.accentId],
  );
  const [tab, setTab] = useState<'english' | 'world'>(
    activeAccent?.tab === 'world' ? 'world' : 'english',
  );

  useEffect(() => {
    if (activeAccent) {
      setTab(activeAccent.tab);
    }
  }, [activeAccent]);

  const englishAccents = useMemo(
    () => ZONOS_ACCENT_OPTIONS.filter((a) => a.tab === 'english'),
    [],
  );
  const worldAccents = useMemo(
    () => ZONOS_ACCENT_OPTIONS.filter((a) => a.tab === 'world'),
    [],
  );

  const selectAccent = (accentId: string, strengthOverride?: number) => {
    if (disabled) return;
    const spec = ZONOS_ACCENT_OPTIONS.find((a) => a.id === accentId);
    if (!spec) return;
    const maxVal = spec.range[1];
    const nextStrength =
      strengthOverride !== undefined
        ? clamp(roundStep(strengthOverride, 0.05), 0.1, maxVal)
        : design.accentId === accentId && design.accentStrength > 0
          ? clamp(design.accentStrength, 0.1, maxVal)
          : Math.min(0.85, maxVal);
    onPatch({ accentId, accentStrength: nextStrength });
  };

  const handleRegionClick = (
    e: React.MouseEvent<SVGElement | HTMLButtonElement>,
    accentId: string,
  ) => {
    if (disabled) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const spec = ZONOS_ACCENT_OPTIONS.find((a) => a.id === accentId);
    if (!spec) return;
    // Deeper toward center of the clicked region yields a stronger accent dose
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const dx = Math.abs(e.clientX - cx) / Math.max(rect.width / 2, 1);
    const dy = Math.abs(e.clientY - cy) / Math.max(rect.height / 2, 1);
    const depth = clamp(1 - Math.hypot(dx, dy) * 0.65, 0.25, 1);
    const strength = roundStep(0.25 + depth * (spec.safe[1] - 0.25), 0.05);
    selectAccent(accentId, strength);
  };

  const maxStrength = activeAccent?.range[1] ?? 2;
  const safeStrength = activeAccent?.safe[1] ?? 1.5;
  const accentStrong = activeAccent !== null && design.accentStrength > safeStrength + 0.01;

  return (
    <div className={`zonos-panel zonos-accent-panel ${disabled ? 'is-dimmed' : ''}`}>
      <div className="zonos-panel-head">
        <span className="zonos-panel-title">
          <span className="zonos-dot" />
          ACCENT
        </span>
        <span className="zonos-panel-hint">click a region · deeper = stronger</span>
        <div className="zonos-accent-status">
          {activeAccent && design.accentStrength > 0 ? (
            <>
              <span className="zonos-accent-readout">
                {activeAccent.label} {design.accentStrength.toFixed(2)}
              </span>
              <button
                type="button"
                className="zonos-home-link"
                disabled={disabled}
                onClick={() => onPatch({ accentId: null, accentStrength: 0 })}
                title="Reset to home accent"
              >
                <Home size={11} />
                <span>home</span>
              </button>
            </>
          ) : (
            <span className="zonos-accent-readout muted">home · no accent</span>
          )}
        </div>
      </div>

      <div className="zonos-accent-tabs">
        <button
          type="button"
          className={`zonos-tab-pill ${tab === 'english' ? 'active' : ''}`}
          onClick={() => setTab('english')}
        >
          <span>English accents</span>
          {activeAccent?.tab === 'english' && design.accentStrength > 0 && (
            <span className="zonos-tab-indicator" />
          )}
        </button>
        <button
          type="button"
          className={`zonos-tab-pill ${tab === 'world' ? 'active' : ''}`}
          onClick={() => setTab('world')}
        >
          <span>Other languages</span>
          {activeAccent?.tab === 'world' && design.accentStrength > 0 && (
            <span className="zonos-tab-indicator" />
          )}
        </button>
      </div>

      {tab === 'english' ? (
        <div className="zonos-atlas-wrap">
          <svg
            viewBox="0 0 420 236"
            className="zonos-atlas-svg"
            role="img"
            aria-label="Interactive English accent map"
          >
            {/* Card 1: North America */}
            <rect x="10" y="8" width="184" height="104" rx="7" className="zonos-atlas-card" />
            <text x="18" y="104" className="zonos-atlas-region-tag">
              NORTH AMERICA
            </text>
            <g
              className={`zonos-atlas-region ${design.accentId === 'american' ? 'active' : ''}`}
              onClick={(e) => handleRegionClick(e, 'american')}
            >
              <path d="M24,18 L152,16 L176,34 L164,52 L172,62 L152,78 L138,94 L126,90 L114,98 L98,90 L82,92 L66,76 L50,70 L40,52 L28,44 Z" />
              <text x="104" y="48" className="zonos-atlas-label">
                North America
              </text>
            </g>

            {/* Card 2: British Isles */}
            <rect x="202" y="8" width="208" height="114" rx="7" className="zonos-atlas-card" />
            <text x="210" y="114" className="zonos-atlas-region-tag">
              BRITISH ISLES
            </text>
            {/* Scotland */}
            <g
              className={`zonos-atlas-region ${design.accentId === 'scottish' ? 'active' : ''}`}
              onClick={(e) => handleRegionClick(e, 'scottish')}
            >
              <path d="M294,16 L328,16 L338,34 L328,50 L296,50 L288,36 Z" />
              <text x="313" y="38" className="zonos-atlas-label">
                Scotland
              </text>
            </g>
            {/* Ireland */}
            <g
              className={`zonos-atlas-region ${design.accentId === 'irish' ? 'active' : ''}`}
              onClick={(e) => handleRegionClick(e, 'irish')}
            >
              <path d="M234,54 L268,52 L274,78 L258,98 L228,96 L222,74 Z" />
              <text x="249" y="79" className="zonos-atlas-label">
                Ireland
              </text>
            </g>
            {/* Wales */}
            <g
              className={`zonos-atlas-region ${design.accentId === 'welsh' ? 'active' : ''}`}
              onClick={(e) => handleRegionClick(e, 'welsh')}
            >
              <path d="M288,68 L314,66 L316,96 L290,98 L284,82 Z" />
              <text x="300" y="85" className="zonos-atlas-label">
                Wales
              </text>
            </g>
            {/* England */}
            <g
              className={`zonos-atlas-region ${design.accentId === 'british' ? 'active' : ''}`}
              onClick={(e) => handleRegionClick(e, 'british')}
            >
              <path d="M316,52 L346,52 L366,76 L376,102 L348,112 L316,106 L318,68 Z" />
              <text x="344" y="88" className="zonos-atlas-label">
                England
              </text>
            </g>

            {/* Home / No Accent circle */}
            <g
              className={`zonos-atlas-home ${!design.accentId ? 'active' : ''}`}
              onClick={() => {
                if (!disabled) onPatch({ accentId: null, accentStrength: 0 });
              }}
            >
              <circle cx="58" cy="170" r="14" className="zonos-home-circle" />
              <text x="58" y="198" className="zonos-home-caption">
                home · no accent
              </text>
            </g>

            {/* Card 3: South Asia (India) */}
            <rect x="110" y="120" width="84" height="106" rx="7" className="zonos-atlas-card" />
            <text x="118" y="218" className="zonos-atlas-region-tag">
              SOUTH ASIA
            </text>
            <g
              className={`zonos-atlas-region ${design.accentId === 'indian' ? 'active' : ''}`}
              onClick={(e) => handleRegionClick(e, 'indian')}
            >
              <path d="M138,128 L156,130 L170,148 L184,154 L168,176 L154,206 L142,202 L134,174 L120,158 L130,140 Z" />
              <text x="150" y="168" className="zonos-atlas-label">
                India
              </text>
            </g>

            {/* Card 4: Australia */}
            <rect x="202" y="130" width="208" height="96" rx="7" className="zonos-atlas-card" />
            <text x="210" y="218" className="zonos-atlas-region-tag">
              AUSTRALIA
            </text>
            <g
              className={`zonos-atlas-region ${design.accentId === 'australian' ? 'active' : ''}`}
              onClick={(e) => handleRegionClick(e, 'australian')}
            >
              <path d="M276,144 L318,140 L338,148 L352,168 L342,196 L318,200 L294,192 L264,194 L250,178 L256,156 Z" />
              <text x="302" y="174" className="zonos-atlas-label">
                Australia
              </text>
            </g>

            {/* Active Pin Marker (offset cleanly from region label) */}
            {activeAccent?.tab === 'english' && design.accentStrength > 0 && (() => {
              const pinCoords: Record<string, [number, number]> = {
                american: [148, 68],
                scottish: [324, 24],
                irish: [238, 64],
                welsh: [300, 72],
                british: [346, 68],
                indian: [152, 146],
                australian: [326, 158],
              };
              const [px, py] = pinCoords[activeAccent.id] ?? [148, 68];
              return (
                <g className="zonos-atlas-pin" pointerEvents="none">
                  <circle cx={px} cy={py} r="6" fill="#fb923c" stroke="#11151d" strokeWidth="1.8" />
                  <circle cx={px} cy={py} r="2" fill="#11151d" />
                </g>
              );
            })()}
          </svg>

          <div className="zonos-accent-chip-strip">
            {englishAccents.map((acc) => {
              const active = design.accentId === acc.id && design.accentStrength > 0;
              return (
                <button
                  key={acc.id}
                  type="button"
                  disabled={disabled}
                  className={`zonos-chip ${active ? 'active' : ''}`}
                  onClick={() =>
                    active
                      ? onPatch({ accentId: null, accentStrength: 0 })
                      : selectAccent(acc.id)
                  }
                >
                  {acc.label}
                </button>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="zonos-world-accent-grid">
          {worldAccents.map((acc) => {
            const active = design.accentId === acc.id && design.accentStrength > 0;
            return (
              <button
                key={acc.id}
                type="button"
                disabled={disabled}
                className={`zonos-world-card ${active ? 'active' : ''}`}
                onClick={() =>
                  active
                    ? onPatch({ accentId: null, accentStrength: 0 })
                    : selectAccent(acc.id)
                }
              >
                <span className="zonos-world-region">{acc.regionLabel}</span>
                <strong>{acc.label}</strong>
              </button>
            );
          })}
        </div>
      )}

      <div className="zonos-inline-slider-row">
        <span className="zonos-slider-name">Accent strength</span>
        <div className="zonos-track-shell">
          <div
            className="zonos-track-safe"
            style={{ left: '0%', width: `${(safeStrength / maxStrength) * 100}%` }}
          />
          <input
            type="range"
            aria-label="Accent strength"
            className="zonos-studio-range"
            min={0}
            max={maxStrength}
            step={0.05}
            disabled={disabled || !activeAccent}
            value={activeAccent ? design.accentStrength : 0}
            onChange={(e) => {
              const val = Number(e.target.value);
              if (val <= 0.01) {
                onPatch({ accentId: null, accentStrength: 0 });
              } else if (activeAccent) {
                onPatch({ accentStrength: val });
              }
            }}
          />
        </div>
        {accentStrong ? (
          <span className="zonos-strong-pill">STRONG</span>
        ) : (
          <span className="zonos-slider-val">
            {activeAccent ? design.accentStrength.toFixed(2) : '0.00'}
          </span>
        )}
      </div>
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* TEXTURE Panel: Interactive 6-Axis Radar / Spider Chart                     */
/* -------------------------------------------------------------------------- */
const TexturePanel: React.FC<{
  design: ZonosVoiceDesign;
  disabled: boolean;
  onPatch: (patch: Partial<ZonosVoiceDesign>) => void;
}> = ({ design, disabled, onPatch }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const activeAxisRef = useRef<(typeof ZONOS_TEXTURE_AXES)[number]['key'] | null>(null);

  const cx = 110;
  const cy = 96;
  const maxR = 64;

  const axisAngle = (idx: number) => -Math.PI / 2 + (idx * Math.PI * 2) / 6;

  const pointAt = (idx: number, val: number): [number, number] => {
    const a = axisAngle(idx);
    const r = (clamp(val, 0, 6) / 6) * maxR;
    return [cx + Math.cos(a) * r, cy + Math.sin(a) * r];
  };

  const ringPath = (level: number) =>
    ZONOS_TEXTURE_AXES.map((_, idx) => pointAt(idx, level).join(',')).join(' ');

  const polyPoints = ZONOS_TEXTURE_AXES.map((axis, idx) =>
    pointAt(idx, design[axis.key]).join(','),
  ).join(' ');

  const setAxisFromPointer = (
    clientX: number,
    clientY: number,
    lockedKey: (typeof ZONOS_TEXTURE_AXES)[number]['key'] | null,
  ) => {
    if (disabled || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * 220;
    const sy = ((clientY - rect.top) / rect.height) * 192;
    const dx = sx - cx;
    const dy = sy - cy;

    let key = lockedKey;
    let axisIdx = key ? ZONOS_TEXTURE_AXES.findIndex((a) => a.key === key) : -1;
    if (axisIdx < 0) {
      let bestDot = -Infinity;
      ZONOS_TEXTURE_AXES.forEach((axis, idx) => {
        const a = axisAngle(idx);
        const proj = dx * Math.cos(a) + dy * Math.sin(a);
        if (proj > bestDot) {
          bestDot = proj;
          axisIdx = idx;
          key = axis.key;
        }
      });
    }
    if (!key || axisIdx < 0) return;

    const a = axisAngle(axisIdx);
    const proj = dx * Math.cos(a) + dy * Math.sin(a);
    const dose = roundStep(clamp((proj / maxR) * 6, 0, 6), 0.2);
    onPatch({ [key]: dose } as Partial<ZonosVoiceDesign>);
    activeAxisRef.current = key;
  };

  const activeTextures = ZONOS_TEXTURE_AXES.filter((a) => design[a.key] > 0.05);

  return (
    <div className={`zonos-panel zonos-texture-panel ${disabled ? 'is-dimmed' : ''}`}>
      <div className="zonos-panel-head">
        <span className="zonos-panel-title">
          <span className="zonos-dot" />
          TEXTURE
        </span>
        {activeTextures.length > 0 && (
          <button
            type="button"
            className="zonos-mini-reset"
            disabled={disabled}
            onClick={() =>
              onPatch({ deep: 0, bright: 0, husky: 0, raspy: 0, soft: 0, authority: 0 })
            }
          >
            clear
          </button>
        )}
      </div>

      <svg
        ref={svgRef}
        viewBox="0 0 220 192"
        className="zonos-radar-svg"
        role="application"
        aria-label="Voice texture six-axis radar"
        onPointerDown={(e) => {
          if (disabled) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          setAxisFromPointer(e.clientX, e.clientY, null);
        }}
        onPointerMove={(e) => {
          if (!activeAxisRef.current || disabled) return;
          setAxisFromPointer(e.clientX, e.clientY, activeAxisRef.current);
        }}
        onPointerUp={(e) => {
          activeAxisRef.current = null;
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        }}
      >
        {[2, 4, 6].map((level) => (
          <polygon
            key={level}
            points={ringPath(level)}
            className={level === 4 ? 'zonos-radar-ring safe' : 'zonos-radar-ring'}
          />
        ))}

        {ZONOS_TEXTURE_AXES.map((axis, idx) => {
          const [ex, ey] = pointAt(idx, 6);
          const [lx, ly] = pointAt(idx, 7.65);
          return (
            <g key={axis.key}>
              <line x1={cx} y1={cy} x2={ex} y2={ey} className="zonos-radar-spoke" />
              <text
                x={lx}
                y={ly}
                textAnchor="middle"
                dominantBaseline="middle"
                className={`zonos-radar-label ${design[axis.key] > 0.05 ? 'active' : ''}`}
              >
                {axis.label}
              </text>
            </g>
          );
        })}

        <polygon points={polyPoints} className="zonos-radar-fill" />

        {ZONOS_TEXTURE_AXES.map((axis, idx) => {
          const [px, py] = pointAt(idx, design[axis.key]);
          const active = design[axis.key] > 0.05;
          return (
            <circle
              key={axis.key}
              cx={px}
              cy={py}
              r={active ? 4.2 : 2.6}
              className={`zonos-radar-vertex ${active ? 'active' : ''}`}
            />
          );
        })}
        <circle cx={cx} cy={cy} r="2.2" fill="#e2e8f0" opacity={0.75} />
      </svg>

      {activeTextures.length > 0 && (
        <div className="zonos-texture-readout">
          {activeTextures.map((a) => (
            <span key={a.key} className="zonos-mini-pill">
              {a.label} {design[a.key].toFixed(1)}
            </span>
          ))}
        </div>
      )}
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* ROOM Panel: Phone (-2) <-> Podcast (+1) <-> Studio (+4)                    */
/* -------------------------------------------------------------------------- */
const RoomPanel: React.FC<{
  design: ZonosVoiceDesign;
  disabled: boolean;
  onPatch: (patch: Partial<ZonosVoiceDesign>) => void;
}> = ({ design, disabled, onPatch }) => {
  const safeLeftPct = ((-2 + 4) / 10) * 100;
  const safeWidthPct = ((4 - -2) / 10) * 100;
  const isStrong = design.room < -2.01 || design.room > 4.01;

  return (
    <div className={`zonos-panel zonos-room-panel ${disabled ? 'is-dimmed' : ''}`}>
      <div className="zonos-panel-head">
        <span className="zonos-panel-title">
          <span className="zonos-dot" />
          ROOM
        </span>
        {isStrong && <span className="zonos-strong-pill">STRONG</span>}
      </div>

      <div className="zonos-room-presets">
        <button
          type="button"
          disabled={disabled}
          className={`zonos-room-btn ${Math.abs(design.room - -2) < 0.35 ? 'active' : ''}`}
          onClick={() => onPatch({ room: -2 })}
        >
          <Phone size={13} />
          <span>phone</span>
        </button>
        <button
          type="button"
          disabled={disabled}
          className={`zonos-room-btn ${Math.abs(design.room - 1) < 0.35 ? 'active' : ''}`}
          onClick={() => onPatch({ room: 1 })}
        >
          <Mic size={13} />
          <span>podcast</span>
        </button>
        <button
          type="button"
          disabled={disabled}
          className={`zonos-room-btn ${Math.abs(design.room - 4) < 0.35 ? 'active' : ''}`}
          onClick={() => onPatch({ room: 4 })}
        >
          <Radio size={13} />
          <span>studio</span>
        </button>
      </div>

      <div className="zonos-track-shell">
        <div
          className="zonos-track-safe"
          style={{ left: `${safeLeftPct}%`, width: `${safeWidthPct}%` }}
        />
        <input
          type="range"
          aria-label="Room acoustics"
          className="zonos-studio-range"
          min={-4}
          max={6}
          step={0.1}
          disabled={disabled}
          value={design.room}
          onChange={(e) => onPatch({ room: Number(e.target.value) })}
        />
      </div>

      <div className="zonos-room-axis">
        <span>phone</span>
        <strong>{formatSigned(design.room)}</strong>
        <span>studio</span>
      </div>
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* DELIVERY Panel: 5 Studio Sliders with Safe Zones & STRONG Pill             */
/* -------------------------------------------------------------------------- */
const DeliveryPanel: React.FC<{
  design: ZonosVoiceDesign;
  onPatch: (patch: Partial<ZonosVoiceDesign>) => void;
}> = ({ design, onPatch }) => {
  return (
    <div className="zonos-panel zonos-delivery-panel">
      <div className="zonos-panel-head">
        <span className="zonos-panel-title">
          <span className="zonos-dot" />
          DELIVERY
        </span>
      </div>

      <div className="zonos-delivery-list">
        {ZONOS_DELIVERY_SLIDERS.map((spec) => {
          const val = design[spec.key];
          const [minVal, maxVal] = spec.range;
          const [safeMin, safeMax] = spec.safe;
          const span = maxVal - minVal;
          const safeLeft = ((safeMin - minVal) / span) * 100;
          const safeWidth = ((safeMax - safeMin) / span) * 100;
          const isStrong = val < safeMin - 0.01 || val > safeMax + 0.01;
          const zeroLeft = ((0 - minVal) / span) * 100;
          const valLeft = ((val - minVal) / span) * 100;

          return (
            <div key={spec.key} className="zonos-delivery-row">
              <span className="zonos-slider-name" title={`${spec.poles[0]} <-> ${spec.poles[1]}`}>
                {spec.label}
              </span>
              <div className="zonos-track-shell">
                <div
                  className="zonos-track-safe"
                  style={{ left: `${safeLeft}%`, width: `${safeWidth}%` }}
                />
                <div
                  className="zonos-track-active-fill"
                  style={{
                    left: `${Math.min(zeroLeft, valLeft)}%`,
                    width: `${Math.abs(valLeft - zeroLeft)}%`,
                  }}
                />
                <input
                  type="range"
                  aria-label={spec.label}
                  className="zonos-studio-range"
                  min={minVal}
                  max={maxVal}
                  step={spec.step}
                  value={val}
                  onChange={(e) =>
                    onPatch({ [spec.key]: Number(e.target.value) } as Partial<ZonosVoiceDesign>)
                  }
                />
              </div>
              <div className="zonos-delivery-val-col">
                {isStrong ? (
                  <span className="zonos-strong-pill" title={formatSigned(val)}>
                    STRONG
                  </span>
                ) : (
                  <span className="zonos-slider-val">{formatSigned(val)}</span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* MOOD Panel: 2D Valence x Arousal Pad + 6 Emotion Preset Chips              */
/* -------------------------------------------------------------------------- */
const MoodPanel: React.FC<{
  design: ZonosVoiceDesign;
  onPatch: (patch: Partial<ZonosVoiceDesign>) => void;
}> = ({ design, onPatch }) => {
  const padRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const activePreset = useMemo(
    () => ZONOS_MOOD_PRESETS.find((m) => m.id === design.moodPreset) ?? null,
    [design.moodPreset],
  );

  const updatePadFromClient = (clientX: number, clientY: number) => {
    if (!padRef.current) return;
    const rect = padRef.current.getBoundingClientRect();
    const nx = clamp((clientX - rect.left) / rect.width, 0, 1);
    const ny = clamp((clientY - rect.top) / rect.height, 0, 1);
    const valence = roundStep(-6 + nx * 12, 0.2);
    const arousal = roundStep(6 - ny * 12, 0.2);
    onPatch({ valence, arousal });
  };

  const toggleMoodPreset = (presetId: ZonosMoodPresetId) => {
    const spec = ZONOS_MOOD_PRESETS.find((m) => m.id === presetId);
    if (!spec) return;
    if (design.moodPreset === presetId && design.moodDose > 0) {
      onPatch({ moodPreset: null, moodDose: 0 });
    } else {
      onPatch({
        moodPreset: presetId,
        moodDose: spec.defaultDose,
        valence: roundStep(spec.valence * 4, 0.2),
        arousal: roundStep(spec.arousal * 4, 0.2),
      });
    }
  };

  const dotLeftPct = ((design.valence + 6) / 12) * 100;
  const dotTopPct = ((6 - design.arousal) / 12) * 100;

  return (
    <div className="zonos-panel zonos-mood-panel">
      <div className="zonos-panel-head">
        <span className="zonos-panel-title">
          <span className="zonos-dot" />
          MOOD
        </span>
        {(design.moodPreset || Math.abs(design.valence) > 0.05 || Math.abs(design.arousal) > 0.05) && (
          <button
            type="button"
            className="zonos-mini-reset"
            onClick={() => onPatch({ valence: 0, arousal: 0, moodPreset: null, moodDose: 0 })}
          >
            neutral
          </button>
        )}
      </div>

      <div className="zonos-mood-body">
        <div
          ref={padRef}
          className="zonos-2d-pad zonos-mood-pad"
          role="application"
          aria-label="Mood valence and arousal pad"
          onPointerDown={(e) => {
            draggingRef.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            updatePadFromClient(e.clientX, e.clientY);
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current) return;
            updatePadFromClient(e.clientX, e.clientY);
          }}
          onPointerUp={(e) => {
            draggingRef.current = false;
            if (e.currentTarget.hasPointerCapture(e.pointerId)) {
              e.currentTarget.releasePointerCapture(e.pointerId);
            }
          }}
          onDoubleClick={() => onPatch({ valence: 0, arousal: 0 })}
        >
          <div className="zonos-pad-crosshair-x" />
          <div className="zonos-pad-crosshair-y" />

          {ZONOS_MOOD_PRESETS.map((m) => {
            const visualPos: Record<ZonosMoodPresetId, [number, number]> = {
              angry: [24, 14],
              happy: [78, 18],
              scared: [25, 36],
              confused: [50, 56],
              calm: [76, 80],
              sad: [22, 86],
            };
            const [lx, ly] = visualPos[m.id];
            const isSelected = design.moodPreset === m.id && design.moodDose > 0;
            return (
              <span
                key={m.id}
                className={`zonos-mood-landmark ${isSelected ? 'active' : ''}`}
                style={{ left: `${lx}%`, top: `${ly}%` }}
              >
                {m.label}
              </span>
            );
          })}

          <span
            className="zonos-mood-dot"
            style={{ left: `${dotLeftPct}%`, top: `${dotTopPct}%` }}
          />
        </div>

        <div className="zonos-mood-controls">
          <div className="zonos-mood-chips">
            {ZONOS_MOOD_PRESETS.map((m) => {
              const active = design.moodPreset === m.id && design.moodDose > 0;
              return (
                <button
                  key={m.id}
                  type="button"
                  className={`zonos-chip ${active ? 'active mood' : ''}`}
                  onClick={() => toggleMoodPreset(m.id)}
                >
                  {m.label}
                </button>
              );
            })}
          </div>

          {activePreset ? (
            <div className="zonos-mood-dose-row">
              <div className="zonos-mood-dose-head">
                <span>{activePreset.label} intensity</span>
                <strong>{design.moodDose.toFixed(1)}</strong>
              </div>
              <div className="zonos-track-shell">
                <div
                  className="zonos-track-safe"
                  style={{
                    left: '0%',
                    width: `${(activePreset.safeMax / activePreset.maxDose) * 100}%`,
                  }}
                />
                <input
                  type="range"
                  aria-label={`${activePreset.label} intensity`}
                  className="zonos-studio-range"
                  min={0}
                  max={activePreset.maxDose}
                  step={0.5}
                  value={design.moodDose}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    onPatch(
                      val <= 0.05
                        ? { moodPreset: null, moodDose: 0 }
                        : { moodDose: val },
                    );
                  }}
                />
              </div>
            </div>
          ) : (
            <div className="zonos-mood-hint">
              Drag the pad or pick a mood ({formatSigned(design.valence)}V,{' '}
              {formatSigned(design.arousal)}A)
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

/* -------------------------------------------------------------------------- */
/* Main ZonosVoiceShaper Component (Inline Card + Fullscreen Studio Modal)    */
/* -------------------------------------------------------------------------- */
export const ZonosVoiceShaper: React.FC<ZonosVoiceShaperProps> = ({
  personaName,
  voiceName,
  design,
  defaultDesign,
  onChange,
  onAuditionVoice,
}) => {
  const [inlineOpen, setInlineOpen] = useState<boolean>(loadInlineExpanded);
  const [modalOpen, setModalOpen] = useState(false);

  const resolvedDefaultDesign = useMemo(
    () => defaultDesign ?? createDefaultZonosVoiceDesign(),
    [defaultDesign],
  );
  const isAtDefault = useMemo(
    () => areZonosVoiceDesignsEqual(design, resolvedDefaultDesign),
    [design, resolvedDefaultDesign],
  );
  const activeCount = useMemo(() => countActiveZonosControls(design), [design]);
  const identity = useMemo(() => estimateZonosIdentity(design), [design]);

  useEffect(() => {
    if (!modalOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setModalOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [modalOpen]);

  const toggleInline = () => {
    setInlineOpen((prev) => {
      const next = !prev;
      try {
        localStorage.setItem(SHAPER_EXPANDED_STORAGE_KEY, next ? '1' : '0');
      } catch {
        // Ignore storage errors
      }
      return next;
    });
  };

  const patchDesign = (patch: Partial<ZonosVoiceDesign>) => {
    onChange({ ...design, ...patch });
  };

  const applyStudioPreset = (presetId: string) => {
    const preset = ZONOS_STUDIO_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    onChange({ ...createDefaultZonosVoiceDesign(), ...preset.patch });
  };

  const handleRoll = () => {
    onChange(rollZonosVoiceDesign());
  };

  const handleReset = () => {
    onChange({ ...resolvedDefaultDesign });
  };

  const voiceTitle = `${personaName} · ${voiceName}`;
  const rawControlsDisabled = design.mode === 'keep';

  const identityBarColor =
    identity.label === 'Same person'
      ? '#4ade80'
      : identity.label === 'Close'
        ? '#facc15'
        : '#fb923c';

  const renderStudioToolbar = (isModal: boolean) => (
    <div className={`zonos-toolbar ${isModal ? 'modal' : 'compact'}`}>
      <div className="zonos-toolbar-left">
        <div className="zonos-eyebrow">SHAPE THE VOICE</div>
        <div className="zonos-title-row">
          <strong className="zonos-voice-title">{voiceTitle}</strong>
          {isModal && (
            <button
              type="button"
              className="zonos-speak-btn"
              onClick={onAuditionVoice}
              title={`Audition ${personaName} with current ZONOS3 voice shaping`}
            >
              <Play size={12} fill="currentColor" />
              <span>Speak</span>
            </button>
          )}
        </div>
      </div>

      <div className="zonos-toolbar-controls">
        <div className="zonos-mode-switch" role="group" aria-label="Voice shaping mode">
          <button
            type="button"
            className={design.mode === 'shape' ? 'active' : ''}
            onClick={() => patchDesign({ mode: 'shape' })}
          >
            Shape it
          </button>
          <button
            type="button"
            className={design.mode === 'keep' ? 'active' : ''}
            onClick={() => patchDesign({ mode: 'keep' })}
            title="Keep original speaker identity (WHO, Accent, Texture, Room bypassed; Delivery and Mood remain active)"
          >
            Keep as is
          </button>
        </div>

        <div className="zonos-identity-meter" title={`Estimated speaker similarity: ${Math.round(identity.score * 100)}%`}>
          <span className="zonos-identity-eyebrow">IDENTITY</span>
          <div className="zonos-identity-bar">
            <div
              className="zonos-identity-fill"
              style={{
                width: `${Math.round(identity.score * 100)}%`,
                background: identityBarColor,
              }}
            />
          </div>
          <span className="zonos-identity-label" style={{ color: identityBarColor }}>
            {identity.label}
          </span>
        </div>

        <button
          type="button"
          className="zonos-action-btn"
          onClick={handleRoll}
          title="Roll a fresh voice inside safe steering bounds"
        >
          <Dices size={12} />
          <span>Roll a voice</span>
        </button>

        <button
          type="button"
          className="zonos-icon-btn"
          onClick={handleReset}
          disabled={isAtDefault}
          title={`Reset ${personaName} to default ZONOS3 voice settings`}
          aria-label="Reset voice shaping"
        >
          <RotateCcw size={13} />
        </button>

        {isModal ? (
          <button
            type="button"
            className="zonos-icon-btn"
            onClick={() => setModalOpen(false)}
            aria-label="Close ZONOS3 Voice Studio"
            title="Close Studio (Esc)"
          >
            <X size={14} />
          </button>
        ) : (
          <button
            type="button"
            className="zonos-icon-btn"
            onClick={() => setModalOpen(true)}
            aria-label="Open full-screen ZONOS3 Voice Studio"
            title="Open Full Studio"
          >
            <Maximize2 size={13} />
          </button>
        )}
      </div>
    </div>
  );

  const renderPresetBar = () => (
    <div className="zonos-preset-strip">
      <span className="zonos-preset-label">
        <Sparkles size={11} />
        Presets
      </span>
      <div className="zonos-preset-chips">
        {ZONOS_STUDIO_PRESETS.map((preset) => (
          <button
            key={preset.id}
            type="button"
            className="zonos-chip"
            onClick={() => applyStudioPreset(preset.id)}
          >
            {preset.label}
          </button>
        ))}
      </div>
    </div>
  );

  const renderPanels = (isModal: boolean) => (
    <div className={`zonos-studio-grid ${isModal ? 'widescreen' : 'compact'}`}>
      <div className="zonos-row-top">
        <WhoPanel
          voiceLabel={voiceTitle}
          design={design}
          disabled={rawControlsDisabled}
          identityLabel={identity.label}
          onPatch={patchDesign}
        />
        <AccentPanel design={design} disabled={rawControlsDisabled} onPatch={patchDesign} />
      </div>
      <div className="zonos-row-bottom">
        <TexturePanel design={design} disabled={rawControlsDisabled} onPatch={patchDesign} />
        <RoomPanel design={design} disabled={rawControlsDisabled} onPatch={patchDesign} />
        <DeliveryPanel design={design} onPatch={patchDesign} />
        <MoodPanel design={design} onPatch={patchDesign} />
      </div>
    </div>
  );

  return (
    <div className="zonos-shaper-card">
      <div className="zonos-shaper-card-head">
        <button
          type="button"
          className="zonos-shaper-toggle"
          aria-expanded={inlineOpen}
          onClick={toggleInline}
        >
          <span className="zonos-shaper-toggle-left">
            {inlineOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            <Sliders size={12} />
            <span>Shape the Voice</span>
          </span>
          <span className="zonos-shaper-toggle-meta">
            {activeCount > 0 ? `${activeCount} active` : 'Default'}
            {' · '}
            {identity.label}
          </span>
        </button>

        <button
          type="button"
          className="zonos-expand-pill"
          onClick={() => setModalOpen(true)}
          title="Open widescreen ZONOS3 Voice Studio"
        >
          <Maximize2 size={11} />
          <span>Studio</span>
        </button>
      </div>

      {inlineOpen && (
        <div className="zonos-shaper-inline-body">
          {renderStudioToolbar(false)}
          {renderPresetBar()}
          {renderPanels(false)}
        </div>
      )}

      {modalOpen &&
        createPortal(
          <div
            className="zonos-modal-backdrop"
            role="dialog"
            aria-modal="true"
            aria-label="ZONOS3 Voice Shaper Studio"
            onClick={(e) => {
              if (e.target === e.currentTarget) setModalOpen(false);
            }}
          >
            <div className="zonos-modal-window">
              {renderStudioToolbar(true)}
              {renderPresetBar()}
              {renderPanels(true)}
            </div>
          </div>,
          document.body,
        )}
    </div>
  );
};
