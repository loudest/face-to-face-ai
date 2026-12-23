import React, { useMemo } from 'react';
import { AlertCircle, Check, Loader2, ShieldCheck } from 'lucide-react';
import type { ModelKey, ModelLoadProgress, PersonaPreset } from '../core/types';

export interface PipelinePrepStage {
  key: ModelKey;
  stepNumber: string;
  label: string;
  modelId: string;
  status: ModelLoadProgress['status'];
  progress: number; // 0..1
  message: string;
  deviceLabel: string;
}

export interface PipelinePrepSummary {
  overallPercent: number;
  stages: PipelinePrepStage[];
  activeStage: PipelinePrepStage | null;
  statusHeadline: string;
}

const ACTIVE_STATUSES = new Set<ModelLoadProgress['status']>([
  'checking',
  'downloading',
  'initializing',
]);

const DONE_STATUSES = new Set<ModelLoadProgress['status']>(['ready', 'fallback']);

function formatDeviceLabel(device?: ModelLoadProgress['device']): string {
  switch (device) {
    case 'webgpu':
      return 'WEBGPU';
    case 'wasm':
      return 'WASM';
    case 'local-api':
      return 'LOCAL';
    case 'browser':
      return 'BROWSER';
    default:
      return 'LOCAL';
  }
}

function stageCompletionFraction(item: ModelLoadProgress): number {
  if (DONE_STATUSES.has(item.status)) return 1;
  if (ACTIVE_STATUSES.has(item.status)) {
    const clamped = Number.isFinite(item.progress)
      ? Math.min(0.99, Math.max(0, item.progress))
      : 0;
    return Math.max(0.05, clamped);
  }
  return 0;
}

/**
 * Computes weighted overall preparation progress and active step telemetry
 * across the sequential local pipeline stages (LLM -> STT -> TTS -> optional VAD/Mic).
 */
export function computePipelinePrepSummary(
  modelProgress: Record<ModelKey, ModelLoadProgress>,
  includeVadStep: boolean,
): PipelinePrepSummary {
  const keys: ModelKey[] = includeVadStep
    ? ['llm', 'stt', 'tts', 'vad']
    : ['llm', 'stt', 'tts'];

  const weights: Record<ModelKey, number> = includeVadStep
    ? { llm: 0.45, stt: 0.25, tts: 0.2, vad: 0.1, vision: 0 }
    : { llm: 0.5, stt: 0.3, tts: 0.2, vad: 0, vision: 0 };

  let weightedSum = 0;
  let totalWeight = 0;

  const stages: PipelinePrepStage[] = keys.map((key, idx) => {
    const item = modelProgress[key];
    const frac = stageCompletionFraction(item);
    const w = weights[key] ?? 0;
    weightedSum += frac * w;
    totalWeight += w;

    return {
      key,
      stepNumber: `0${idx + 1}`,
      label:
        key === 'vad'
          ? item.label === 'Silero VAD'
            ? 'Silero VAD & Microphone'
            : item.label
          : item.label,
      modelId: item.modelId,
      status: item.status,
      progress: frac,
      message: item.message,
      deviceLabel: formatDeviceLabel(item.device),
    };
  });

  const overallPercent = Math.round(
    Math.min(100, Math.max(0, totalWeight > 0 ? (weightedSum / totalWeight) * 100 : 0)),
  );

  const activeStage =
    stages.find((s) => ACTIVE_STATUSES.has(s.status)) ??
    stages.find((s) => s.status === 'error') ??
    stages.find((s) => !DONE_STATUSES.has(s.status)) ??
    null;

  let statusHeadline = 'Finalizing local audio and visual stage...';
  if (activeStage) {
    const stepIdx = stages.findIndex((s) => s.key === activeStage.key);
    const stepPrefix = stepIdx >= 0 ? `Step ${stepIdx + 1} of ${stages.length}` : 'Preparing';
    if (activeStage.status === 'error') {
      statusHeadline = activeStage.message || `Failed to load ${activeStage.label}`;
    } else if (ACTIVE_STATUSES.has(activeStage.status)) {
      statusHeadline = `${stepPrefix}: ${activeStage.label}`;
    } else {
      statusHeadline = `${stepPrefix}: Starting ${activeStage.label}...`;
    }
  } else if (overallPercent >= 100) {
    statusHeadline = 'Pipeline ready, bringing studio into focus...';
  }

  return {
    overallPercent,
    stages,
    activeStage,
    statusHeadline,
  };
}

interface PipelinePrepOverlayProps {
  visible: boolean;
  persona: PersonaPreset;
  modelProgress: Record<ModelKey, ModelLoadProgress>;
  includeVadStep: boolean;
}

export const PipelinePrepOverlay: React.FC<PipelinePrepOverlayProps> = ({
  visible,
  persona,
  modelProgress,
  includeVadStep,
}) => {
  const summary = useMemo(
    () => computePipelinePrepSummary(modelProgress, includeVadStep),
    [modelProgress, includeVadStep],
  );

  if (!visible) return null;

  const ringRadius = 23;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const ringOffset = ringCircumference * (1 - summary.overallPercent / 100);

  return (
    <div
      className="pipeline-prep-overlay"
      role="status"
      aria-live="polite"
      aria-label="Preparing AI Pipeline"
    >
      <div className="pipeline-prep-card">
        <div className="pipeline-prep-header">
          <div className="pipeline-prep-ring-wrap" aria-hidden="true">
            <svg viewBox="0 0 56 56" className="pipeline-prep-ring-svg">
              <defs>
                <linearGradient id="prep-ring-grad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#7cb0ff" />
                  <stop offset="55%" stopColor="#a78bfa" />
                  <stop offset="100%" stopColor="#34d399" />
                </linearGradient>
                <linearGradient id="prep-orbit-grad" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stopColor="rgba(255,255,255,0)" />
                  <stop offset="100%" stopColor="rgba(167,199,255,0.85)" />
                </linearGradient>
              </defs>

              <circle
                cx="28"
                cy="28"
                r={ringRadius}
                className="pipeline-prep-ring-track"
              />
              <circle
                cx="28"
                cy="28"
                r={ringRadius}
                className="pipeline-prep-ring-orbit"
                stroke="url(#prep-orbit-grad)"
                strokeDasharray={`${ringCircumference * 0.24} ${ringCircumference * 0.76}`}
              />
              <circle
                cx="28"
                cy="28"
                r={ringRadius}
                className="pipeline-prep-ring-fill"
                stroke="url(#prep-ring-grad)"
                strokeDasharray={ringCircumference}
                strokeDashoffset={ringOffset}
              />
            </svg>
            <span className="pipeline-prep-ring-pct">{summary.overallPercent}%</span>
          </div>

          <div className="pipeline-prep-heading">
            <div className="pipeline-prep-eyebrow">
              <ShieldCheck size={11} />
              <span>100% On-Device</span>
              <span className="pipeline-prep-eyebrow-dot" />
              <span>Connecting with {persona.name}</span>
            </div>
            <h2 className="pipeline-prep-title">Preparing AI Pipeline</h2>
            {(() => {
              const statusText = summary.stages.some((s) => s.status === 'error')
                ? summary.activeStage?.message || 'Failed to prepare local AI pipeline'
                : summary.overallPercent >= 100
                  ? 'Pipeline ready, bringing studio into focus...'
                  : 'Loading WebLLM, Speech Recognition & TTS...';
              return (
                <p className="pipeline-prep-status-line" title={statusText}>
                  {statusText}
                </p>
              );
            })()}
          </div>
        </div>

        <div
          className="pipeline-prep-master-bar"
          role="progressbar"
          aria-valuenow={summary.overallPercent}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="Overall AI pipeline preparation progress"
        >
          <div
            className="pipeline-prep-master-fill"
            style={{ width: `${Math.max(4, summary.overallPercent)}%` }}
          />
        </div>

        <div className="pipeline-prep-steps">
          {(() => {
            const active = summary.activeStage;
            const hasError = summary.stages.some((s) => s.status === 'error');
            const isDone = !hasError && summary.overallPercent >= 100;
            const isActive = !hasError && !isDone;
            const activeMessage = active?.message?.trim() || 'Preparing local neural models...';

            return (
              <div
                className={`pipeline-prep-step ${
                  isDone ? 'is-done' : hasError ? 'is-error' : 'is-active'
                }`}
              >
                <div className="pipeline-prep-step-main">
                  <span className="pipeline-prep-step-icon" aria-hidden="true">
                    {isDone ? (
                      <Check size={12} strokeWidth={2.6} />
                    ) : hasError ? (
                      <AlertCircle size={12} />
                    ) : (
                      <Loader2 size={12} className="pipeline-prep-spin" />
                    )}
                  </span>

                  <div className="pipeline-prep-step-copy">
                    <div className="pipeline-prep-step-label-row">
                      <span className="pipeline-prep-step-name">
                        Local AI Pipeline (LLM, Speech &amp; TTS)
                      </span>
                      {active?.deviceLabel && (
                        <span className="pipeline-prep-device-tag">{active.deviceLabel}</span>
                      )}
                    </div>
                    {isActive && (
                      <div className="pipeline-prep-step-detail" title={activeMessage}>
                        {activeMessage}
                      </div>
                    )}
                    {hasError && active?.message && (
                      <div className="pipeline-prep-step-detail" title={active.message}>
                        {active.message}
                      </div>
                    )}
                  </div>

                  <span className="pipeline-prep-step-state">
                    {isDone ? 'Ready' : hasError ? 'Error' : `${summary.overallPercent}%`}
                  </span>
                </div>
              </div>
            );
          })()}
        </div>
      </div>
    </div>
  );
};
