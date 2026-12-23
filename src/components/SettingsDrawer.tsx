import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  HardDrive,
  RefreshCw,
  RotateCcw,
  Settings,
  ShieldCheck,
  Trash2,
  Volume2,
  X,
} from 'lucide-react';
import type {
  CacheStorageSummary,
  ConversationState,
  HardwareDiagnosticsReport,
  LocalLLMEngine,
  ModelKey,
  ModelLoadProgress,
  PersonaPreset,
  PipelineSettings,
  ZonosVoiceDesign,
} from '../core/types';
import type { GuardrailConfig, IAgentSkill } from '../agent/types';
import {
  LLM_MODELS,
  MLX_AUDIO_PRESETS,
  getDefaultMlxVoiceForPersona,
  getDefaultSystemPromptForPersona,
  getMlxPresetById,
  getMlxPresetByModel,
  resolveMlxVoiceInstruct,
} from '../config/personas';
import { getDefaultZonosVoiceDesignForPersona } from '../config/zonos3Controls';
import { ZonosVoiceShaper } from './ZonosVoiceShaper';
import { formatBytes } from '../core/CacheInspector';
import {
  IOS_MAX_WEBLLM_VRAM_GB,
  isConstrainedMobileBrowser,
  isIOSDevice,
  isLocalWhisperDisabled,
  isSileroVadDisabled,
  usesExclusiveWebGpuSwap,
} from '../core/PlatformProfile';
import { getHostFeatureFlags } from '../core/FeatureFlags';
import {
  discoverLocalModels,
  type DiscoveredLocalModel,
} from '../providers/llm/LocalEndpointLLMProvider';
import {
  ABLITERATED_MLC_PRESETS_BY_TIER,
  getVisibleWebLLMModels,
  reconcileWebLLMSettingsForPlatform,
} from '../providers/llm/WebLLMProvider';

const ORDERED_PIPELINE_KEYS: ModelKey[] = ['llm', 'stt', 'tts'];
const AGENTIC_SECTION_STORAGE_KEY = 'face-to-face-settings-agentic-expanded-v1';
const SETTINGS_SECTIONS_STORAGE_KEY = 'face-to-face-settings-sections-expanded-v1';

type CollapsibleSectionKey =
  | 'llm'
  | 'stt'
  | 'tts'
  | 'vad'
  | 'agentic'
  | 'camera'
  | 'diagnostics';

type ExpandedSectionsState = Record<CollapsibleSectionKey, boolean>;

const DEFAULT_EXPANDED_SECTIONS: ExpandedSectionsState = {
  llm: false,
  stt: false,
  tts: false,
  vad: false,
  agentic: false,
  camera: false,
  diagnostics: false,
};

function loadExpandedSections(): ExpandedSectionsState {
  try {
    const raw = localStorage.getItem(SETTINGS_SECTIONS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<ExpandedSectionsState>;
      return {
        llm: Boolean(parsed.llm),
        stt: Boolean(parsed.stt),
        tts: Boolean(parsed.tts),
        vad: Boolean(parsed.vad),
        agentic: Boolean(parsed.agentic),
        camera: Boolean(parsed.camera),
        diagnostics: Boolean(parsed.diagnostics),
      };
    }
    const legacyAgentic = localStorage.getItem(AGENTIC_SECTION_STORAGE_KEY) === '1';
    return { ...DEFAULT_EXPANDED_SECTIONS, agentic: legacyAgentic };
  } catch {
    return { ...DEFAULT_EXPANDED_SECTIONS };
  }
}

interface SettingsDrawerProps {
  open: boolean;
  persona: PersonaPreset;
  state: ConversationState;
  settings: PipelineSettings;
  modelProgress: Record<ModelKey, ModelLoadProgress>;
  diagnostics: HardwareDiagnosticsReport | null;
  lastError: string | null;
  cacheSummary: CacheStorageSummary | null;
  skills: IAgentSkill[];
  savedMemoryCount: number;
  activeReminderCount: number;
  onApplySettings: (next: PipelineSettings) => void;
  onInitializeModels: (next?: PipelineSettings) => void;
  onAuditionVoice: () => void;
  onClearMemories: () => void;
  onClearCaches: () => void;
  onClose: () => void;
}

export const SettingsDrawer: React.FC<SettingsDrawerProps> = ({
  open,
  persona,
  state,
  settings,
  modelProgress,
  diagnostics,
  lastError,
  cacheSummary,
  skills,
  savedMemoryCount,
  activeReminderCount,
  onApplySettings,
  onInitializeModels,
  onAuditionVoice,
  onClearMemories,
  onClearCaches,
  onClose,
}) => {
  const [draftEngine, setDraftEngine] = useState<LocalLLMEngine>(settings.llmEngine);
  const [draftCustomGemma4Enabled, setDraftCustomGemma4Enabled] = useState<boolean>(
    Boolean(settings.customGemma4Model?.enabled),
  );
  const [draftCustomGemma4Url, setDraftCustomGemma4Url] = useState<string>(
    settings.customGemma4Model?.modelUrl ?? '',
  );
  const [draftCustomGemma4Lib, setDraftCustomGemma4Lib] = useState<string>(
    settings.customGemma4Model?.modelLibUrl ?? '',
  );
  const [draftOllamaUrl, setDraftOllamaUrl] = useState(settings.ollamaBaseUrl);
  const [draftOllamaModel, setDraftOllamaModel] = useState(settings.ollamaModel);
  const [draftLmStudioUrl, setDraftLmStudioUrl] = useState(settings.lmStudioBaseUrl);
  const [draftLmStudioModel, setDraftLmStudioModel] = useState(settings.lmStudioModel);
  const [draftMlxModel, setDraftMlxModel] = useState(settings.mlxAudioModel);
  const [draftMlxVoice, setDraftMlxVoice] = useState(settings.mlxAudioVoice);
  const [draftMlxInstruct, setDraftMlxInstruct] = useState(settings.mlxAudioInstruct ?? '');
  const [discovered, setDiscovered] = useState<DiscoveredLocalModel[]>([]);
  const [discovering, setDiscovering] = useState(false);
  const [discoverError, setDiscoverError] = useState<string | null>(null);
  const [expandedSections, setExpandedSections] =
    useState<ExpandedSectionsState>(loadExpandedSections);

  const toggleSection = (key: CollapsibleSectionKey) => {
    setExpandedSections((prev) => {
      const next: ExpandedSectionsState = { ...prev, [key]: !prev[key] };
      try {
        localStorage.setItem(SETTINGS_SECTIONS_STORAGE_KEY, JSON.stringify(next));
        if (key === 'agentic') {
          localStorage.setItem(AGENTIC_SECTION_STORAGE_KEY, next.agentic ? '1' : '0');
        }
      } catch {
        // Ignore storage quota errors
      }
      return next;
    });
  };

  useEffect(() => {
    setDraftEngine(settings.llmEngine);
    setDraftCustomGemma4Enabled(Boolean(settings.customGemma4Model?.enabled));
    setDraftCustomGemma4Url(settings.customGemma4Model?.modelUrl ?? '');
    setDraftCustomGemma4Lib(settings.customGemma4Model?.modelLibUrl ?? '');
    setDraftOllamaUrl(settings.ollamaBaseUrl);
    setDraftOllamaModel(settings.ollamaModel);
    setDraftLmStudioUrl(settings.lmStudioBaseUrl);
    setDraftLmStudioModel(settings.lmStudioModel);
    setDraftMlxModel(settings.mlxAudioModel);
    setDraftMlxVoice(settings.mlxAudioVoice);
    setDraftMlxInstruct(settings.mlxAudioInstruct ?? '');
  }, [
    settings.llmEngine,
    settings.customGemma4Model?.enabled,
    settings.customGemma4Model?.modelUrl,
    settings.customGemma4Model?.modelLibUrl,
    settings.ollamaBaseUrl,
    settings.ollamaModel,
    settings.lmStudioBaseUrl,
    settings.lmStudioModel,
    settings.mlxAudioModel,
    settings.mlxAudioVoice,
    settings.mlxAudioInstruct,
  ]);

  if (!open) return null;

  const isLoading = state === 'LOADING_MODELS';
  const isReady = state !== 'UNINITIALIZED' && state !== 'LOADING_MODELS';
  const isMobile = isConstrainedMobileBrowser();
  const onIOS = isIOSDevice();
  const hostFlags = getHostFeatureFlags();
  const localLlmEndpointsAllowed = hostFlags.localLlmEndpoints;
  const abliteratedFeatureAllowed = hostFlags.abliteratedModels;
  const pipelineSettingsAllowed = hostFlags.pipelineSettings;
  const effectiveDraftEngine: LocalLLMEngine = localLlmEndpointsAllowed ? draftEngine : 'webllm';
  const effectiveAbliteratedEnabled = abliteratedFeatureAllowed && draftCustomGemma4Enabled;
  const whisperDisabled = isLocalWhisperDisabled();
  const vadDisabled = isSileroVadDisabled();
  const exclusiveGpuSwap = usesExclusiveWebGpuSwap();
  const isWebSpeechTts = settings.ttsEngine === 'webspeech';
  const activeMlxPreset = getMlxPresetByModel(draftMlxModel);
  const webGpuBlocked =
    diagnostics !== null &&
    (!diagnostics.webgpuSupported ||
      (!pipelineSettingsAllowed && (!diagnostics.webllmSupported || !diagnostics.webglSupported)));

  const reconciledWebLlm = reconcileWebLLMSettingsForPlatform(
    LLM_MODELS,
    {
      llmModelId: settings.llmModelId,
      customGemma4Model: {
        enabled: effectiveAbliteratedEnabled,
        modelUrl: draftCustomGemma4Url.trim(),
        modelLibUrl: draftCustomGemma4Lib.trim(),
      },
    },
    {
      isIOS: onIOS,
      abliteratedFeatureAllowed,
    },
  );

  const buildDraftSettings = (patch: Partial<PipelineSettings> = {}): PipelineSettings => {
    if (!pipelineSettingsAllowed) {
      return {
        ...settings,
        llmEngine: 'webllm',
        llmModelId: reconciledWebLlm.llmModelId,
        customGemma4Model: { enabled: false, modelUrl: '', modelLibUrl: '' },
        sttEngine: whisperDisabled ? 'webspeech' : settings.sttEngine,
        ...patch,
      };
    }
    return {
      ...settings,
      llmEngine: effectiveDraftEngine,
      llmModelId: reconciledWebLlm.llmModelId,
      customGemma4Model: reconciledWebLlm.customGemma4Model,
      sttEngine: whisperDisabled ? 'webspeech' : settings.sttEngine,
      ollamaBaseUrl: draftOllamaUrl,
      ollamaModel: draftOllamaModel,
      lmStudioBaseUrl: draftLmStudioUrl,
      lmStudioModel: draftLmStudioModel,
      ttsEngine: settings.ttsEngine === 'webspeech' ? 'webspeech' : 'zonos-webgpu',
      mlxAudioBaseUrl: '',
      mlxAudioModel: activeMlxPreset.model,
      mlxAudioVoice: draftMlxVoice,
      mlxAudioInstruct: draftMlxInstruct,
      ...patch,
    };
  };

  const update = (patch: Partial<PipelineSettings>) => {
    onApplySettings({ ...settings, ...patch });
  };

  const defaultZonosDesign: ZonosVoiceDesign = getDefaultZonosVoiceDesignForPersona(persona.id);
  const activeZonosDesign: ZonosVoiceDesign =
    settings.zonosDesignByPersona?.[persona.id] ?? defaultZonosDesign;

  const updateZonosDesign = (nextDesign: ZonosVoiceDesign) => {
    update({
      zonosDesignByPersona: {
        ...(settings.zonosDesignByPersona ?? {}),
        [persona.id]: nextDesign,
      },
    });
  };

  const updateGuardrails = (patch: Partial<GuardrailConfig>) => {
    update({
      guardrails: {
        ...settings.guardrails,
        ...patch,
      },
    });
  };

  const toggleSkill = (skillId: string, enabled: boolean) => {
    const current = new Set(settings.guardrails.enabledSkillIds);
    if (enabled) current.add(skillId);
    else current.delete(skillId);
    updateGuardrails({ enabledSkillIds: Array.from(current) });
  };

  const activeDraftUrl = effectiveDraftEngine === 'ollama' ? draftOllamaUrl : draftLmStudioUrl;
  const activeDraftModel = effectiveDraftEngine === 'ollama' ? draftOllamaModel : draftLmStudioModel;

  const handleFetchModels = async () => {
    if (!localLlmEndpointsAllowed || effectiveDraftEngine === 'webllm') return;
    setDiscovering(true);
    setDiscoverError(null);
    try {
      const list = await discoverLocalModels(effectiveDraftEngine, activeDraftUrl);
      setDiscovered(list);
      if (list.length > 0 && !activeDraftModel) {
        if (effectiveDraftEngine === 'ollama') setDraftOllamaModel(list[0].id);
        else setDraftLmStudioModel(list[0].id);
      } else if (list.length === 0) {
        setDiscoverError(
          effectiveDraftEngine === 'ollama'
            ? 'Connected, but no Ollama models found. Run "ollama pull llama3.2".'
            : 'Connected to LM Studio, but no model is currently loaded.',
        );
      }
    } catch (err) {
      setDiscovered([]);
      setDiscoverError(err instanceof Error ? err.message : String(err));
    } finally {
      setDiscovering(false);
    }
  };

  const handleApplyLlmEndpoint = () => {
    if (!localLlmEndpointsAllowed) {
      update({ llmEngine: 'webllm' });
      return;
    }
    update({
      llmEngine: effectiveDraftEngine,
      ollamaBaseUrl: draftOllamaUrl,
      ollamaModel: draftOllamaModel,
      lmStudioBaseUrl: draftLmStudioUrl,
      lmStudioModel: draftLmStudioModel,
    });
  };

  const getCachedFlag = (key: ModelKey): boolean => {
    if (key === 'llm' && modelProgress.llm.status === 'idle') {
      return effectiveDraftEngine === 'webllm' ? Boolean(cacheSummary?.caches.webllm) : true;
    }
    if (modelProgress[key].cached) return true;
    if (!cacheSummary) return false;
    if (key === 'llm') return effectiveDraftEngine === 'webllm' && cacheSummary.caches.webllm;
    if (key === 'stt') {
      return whisperDisabled || settings.sttEngine === 'webspeech'
        ? true
        : cacheSummary.caches.transformers;
    }
    if (key === 'tts') return isWebSpeechTts ? true : cacheSummary.caches.zonos;
    return false;
  };

  const getDisplayCardMeta = (key: ModelKey): ModelLoadProgress => {
    const item = modelProgress[key];
    if (key === 'stt' && item.status === 'idle' && (whisperDisabled || settings.sttEngine === 'webspeech')) {
      return {
        ...item,
        label: 'Web Speech Recognition',
        modelId: 'browser-web-speech',
        device: 'browser',
        message: whisperDisabled
          ? 'Local Whisper disabled on iOS; using Web Speech Recognition'
          : 'Waiting for sequential load',
        cached: true,
      };
    }
    if (key === 'tts' && item.status === 'idle') {
      if (isWebSpeechTts) {
        return {
          ...item,
          label: 'On-Device Web Speech (Mobile Safe)',
          modelId: `on-device-speech-synthesis (${persona.name})`,
          device: 'browser',
          message: 'Ready on device (0 MB VRAM)',
          cached: true,
        };
      }
      const activeVoice =
        draftMlxVoice || getDefaultMlxVoiceForPersona(persona.id, activeMlxPreset.model);
      return {
        ...item,
        label: 'ZONOS3-Mini (In-Browser WebGPU)',
        modelId: `${activeMlxPreset.model} / ${activeVoice} (${settings.ttsSpeed.toFixed(2)}x)`,
        device: 'webgpu',
        message: 'Waiting to initialize on WebGPU',
        cached: Boolean(cacheSummary?.caches.zonos),
      };
    }
    if (key !== 'llm' || item.status !== 'idle') {
      return item;
    }
    if (effectiveDraftEngine === 'ollama') {
      return {
        ...item,
        label: 'Ollama Local LLM',
        modelId: draftOllamaModel || 'auto-detect',
        device: 'local-api',
        message: `Localhost endpoint: ${draftOllamaUrl}`,
      };
    }
    if (effectiveDraftEngine === 'lmstudio') {
      return {
        ...item,
        label: 'LM Studio Local LLM',
        modelId: draftLmStudioModel || 'loaded-model (auto)',
        device: 'local-api',
        message: `Localhost endpoint: ${draftLmStudioUrl}`,
      };
    }
    return {
      ...item,
      label: 'WebLLM Conversational Brain',
      modelId:
        reconciledWebLlm.customGemma4Model.enabled &&
        reconciledWebLlm.customGemma4Model.modelUrl.trim()
          ? reconciledWebLlm.customGemma4Model.modelUrl.trim()
          : reconciledWebLlm.llmModelId,
      device: 'webgpu',
      message: 'Waiting to initialize on WebGPU',
      cached: Boolean(cacheSummary?.caches.webllm),
    };
  };

  return (
    <aside className="side-drawer settings-drawer" aria-label="Pipeline settings">
      <div className="drawer-header">
        <h3>
          <Settings size={15} />
          Pipeline Settings
        </h3>
        <button
          type="button"
          className="dock-icon-btn"
          style={{ width: '30px', height: '30px' }}
          onClick={onClose}
          aria-label="Close settings"
        >
          <X size={14} />
        </button>
      </div>

      <div className="drawer-body">
        {/* Local AI Pipeline Status & Bootstrap Control */}
        <section className="settings-section">
          <h4>Local AI</h4>
          <div className="model-progress-list">
            {ORDERED_PIPELINE_KEYS.map((key, idx) => {
              const item = getDisplayCardMeta(key);
              const pct = Math.round(item.progress * 100);
              const cached = getCachedFlag(key);
              return (
                <div key={key} className="model-progress-card">
                  <div className="model-progress-top">
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '6px',
                        minWidth: 0,
                        flexWrap: 'wrap',
                      }}
                    >
                      <span style={{ color: 'var(--text-muted)', fontSize: '11.5px' }}>
                        0{idx + 1}
                      </span>
                      <strong style={{ fontSize: '12.5px' }}>{item.label}</strong>
                      <span className="badge">
                        {item.device === 'local-api'
                          ? 'LOCALHOST'
                          : (item.device ?? 'wasm').toUpperCase()}
                      </span>
                      {cached && (
                        <span className="badge ok">
                          <HardDrive size={10} />
                          {item.device === 'local-api' ? 'Local' : 'Cached'}
                        </span>
                      )}
                    </div>
                    <div style={{ flexShrink: 0 }}>
                      {item.status === 'ready' || item.status === 'fallback' ? (
                        <span className="badge ok">
                          <CheckCircle2 size={11} />
                          {item.status === 'fallback' ? 'Fallback' : 'Ready'}
                        </span>
                      ) : item.status === 'error' ? (
                        <span className="badge err">Error</span>
                      ) : (
                        <span style={{ fontSize: '11.5px', color: 'var(--text-secondary)' }}>
                          {pct}%
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="progress-track">
                    <div
                      className={`progress-fill ${item.status === 'error' ? 'error' : ''}`}
                      style={{ width: `${Math.max(item.status === 'ready' ? 100 : pct, 2)}%` }}
                    />
                  </div>

                  <div
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '2px',
                      fontSize: '11px',
                      color: 'var(--text-muted)',
                    }}
                  >
                    <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {item.message}
                    </span>
                    <span
                      style={{
                        fontFamily: 'monospace',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                        color: 'var(--text-secondary)',
                      }}
                      title={item.modelId}
                    >
                      {item.modelId}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>

          {lastError && (
            <div
              style={{
                padding: '9px 11px',
                borderRadius: '10px',
                background: 'rgba(244, 63, 94, 0.14)',
                border: '1px solid rgba(251, 113, 133, 0.35)',
                color: '#fecdd3',
                fontSize: '12px',
                lineHeight: 1.4,
              }}
            >
              <strong>Pipeline error:</strong> {lastError}
            </div>
          )}

          <button
            type="button"
            className="primary-action-btn"
            style={{ width: '100%', padding: '10px 16px', fontSize: '13px' }}
            disabled={isLoading || webGpuBlocked}
            onClick={() => onInitializeModels(buildDraftSettings())}
          >
            {isReady ? <Cpu size={14} /> : <Download size={14} />}
            <span>
              {isLoading
                ? 'Loading Local Pipeline...'
                : isReady
                  ? 'Reload Local Pipeline'
                  : 'Initialize Local Pipeline'}
            </span>
          </button>
        </section>

        {pipelineSettingsAllowed && (
          <>
            {/* Local LLM Brain (WebLLM / Ollama / LM Studio) - Collapsible / Hidable */}
            <section className="settings-section">
          <button
            type="button"
            className="settings-section-toggle"
            aria-expanded={expandedSections.llm}
            aria-controls="settings-llm-section-body"
            onClick={() => toggleSection('llm')}
          >
            <span className="settings-section-toggle-title">
              {expandedSections.llm ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <span>Local LLM Brain</span>
            </span>
            <span className="settings-section-toggle-meta">
              {effectiveDraftEngine === 'lmstudio'
                ? 'LM Studio'
                : effectiveDraftEngine === 'ollama'
                  ? 'Ollama'
                  : abliteratedFeatureAllowed &&
                      settings.customGemma4Model?.enabled &&
                      settings.customGemma4Model.modelUrl.trim()
                    ? 'WebLLM · Custom MLC'
                    : 'WebLLM'}
              {' · '}
              {expandedSections.llm ? 'Hide' : 'Show'}
            </span>
          </button>

          {expandedSections.llm && (
            <div id="settings-llm-section-body" className="settings-section-body">
              {localLlmEndpointsAllowed && (
                <div className="field-row">
                  <label htmlFor="set-llm-engine">Inference Backend</label>
                  <select
                    id="set-llm-engine"
                    className="field-select"
                    value={effectiveDraftEngine}
                    onChange={(e) => {
                      const next = e.target.value as LocalLLMEngine;
                      setDraftEngine(next);
                      setDiscovered([]);
                      setDiscoverError(null);
                      if (next === 'webllm') {
                        update({ llmEngine: 'webllm' });
                      }
                    }}
                  >
                    <option value="webllm">WebLLM (In-Browser WebGPU)</option>
                    <option value="ollama">Ollama (Local Endpoint)</option>
                    <option value="lmstudio">LM Studio (Local Endpoint)</option>
                  </select>
                </div>
              )}

              {effectiveDraftEngine === 'webllm' ? (
                <>
                  <div className="field-row">
                    <label htmlFor="set-llm-model">WebLLM Model Tier (WebGPU)</label>
                    {(() => {
                      const visibleModels = getVisibleWebLLMModels(LLM_MODELS, {
                        abliteratedEnabled: effectiveAbliteratedEnabled,
                        isIOS: onIOS,
                        abliteratedFeatureAllowed,
                      });
                      const selectedValue = reconciledWebLlm.llmModelId;
                      return (
                        <>
                          <select
                            id="set-llm-model"
                            className="field-select"
                            value={selectedValue}
                            onChange={(e) => {
                              const nextModelId = e.target.value as PipelineSettings['llmModelId'];
                              const nextReconciled = reconcileWebLLMSettingsForPlatform(
                                LLM_MODELS,
                                {
                                  llmModelId: nextModelId,
                                  customGemma4Model: {
                                    enabled: effectiveAbliteratedEnabled,
                                    modelUrl: '',
                                    modelLibUrl: '',
                                  },
                                },
                                {
                                  isIOS: onIOS,
                                  abliteratedFeatureAllowed,
                                },
                              );
                              setDraftCustomGemma4Url(nextReconciled.customGemma4Model.modelUrl);
                              setDraftCustomGemma4Lib('');
                              update({
                                llmEngine: 'webllm',
                                llmModelId: nextReconciled.llmModelId,
                                customGemma4Model: nextReconciled.customGemma4Model,
                              });
                            }}
                          >
                            {visibleModels.map((m) => (
                              <option key={m.id} value={m.id}>
                                {effectiveAbliteratedEnabled && ABLITERATED_MLC_PRESETS_BY_TIER[m.id]
                                  ? `${ABLITERATED_MLC_PRESETS_BY_TIER[m.id]!.label} (${m.approxVramGb} GB VRAM)`
                                  : `${m.label} (${m.approxVramGb} GB VRAM)`}
                              </option>
                            ))}
                          </select>
                          {(() => {
                            const selected = LLM_MODELS.find((m) => m.id === selectedValue);
                            if (!selected) return null;
                            const preset = ABLITERATED_MLC_PRESETS_BY_TIER[selected.id];
                            return (
                              <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.35 }}>
                                {effectiveAbliteratedEnabled && preset
                                  ? `Hugging Face MLC: ${preset.repo}`
                                  : selected.description}
                                {onIOS
                                  ? ` (Filtered to iOS-compatible MLC models <= ${IOS_MAX_WEBLLM_VRAM_GB.toFixed(1)} GB VRAM.)`
                                  : ''}
                              </div>
                            );
                          })()}
                        </>
                      );
                    })()}
                  </div>
                </>
              ) : (
                <>
                  <div className="field-row">
                    <label htmlFor="set-local-llm-url">
                      <span>
                        {draftEngine === 'ollama' ? 'Ollama Endpoint' : 'LM Studio Endpoint'}
                      </span>
                      <button
                        type="button"
                        className="glass-button"
                        style={{ padding: '3px 8px', fontSize: '11px' }}
                        disabled={discovering}
                        onClick={() => void handleFetchModels()}
                      >
                        <RefreshCw size={11} />
                        <span>{discovering ? 'Scanning...' : 'Fetch Models'}</span>
                      </button>
                    </label>
                    <input
                      id="set-local-llm-url"
                      type="text"
                      className="field-select"
                      value={activeDraftUrl}
                      placeholder={
                        draftEngine === 'ollama'
                          ? 'http://127.0.0.1:11434'
                          : 'http://127.0.0.1:1234'
                      }
                      onChange={(e) =>
                        draftEngine === 'ollama'
                          ? setDraftOllamaUrl(e.target.value)
                          : setDraftLmStudioUrl(e.target.value)
                      }
                    />
                  </div>

                  <div className="field-row">
                    <label htmlFor="set-local-llm-model">Model Name</label>
                    {discovered.length > 0 ? (
                      <select
                        id="set-local-llm-model"
                        className="field-select"
                        value={activeDraftModel}
                        onChange={(e) =>
                          draftEngine === 'ollama'
                            ? setDraftOllamaModel(e.target.value)
                            : setDraftLmStudioModel(e.target.value)
                        }
                      >
                        {discovered.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        id="set-local-llm-model"
                        type="text"
                        className="field-select"
                        value={activeDraftModel}
                        placeholder={
                          draftEngine === 'ollama'
                            ? 'llama3.2:latest'
                            : 'Leave blank for loaded model'
                        }
                        onChange={(e) =>
                          draftEngine === 'ollama'
                            ? setDraftOllamaModel(e.target.value)
                            : setDraftLmStudioModel(e.target.value)
                        }
                      />
                    )}
                  </div>

                  {discoverError && (
                    <div style={{ fontSize: '11.5px', color: '#fda4af' }}>{discoverError}</div>
                  )}

                  <button
                    type="button"
                    className="glass-button active"
                    onClick={handleApplyLlmEndpoint}
                  >
                    Apply & Connect {draftEngine === 'ollama' ? 'Ollama' : 'LM Studio'}
                  </button>
                </>
              )}

              <div className="field-row" style={{ marginTop: '4px' }}>
                <label htmlFor="set-system-prompt">
                  <span>Avatar Personality Prompt ({persona.name})</span>
                  <button
                    type="button"
                    className="glass-button"
                    style={{ padding: '3px 8px', fontSize: '11px' }}
                    disabled={settings.systemPrompt === getDefaultSystemPromptForPersona(persona.id)}
                    onClick={() =>
                      update({ systemPrompt: getDefaultSystemPromptForPersona(persona.id) })
                    }
                  >
                    <RotateCcw size={11} />
                    <span>Reset</span>
                  </button>
                </label>
                <textarea
                  id="set-system-prompt"
                  className="field-textarea"
                  rows={5}
                  value={settings.systemPrompt}
                  onChange={(e) => update({ systemPrompt: e.target.value })}
                />
                <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                  Active persona identity ({persona.name}) is automatically injected ahead of these
                  style rules on every turn.
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Speech Recognition (STT) - Collapsible / Hidable */}
        <section className="settings-section">
          <button
            type="button"
            className="settings-section-toggle"
            aria-expanded={expandedSections.stt}
            aria-controls="settings-stt-section-body"
            onClick={() => toggleSection('stt')}
          >
            <span className="settings-section-toggle-title">
              {expandedSections.stt ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <span>Speech Recognition (STT)</span>
            </span>
            <span className="settings-section-toggle-meta">
              {whisperDisabled
                ? 'Web Speech (iOS Default)'
                : settings.sttEngine === 'whisper'
                  ? `Whisper · ${settings.sttDevice.toUpperCase()}`
                  : 'Web Speech'}
              {' · '}
              {expandedSections.stt ? 'Hide' : 'Show'}
            </span>
          </button>

          {expandedSections.stt && (
            <div id="settings-stt-section-body" className="settings-section-body">
              <div className="field-row">
                <label htmlFor="set-stt-engine">Engine</label>
                <select
                  id="set-stt-engine"
                  className="field-select"
                  disabled={whisperDisabled}
                  value={whisperDisabled ? 'webspeech' : settings.sttEngine}
                  onChange={(e) => {
                    const next = e.target.value as PipelineSettings['sttEngine'];
                    if (whisperDisabled && next === 'whisper') return;
                    update({ sttEngine: next });
                  }}
                >
                  <option value="webspeech">
                    {whisperDisabled
                      ? 'Web Speech Recognition (iOS Default)'
                      : 'Browser Web Speech API Fallback'}
                  </option>
                  {!whisperDisabled && (
                    <option value="whisper">Local Whisper (Web Worker)</option>
                  )}
                </select>
                {whisperDisabled && (
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.35 }}>
                    Local Whisper WASM is disabled on iOS to preserve WebKit memory for WebLLM and
                    avoid tab crashes. Browser Web Speech Recognition is used by default.
                  </div>
                )}
              </div>

              {!whisperDisabled && settings.sttEngine === 'whisper' && (
                <>
                  <div className="field-row">
                    <label htmlFor="set-whisper-model">Whisper Weights</label>
                    <select
                      id="set-whisper-model"
                      className="field-select"
                      value={settings.whisperModelId}
                      onChange={(e) =>
                        update({
                          whisperModelId: e.target.value as PipelineSettings['whisperModelId'],
                        })
                      }
                    >
                      <option value="onnx-community/whisper-base.en">
                        whisper-base.en (Default, Higher Accuracy)
                      </option>
                      <option value="onnx-community/whisper-tiny.en">
                        whisper-tiny.en (Fastest)
                      </option>
                    </select>
                  </div>
                  <div className="field-row">
                    <label htmlFor="set-stt-device">Compute Backend</label>
                    <select
                      id="set-stt-device"
                      className="field-select"
                      value={settings.sttDevice}
                      onChange={(e) =>
                        update({ sttDevice: e.target.value as PipelineSettings['sttDevice'] })
                      }
                    >
                      <option value="webgpu">WebGPU (Default)</option>
                      <option value="wasm">WASM CPU Threads</option>
                    </select>
                  </div>
                </>
              )}
            </div>
          )}
        </section>

        {/* Neural Voice Synthesis (TTS) - Collapsible / Hidable */}
        <section className="settings-section">
          <button
            type="button"
            className="settings-section-toggle"
            aria-expanded={expandedSections.tts}
            aria-controls="settings-tts-section-body"
            onClick={() => toggleSection('tts')}
          >
            <span className="settings-section-toggle-title">
              {expandedSections.tts ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <span>Voice Synthesis (TTS)</span>
            </span>
            <span className="settings-section-toggle-meta">
              {isWebSpeechTts
                ? 'Web Speech'
                : draftMlxVoice || getDefaultMlxVoiceForPersona(persona.id, activeMlxPreset.model)}
              {' · '}
              {expandedSections.tts ? 'Hide' : 'Show'}
            </span>
          </button>

          {expandedSections.tts && (
            <div id="settings-tts-section-body" className="settings-section-body">
              <div className="field-row">
                <label htmlFor="set-tts-engine">Engine</label>
                <select
                  id="set-tts-engine"
                  className="field-select"
                  value={settings.ttsEngine}
                  onChange={(e) =>
                    update({
                      ttsEngine:
                        e.target.value === 'webspeech' ? 'webspeech' : 'zonos-webgpu',
                    })
                  }
                >
                  <option value="zonos-webgpu">ZONOS3-Mini (In-Browser WebGPU, ~920 MB)</option>
                  <option value="webspeech">
                    On-Device Web Speech (Zero-VRAM Fallback)
                  </option>
                </select>
                {isWebSpeechTts ? (
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.35 }}>
                    Uses your device&apos;s built-in on-device speech voices with zero GPU memory
                    usage.
                  </div>
                ) : exclusiveGpuSwap ? (
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.35 }}>
                    iOS Exclusive WebGPU mode active: WebLLM and ZONOS3-Mini take turns in GPU
                    memory from local cache so ZONOS3-Mini runs safely without hitting iOS tab
                    memory limits.
                  </div>
                ) : isMobile ? (
                  <div style={{ fontSize: '11px', color: '#fde68a', lineHeight: 1.35 }}>
                    Note: ZONOS3-Mini requires ~920 MB of GPU memory alongside WebLLM and may hit
                    iOS browser memory limits. Switch to On-Device Web Speech if the tab reloads.
                  </div>
                ) : null}
              </div>

              {!isWebSpeechTts && (
                <>
                  <div className="field-row">
                    <label htmlFor="set-mlx-preset">
                      <span>Neural Voice Model</span>
                      <span style={{ fontSize: '10.5px', color: 'var(--text-muted)' }}>
                        {(activeMlxPreset.sampleRate / 1000).toFixed(
                          activeMlxPreset.sampleRate % 1000 === 0 ? 0 : 1,
                        )}{' '}
                        kHz WebGPU Stream
                      </span>
                    </label>
                    <select
                      id="set-mlx-preset"
                      className="field-select"
                      value={activeMlxPreset.id}
                      onChange={(e) => {
                        const preset = getMlxPresetById(e.target.value);
                        const defaultVoice = getDefaultMlxVoiceForPersona(
                          persona.id,
                          preset.model,
                        );
                        setDraftMlxModel(preset.model);
                        setDraftMlxVoice(defaultVoice);
                        setDraftMlxInstruct('');
                        update({
                          ttsEngine: 'zonos-webgpu',
                          mlxAudioBaseUrl: '',
                          mlxAudioModel: preset.model,
                          mlxAudioVoice: defaultVoice,
                          mlxAudioInstruct: '',
                        });
                      }}
                    >
                      {MLX_AUDIO_PRESETS.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.label}
                        </option>
                      ))}
                    </select>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.35 }}>
                      {activeMlxPreset.description}
                    </div>
                  </div>

                  <div className="field-row">
                    <label htmlFor="set-mlx-voice">
                      {activeMlxPreset.usesInstruct ? 'Voice Design Preset' : 'Voice Speaker'}
                    </label>
                    {(() => {
                      const voiceOptions = activeMlxPreset.voices.includes(draftMlxVoice)
                        ? activeMlxPreset.voices
                        : [draftMlxVoice, ...activeMlxPreset.voices].filter(Boolean);
                      return (
                        <select
                          id="set-mlx-voice"
                          className="field-select"
                          value={draftMlxVoice}
                          onChange={(e) => {
                            setDraftMlxVoice(e.target.value);
                            update({
                              ttsEngine: 'zonos-webgpu',
                              mlxAudioBaseUrl: '',
                              mlxAudioModel: activeMlxPreset.model,
                              mlxAudioVoice: e.target.value,
                              mlxAudioInstruct: draftMlxInstruct,
                            });
                          }}
                        >
                          {voiceOptions.map((voice) => (
                            <option key={voice} value={voice}>
                              {activeMlxPreset.voiceLabels?.[voice] ?? voice}
                            </option>
                          ))}
                        </select>
                      );
                    })()}
                  </div>

                  {activeMlxPreset.usesInstruct && (
                    <div className="field-row">
                      <label htmlFor="set-mlx-instruct">
                        <span>Custom Voice Design Prompt (Optional)</span>
                        {draftMlxInstruct && (
                          <button
                            type="button"
                            className="glass-button"
                            style={{ padding: '2px 7px', fontSize: '10.5px' }}
                            onClick={() => {
                              setDraftMlxInstruct('');
                              update({ mlxAudioInstruct: '' });
                            }}
                          >
                            Reset
                          </button>
                        )}
                      </label>
                      <textarea
                        id="set-mlx-instruct"
                        className="field-textarea"
                        rows={2}
                        placeholder={resolveMlxVoiceInstruct(activeMlxPreset.model, draftMlxVoice)}
                        value={draftMlxInstruct}
                        onChange={(e) => setDraftMlxInstruct(e.target.value)}
                      />
                    </div>
                  )}

                  <ZonosVoiceShaper
                    personaName={persona.name}
                    voiceName={
                      draftMlxVoice ||
                      getDefaultMlxVoiceForPersona(persona.id, activeMlxPreset.model)
                    }
                    design={activeZonosDesign}
                    defaultDesign={defaultZonosDesign}
                    onChange={updateZonosDesign}
                    onAuditionVoice={onAuditionVoice}
                  />

                  <label className="toggle-row">
                    <span>Studio Vocal Mastering (Warmth, Air & Room)</span>
                    <input
                      type="checkbox"
                      checked={settings.studioAudioMastering}
                      onChange={(e) => update({ studioAudioMastering: e.target.checked })}
                    />
                  </label>
                </>
              )}

              <div className="field-row">
                <label htmlFor="set-tts-speed">
                  <span>Speaking Tempo (Emotion-Adaptive)</span>
                  <span>{settings.ttsSpeed.toFixed(2)}x</span>
                </label>
                <input
                  id="set-tts-speed"
                  type="range"
                  min={0.8}
                  max={1.25}
                  step={0.05}
                  value={settings.ttsSpeed}
                  onChange={(e) => update({ ttsSpeed: Number(e.target.value) })}
                />
              </div>

              <button
                type="button"
                className="glass-button"
                onClick={onAuditionVoice}
                title={
                  isWebSpeechTts
                    ? `Speak a live test sentence as ${persona.name} using your device's built-in speech synthesizer`
                    : `Speak a live test sentence as ${persona.name} through in-browser ZONOS3-Mini WebGPU and the studio mastering chain`
                }
              >
                <Volume2 size={14} />
                <span>Audition Live Voice</span>
              </button>
            </div>
          )}
        </section>

        {/* VAD & Barge-In - Collapsible / Hidable */}
        <section className="settings-section">
          <button
            type="button"
            className="settings-section-toggle"
            aria-expanded={expandedSections.vad}
            aria-controls="settings-vad-section-body"
            onClick={() => toggleSection('vad')}
          >
            <span className="settings-section-toggle-title">
              {expandedSections.vad ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <span>Silero VAD & Barge-In</span>
            </span>
            <span className="settings-section-toggle-meta">
              {vadDisabled
                ? 'VAD Off (iOS)'
                : settings.bargeInEnabled
                  ? 'Barge-in On'
                  : 'Barge-in Off'}
              {' · '}
              {expandedSections.vad ? 'Hide' : 'Show'}
            </span>
          </button>

          {expandedSections.vad && (
            <div id="settings-vad-section-body" className="settings-section-body">
              {vadDisabled ? (
                <>
                  <div
                    style={{
                      padding: '8px 10px',
                      borderRadius: '9px',
                      background: 'rgba(251, 191, 36, 0.1)',
                      border: '1px solid rgba(251, 191, 36, 0.28)',
                      color: '#fde68a',
                      fontSize: '11.5px',
                      lineHeight: 1.4,
                    }}
                  >
                    Silero VAD is disabled on iOS to prevent WebKit AudioSession capture conflicts.
                    Choose an iOS-compatible voice or text alternative below:
                  </div>

                  <div className="field-row">
                    <label htmlFor="set-ios-input-alt">iOS Voice Input Alternative</label>
                    <select
                      id="set-ios-input-alt"
                      className="field-select"
                      value={settings.inputMode === 'vad' ? 'ptt' : settings.inputMode}
                      onChange={(e) =>
                        update({
                          inputMode: e.target.value as PipelineSettings['inputMode'],
                        })
                      }
                    >
                      <option value="ptt">
                        Push-to-Talk (Hold to Talk with Web Speech, Recommended)
                      </option>
                      <option value="webspeech-live">
                        Hands-Free Web Speech Dictation (Auto-Pauses While Speaking)
                      </option>
                      <option value="text">Text Chat Only (Type in Transcript, No Mic)</option>
                    </select>
                  </div>
                </>
              ) : (
                <>
                  <label className="toggle-row">
                    <span>Enable Instant Mid-Sentence Barge-In</span>
                    <input
                      type="checkbox"
                      checked={settings.bargeInEnabled}
                      onChange={(e) => update({ bargeInEnabled: e.target.checked })}
                    />
                  </label>

                  <div className="field-row">
                    <label htmlFor="set-vad-thresh">
                      <span>Speech Detection Threshold</span>
                      <span>{settings.vadPositiveThreshold.toFixed(2)}</span>
                    </label>
                    <input
                      id="set-vad-thresh"
                      type="range"
                      min={0.4}
                      max={0.85}
                      step={0.05}
                      value={settings.vadPositiveThreshold}
                      onChange={(e) => update({ vadPositiveThreshold: Number(e.target.value) })}
                    />
                  </div>

                  <div className="field-row">
                    <label htmlFor="set-vad-redemption">
                      <span>End-of-Speech Pause Window</span>
                      <span>{settings.vadRedemptionMs} ms</span>
                    </label>
                    <input
                      id="set-vad-redemption"
                      type="range"
                      min={300}
                      max={1200}
                      step={50}
                      value={settings.vadRedemptionMs}
                      onChange={(e) => update({ vadRedemptionMs: Number(e.target.value) })}
                    />
                  </div>
                </>
              )}
            </div>
          )}
        </section>

        {/* Agentic Skills & Guardrails (Collapsible / Hidable) */}
        <section className="settings-section">
          <button
            type="button"
            className="settings-section-toggle"
            aria-expanded={expandedSections.agentic}
            aria-controls="settings-agentic-section-body"
            onClick={() => toggleSection('agentic')}
          >
            <span className="settings-section-toggle-title">
              {expandedSections.agentic ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <span>Agentic Skills & Guardrails</span>
            </span>
            <span className="settings-section-toggle-meta">
              {settings.guardrails.agentModeEnabled
                ? `On (${settings.guardrails.enabledSkillIds.length} skills)`
                : 'Off'}
              {' · '}
              {expandedSections.agentic ? 'Hide' : 'Show'}
            </span>
          </button>

          {expandedSections.agentic && (
            <div id="settings-agentic-section-body" className="settings-section-body">
              <label className="toggle-row">
                <span>Enable Standalone Agentic Mode</span>
                <input
                  type="checkbox"
                  checked={settings.guardrails.agentModeEnabled}
                  onChange={(e) => updateGuardrails({ agentModeEnabled: e.target.checked })}
                />
              </label>

              <label className="toggle-row">
                <span>Require Approval for Write / Sensitive Actions</span>
                <input
                  type="checkbox"
                  checked={settings.guardrails.requireApprovalForWrites}
                  onChange={(e) => updateGuardrails({ requireApprovalForWrites: e.target.checked })}
                />
              </label>

              <label className="toggle-row">
                <span>Prompt-Injection & Spoofed Tool Defense</span>
                <input
                  type="checkbox"
                  checked={settings.guardrails.promptInjectionDefense}
                  onChange={(e) => updateGuardrails({ promptInjectionDefense: e.target.checked })}
                />
              </label>

              <label className="toggle-row">
                <span>Privacy PII & API Secret Redaction</span>
                <input
                  type="checkbox"
                  checked={settings.guardrails.piiRedaction}
                  onChange={(e) => updateGuardrails({ piiRedaction: e.target.checked })}
                />
              </label>

              {abliteratedFeatureAllowed && (
                <label className="skill-item">
                  <div className="skill-item-main">
                    <div className="skill-item-top">
                      <strong>Abliterated WebLLM Models (Hugging Face MLC)</strong>
                      <span className="risk-badge sensitive">HIGH RISK</span>
                    </div>
                    <span className="skill-item-desc">
                      Disabled by default due to reduced/removed model safety guardrails. When enabled, only WebLLM models with a Hugging Face abliterated preset are shown.
                    </span>
                  </div>
                  <input
                    id="set-custom-gemma4-enabled"
                    type="checkbox"
                    checked={effectiveAbliteratedEnabled}
                    onChange={(e) => {
                      const nextEnabled = e.target.checked;
                      setDraftCustomGemma4Enabled(nextEnabled);
                      const nextReconciled = reconcileWebLLMSettingsForPlatform(
                        LLM_MODELS,
                        {
                          llmModelId: settings.llmModelId,
                          customGemma4Model: {
                            enabled: nextEnabled,
                            modelUrl: '',
                            modelLibUrl: '',
                          },
                        },
                        {
                          isIOS: onIOS,
                          abliteratedFeatureAllowed,
                        },
                      );
                      setDraftCustomGemma4Url(nextReconciled.customGemma4Model.modelUrl);
                      setDraftCustomGemma4Lib('');
                      update({
                        llmModelId: nextReconciled.llmModelId,
                        customGemma4Model: nextReconciled.customGemma4Model,
                      });
                    }}
                  />
                </label>
              )}

              <div className="field-row">
                <label htmlFor="set-max-steps">
                  <span>Max Skill Steps per Turn (Loop Breaker)</span>
                  <span>{settings.guardrails.maxToolStepsPerTurn}</span>
                </label>
                <input
                  id="set-max-steps"
                  type="range"
                  min={1}
                  max={6}
                  step={1}
                  value={settings.guardrails.maxToolStepsPerTurn}
                  onChange={(e) =>
                    updateGuardrails({ maxToolStepsPerTurn: Number(e.target.value) })
                  }
                />
              </div>

              <div className="field-row">
                <label htmlFor="set-custom-guardrails">
                  Custom Guardrail Policy (1 rule per line)
                </label>
                <textarea
                  id="set-custom-guardrails"
                  className="field-textarea"
                  rows={2}
                  placeholder="e.g. Never give medical diagnoses; keep financial math estimates clearly labeled."
                  value={settings.guardrails.customGuardrailRules}
                  onChange={(e) => updateGuardrails({ customGuardrailRules: e.target.value })}
                />
              </div>

              <div className="skill-list">
                {skills.map((skill) => {
                  const checked = settings.guardrails.enabledSkillIds.includes(skill.id);
                  return (
                    <label key={skill.id} className="skill-item">
                      <div className="skill-item-main">
                        <div className="skill-item-top">
                          <strong>{skill.name}</strong>
                          <span className={`risk-badge ${skill.riskLevel}`}>
                            {skill.riskLevel.toUpperCase()}
                          </span>
                        </div>
                        <span className="skill-item-desc">{skill.description}</span>
                      </div>
                      <input
                        type="checkbox"
                        disabled={!settings.guardrails.agentModeEnabled}
                        checked={checked}
                        onChange={(e) => toggleSkill(skill.id, e.target.checked)}
                      />
                    </label>
                  );
                })}
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '8px',
                  fontSize: '11.5px',
                  color: 'var(--text-muted)',
                }}
              >
                <span>
                  Local Memory: {savedMemoryCount} | Active Timers: {activeReminderCount}
                </span>
                {savedMemoryCount > 0 && (
                  <button
                    type="button"
                    className="glass-button"
                    style={{ padding: '4px 9px', fontSize: '11px', color: '#fda4af' }}
                    onClick={onClearMemories}
                  >
                    Clear Memory
                  </button>
                )}
              </div>
            </div>
          )}
        </section>

        {/* Camera Widget & Eye Tracking Debug Mode (Collapsible / Hidable) */}
        <section className="settings-section">
          <button
            type="button"
            className="settings-section-toggle"
            aria-expanded={expandedSections.camera}
            aria-controls="settings-camera-section-body"
            onClick={() => toggleSection('camera')}
          >
            <span className="settings-section-toggle-title">
              {expandedSections.camera ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <span>Camera & Eye Tracking</span>
            </span>
            <span className="settings-section-toggle-meta">
              {settings.webcamLieDetectionEnabled
                ? 'Emotion + Lie Cues'
                : settings.webcamEmotionTrackingEnabled
                  ? 'Emotion On'
                  : settings.webcamDebugOverlay
                    ? 'Debug On'
                    : 'Eye Tracking'}
              {' · '}
              {expandedSections.camera ? 'Hide' : 'Show'}
            </span>
          </button>

          {expandedSections.camera && (
            <div id="settings-camera-section-body" className="settings-section-body">
              <label className="toggle-row">
                <span>Emotion & Expression Tracking</span>
                <input
                  id="set-webcam-emotion"
                  type="checkbox"
                  checked={settings.webcamEmotionTrackingEnabled}
                  onChange={(e) => update({ webcamEmotionTrackingEnabled: e.target.checked })}
                />
              </label>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.4 }}>
                Tracks live facial emotions (happy, amused, surprised, skeptical, stressed, angry,
                disgusted, sad, focused) and micro-expressions locally on your device.
              </div>

              <label className="toggle-row" style={{ marginTop: '6px' }}>
                <span>Lie / Deception Cue Detection (Beta)</span>
                <input
                  id="set-webcam-lie-detection"
                  type="checkbox"
                  checked={settings.webcamLieDetectionEnabled}
                  onChange={(e) => update({ webcamLieDetectionEnabled: e.target.checked })}
                />
              </label>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.4 }}>
                Analyzes gaze aversion, blink-rate spikes, lip compression, asymmetric smirks, and
                micro-tension locally on-device. Interactive heuristic cue meter only, not a
                scientific polygraph.
              </div>

              <label className="toggle-row" style={{ marginTop: '6px' }}>
                <span>Camera Debug Mode (Tracking Overlay & Telemetry)</span>
                <input
                  id="set-webcam-debug"
                  type="checkbox"
                  checked={settings.webcamDebugOverlay}
                  onChange={(e) => update({ webcamDebugOverlay: e.target.checked })}
                />
              </label>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.4 }}>
                Shows eye (green), lip/mouth (yellow-orange), and head (brown) tracking boxes plus
                live emotion, expression, and lie-cue telemetry in the camera widget. Disable to
                keep the camera preview clean while tracking continues locally in the background.
              </div>
            </div>
          )}
        </section>
          </>
        )}

        {/* System Diagnostics & Offline Weight Cache (Collapsible on trusted hosts; always expanded on restricted hosts) */}
        <section className="settings-section">
          {pipelineSettingsAllowed ? (
            <button
              type="button"
              className="settings-section-toggle"
              aria-expanded={expandedSections.diagnostics}
              aria-controls="settings-diagnostics-section-body"
              onClick={() => toggleSection('diagnostics')}
            >
              <span className="settings-section-toggle-title">
                {expandedSections.diagnostics ? (
                  <ChevronDown size={14} />
                ) : (
                  <ChevronRight size={14} />
                )}
                <span>System Diagnostics & Cache</span>
              </span>
              <span className="settings-section-toggle-meta">
                {diagnostics
                  ? diagnostics.webgpuSupported
                    ? 'WebGPU'
                    : 'No WebGPU'
                  : 'Checking'}
                {' · '}
                {expandedSections.diagnostics ? 'Hide' : 'Show'}
              </span>
            </button>
          ) : (
            <h4>System Diagnostics & Cache</h4>
          )}

          {(!pipelineSettingsAllowed || expandedSections.diagnostics) && (
            <div id="settings-diagnostics-section-body" className="settings-section-body">
              {diagnostics && (
                <div className="diag-grid">
                  <div className="diag-cell">
                    <span>WebGPU / WebLLM</span>
                    <strong style={{ color: diagnostics.webllmSupported ? '#6ee7b7' : '#fda4af' }}>
                      {diagnostics.webgpuSupported ? diagnostics.webgpuAdapterName : 'Not Supported'}
                    </strong>
                  </div>
                  <div className="diag-cell">
                    <span>WebGL Avatar Renderer</span>
                    <strong style={{ color: diagnostics.webglSupported ? '#6ee7b7' : '#fda4af' }}>
                      {diagnostics.webglSupported ? diagnostics.webglRendererName : 'Not Supported'}
                    </strong>
                  </div>
                  <div className="diag-cell" style={{ gridColumn: '1 / -1' }}>
                    <span>COOP / COEP Isolation</span>
                    <strong
                      style={{ color: diagnostics.crossOriginIsolated ? '#6ee7b7' : '#fde68a' }}
                    >
                      {diagnostics.crossOriginIsolated
                        ? 'Active (SharedArrayBuffer)'
                        : 'Single-Threaded WASM'}
                    </strong>
                  </div>
                  <div className="diag-cell" style={{ gridColumn: '1 / -1' }}>
                    <span>Offline Weight Cache</span>
                    <strong>
                      {cacheSummary
                        ? `${formatBytes(cacheSummary.usageBytes)} stored${
                            cacheSummary.quotaBytes > 0
                              ? ` of ${formatBytes(cacheSummary.quotaBytes)}`
                              : ''
                          }`
                        : 'Inspecting...'}
                    </strong>
                  </div>
                </div>
              )}

              {diagnostics && diagnostics.warnings.length > 0 && (
                <div
                  style={{
                    padding: '9px 11px',
                    borderRadius: '10px',
                    background: 'rgba(251, 191, 36, 0.1)',
                    border: '1px solid rgba(251, 191, 36, 0.3)',
                    color: '#fde68a',
                    fontSize: '11.5px',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '5px',
                  }}
                >
                  {diagnostics.warnings.map((w) => (
                    <div key={w} style={{ display: 'flex', gap: '6px', alignItems: 'flex-start' }}>
                      <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: '2px' }} />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}

              <button
                type="button"
                className="glass-button"
                onClick={onClearCaches}
                style={{ color: '#fda4af', borderColor: 'rgba(251, 113, 133, 0.35)' }}
              >
                <Trash2 size={14} />
                <span>Clear Cached Model Weights</span>
              </button>

              <div
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  fontSize: '11.5px',
                  color: 'var(--text-muted)',
                }}
              >
                <ShieldCheck size={13} color="#6ee7b7" />
                <span>100% local on your machine (zero external cloud APIs)</span>
              </div>
            </div>
          )}
        </section>
      </div>
    </aside>
  );
};
