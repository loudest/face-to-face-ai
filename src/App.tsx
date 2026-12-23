import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  DEFAULT_SETTINGS,
  LLM_MODELS,
  MLX_AUDIO_PRESETS,
  PERSONA_PRESETS,
  getDefaultMlxModelForPersona,
  getDefaultMlxVoiceForPersona,
  getDefaultSystemPromptForPersona,
  getDefaultTempoForPersona,
  getMlxPresetByModel,
  getPersonaById,
  normalizePersonaId,
} from './config/personas';
import {
  getDefaultZonosVoiceDesignForPersona,
  normalizeZonosVoiceDesign,
} from './config/zonos3Controls';
import type {
  CacheStorageSummary,
  HardwareDiagnosticsReport,
  PipelineSettings,
  VisualPresenceData,
} from './core/types';
import {
  ConversationOrchestrator,
  type OrchestratorSnapshot,
} from './core/Orchestrator';
import {
  evaluateMobileCompatibility,
  runHardwareDiagnostics,
} from './core/HardwareDiagnostics';
import {
  clearAllModelCaches,
  inspectModelCaches,
} from './core/CacheInspector';
import { preloadPageAssets } from './core/AssetPreloader';
import {
  getMobileSafeSettingsPatch,
  isConstrainedMobileBrowser,
  isIOSDevice,
  isLocalWhisperDisabled,
  isMacOSDevice,
  isSileroVadDisabled,
  normalizeVoiceInputModeForPlatform,
} from './core/PlatformProfile';
import {
  getHostFeatureFlags,
  getRestrictedHostCoreSettingsPatch,
  normalizeRestrictedHostInputMode,
} from './core/FeatureFlags';
import {
  clearStoredMemories,
  listStoredMemories,
} from './agent/skills/builtinSkills';
import { AvatarController } from './avatar/AvatarController';
import { MediaPipePresenceProvider } from './providers/vision/MediaPipePresenceProvider';
import { reconcileWebLLMSettingsForPlatform } from './providers/llm/WebLLMProvider';
import { AvatarStage } from './components/AvatarStage';
import { AvatarSelectorScreen } from './components/AvatarSelectorScreen';
import { TopHudBar } from './components/TopHudBar';
import { CallControlBar } from './components/CallControlBar';
import { TranscriptDrawer } from './components/TranscriptDrawer';
import { SettingsDrawer } from './components/SettingsDrawer';

const SETTINGS_STORAGE_KEY = 'face-to-face-persona-settings-v1';
const MLX_ORPHEUS_MIGRATION_KEY = 'face-to-face-mlx-default-v2';
const STT_WEBGPU_MIGRATION_KEY = 'face-to-face-stt-webgpu-v1';
const PERSONA_VOICE_TEMPO_MIGRATION_KEY = 'face-to-face-persona-voice-tempo-v1';
const MARK_PROMPT_MIGRATION_KEY = 'face-to-face-mark-prompt-v3';
const SARAH_PROMPT_MIGRATION_KEY = 'face-to-face-sarah-prompt-v1';
const ANNA_PROMPT_MIGRATION_KEY = 'face-to-face-anna-prompt-v3';
const WHISPER_BASE_TARA_MIGRATION_KEY = 'face-to-face-whisper-base-v1';
const SARAH_TEMPO_1X_MIGRATION_KEY = 'face-to-face-sarah-tempo-1x-v1';
const SARAH_ZONOS3_MIGRATION_KEY = 'face-to-face-sarah-zonos3-v1';
const MARK_ZONOS3_MIGRATION_KEY = 'face-to-face-mark-zonos3-v3';
const ANNA_ZONOS3_MIGRATION_KEY = 'face-to-face-anna-zonos3-v1';
const SARAH_ZONOS_VOICE_DESIGN_MIGRATION_KEY = 'face-to-face-sarah-zonos-design-v1';
const MARK_ZONOS_VOICE_DESIGN_MIGRATION_KEY = 'face-to-face-mark-zonos-design-v6';
const ANNA_ZONOS_VOICE_DESIGN_MIGRATION_KEY = 'face-to-face-anna-zonos-design-v6';
const WEBLLM_GEMMA4_DEFAULT_MIGRATION_KEY = 'face-to-face-webllm-gemma4-e2b-fp16-v1';
const WEBLLM_LLAMA32_1B_DEFAULT_MIGRATION_KEY = 'face-to-face-webllm-llama32-1b-v1';
const MOBILE_SAFE_PROFILE_MIGRATION_KEY = 'face-to-face-mobile-safe-profile-v1';
const MOBILE_SAFE_TTS_MIGRATION_KEY = 'face-to-face-mobile-safe-tts-v1';
const MOBILE_ZONOS3_DEFAULT_MIGRATION_KEY = 'face-to-face-mobile-zonos3-default-v2';
const MACOS_WHISPER_DEFAULT_MIGRATION_KEY = 'face-to-face-macos-whisper-default-v1';
const IOS_WEBSPEECH_NOVAD_MIGRATION_KEY = 'face-to-face-ios-webspeech-novad-v1';

function loadPersistedSettings(): PipelineSettings {
  const isMobile = isConstrainedMobileBrowser();
  const isIos = isIOSDevice();
  const isMac = isMacOSDevice();
  const hostFlags = getHostFeatureFlags();
  const restrictedPatch = !hostFlags.pipelineSettings ? getRestrictedHostCoreSettingsPatch() : null;
  const baseDefaults: PipelineSettings = {
    ...DEFAULT_SETTINGS,
    ...(isMobile ? getMobileSafeSettingsPatch() : {}),
    ...(restrictedPatch ?? {}),
  };

  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) {
      if (isMobile) {
        try {
          localStorage.setItem(MOBILE_SAFE_PROFILE_MIGRATION_KEY, '1');
          localStorage.setItem(MOBILE_SAFE_TTS_MIGRATION_KEY, '1');
          localStorage.setItem(MOBILE_ZONOS3_DEFAULT_MIGRATION_KEY, '1');
          if (isIos) {
            localStorage.setItem(IOS_WEBSPEECH_NOVAD_MIGRATION_KEY, '1');
          }
        } catch {
          // Ignore storage quota errors
        }
      }
      if (isMac) {
        try {
          localStorage.setItem(MACOS_WHISPER_DEFAULT_MIGRATION_KEY, '1');
        } catch {
          // Ignore storage quota errors
        }
      }
      return baseDefaults;
    }
    const rawParsed: unknown = JSON.parse(raw);
    if (!rawParsed || typeof rawParsed !== 'object' || Array.isArray(rawParsed)) {
      return baseDefaults;
    }
    const parsedRecord: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(rawParsed as Record<string, unknown>)) {
      if (k === '__proto__' || k === 'constructor' || k === 'prototype') continue;
      parsedRecord[k] = v;
    }
    const parsed = parsedRecord as Partial<PipelineSettings> & { ttsEngine?: string };
    const needsMobileSafeMigration =
      isMobile && !localStorage.getItem(MOBILE_SAFE_PROFILE_MIGRATION_KEY);
    const needsMobileSafeTtsMigration =
      isMobile && !localStorage.getItem(MOBILE_SAFE_TTS_MIGRATION_KEY);
    const needsMobileZonos3DefaultMigration =
      isMobile && !localStorage.getItem(MOBILE_ZONOS3_DEFAULT_MIGRATION_KEY);
    const needsMacOsWhisperDefaultMigration =
      isMac && !localStorage.getItem(MACOS_WHISPER_DEFAULT_MIGRATION_KEY);
    const needsIosWebSpeechNoVadMigration =
      isIos && !localStorage.getItem(IOS_WEBSPEECH_NOVAD_MIGRATION_KEY);
    const isSupportedTtsEngine =
      parsed.ttsEngine === 'zonos-webgpu' || parsed.ttsEngine === 'webspeech';
    const migratedFromLegacyEngine =
      typeof parsed.ttsEngine === 'string' && !isSupportedTtsEngine;
    const needsOrpheusDefaultMigration = !localStorage.getItem(MLX_ORPHEUS_MIGRATION_KEY);
    const needsSttWebGpuMigration = !localStorage.getItem(STT_WEBGPU_MIGRATION_KEY);
    const needsPersonaVoiceTempoMigration = !localStorage.getItem(
      PERSONA_VOICE_TEMPO_MIGRATION_KEY,
    );
    const needsMarkPromptMigration = !localStorage.getItem(MARK_PROMPT_MIGRATION_KEY);
    const needsSarahPromptMigration = !localStorage.getItem(SARAH_PROMPT_MIGRATION_KEY);
    const needsAnnaPromptMigration = !localStorage.getItem(ANNA_PROMPT_MIGRATION_KEY);
    const needsWhisperBaseTaraMigration = !localStorage.getItem(WHISPER_BASE_TARA_MIGRATION_KEY);
    const needsSarahTempo1xMigration = !localStorage.getItem(SARAH_TEMPO_1X_MIGRATION_KEY);
    const needsSarahZonos3Migration = !localStorage.getItem(SARAH_ZONOS3_MIGRATION_KEY);
    const needsMarkZonos3Migration = !localStorage.getItem(MARK_ZONOS3_MIGRATION_KEY);
    const needsAnnaZonos3Migration = !localStorage.getItem(ANNA_ZONOS3_MIGRATION_KEY);
    const needsSarahZonosDesignMigration = !localStorage.getItem(
      SARAH_ZONOS_VOICE_DESIGN_MIGRATION_KEY,
    );
    const needsMarkZonosDesignMigration = !localStorage.getItem(
      MARK_ZONOS_VOICE_DESIGN_MIGRATION_KEY,
    );
    const needsAnnaZonosDesignMigration = !localStorage.getItem(
      ANNA_ZONOS_VOICE_DESIGN_MIGRATION_KEY,
    );
    const needsWebLlmGemma4Migration = !localStorage.getItem(
      WEBLLM_GEMMA4_DEFAULT_MIGRATION_KEY,
    );
    const needsWebLlmLlama32Migration = !localStorage.getItem(
      WEBLLM_LLAMA32_1B_DEFAULT_MIGRATION_KEY,
    );
    const activePersonaId =
      typeof parsed.activePersonaId === 'string' && parsed.activePersonaId.trim()
        ? normalizePersonaId(parsed.activePersonaId.trim())
        : DEFAULT_SETTINGS.activePersonaId;

    if (needsOrpheusDefaultMigration) {
      try {
        localStorage.setItem(MLX_ORPHEUS_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsSttWebGpuMigration) {
      try {
        localStorage.setItem(STT_WEBGPU_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsPersonaVoiceTempoMigration) {
      try {
        localStorage.setItem(PERSONA_VOICE_TEMPO_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsMarkPromptMigration) {
      try {
        localStorage.setItem(MARK_PROMPT_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsSarahPromptMigration) {
      try {
        localStorage.setItem(SARAH_PROMPT_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsAnnaPromptMigration) {
      try {
        localStorage.setItem(ANNA_PROMPT_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsWhisperBaseTaraMigration) {
      try {
        localStorage.setItem(WHISPER_BASE_TARA_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsSarahTempo1xMigration) {
      try {
        localStorage.setItem(SARAH_TEMPO_1X_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsSarahZonos3Migration) {
      try {
        localStorage.setItem(SARAH_ZONOS3_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsMarkZonos3Migration) {
      try {
        localStorage.setItem(MARK_ZONOS3_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsAnnaZonos3Migration) {
      try {
        localStorage.setItem(ANNA_ZONOS3_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsSarahZonosDesignMigration) {
      try {
        localStorage.setItem(SARAH_ZONOS_VOICE_DESIGN_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsMarkZonosDesignMigration) {
      try {
        localStorage.setItem(MARK_ZONOS_VOICE_DESIGN_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsAnnaZonosDesignMigration) {
      try {
        localStorage.setItem(ANNA_ZONOS_VOICE_DESIGN_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsWebLlmGemma4Migration) {
      try {
        localStorage.setItem(WEBLLM_GEMMA4_DEFAULT_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsWebLlmLlama32Migration) {
      try {
        localStorage.setItem(WEBLLM_LLAMA32_1B_DEFAULT_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsMobileSafeMigration) {
      try {
        localStorage.setItem(MOBILE_SAFE_PROFILE_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsMobileSafeTtsMigration) {
      try {
        localStorage.setItem(MOBILE_SAFE_TTS_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsMobileZonos3DefaultMigration) {
      try {
        localStorage.setItem(MOBILE_ZONOS3_DEFAULT_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsMacOsWhisperDefaultMigration) {
      try {
        localStorage.setItem(MACOS_WHISPER_DEFAULT_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }
    if (needsIosWebSpeechNoVadMigration) {
      try {
        localStorage.setItem(IOS_WEBSPEECH_NOVAD_MIGRATION_KEY, '1');
      } catch {
        // Ignore storage quota errors
      }
    }

    const allowedMlxModels = new Set(MLX_AUDIO_PRESETS.map((p) => p.model));
    const hasDisallowedMlxModel =
      typeof parsed.mlxAudioModel !== 'string' || !allowedMlxModels.has(parsed.mlxAudioModel.trim());

    const mlxAudioModel =
      migratedFromLegacyEngine ||
      needsOrpheusDefaultMigration ||
      (needsSarahZonos3Migration && activePersonaId === 'sarah') ||
      (needsMarkZonos3Migration && activePersonaId === 'mark') ||
      (needsAnnaZonos3Migration && activePersonaId === 'anna') ||
      hasDisallowedMlxModel
        ? getDefaultMlxModelForPersona(activePersonaId)
        : parsed.mlxAudioModel!.trim();

    const activePreset = getMlxPresetByModel(mlxAudioModel);
    const allowedVoices = activePreset.voices;
    const hasDisallowedVoice =
      typeof parsed.mlxAudioVoice !== 'string' || !allowedVoices.includes(parsed.mlxAudioVoice.trim());

    const mlxAudioVoice =
      migratedFromLegacyEngine ||
      needsOrpheusDefaultMigration ||
      needsPersonaVoiceTempoMigration ||
      (needsWhisperBaseTaraMigration && activePersonaId === 'sarah') ||
      (needsSarahZonos3Migration && activePersonaId === 'sarah') ||
      (needsMarkZonos3Migration && activePersonaId === 'mark') ||
      (needsAnnaZonos3Migration && activePersonaId === 'anna') ||
      hasDisallowedMlxModel ||
      hasDisallowedVoice
        ? getDefaultMlxVoiceForPersona(activePersonaId, mlxAudioModel)
        : parsed.mlxAudioVoice!.trim();

    const mlxAudioInstruct =
      typeof parsed.mlxAudioInstruct === 'string' ? parsed.mlxAudioInstruct : '';

    const ttsSpeed =
      needsPersonaVoiceTempoMigration ||
      (needsSarahTempo1xMigration && activePersonaId === 'sarah') ||
      (needsSarahZonos3Migration && activePersonaId === 'sarah') ||
      (needsMarkZonos3Migration && activePersonaId === 'mark') ||
      (needsAnnaZonos3Migration && activePersonaId === 'anna') ||
      typeof parsed.ttsSpeed !== 'number'
        ? getDefaultTempoForPersona(activePersonaId)
        : parsed.ttsSpeed;

    const systemPrompt =
      (needsMarkPromptMigration && activePersonaId === 'mark') ||
      (needsSarahPromptMigration && activePersonaId === 'sarah') ||
      (needsAnnaPromptMigration && activePersonaId === 'anna') ||
      typeof parsed.systemPrompt !== 'string' ||
      !parsed.systemPrompt.trim()
        ? getDefaultSystemPromptForPersona(activePersonaId)
        : parsed.systemPrompt;

    const zonosDesignByPersona: PipelineSettings['zonosDesignByPersona'] = {};
    if (parsed.zonosDesignByPersona && typeof parsed.zonosDesignByPersona === 'object') {
      for (const [pid, rawDesign] of Object.entries(parsed.zonosDesignByPersona)) {
        zonosDesignByPersona[normalizePersonaId(pid)] = normalizeZonosVoiceDesign(rawDesign);
      }
    }
    if (needsSarahZonosDesignMigration || !zonosDesignByPersona.sarah) {
      zonosDesignByPersona.sarah = getDefaultZonosVoiceDesignForPersona('sarah');
    }
    if (needsMarkZonosDesignMigration || !zonosDesignByPersona.mark) {
      zonosDesignByPersona.mark = getDefaultZonosVoiceDesignForPersona('mark');
    }
    if (needsAnnaZonosDesignMigration || !zonosDesignByPersona.anna) {
      zonosDesignByPersona.anna = getDefaultZonosVoiceDesignForPersona('anna');
    }
    if (!zonosDesignByPersona.kiara) {
      zonosDesignByPersona.kiara = getDefaultZonosVoiceDesignForPersona('kiara');
    }

    const allowedLlmModels = new Set<string>(LLM_MODELS.map((m) => m.id));
    const rawLlmModelId =
      !hostFlags.pipelineSettings ||
      needsMobileSafeMigration ||
      needsWebLlmGemma4Migration ||
      needsWebLlmLlama32Migration ||
      typeof parsed.llmModelId !== 'string' ||
      !allowedLlmModels.has(parsed.llmModelId)
        ? baseDefaults.llmModelId
        : (parsed.llmModelId as PipelineSettings['llmModelId']);

    const reconciledWebLlm = reconcileWebLLMSettingsForPlatform(
      LLM_MODELS,
      {
        llmModelId: rawLlmModelId,
        customGemma4Model: {
          enabled: Boolean(parsed.customGemma4Model?.enabled),
          modelUrl:
            typeof parsed.customGemma4Model?.modelUrl === 'string'
              ? parsed.customGemma4Model.modelUrl
              : '',
          modelLibUrl:
            typeof parsed.customGemma4Model?.modelLibUrl === 'string'
              ? parsed.customGemma4Model.modelLibUrl
              : '',
        },
      },
      {
        isIOS: isIos,
        abliteratedFeatureAllowed: hostFlags.abliteratedModels,
      },
    );

    if (restrictedPatch) {
      const restrictedMlxModel = getDefaultMlxModelForPersona(activePersonaId);
      const restrictedMlxVoice = getDefaultMlxVoiceForPersona(activePersonaId, restrictedMlxModel);
      return {
        ...baseDefaults,
        ...restrictedPatch,
        llmModelId: reconciledWebLlm.llmModelId,
        customGemma4Model: reconciledWebLlm.customGemma4Model,
        activePersonaId,
        systemPrompt: getDefaultSystemPromptForPersona(activePersonaId),
        ttsSpeed: getDefaultTempoForPersona(activePersonaId),
        mlxAudioBaseUrl: '',
        mlxAudioModel: restrictedMlxModel,
        mlxAudioVoice: restrictedMlxVoice,
        mlxAudioInstruct: '',
        zonosDesignByPersona: {
          sarah: getDefaultZonosVoiceDesignForPersona('sarah'),
          mark: getDefaultZonosVoiceDesignForPersona('mark'),
          anna: getDefaultZonosVoiceDesignForPersona('anna'),
          kiara: getDefaultZonosVoiceDesignForPersona('kiara'),
        },
        studioAudioMastering: DEFAULT_SETTINGS.studioAudioMastering,
        iosAudioOutputRoute:
          parsed.iosAudioOutputRoute === 'earpiece' ? 'earpiece' : 'speaker',
        inputMode: normalizeRestrictedHostInputMode(parsed.inputMode),
        bargeInEnabled: restrictedPatch.bargeInEnabled,
        webcamPresenceEnabled: false,
        webcamDebugOverlay: false,
        webcamEmotionTrackingEnabled: true,
        webcamLieDetectionEnabled: true,
        guardrails: { ...DEFAULT_SETTINGS.guardrails },
      };
    }

    return {
      ...baseDefaults,
      ...parsed,
      llmEngine:
        !hostFlags.localLlmEndpoints ||
        needsWebLlmGemma4Migration ||
        needsWebLlmLlama32Migration
          ? 'webllm'
          : (parsed.llmEngine ?? baseDefaults.llmEngine),
      llmModelId: reconciledWebLlm.llmModelId,
      customGemma4Model: reconciledWebLlm.customGemma4Model,
      activePersonaId,
      systemPrompt,
      ttsSpeed: Number.isFinite(ttsSpeed) ? Math.min(1.4, Math.max(0.65, ttsSpeed)) : baseDefaults.ttsSpeed,
      vadPositiveThreshold:
        typeof parsed.vadPositiveThreshold === 'number' && Number.isFinite(parsed.vadPositiveThreshold)
          ? Math.min(0.99, Math.max(0.1, parsed.vadPositiveThreshold))
          : baseDefaults.vadPositiveThreshold,
      vadRedemptionMs:
        typeof parsed.vadRedemptionMs === 'number' && Number.isFinite(parsed.vadRedemptionMs)
          ? Math.round(Math.min(3000, Math.max(100, parsed.vadRedemptionMs)))
          : baseDefaults.vadRedemptionMs,
      sttEngine: isLocalWhisperDisabled()
        ? 'webspeech'
        : needsSttWebGpuMigration || needsMacOsWhisperDefaultMigration
          ? 'whisper'
          : (parsed.sttEngine ?? baseDefaults.sttEngine),
      whisperModelId:
        needsMobileSafeMigration || needsSttWebGpuMigration || needsWhisperBaseTaraMigration
          ? baseDefaults.whisperModelId
          : (parsed.whisperModelId ?? baseDefaults.whisperModelId),
      sttDevice:
        needsMobileSafeMigration || needsSttWebGpuMigration
          ? baseDefaults.sttDevice
          : (parsed.sttDevice ?? baseDefaults.sttDevice),
      ttsEngine:
        needsMobileSafeMigration ||
        needsMobileSafeTtsMigration ||
        needsMobileZonos3DefaultMigration ||
        !isSupportedTtsEngine
          ? baseDefaults.ttsEngine
          : (parsed.ttsEngine as PipelineSettings['ttsEngine']),
      mlxAudioBaseUrl: '',
      mlxAudioModel,
      mlxAudioVoice,
      mlxAudioInstruct,
      zonosDesignByPersona,
      iosAudioOutputRoute:
        parsed.iosAudioOutputRoute === 'earpiece' ? 'earpiece' : 'speaker',
      inputMode: normalizeVoiceInputModeForPlatform(
        needsIosWebSpeechNoVadMigration
          ? baseDefaults.inputMode
          : (parsed.inputMode ?? baseDefaults.inputMode),
      ),
      bargeInEnabled: isSileroVadDisabled()
        ? false
        : typeof parsed.bargeInEnabled === 'boolean'
          ? parsed.bargeInEnabled
          : baseDefaults.bargeInEnabled,
      // Camera streams do not survive page reloads; always start disabled until toggled on
      webcamPresenceEnabled: false,
      webcamDebugOverlay:
        typeof parsed.webcamDebugOverlay === 'boolean'
          ? parsed.webcamDebugOverlay
          : baseDefaults.webcamDebugOverlay,
      webcamEmotionTrackingEnabled:
        typeof parsed.webcamEmotionTrackingEnabled === 'boolean'
          ? parsed.webcamEmotionTrackingEnabled
          : baseDefaults.webcamEmotionTrackingEnabled,
      webcamLieDetectionEnabled:
        typeof parsed.webcamLieDetectionEnabled === 'boolean'
          ? parsed.webcamLieDetectionEnabled
          : baseDefaults.webcamLieDetectionEnabled,
      guardrails: {
        ...DEFAULT_SETTINGS.guardrails,
        ...(parsed.guardrails && typeof parsed.guardrails === 'object' ? parsed.guardrails : {}),
        enabledSkillIds:
          Array.isArray(parsed.guardrails?.enabledSkillIds)
            ? parsed.guardrails.enabledSkillIds
            : DEFAULT_SETTINGS.guardrails.enabledSkillIds,
      },
    };
  } catch {
    return baseDefaults;
  }
}

export const App: React.FC = () => {
  const [settings, setSettings] = useState<PipelineSettings>(loadPersistedSettings);
  const [viewMode, setViewMode] = useState<'lobby' | 'call'>('lobby');
  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [isStartingCall, setIsStartingCall] = useState(false);
  const [pttPressed, setPttPressed] = useState(false);
  const [fps, setFps] = useState(60);
  const [dismissedError, setDismissedError] = useState<string | null>(null);
  const callSessionIdRef = useRef(0);

  const [diagnostics, setDiagnostics] = useState<HardwareDiagnosticsReport | null>(null);
  const [cacheSummary, setCacheSummary] = useState<CacheStorageSummary | null>(null);
  const [visualPresence, setVisualPresence] = useState<VisualPresenceData | null>(null);

  const orchestratorRef = useRef<ConversationOrchestrator | null>(null);
  const existingOrchestrator: unknown = orchestratorRef.current;
  if (!(existingOrchestrator instanceof ConversationOrchestrator)) {
    if (
      existingOrchestrator &&
      typeof (existingOrchestrator as { dispose?: () => Promise<void> }).dispose === 'function'
    ) {
      void (existingOrchestrator as { dispose: () => Promise<void> }).dispose();
    }
    orchestratorRef.current = new ConversationOrchestrator(settings);
  }

  const avatarRef = useRef<AvatarController | null>(null);
  if (!avatarRef.current) {
    avatarRef.current = new AvatarController();
  }

  const visionRef = useRef<MediaPipePresenceProvider | null>(null);
  if (!visionRef.current) {
    visionRef.current = new MediaPipePresenceProvider();
  }

  const webcamVideoRef = useRef<HTMLVideoElement | null>(null);

  const [snapshot, setSnapshot] = useState<OrchestratorSnapshot>(() =>
    orchestratorRef.current!.getSnapshot(),
  );

  const activePersona = useMemo(
    () => getPersonaById(settings.activePersonaId),
    [settings.activePersonaId],
  );

  const refreshCaches = useCallback(async () => {
    const summary = await inspectModelCaches();
    setCacheSummary(summary);
  }, []);

  // Subscribe to orchestrator snapshots & run initial hardware/cache probes
  useEffect(() => {
    const orch = orchestratorRef.current!;
    const unsubscribe = orch.subscribe((nextSnap) => {
      setSnapshot(nextSnap);
      if (nextSnap.lastError) {
        setDismissedError(null);
      }
    });

    void runHardwareDiagnostics().then(setDiagnostics);
    void refreshCaches();

    const fpsTimer = window.setInterval(() => {
      if (avatarRef.current) {
        setFps(avatarRef.current.getFps());
      }
    }, 600);

    return () => {
      unsubscribe();
      window.clearInterval(fpsTimer);
    };
  }, [refreshCaches]);

  // Clean shutdown when the browser tab closes (avoids React StrictMode double-mount disposal)
  useEffect(() => {
    const onBeforeUnload = () => {
      void visionRef.current?.dispose();
      avatarRef.current?.unmount();
      void orchestratorRef.current?.dispose();
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => {
      window.removeEventListener('beforeunload', onBeforeUnload);
      visionRef.current?.stop();
    };
  }, []);

  // Persist settings locally
  useEffect(() => {
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // Ignore storage quota errors
    }
  }, [settings]);

  const activePersonaIdRef = useRef(settings.activePersonaId);
  activePersonaIdRef.current = settings.activePersonaId;

  // Mount Three.js canvas host & attach AvatarController to Orchestrator
  const handleMountCanvas = useCallback(
    (container: HTMLDivElement | null) => {
      const avatar = avatarRef.current!;
      const orch = orchestratorRef.current!;
      if (container) {
        avatar.mount(container);
        orch.attachAvatar(avatar);
        void avatar.applyPersona(activePersonaIdRef.current, null);
      } else {
        orch.attachAvatar(null);
        avatar.unmount();
      }
    },
    [],
  );

  // Spacebar shortcut for Push-to-Talk mode
  useEffect(() => {
    if (!snapshot.callActive || settings.inputMode !== 'ptt') return;

    const isEditable = (target: EventTarget | null) => {
      const el = target as HTMLElement | null;
      return (
        el?.tagName === 'INPUT' ||
        el?.tagName === 'TEXTAREA' ||
        el?.tagName === 'SELECT' ||
        Boolean(el?.isContentEditable)
      );
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Space' && !e.repeat && !isEditable(e.target)) {
        e.preventDefault();
        setPttPressed(true);
        orchestratorRef.current?.startPushToTalk();
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space' && !isEditable(e.target)) {
        e.preventDefault();
        setPttPressed(false);
        orchestratorRef.current?.stopPushToTalk();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [snapshot.callActive, settings.inputMode]);

  const handleInitializeModels = useCallback(
    async (overrideSettings?: PipelineSettings) => {
      // Unlock AudioContext synchronously during user click before async model loading
      orchestratorRef.current?.unlockAudio();
      const target = overrideSettings ?? settings;
      if (overrideSettings) {
        setSettings(overrideSettings);
      }
      try {
        await orchestratorRef.current!.bootstrapModels(target);
        await refreshCaches();
      } catch {
        // Error surfaced cleanly in Orchestrator snapshot
      }
    },
    [settings, refreshCaches],
  );

  const handleApplySettings = useCallback(
    async (next: PipelineSettings) => {
      const flags = getHostFeatureFlags();
      const normalized: PipelineSettings = {
        ...next,
        llmEngine: flags.localLlmEndpoints ? next.llmEngine : 'webllm',
        sttEngine: isLocalWhisperDisabled() ? 'webspeech' : next.sttEngine,
        inputMode: normalizeVoiceInputModeForPlatform(next.inputMode),
        bargeInEnabled: isSileroVadDisabled() ? false : next.bargeInEnabled,
        webcamDebugOverlay: flags.pipelineSettings ? next.webcamDebugOverlay : false,
      };
      setSettings(normalized);
      try {
        await orchestratorRef.current!.applySettings(normalized);
        await refreshCaches();
      } catch {
        // Error surfaced in snapshot
      }
    },
    [refreshCaches],
  );

  const handleReturnToLobby = useCallback(async () => {
    callSessionIdRef.current += 1;
    const orch = orchestratorRef.current!;
    if (settings.webcamPresenceEnabled) {
      await visionRef.current?.dispose();
      setVisualPresence(null);
      avatarRef.current?.updateVisualPresence(null);
      orch.updateVisualPresence(null);
      setSettings((prev) => ({ ...prev, webcamPresenceEnabled: false }));
    }
    await orch.endCall();
    setTranscriptOpen(false);
    setSettingsOpen(false);
    setIsStartingCall(false);
    setViewMode('lobby');
  }, [settings.webcamPresenceEnabled]);

  const handleSelectAvatarAndStartCall = useCallback(
    async (personaId: string) => {
      if (isStartingCall) return;
      const orch = orchestratorRef.current!;
      // Unlock Web Audio synchronously inside the avatar tap/click gesture BEFORE
      // async model bootstrapping (which can exceed browser user-activation timeouts).
      orch.unlockAudio();

      const normalizedId = normalizePersonaId(personaId);
      const nextModel = getDefaultMlxModelForPersona(normalizedId);
      const nextSettings: PipelineSettings = {
        ...settings,
        activePersonaId: normalizedId,
        mlxAudioModel: nextModel,
        mlxAudioVoice: getDefaultMlxVoiceForPersona(normalizedId, nextModel),
        ttsSpeed: getDefaultTempoForPersona(normalizedId),
        systemPrompt: getDefaultSystemPromptForPersona(normalizedId),
      };

      const sessionId = ++callSessionIdRef.current;
      setSettings(nextSettings);
      setSettingsOpen(false);
      setTranscriptOpen(false);
      setDismissedError(null);
      setViewMode('call');
      setIsStartingCall(true);

      try {
        await orch.switchPersona(normalizedId, { reloadModels: false });
        if (sessionId !== callSessionIdRef.current) return;
        await orch.bootstrapModels(nextSettings);
        if (sessionId !== callSessionIdRef.current) return;
        await refreshCaches();
        if (sessionId !== callSessionIdRef.current) return;
        await orch.startCall(true);
      } catch {
        // Error surfaced cleanly in Orchestrator snapshot
      } finally {
        if (sessionId === callSessionIdRef.current) {
          setIsStartingCall(false);
        }
      }
    },
    [isStartingCall, settings, refreshCaches],
  );

  const handleToggleCall = useCallback(async () => {
    const orch = orchestratorRef.current!;
    if (snapshot.callActive) {
      await handleReturnToLobby();
    } else {
      // Unlock Web Audio synchronously inside the Start Call click gesture BEFORE
      // async model bootstrapping (which can exceed browser user-activation timeouts).
      orch.unlockAudio();
      const sessionId = ++callSessionIdRef.current;
      setIsStartingCall(true);
      try {
        // Always load (when unloaded) or reload (when already ready) all local pipeline models on Start Call
        await orch.bootstrapModels(settings);
        if (sessionId !== callSessionIdRef.current) return;
        await refreshCaches();
        if (sessionId !== callSessionIdRef.current) return;
        await orch.startCall(true);
      } catch {
        // Error surfaced in snapshot
      } finally {
        if (sessionId === callSessionIdRef.current) {
          setIsStartingCall(false);
        }
      }
    }
  }, [snapshot.callActive, settings, refreshCaches, handleReturnToLobby]);

  const handleSendText = useCallback(
    async (text: string) => {
      const orch = orchestratorRef.current!;
      orch.unlockAudio();
      try {
        if (orch.getSnapshot().state === 'UNINITIALIZED') {
          await orch.bootstrapModels(settings);
          await refreshCaches();
        }
        await orch.sendTextTurn(text);
      } catch {
        // Error surfaced in snapshot
      }
    },
    [settings, refreshCaches],
  );

  const handleAuditionVoice = useCallback(async () => {
    const orch = orchestratorRef.current!;
    orch.unlockAudio();
    try {
      if (orch.getSnapshot().state === 'UNINITIALIZED') {
        await orch.bootstrapModels(settings);
        await refreshCaches();
      }
      await orch.auditionVoice();
    } catch {
      // Error surfaced in snapshot
    }
  }, [settings, refreshCaches]);

  const handleToggleMute = useCallback(() => {
    orchestratorRef.current?.setMuted(!snapshot.isMuted);
  }, [snapshot.isMuted]);

  const vadDisabledOnDevice = isSileroVadDisabled();
  const isIosDevice = useMemo(() => isIOSDevice(), []);
  const hostFlags = useMemo(() => getHostFeatureFlags(), []);

  const handleToggleAudioOutputRoute = useCallback(() => {
    const nextRoute: PipelineSettings['iosAudioOutputRoute'] =
      (settings.iosAudioOutputRoute ?? 'speaker') === 'speaker' ? 'earpiece' : 'speaker';
    orchestratorRef.current?.unlockAudio();
    setSettings((prev) => ({ ...prev, iosAudioOutputRoute: nextRoute }));
    void orchestratorRef.current?.setIosAudioOutputRoute(nextRoute);
  }, [settings.iosAudioOutputRoute]);

  const mobileCompatibility = useMemo(
    () =>
      diagnostics
        ? evaluateMobileCompatibility(diagnostics, undefined, {
            enforceOnDesktop: !hostFlags.pipelineSettings,
          })
        : null,
    [diagnostics, hostFlags.pipelineSettings],
  );
  const mobileUnsupported = Boolean(mobileCompatibility && !mobileCompatibility.supported);

  const handleToggleInputMode = useCallback(() => {
    if (vadDisabledOnDevice || settings.sttEngine === 'webspeech') {
      // Silero VAD is bypassed in Web Speech capture mode; cycle between Push-to-Talk, Live Web Speech Dictation, and Text Chat
      const nextMode: PipelineSettings['inputMode'] =
        settings.inputMode === 'ptt'
          ? 'webspeech-live'
          : settings.inputMode === 'webspeech-live'
            ? 'text'
            : 'ptt';
      if (nextMode === 'text') {
        setTranscriptOpen(true);
        setSettingsOpen(false);
      }
      void handleApplySettings({ ...settings, inputMode: nextMode });
      return;
    }
    const nextMode = settings.inputMode === 'vad' ? 'ptt' : 'vad';
    void handleApplySettings({ ...settings, inputMode: nextMode });
  }, [settings, vadDisabledOnDevice, handleApplySettings]);

  const handleToggleWebcam = useCallback(async () => {
    const vision = visionRef.current!;
    const avatar = avatarRef.current!;
    const orch = orchestratorRef.current!;

    if (settings.webcamPresenceEnabled) {
      vision.stop();
      setVisualPresence(null);
      avatar.updateVisualPresence(null);
      orch.updateVisualPresence(null);
      setSettings((prev) => ({ ...prev, webcamPresenceEnabled: false }));
      return;
    }

    const videoEl = webcamVideoRef.current;
    if (!videoEl) return;

    setSettings((prev) => ({ ...prev, webcamPresenceEnabled: true }));
    try {
      await vision.start(
        videoEl,
        (data) => {
          setVisualPresence(data);
          avatar.updateVisualPresence(data);
          orch.updateVisualPresence(data);
        },
        (progress) => orch.reportVisionProgress(progress),
      );
    } catch (err) {
      console.error('[Webcam] Failed to initialize eye/face tracking:', err);
      setSettings((prev) => ({ ...prev, webcamPresenceEnabled: false }));
      setVisualPresence(null);
      avatar.updateVisualPresence(null);
      orch.updateVisualPresence(null);
    }
  }, [settings.webcamPresenceEnabled]);

  const [memoryCount, setMemoryCount] = useState<number>(() => listStoredMemories().length);

  const handleClearCaches = useCallback(async () => {
    await clearAllModelCaches();
    await refreshCaches();
  }, [refreshCaches]);

  const handleClearMemories = useCallback(() => {
    clearStoredMemories();
    setMemoryCount(0);
  }, []);

  useEffect(() => {
    // Wait for preload hardware check on mobile; skip preloading assets when device lacks WebLLM or WebGL
    if (isConstrainedMobileBrowser() && (!diagnostics || mobileUnsupported)) {
      return;
    }
    const controller = new AbortController();
    void preloadPageAssets(settings.activePersonaId, { signal: controller.signal });
    return () => {
      controller.abort();
    };
  }, [settings.activePersonaId, diagnostics, mobileUnsupported]);

  useEffect(() => {
    setMemoryCount(listStoredMemories().length);
  }, [snapshot.transcript.length, settingsOpen]);

  const registeredSkills = useMemo(
    () => orchestratorRef.current?.getRegisteredSkills() ?? [],
    [],
  );

  const visibleError =
    snapshot.lastError && snapshot.lastError !== dismissedError
      ? snapshot.lastError
      : null;

  const isPreparingPipeline = snapshot.state === 'LOADING_MODELS' || isStartingCall;

  return (
    <main className="app-shell">
      {viewMode === 'lobby' ? (
        <AvatarSelectorScreen
          personas={PERSONA_PRESETS}
          disabled={mobileUnsupported || isStartingCall}
          settingsOpen={settingsOpen}
          onSelectAvatar={(id) => void handleSelectAvatarAndStartCall(id)}
          onToggleSettings={() => {
            setSettingsOpen((prev) => !prev);
            setTranscriptOpen(false);
          }}
        />
      ) : (
        <>
          <AvatarStage
            persona={activePersona}
            state={snapshot.state}
            isPreparingPipeline={isPreparingPipeline}
            includeVadInPrep={isStartingCall}
            modelProgress={snapshot.modelProgress}
            interimUserText={snapshot.interimUserText}
            audioBlocked={snapshot.audioBlocked}
            onUnlockAudio={() => orchestratorRef.current?.unlockAudio()}
            lastError={visibleError}
            onDismissError={() => setDismissedError(snapshot.lastError)}
            pendingApproval={snapshot.pendingApproval}
            onResolveApproval={(approvalId, approved) =>
              orchestratorRef.current?.resolvePendingToolApproval(approvalId, approved)
            }
            triggeredReminder={snapshot.triggeredReminder}
            onDismissReminder={() => orchestratorRef.current?.dismissTriggeredReminder()}
            onMountCanvas={handleMountCanvas}
            webcamEnabled={settings.webcamPresenceEnabled}
            webcamDebugOverlay={hostFlags.pipelineSettings && settings.webcamDebugOverlay}
            webcamEmotionTrackingEnabled={settings.webcamEmotionTrackingEnabled}
            webcamLieDetectionEnabled={settings.webcamLieDetectionEnabled}
            webcamVideoRef={webcamVideoRef}
            visualPresence={visualPresence}
          />

          <TopHudBar
            persona={activePersona}
            state={snapshot.state}
            isPreparingPipeline={isPreparingPipeline}
            emotion={snapshot.activeEmotion}
            transcriptOpen={transcriptOpen}
            onToggleTranscript={() => {
              setTranscriptOpen((prev) => !prev);
              setSettingsOpen(false);
            }}
            onBackToLobby={() => void handleReturnToLobby()}
          />

          <CallControlBar
            state={snapshot.state}
            isPreparingPipeline={isPreparingPipeline}
            callActive={snapshot.callActive}
            isMuted={snapshot.isMuted}
            micLevel={snapshot.micLevel}
            inputMode={settings.inputMode}
            vadDisabledOnDevice={vadDisabledOnDevice}
            webSpeechCaptureActive={vadDisabledOnDevice || settings.sttEngine === 'webspeech'}
            startCallDisabled={mobileUnsupported}
            showAudioOutputToggle={isIosDevice}
            audioOutputRoute={settings.iosAudioOutputRoute ?? 'speaker'}
            pttPressed={pttPressed}
            webcamEnabled={settings.webcamPresenceEnabled}
            settingsOpen={settingsOpen}
            telemetry={snapshot.telemetry}
            fps={fps}
            onToggleCall={handleToggleCall}
            onToggleMute={handleToggleMute}
            onToggleInputMode={handleToggleInputMode}
            onToggleAudioOutputRoute={handleToggleAudioOutputRoute}
            onPttDown={() => {
              orchestratorRef.current?.unlockAudio();
              setPttPressed(true);
              orchestratorRef.current?.startPushToTalk();
            }}
            onPttUp={() => {
              setPttPressed(false);
              orchestratorRef.current?.stopPushToTalk();
            }}
            onToggleWebcam={handleToggleWebcam}
            onToggleSettings={() => {
              setSettingsOpen((prev) => !prev);
              setTranscriptOpen(false);
            }}
          />

          <TranscriptDrawer
            open={transcriptOpen}
            persona={activePersona}
            state={snapshot.state}
            entries={snapshot.transcript}
            onSendText={(text) => void handleSendText(text)}
            onClear={() => orchestratorRef.current?.clearTranscript()}
            onClose={() => setTranscriptOpen(false)}
          />
        </>
      )}

      {mobileUnsupported && mobileCompatibility && (
        <section
          className="mobile-unsupported-overlay"
          role="alert"
          aria-live="assertive"
          aria-label="Device not supported"
        >
          <div className="mobile-unsupported-card">
            <div className="mobile-unsupported-eyebrow">COMPATIBILITY CHECK</div>
            <h2 className="mobile-unsupported-title">{mobileCompatibility.headline}</h2>
            <p className="mobile-unsupported-subtitle">
              Face to Face runs 100% locally in your browser and requires both WebLLM (WebGPU) and
              WebGL.
            </p>

            <div className="mobile-unsupported-checks">
              <div
                className={`mobile-compat-pill ${mobileCompatibility.webllmSupported ? 'ok' : 'err'}`}
              >
                <span>WebLLM (WebGPU)</span>
                <strong>{mobileCompatibility.webllmSupported ? 'Supported' : 'Not Supported'}</strong>
              </div>
              <div
                className={`mobile-compat-pill ${mobileCompatibility.webglSupported ? 'ok' : 'err'}`}
              >
                <span>WebGL (Avatar)</span>
                <strong>{mobileCompatibility.webglSupported ? 'Supported' : 'Not Supported'}</strong>
              </div>
            </div>

            <div className="mobile-unsupported-section">
              <h3>Why this device is not supported</h3>
              <ul>
                {mobileCompatibility.reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            </div>

            <div className="mobile-unsupported-section">
              <h3>How to run Face to Face</h3>
              <ul>
                {mobileCompatibility.recommendations.map((rec) => (
                  <li key={rec}>{rec}</li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}

      <SettingsDrawer
        open={settingsOpen}
        persona={activePersona}
        state={snapshot.state}
        settings={settings}
        modelProgress={snapshot.modelProgress}
        diagnostics={diagnostics}
        lastError={snapshot.lastError}
        cacheSummary={cacheSummary}
        skills={registeredSkills}
        savedMemoryCount={memoryCount}
        activeReminderCount={snapshot.activeReminders.length}
        onApplySettings={handleApplySettings}
        onInitializeModels={(next) => void handleInitializeModels(next)}
        onAuditionVoice={() => void handleAuditionVoice()}
        onClearMemories={handleClearMemories}
        onClearCaches={handleClearCaches}
        onClose={() => setSettingsOpen(false)}
      />
    </main>
  );
};
export default App;
