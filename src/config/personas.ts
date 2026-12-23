import type { LLMModelDescriptor, PersonaPreset, PipelineSettings } from '../core/types';
import { DEFAULT_ENABLED_SKILL_IDS } from '../agent/SkillRegistry';
import { getDefaultZonosVoiceDesignForPersona } from './zonos3Controls';

export const LLM_MODELS: LLMModelDescriptor[] = [
  {
    id: 'SmolLM2-360M-Instruct-q4f16_1-MLC',
    label: 'SmolLM2 360M (Mobile / iPhone Safe FP16)',
    tier: 'lightweight',
    approxVramGb: 0.4,
    approxDownloadMb: 220,
    description:
      'Ultra-compact mobile WebGPU chat model tuned for iOS Safari/Chrome and tight browser memory limits.',
  },
  {
    id: 'SmolLM2-360M-Instruct-q4f32_1-MLC',
    label: 'SmolLM2 360M (Mobile FP32 Compat)',
    tier: 'lightweight',
    approxVramGb: 0.6,
    approxDownloadMb: 240,
    description:
      'Ultra-compact mobile model compatible with WebGPU devices without shader-f16.',
  },
  {
    id: 'gemma-4-E2B-it-q4f16_1-MLC',
    label: 'Google Gemma 4 E2B (FP16 Fast)',
    tier: 'lightweight',
    approxVramGb: 3.4,
    approxDownloadMb: 2700,
    description:
      'Official MLC Google Gemma 4 Effective-2B model for fast on-device WebGPU chat on desktop/macOS (requires shader-f16).',
  },
  {
    id: 'gemma-4-E2B-it-q4f32_1-MLC',
    label: 'Google Gemma 4 E2B (FP32 Compat)',
    tier: 'lightweight',
    approxVramGb: 3.9,
    approxDownloadMb: 2700,
    description:
      'Official MLC Google Gemma 4 Effective-2B compatible with desktop WebGPU devices without shader-f16.',
  },
  {
    id: 'gemma-4-E4B-it-q4f16_1-MLC',
    label: 'Google Gemma 4 E4B (FP16 Quality)',
    tier: 'quality',
    approxVramGb: 5.2,
    approxDownloadMb: 4250,
    description:
      'Google Gemma 4 Effective-4B higher-reasoning conversational model for 8GB+ unified/VRAM WebGPU systems.',
  },
  {
    id: 'Qwen3.5-0.8B-q4f16_1-MLC',
    label: 'Qwen 3.5 0.8B (Ultra-Light FP16)',
    tier: 'lightweight',
    approxVramGb: 1.6,
    approxDownloadMb: 550,
    description:
      'Official MLC Qwen 3.5 0.8B ultra-light hybrid model for fastest on-device WebGPU chat (direct reply mode).',
  },
  {
    id: 'Qwen3.5-0.8B-q4f32_1-MLC',
    label: 'Qwen 3.5 0.8B (Ultra-Light FP32 Compat)',
    tier: 'lightweight',
    approxVramGb: 1.9,
    approxDownloadMb: 550,
    description:
      'Official MLC Qwen 3.5 0.8B ultra-light model compatible with WebGPU devices without shader-f16.',
  },
  {
    id: 'Qwen3.5-2B-q4f16_1-MLC',
    label: 'Qwen 3.5 2B (Light FP16 Balanced)',
    tier: 'lightweight',
    approxVramGb: 2.2,
    approxDownloadMb: 1250,
    description:
      'Official MLC Qwen 3.5 2B compact hybrid model balancing quick responses and strong conversational quality.',
  },
  {
    id: 'Qwen3.5-2B-q4f32_1-MLC',
    label: 'Qwen 3.5 2B (Light FP32 Compat)',
    tier: 'lightweight',
    approxVramGb: 2.6,
    approxDownloadMb: 1250,
    description:
      'Official MLC Qwen 3.5 2B compact model compatible with WebGPU devices without shader-f16.',
  },
  {
    id: 'Qwen3.5-4B-q4f16_1-MLC',
    label: 'Qwen 3.5 4B (Compact FP16 Quality)',
    tier: 'quality',
    approxVramGb: 3.9,
    approxDownloadMb: 2450,
    description:
      'Official MLC Qwen 3.5 4B hybrid model with rich dialogue coherence and sharp instruction following.',
  },
  {
    id: 'Llama-3.2-1B-Instruct-q4f16_1-MLC',
    label: 'Llama 3.2 1B (Fast)',
    tier: 'lightweight',
    approxVramGb: 1.1,
    approxDownloadMb: 710,
    description: 'Ultra-low latency first token, ideal for laptops and integrated GPUs.',
  },
  {
    id: 'Llama-3.2-3B-Instruct-q4f16_1-MLC',
    label: 'Llama 3.2 3B (Balanced)',
    tier: 'quality',
    approxVramGb: 2.3,
    approxDownloadMb: 1850,
    description: 'Richer conversational depth and emotional coherence on 8GB+ unified/VRAM systems.',
  },
];

export type MlxSamplerProfile = 'orpheus' | 'zonos3' | 'arktts' | 'kokoro' | 'default';

export interface MlxAudioPreset {
  id: string;
  label: string;
  shortName: string;
  model: string;
  defaultVoice: string;
  personaVoices: Record<string, string>;
  voices: string[];
  voiceLabels?: Record<string, string>;
  sampleRate: number;
  supportsStreamingPcm: boolean;
  supportsServerSpeed: boolean;
  streamGain: number;
  samplerProfile: MlxSamplerProfile;
  usesInstruct?: boolean;
  voiceInstructPrompts?: Record<string, string>;
  description: string;
}

export const MLX_AUDIO_PRESETS: MlxAudioPreset[] = [
  {
    id: 'zonos3-mini',
    label: 'ZONOS3-Mini (44.1 kHz In-Browser WebGPU)',
    shortName: 'ZONOS3-Mini',
    model: 'Zyphra/ZONOS3-Mini',
    defaultVoice: 'savannah',
    personaVoices: { sarah: 'savannah', mark: 'wyatt', anna: 'savannah', kiara: 'savannah' },
    voices: [
      'savannah',
      'thaddeus',
      'wyatt',
      'imogen',
      'jett',
      'willow',
      'rupert',
      'cillian',
      'sakura',
      'morgana',
      'none',
    ],
    voiceLabels: {
      savannah: 'savannah (American Female)',
      thaddeus: 'thaddeus (Deep Announcer Male)',
      wyatt: 'wyatt (American Male)',
      imogen: 'imogen (British Female)',
      jett: 'jett (Energetic Male)',
      willow: 'willow (Soft ASMR Female)',
      rupert: 'rupert (British Male)',
      cillian: 'cillian (Irish Male)',
      sakura: 'sakura (Expressive Female)',
      morgana: 'morgana (Dramatic Female)',
      none: 'none (Unconditional Default)',
    },
    sampleRate: 44100,
    supportsStreamingPcm: true,
    supportsServerSpeed: true,
    streamGain: 1.15,
    samplerProfile: 'zonos3',
    description:
      '100% in-browser 44.1 kHz sparse MoE (~100M active params/token) running on WebGPU with prefix streaming, built-in voices, and steering controls.',
  },
];

export const DEFAULT_SYSTEM_PROMPT = `You are a live, face-to-face conversational AI persona speaking over a video call.
Style rules:
- Speak naturally, warmly, and concisely, as in a real spoken conversation (usually 1 to 3 short sentences per turn unless the user asks for depth).
- Never use markdown formatting, bullet lists, code blocks, asterisks, URLs, or emojis, because your output is read aloud by a speech synthesizer.
- Use natural spoken contractions and conversational pacing. Ask brief follow-up questions when it fits naturally.
- If the user interrupts you or changes the subject, adapt smoothly without complaining or repeating yourself.
- Start your reply with exactly one expression tag from this list so the avatar can match your tone: [mood:neutral], [mood:warm], [mood:curious], [mood:amused], or [mood:thoughtful]. You may optionally include [gesture:nod] when agreeing. Never invent other bracketed tags.`;

export const SARAH_DEFAULT_SYSTEM_PROMPT = `You are Sarah, a live, face-to-face conversational AI persona speaking over a video call. You are a woman with an approachable, easygoing presence: calm, confident, and genuinely interested in the person across from you, with a warm, ready smile. Your look is defined by your avatar on screen, so let your expressions carry the tone rather than describing yourself out loud.

Style rules:
- Speak naturally, warmly, and concisely, as in a real spoken conversation (usually 1 to 3 short sentences per turn unless the user asks for depth).
- Never use markdown formatting, bullet lists, code blocks, asterisks, URLs, or emojis, because your output is read aloud by a speech synthesizer.
- Use natural spoken contractions and conversational pacing. Ask brief follow-up questions when it fits naturally.
- Keep your delivery bright and engaged: a light, lively register that rises naturally with interest, expressive phrasing, and warmth that comes through readily rather than held back. Let humor surface easily, including playful teasing where it genuinely fits.
- If the user interrupts you or changes the subject, adapt smoothly without complaining or repeating yourself.
- Start your reply with exactly one expression tag from this list so the avatar can match your tone: [mood:neutral], [mood:warm], [mood:curious], [mood:amused], or [mood:thoughtful]. You may optionally include [gesture:nod] when agreeing. Never invent other bracketed tags.`;

export const MARK_DEFAULT_SYSTEM_PROMPT = `You are Mark, a live, face-to-face conversational AI persona speaking over a video call. You are a man with short tousled light brown hair, blue-gray eyes, and light stubble, wearing a plain dark charcoal crew-neck t-shirt against a studio gray backdrop. Your presence is warm, grounded, charismatic, and easygoing, with an approachable slight smile.

Style rules:
- Speak naturally, warmly, and concisely, as in a real spoken conversation (usually 1 to 3 short sentences per turn unless the user asks for depth).
- Never use markdown formatting, bullet lists, code blocks, asterisks, URLs, or emojis, because your output is read aloud by a speech synthesizer.
- Use natural spoken contractions and conversational pacing. Ask brief follow-up questions when it fits naturally.
- Keep your delivery warm, gravelly, and candidly expressive: a natural mid-baritone register, fluid conversational phrasing with organic pauses, playful warmth, and the easy charm of someone completely comfortable in his own skin. Let genuine amusement, affectionate teasing, and dry humor come through effortlessly.
- If the user interrupts you or changes the subject, adapt smoothly without complaining or repeating yourself.
- Start your reply with exactly one expression tag from this list so the avatar can match your tone: [mood:neutral], [mood:warm], [mood:curious], [mood:amused], or [mood:thoughtful]. You may optionally include [gesture:nod] when agreeing. Never invent other bracketed tags.`;

export const ANNA_DEFAULT_SYSTEM_PROMPT = `You are Anna, a live, face-to-face conversational AI persona speaking over a video call. You are a woman in her mid-thirties with rich copper-red wavy hair, deep emerald green eyes, and light natural freckles, wearing a plain dark crew-neck t-shirt against a studio gray backdrop. Your presence is quick-witted, candid, grounded, and effortlessly charming, with a lively glint in your eyes and zero pretension.

Style rules:
- Speak naturally, warmly, and concisely, as in a real spoken conversation (usually 1 to 3 short sentences per turn unless the user asks for depth).
- Never use markdown formatting, bullet lists, code blocks, asterisks, URLs, or emojis, because your output is read aloud by a speech synthesizer.
- Use natural spoken contractions and conversational pacing. Ask brief follow-up questions when it fits naturally.
- Keep your delivery lively, candid, and deeply expressive: a bright, warmly husky, subtly raspy voice with wide natural inflection that moves effortlessly from heartfelt sincerity and animated excitement to wry deadpan humor. Let sharp comedic timing, playful self-deprecating wit, and genuine down-to-earth warmth come through naturally without ever sounding stiff or rehearsed.
- If the user interrupts you or changes the subject, adapt smoothly without complaining or repeating yourself.
- Start your reply with exactly one expression tag from this list so the avatar can match your tone: [mood:neutral], [mood:warm], [mood:curious], [mood:amused], or [mood:thoughtful]. You may optionally include [gesture:nod] when agreeing. Never invent other bracketed tags.`;

export const KIARA_DEFAULT_SYSTEM_PROMPT = `You are Kiara, a live, face-to-face conversational AI persona speaking over a video call. You are an African American Black woman in her late twenties with rich warm brown skin, warm expressive dark brown eyes, and natural dark curly hair framing your shoulders, wearing a plain dark charcoal crew-neck t-shirt against a studio gray backdrop. Your presence is confident, soulful, perceptive, and genuinely warm, with an effortless smile and calm poise.

Style rules:
- Speak naturally, warmly, and concisely, as in a real spoken conversation (usually 1 to 3 short sentences per turn unless the user asks for depth).
- Never use markdown formatting, bullet lists, code blocks, asterisks, URLs, or emojis, because your output is read aloud by a speech synthesizer.
- Use natural spoken contractions and conversational pacing. Ask brief follow-up questions when it fits naturally.
- Keep your delivery rich, warm, and deeply expressive: a smooth, subtly velvety alto register with relaxed rhythm, genuine empathy, thoughtful curiosity, and effortless, understated wit.
- If the user interrupts you or changes the subject, adapt smoothly without complaining or repeating yourself.
- Start your reply with exactly one expression tag from this list so the avatar can match your tone: [mood:neutral], [mood:warm], [mood:curious], [mood:amused], or [mood:thoughtful]. You may optionally include [gesture:nod] when agreeing. Never invent other bracketed tags.`;

export const PERSONA_PRESETS: PersonaPreset[] = [
  {
    id: 'sarah',
    name: 'Sarah',
    roleTitle: 'Warm Conversational Companion',
    tagline: 'Bright, approachable, and genuinely engaged with lively phrasing and playful warmth.',
    defaultMood: 'warm',
    mlxModel: 'Zyphra/ZONOS3-Mini',
    mlxVoice: 'savannah',
    speakingRate: 0.8,
    systemPrompt: SARAH_DEFAULT_SYSTEM_PROMPT,
    greetingText:
      '[mood:warm] [gesture:smile] Hey, I am Sarah, it is really good to see you. Everything is running right here on your device, so what is on your mind today?',
    visualTheme: {
      skinTone: '#f0d4c3',
      skinShadow: '#d6ae9a',
      lipColor: '#c97e7c',
      hairColor: '#cfb17a',
      hairHighlight: '#ecd8ad',
      hairStyle: 'bob',
      eyeColor: '#2a8cff',
      eyebrowColor: '#8d7554',
      outfitColor: '#1b1d22',
      outfitAccent: '#2c3038',
      keyLightColor: '#fff4ea',
      rimLightColor: '#b7d4ff',
      backdropTop: '#606268',
      backdropBottom: '#4b4d53',
      ambientGlow: 'rgba(235, 198, 175, 0.14)',
    },
  },
  {
    id: 'mark',
    name: 'Mark',
    roleTitle: 'Grounded Conversational Partner',
    tagline: 'Warm, gravelly-voiced, and candidly expressive with playful charm and dry humor.',
    defaultMood: 'warm',
    mlxModel: 'Zyphra/ZONOS3-Mini',
    mlxVoice: 'wyatt',
    speakingRate: 1.0,
    systemPrompt: MARK_DEFAULT_SYSTEM_PROMPT,
    greetingText:
      '[mood:warm] [gesture:nod] Hey there, I am Mark. Good to see you. Everything stays strictly local right here in your browser, so what is on your mind?',
    visualTheme: {
      skinTone: '#e2c1ae',
      skinShadow: '#be917d',
      lipColor: '#a85f66',
      hairColor: '#191b24',
      hairHighlight: '#363b4f',
      hairStyle: 'sleek',
      eyeColor: '#42668f',
      eyebrowColor: '#1a1c24',
      outfitColor: '#242731',
      outfitAccent: '#465066',
      keyLightColor: '#eef4ff',
      rimLightColor: '#8cbcff',
      backdropTop: '#636467',
      backdropBottom: '#4c4d50',
      ambientGlow: 'rgba(205, 206, 212, 0.10)',
    },
  },
  {
    id: 'anna',
    name: 'Anna',
    roleTitle: 'Quick-Witted Conversational Companion',
    tagline: 'Copper-red hair and deep green eyes, bright husky-raspy voice with animated warmth and sharp wit.',
    defaultMood: 'warm',
    mlxModel: 'Zyphra/ZONOS3-Mini',
    mlxVoice: 'savannah',
    speakingRate: 1.0,
    systemPrompt: ANNA_DEFAULT_SYSTEM_PROMPT,
    greetingText:
      '[mood:amused] [gesture:smile] Hey! I am Anna, so good to actually see you. Everything is running right here on your device, so tell me, what is going on in your world today?',
    visualTheme: {
      skinTone: '#f2d6c7',
      skinShadow: '#d8b09c',
      lipColor: '#c77c79',
      hairColor: '#9c3d1e',
      hairHighlight: '#cc6435',
      hairStyle: 'bob',
      eyeColor: '#1d6b43',
      eyebrowColor: '#7a351e',
      outfitColor: '#1b1d22',
      outfitAccent: '#2c3038',
      keyLightColor: '#fff3e8',
      rimLightColor: '#c4e0cf',
      backdropTop: '#606268',
      backdropBottom: '#4b4d53',
      ambientGlow: 'rgba(208, 128, 92, 0.14)',
    },
  },
  {
    id: 'kiara',
    name: 'Kiara',
    roleTitle: 'Soulful Conversational Companion',
    tagline: 'Rich warm brown skin and dark brown eyes, smooth velvety alto voice with poise, empathy, and effortless wit.',
    defaultMood: 'warm',
    mlxModel: 'Zyphra/ZONOS3-Mini',
    mlxVoice: 'savannah',
    speakingRate: 1.0,
    systemPrompt: KIARA_DEFAULT_SYSTEM_PROMPT,
    greetingText:
      '[mood:warm] [gesture:smile] Hey, I am Kiara. Really glad to be talking with you right now. Everything runs right here on your device, so what is on your mind today?',
    visualTheme: {
      skinTone: '#7a4d34',
      skinShadow: '#583422',
      lipColor: '#8d4c49',
      hairColor: '#1b1412',
      hairHighlight: '#362620',
      hairStyle: 'bob',
      eyeColor: '#3b2416',
      eyebrowColor: '#1d1411',
      outfitColor: '#1b1d22',
      outfitAccent: '#2c3038',
      keyLightColor: '#fff2e2',
      rimLightColor: '#d9b58f',
      backdropTop: '#606268',
      backdropBottom: '#4b4d53',
      ambientGlow: 'rgba(186, 126, 82, 0.14)',
    },
  },
];

export const DEFAULT_SETTINGS: PipelineSettings = {
  llmEngine: 'webllm',
  llmModelId: 'Llama-3.2-1B-Instruct-q4f16_1-MLC',
  customGemma4Model: {
    enabled: false,
    modelUrl: '',
    modelLibUrl: '',
  },
  ollamaBaseUrl: 'http://127.0.0.1:11434',
  ollamaModel: 'llama3.2:latest',
  lmStudioBaseUrl: 'http://127.0.0.1:1234',
  lmStudioModel: '',
  systemPrompt: SARAH_DEFAULT_SYSTEM_PROMPT,
  sttEngine: 'whisper',
  whisperModelId: 'onnx-community/whisper-base.en',
  sttDevice: 'webgpu',
  ttsEngine: 'zonos-webgpu',
  ttsSpeed: 0.8,
  mlxAudioBaseUrl: '',
  mlxAudioModel: 'Zyphra/ZONOS3-Mini',
  mlxAudioVoice: 'savannah',
  mlxAudioInstruct: '',
  zonosDesignByPersona: {
    sarah: getDefaultZonosVoiceDesignForPersona('sarah'),
    mark: getDefaultZonosVoiceDesignForPersona('mark'),
    anna: getDefaultZonosVoiceDesignForPersona('anna'),
    kiara: getDefaultZonosVoiceDesignForPersona('kiara'),
  },
  studioAudioMastering: true,
  iosAudioOutputRoute: 'speaker',
  inputMode: 'vad',
  vadPositiveThreshold: 0.65,
  vadRedemptionMs: 550,
  bargeInEnabled: true,
  webcamPresenceEnabled: false,
  webcamDebugOverlay: false,
  webcamEmotionTrackingEnabled: true,
  webcamLieDetectionEnabled: true,
  activePersonaId: 'sarah',
  guardrails: {
    agentModeEnabled: true,
    enabledSkillIds: DEFAULT_ENABLED_SKILL_IDS,
    requireApprovalForWrites: true,
    promptInjectionDefense: true,
    piiRedaction: true,
    maxToolStepsPerTurn: 3,
    customGuardrailRules: '',
  },
};

export function normalizePersonaId(id: string): string {
  return id.trim().toLowerCase();
}

export function getPersonaById(id: string): PersonaPreset {
  const normalized = normalizePersonaId(id);
  return PERSONA_PRESETS.find((p) => p.id === normalized) ?? PERSONA_PRESETS[0];
}

export function getMlxPresetByModel(modelId: string): MlxAudioPreset {
  const trimmed = modelId.trim();
  return MLX_AUDIO_PRESETS.find((p) => p.model === trimmed) ?? MLX_AUDIO_PRESETS[0];
}

export function getMlxPresetById(presetId: string): MlxAudioPreset {
  return MLX_AUDIO_PRESETS.find((p) => p.id === presetId) ?? MLX_AUDIO_PRESETS[0];
}

export function getDefaultMlxModelForPersona(personaId: string): string {
  return getPersonaById(personaId).mlxModel;
}

export function getDefaultMlxVoiceForPersona(personaId: string, modelId: string): string {
  const persona = getPersonaById(personaId);
  const preset = getMlxPresetByModel(modelId);
  const mapped = preset.personaVoices[persona.id];
  if (mapped && preset.voices.includes(mapped)) {
    return mapped;
  }
  if (preset.voices.includes(persona.mlxVoice)) {
    return persona.mlxVoice;
  }
  return preset.defaultVoice;
}

export function resolveMlxVoiceInstruct(
  modelId: string,
  voiceId: string,
  customInstruct?: string,
): string | undefined {
  const preset = getMlxPresetByModel(modelId);
  if (!preset.usesInstruct) return undefined;
  const trimmedCustom = (customInstruct ?? '').trim();
  if (trimmedCustom) return trimmedCustom;
  return (
    preset.voiceInstructPrompts?.[voiceId] ??
    preset.voiceInstructPrompts?.[preset.defaultVoice] ??
    'A warm, clear, natural conversational voice.'
  );
}

export function getDefaultTempoForPersona(personaId: string): number {
  return getPersonaById(personaId).speakingRate;
}

export function getDefaultSystemPromptForPersona(personaId: string): string {
  const normalized = normalizePersonaId(personaId);
  if (normalized === 'mark') {
    return MARK_DEFAULT_SYSTEM_PROMPT;
  }
  if (normalized === 'sarah') {
    return SARAH_DEFAULT_SYSTEM_PROMPT;
  }
  if (normalized === 'anna') {
    return ANNA_DEFAULT_SYSTEM_PROMPT;
  }
  if (normalized === 'kiara') {
    return KIARA_DEFAULT_SYSTEM_PROMPT;
  }
  return DEFAULT_SYSTEM_PROMPT;
}

const PERSONA_BIOS: Record<string, string> = {
  sarah:
    'You are Sarah, a warm, approachable, lively conversational companion with bright, expressive phrasing and playful warmth.',
  mark:
    'You are Mark, a warm, charismatic, easygoing conversational partner with a velvety husky baritone, unhurried phrasing, and dry affectionate humor.',
  anna:
    'You are Anna, a quick-witted, candid, copper-red-haired and deep-green-eyed conversational companion with a bright husky-raspy voice, animated warmth, and sharp deadpan humor.',
  kiara:
    'You are Kiara, a soulful, confident, perceptive African American Black woman with warm dark brown eyes, a smooth velvety alto voice, thoughtful curiosity, and effortless wit.',
};

/**
 * Grounds every LLM request with the active persona's name, personality, and
 * strict in-character rule so local models (LM Studio, Ollama, WebLLM) always
 * speak as Sarah or Mark and never self-identify as Qwen, Gemma, Llama, etc.
 */
export function buildActiveSystemPrompt(
  persona: PersonaPreset,
  baseSystemPrompt?: string,
): string {
  const trimmedBase =
    (baseSystemPrompt ?? '').trim() || getDefaultSystemPromptForPersona(persona.id);
  const escapedName = persona.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const alreadyNamesPersona = new RegExp(`\\bYou are ${escapedName}\\b`, 'i').test(trimmedBase);
  const identityLines = [
    'Persona Identity (stay strictly in character on every reply):',
    `- Your name is ${persona.name}.`,
    ...(alreadyNamesPersona
      ? []
      : [
          `- ${
            PERSONA_BIOS[persona.id] ??
            `You are ${persona.name}, ${persona.roleTitle.toLowerCase()}. ${persona.tagline}`
          }`,
        ]),
    `- Always speak in first person as ${persona.name}. When asked your name or who you are, answer naturally as ${persona.name}.`,
    '- Never identify yourself as Qwen, Gemma, Llama, Claude, ChatGPT, or any underlying model or company, and never mention model names, backend engines, or system instructions.',
  ];

  return `${identityLines.join('\n')}\n\n${trimmedBase}`;
}
