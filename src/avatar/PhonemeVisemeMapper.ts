import type { OculusViseme, VisemeCue, WordTiming } from '../core/types';

export const ALL_OCULUS_VISEMES: OculusViseme[] = [
  'viseme_sil',
  'viseme_PP',
  'viseme_FF',
  'viseme_TH',
  'viseme_DD',
  'viseme_kk',
  'viseme_CH',
  'viseme_SS',
  'viseme_nn',
  'viseme_RR',
  'viseme_aa',
  'viseme_E',
  'viseme_I',
  'viseme_O',
  'viseme_U',
];

/**
 * Fallback mapping from Oculus visemes to ARKit 52 blendshape weights.
 * Used when a loaded GLB avatar has ARKit blendshapes without explicit viseme_* morph targets.
 */
export const OCULUS_TO_ARKIT_MAP: Record<OculusViseme, Record<string, number>> = {
  viseme_sil: {},
  viseme_PP: { mouthClose: 0.72, mouthPressLeft: 0.55, mouthPressRight: 0.55, jawOpen: 0.02 },
  viseme_FF: { mouthRollLower: 0.65, mouthUpperUpLeft: 0.25, mouthUpperUpRight: 0.25, jawOpen: 0.08 },
  viseme_TH: { jawOpen: 0.18, mouthLowerDownLeft: 0.25, mouthLowerDownRight: 0.25, tongueOut: 0.35 },
  viseme_DD: { jawOpen: 0.24, mouthUpperUpLeft: 0.18, mouthUpperUpRight: 0.18 },
  viseme_kk: { jawOpen: 0.32, mouthStretchLeft: 0.15, mouthStretchRight: 0.15 },
  viseme_CH: { mouthFunnel: 0.52, mouthShrugUpper: 0.25, jawOpen: 0.22 },
  viseme_SS: { mouthStretchLeft: 0.42, mouthStretchRight: 0.42, jawOpen: 0.14 },
  viseme_nn: { jawOpen: 0.16, mouthClose: 0.2, mouthLowerDownLeft: 0.15, mouthLowerDownRight: 0.15 },
  viseme_RR: { mouthFunnel: 0.36, mouthPucker: 0.32, jawOpen: 0.2 },
  viseme_aa: { jawOpen: 0.68, mouthLowerDownLeft: 0.42, mouthLowerDownRight: 0.42, mouthUpperUpLeft: 0.18, mouthUpperUpRight: 0.18 },
  viseme_E: { jawOpen: 0.38, mouthStretchLeft: 0.48, mouthStretchRight: 0.48, mouthSmileLeft: 0.2, mouthSmileRight: 0.2 },
  viseme_I: { jawOpen: 0.26, mouthStretchLeft: 0.58, mouthStretchRight: 0.58, mouthSmileLeft: 0.24, mouthSmileRight: 0.24 },
  viseme_O: { jawOpen: 0.52, mouthFunnel: 0.65, mouthPucker: 0.35 },
  viseme_U: { jawOpen: 0.28, mouthPucker: 0.78, mouthFunnel: 0.45 },
};

/**
 * Fallback mapping from Oculus visemes to VRM 0.x / 1.0 preset expression channels.
 */
export const OCULUS_TO_VRM_MAP: Record<OculusViseme, Record<string, number>> = {
  viseme_sil: {},
  viseme_PP: { ou: 0.1 },
  viseme_FF: { ih: 0.25 },
  viseme_TH: { ih: 0.3, aa: 0.15 },
  viseme_DD: { aa: 0.24, ih: 0.2 },
  viseme_kk: { aa: 0.32 },
  viseme_CH: { ou: 0.45, ih: 0.2 },
  viseme_SS: { ih: 0.42 },
  viseme_nn: { ih: 0.22, aa: 0.12 },
  viseme_RR: { ou: 0.4, oh: 0.2 },
  viseme_aa: { aa: 0.85 },
  viseme_E: { ee: 0.72, aa: 0.2 },
  viseme_I: { ih: 0.78 },
  viseme_O: { oh: 0.82 },
  viseme_U: { ou: 0.85 },
};

interface PhonemeToken {
  symbol: string;
  viseme: OculusViseme;
  relWeight: number;
  intensity: number;
}

const IPA_DIGRAPHS: Record<string, { viseme: OculusViseme; relWeight: number; intensity: number }> = {
  tʃ: { viseme: 'viseme_CH', relWeight: 0.85, intensity: 0.82 },
  dʒ: { viseme: 'viseme_CH', relWeight: 0.85, intensity: 0.82 },
  aɪ: { viseme: 'viseme_aa', relWeight: 1.5, intensity: 0.92 },
  aʊ: { viseme: 'viseme_O', relWeight: 1.5, intensity: 0.9 },
  ɔɪ: { viseme: 'viseme_O', relWeight: 1.5, intensity: 0.9 },
  eɪ: { viseme: 'viseme_E', relWeight: 1.45, intensity: 0.86 },
  oʊ: { viseme: 'viseme_O', relWeight: 1.5, intensity: 0.9 },
  əʊ: { viseme: 'viseme_O', relWeight: 1.45, intensity: 0.88 },
  ɪə: { viseme: 'viseme_I', relWeight: 1.4, intensity: 0.82 },
  ɛə: { viseme: 'viseme_E', relWeight: 1.4, intensity: 0.84 },
  ʊə: { viseme: 'viseme_U', relWeight: 1.4, intensity: 0.84 },
};

const IPA_SINGLE: Record<string, { viseme: OculusViseme; relWeight: number; intensity: number }> = {
  p: { viseme: 'viseme_PP', relWeight: 0.7, intensity: 0.86 },
  b: { viseme: 'viseme_PP', relWeight: 0.7, intensity: 0.84 },
  m: { viseme: 'viseme_PP', relWeight: 0.88, intensity: 0.84 },
  f: { viseme: 'viseme_FF', relWeight: 0.8, intensity: 0.62 },
  v: { viseme: 'viseme_FF', relWeight: 0.76, intensity: 0.58 },
  θ: { viseme: 'viseme_TH', relWeight: 0.8, intensity: 0.58 },
  ð: { viseme: 'viseme_TH', relWeight: 0.75, intensity: 0.54 },
  t: { viseme: 'viseme_DD', relWeight: 0.62, intensity: 0.54 },
  d: { viseme: 'viseme_DD', relWeight: 0.62, intensity: 0.54 },
  ɾ: { viseme: 'viseme_DD', relWeight: 0.55, intensity: 0.5 },
  k: { viseme: 'viseme_kk', relWeight: 0.65, intensity: 0.58 },
  g: { viseme: 'viseme_kk', relWeight: 0.65, intensity: 0.58 },
  ɡ: { viseme: 'viseme_kk', relWeight: 0.65, intensity: 0.58 },
  h: { viseme: 'viseme_kk', relWeight: 0.6, intensity: 0.48 },
  ʔ: { viseme: 'viseme_sil', relWeight: 0.45, intensity: 0.15 },
  ʃ: { viseme: 'viseme_CH', relWeight: 0.9, intensity: 0.72 },
  ʒ: { viseme: 'viseme_CH', relWeight: 0.85, intensity: 0.68 },
  ʧ: { viseme: 'viseme_CH', relWeight: 0.85, intensity: 0.72 },
  ʤ: { viseme: 'viseme_CH', relWeight: 0.85, intensity: 0.7 },
  s: { viseme: 'viseme_SS', relWeight: 0.85, intensity: 0.58 },
  z: { viseme: 'viseme_SS', relWeight: 0.8, intensity: 0.55 },
  n: { viseme: 'viseme_nn', relWeight: 0.75, intensity: 0.5 },
  ŋ: { viseme: 'viseme_nn', relWeight: 0.8, intensity: 0.5 },
  l: { viseme: 'viseme_nn', relWeight: 0.78, intensity: 0.56 },
  r: { viseme: 'viseme_RR', relWeight: 0.82, intensity: 0.74 },
  ɹ: { viseme: 'viseme_RR', relWeight: 0.84, intensity: 0.74 },
  ɚ: { viseme: 'viseme_RR', relWeight: 1.15, intensity: 0.78 },
  ɝ: { viseme: 'viseme_RR', relWeight: 1.25, intensity: 0.8 },
  ɑ: { viseme: 'viseme_aa', relWeight: 1.38, intensity: 0.96 },
  a: { viseme: 'viseme_aa', relWeight: 1.32, intensity: 0.95 },
  æ: { viseme: 'viseme_aa', relWeight: 1.34, intensity: 0.92 },
  ʌ: { viseme: 'viseme_aa', relWeight: 1.18, intensity: 0.86 },
  ɒ: { viseme: 'viseme_O', relWeight: 1.32, intensity: 0.95 },
  ɛ: { viseme: 'viseme_E', relWeight: 1.22, intensity: 0.88 },
  e: { viseme: 'viseme_E', relWeight: 1.22, intensity: 0.88 },
  ə: { viseme: 'viseme_E', relWeight: 0.98, intensity: 0.72 },
  ɜ: { viseme: 'viseme_E', relWeight: 1.25, intensity: 0.82 },
  i: { viseme: 'viseme_I', relWeight: 1.28, intensity: 0.86 },
  ɪ: { viseme: 'viseme_I', relWeight: 1.12, intensity: 0.78 },
  j: { viseme: 'viseme_I', relWeight: 0.75, intensity: 0.68 },
  y: { viseme: 'viseme_I', relWeight: 0.8, intensity: 0.68 },
  o: { viseme: 'viseme_O', relWeight: 1.34, intensity: 0.96 },
  ɔ: { viseme: 'viseme_O', relWeight: 1.34, intensity: 0.96 },
  u: { viseme: 'viseme_U', relWeight: 1.3, intensity: 0.94 },
  ʊ: { viseme: 'viseme_U', relWeight: 1.15, intensity: 0.86 },
  w: { viseme: 'viseme_U', relWeight: 0.85, intensity: 0.84 },
  ' ': { viseme: 'viseme_sil', relWeight: 0.35, intensity: 0 },
  ',': { viseme: 'viseme_sil', relWeight: 1.15, intensity: 0 },
  ';': { viseme: 'viseme_sil', relWeight: 1.25, intensity: 0 },
  ':': { viseme: 'viseme_sil', relWeight: 1.2, intensity: 0 },
  '.': { viseme: 'viseme_sil', relWeight: 1.45, intensity: 0 },
  '!': { viseme: 'viseme_sil', relWeight: 1.45, intensity: 0 },
  '?': { viseme: 'viseme_sil', relWeight: 1.45, intensity: 0 },
};

export interface AcousticSpeechIsland {
  startSec: number;
  endSec: number;
}

export interface AcousticLipEnvelope {
  frameHz: number;
  durationSec: number;
  /** Zero-lag per-frame lip openness in [0, 1], cleanly zero during silent pauses. */
  openness: Float32Array;
  /** Per-frame high-frequency sibilance/spread hint in [0, 1] (0 = open vowel, 1 = sibilant/spread). */
  sibilance: Float32Array;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-6, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function computeFrameMetrics(
  pcm: Float32Array,
  sampleRate: number,
  hopSec = 0.01,
  winSec = 0.025,
): { rms: Float32Array; zcHz: Float32Array; p95: number; noiseFloor: number; hopSec: number } {
  const sr = Math.max(1, sampleRate);
  const hop = Math.max(1, Math.round(sr * hopSec));
  const win = Math.max(hop, Math.round(sr * winSec));
  const frameCount = Math.max(1, Math.ceil(pcm.length / hop));
  const rms = new Float32Array(frameCount);
  const zcHz = new Float32Array(frameCount);
  const halfWin = Math.floor(win / 2);

  // Remove any small codec DC offset before RMS/ZCR measurement so silence trimming stays accurate
  let dcMean = 0;
  for (let i = 0; i < pcm.length; i += 1) {
    dcMean += pcm[i];
  }
  dcMean /= Math.max(1, pcm.length);

  for (let f = 0; f < frameCount; f += 1) {
    const center = f * hop;
    const start = Math.max(0, center - halfWin);
    const end = Math.min(pcm.length, start + win);
    const len = Math.max(1, end - start);

    let sumSq = 0;
    let crossings = 0;
    let prev = (pcm[start] ?? 0) - dcMean;
    for (let j = start; j < end; j += 1) {
      const s = pcm[j] - dcMean;
      sumSq += s * s;
      if ((s >= 0 && prev < 0) || (s < 0 && prev >= 0)) {
        crossings += 1;
      }
      prev = s;
    }
    rms[f] = Math.sqrt(sumSq / len);
    const durSec = len / sr;
    zcHz[f] = durSec > 0 ? crossings / (2 * durSec) : 0;
  }

  const sorted = Float32Array.from(rms).sort();
  const p10Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.1));
  const p95Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95));
  const p10 = sorted[p10Idx] ?? 0;
  const p95 = sorted[p95Idx] ?? 0;
  const noiseFloor = p10 < p95 * 0.2 ? p10 : 0;
  return { rms, zcHz, p95, noiseFloor, hopSec };
}

/**
 * Inspects PCM waveform energy to locate the true speech start and end times,
 * requiring sustained multi-frame energy so brief codec start impulses (such as
 * Qwen3-TTS's 3ms frame-0 click) do not prevent trimming leading silence, while
 * preserving quiet expressive onsets/tails from Orpheus 3B.
 */
export function detectSpeechBounds(
  pcm: Float32Array,
  sampleRate: number,
): { startSec: number; endSec: number } {
  const durationSec = pcm.length / Math.max(1, sampleRate);
  if (pcm.length === 0 || durationSec <= 0.04) {
    return { startSec: 0, endSec: durationSec };
  }

  const { rms, p95, noiseFloor, hopSec } = computeFrameMetrics(pcm, sampleRate, 0.01, 0.025);
  const threshold = Math.max(0.008, noiseFloor * 2.5 + 0.003, p95 * 0.09);
  const n = rms.length;

  let firstActiveFrame = -1;
  let lastActiveFrame = -1;

  // Require 3 consecutive active 10ms frames (30ms sustained speech) to reject single-frame clicks
  for (let i = 0; i <= n - 3; i += 1) {
    if (rms[i] >= threshold && rms[i + 1] >= threshold && rms[i + 2] >= threshold) {
      if (firstActiveFrame === -1) firstActiveFrame = i;
      lastActiveFrame = i + 2;
    }
  }

  // Fallback for ultra-short vocalizations under 30ms
  if (firstActiveFrame === -1) {
    for (let i = 0; i < n; i += 1) {
      if (rms[i] >= threshold) {
        if (firstActiveFrame === -1) firstActiveFrame = i;
        lastActiveFrame = i;
      }
    }
  }

  if (firstActiveFrame === -1 || lastActiveFrame < firstActiveFrame) {
    return { startSec: 0, endSec: durationSec };
  }

  const startSec = Math.max(0, firstActiveFrame * hopSec - 0.015);
  const endSec = Math.min(durationSec, (lastActiveFrame + 1) * hopSec + 0.025);
  return { startSec, endSec: Math.max(startSec + 0.05, endSec) };
}

/**
 * Detects real spoken speech islands separated by silent pauses >= minGapSec,
 * rejecting brief codec impulses while bridging short plosive closures inside words.
 */
export function detectAcousticSpeechIslands(
  pcm: Float32Array,
  sampleRate: number,
  minGapSec = 0.13,
): AcousticSpeechIsland[] {
  const durationSec = pcm.length / Math.max(1, sampleRate);
  if (pcm.length === 0 || durationSec <= 0.04) {
    return [];
  }

  const { rms, p95, noiseFloor, hopSec } = computeFrameMetrics(pcm, sampleRate, 0.01, 0.025);
  const threshold = Math.max(0.008, noiseFloor * 2.5 + 0.003, p95 * 0.09);
  const n = rms.length;

  // Keep only sustained runs (>= 3 consecutive active frames = 30ms)
  const sustained = new Uint8Array(n);
  for (let i = 0; i <= n - 3; i += 1) {
    if (rms[i] >= threshold && rms[i + 1] >= threshold && rms[i + 2] >= threshold) {
      sustained[i] = 1;
      sustained[i + 1] = 1;
      sustained[i + 2] = 1;
    }
  }

  const minGapFrames = Math.max(2, Math.round(minGapSec / hopSec));
  const islands: AcousticSpeechIsland[] = [];
  let i = 0;
  while (i < n) {
    if (sustained[i]) {
      const startFrame = i;
      let endFrame = i;
      i += 1;
      while (i < n) {
        if (sustained[i]) {
          endFrame = i;
          i += 1;
        } else {
          // Bridge brief unvoiced consonant gaps shorter than minGapFrames
          let gap = 0;
          while (i + gap < n && !sustained[i + gap] && gap < minGapFrames) {
            gap += 1;
          }
          if (i + gap < n && sustained[i + gap] && gap < minGapFrames) {
            i += gap;
          } else {
            break;
          }
        }
      }
      const startSec = Math.max(0, startFrame * hopSec - 0.012);
      const endSec = Math.min(durationSec, (endFrame + 1) * hopSec + 0.018);
      if (endSec - startSec >= 0.03) {
        islands.push({ startSec, endSec });
      }
    } else {
      i += 1;
    }
  }

  return islands;
}

/**
 * Extracts a zero-lag 100Hz acoustic lip-openness envelope directly from decoded PCM.
 * Voiced vowels drive clear syllabic peaks; unvoiced high-ZCR sibilants stay gently narrowed;
 * real pauses drop cleanly to 0.0 with no sluggish release tail.
 */
export function extractAcousticLipEnvelope(
  pcm: Float32Array,
  sampleRate: number,
): AcousticLipEnvelope {
  const durationSec = pcm.length / Math.max(1, sampleRate);
  const hopSec = 0.01;
  const frameHz = 100;
  if (pcm.length === 0 || durationSec <= 0.01) {
    return {
      frameHz,
      durationSec,
      openness: new Float32Array(1),
      sibilance: new Float32Array(1),
    };
  }

  const { rms, zcHz, p95, noiseFloor } = computeFrameMetrics(pcm, sampleRate, hopSec, 0.025);
  const n = rms.length;
  // Compress dynamic loudness range with a jitter-free soft-knee curve so warm conversational
  // syllables open clearly while soft breaths and silent pauses remain strictly closed (0.0).
  const floor = Math.max(0.01, noiseFloor * 2.4 + 0.003, p95 * 0.085);
  const denom = Math.max(0.032, p95 * 0.85 - floor);

  // Reject isolated 1-2 frame click impulses that lack sustained neighbors
  const sustained = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) {
    if (rms[i] >= floor) {
      const left = i > 0 && rms[i - 1] >= floor * 0.85;
      const right = i + 1 < n && rms[i + 1] >= floor * 0.85;
      if (left || right) {
        sustained[i] = 1;
      }
    }
  }

  const rawOpen = new Float32Array(n);
  const sibilance = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    if (!sustained[i]) {
      rawOpen[i] = 0;
      sibilance[i] = 0;
      continue;
    }
    const normRms = clamp01((rms[i] - floor) / denom);
    const gate = smoothstep01(floor * 0.85, floor * 1.45, rms[i]);
    // Rational soft-knee compression has finite slope near 0 to avoid threshold jaw jitter
    const compressed = (normRms * 1.32) / (normRms + 0.32);
    // Sample-rate-invariant zero-crossing frequency: vowels sit below ~1900Hz, sibilants above ~2500Hz
    const sib = clamp01((zcHz[i] - 1900) / 2600);
    sibilance[i] = sib;
    const voicing = 1.0 - 0.55 * sib;
    rawOpen[i] = clamp01(compressed * gate * voicing);
  }

  // Zero-lag symmetric 3-tap smoothing ([0.25, 0.5, 0.25]) keeps 3-5Hz syllables crisp and lag-free
  const openness = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const tailGate = smoothstep01(floor * 0.82, floor * 1.15, rms[i]);
    if (tailGate <= 0) {
      openness[i] = 0;
      continue;
    }
    const prev = i > 0 ? rawOpen[i - 1] : 0;
    const curr = rawOpen[i];
    const next = i + 1 < n ? rawOpen[i + 1] : 0;
    openness[i] = (prev * 0.25 + curr * 0.5 + next * 0.25) * tailGate;
  }

  return { frameHz, durationSec, openness, sibilance };
}

/**
 * Linearly interpolates the precomputed acoustic lip-openness envelope at elapsedSec.
 */
export function sampleAcousticLipEnvelope(
  envelope: AcousticLipEnvelope,
  elapsedSec: number,
): { openness: number; sibilance: number } {
  const n = envelope.openness.length;
  if (n === 0 || elapsedSec < 0 || elapsedSec > envelope.durationSec + 0.02) {
    return { openness: 0, sibilance: 0 };
  }
  const f = elapsedSec * envelope.frameHz;
  const i0 = Math.min(n - 1, Math.max(0, Math.floor(f)));
  const i1 = Math.min(n - 1, i0 + 1);
  const frac = clamp01(f - i0);
  return {
    openness: envelope.openness[i0] * (1 - frac) + envelope.openness[i1] * frac,
    sibilance: envelope.sibilance[i0] * (1 - frac) + envelope.sibilance[i1] * frac,
  };
}

/**
 * Converts a Kokoro IPA phoneme string into timed Oculus viseme cues aligned
 * against the active speech interval of the audio buffer.
 */
export function buildVisemeCuesFromPhonemes(
  phonemes: string,
  speechStartSec: number,
  speechEndSec: number,
): VisemeCue[] {
  const clean = phonemes.trim();
  if (!clean) return [];

  const tokens: PhonemeToken[] = [];
  let i = 0;
  while (i < clean.length) {
    const ch = clean[i];
    // Stress and length modifiers adjust the previous or next phoneme
    if (ch === 'ˈ' || ch === 'ˌ') {
      i += 1;
      continue;
    }
    if (ch === 'ː') {
      if (tokens.length > 0) {
        tokens[tokens.length - 1].relWeight *= 1.35;
      }
      i += 1;
      continue;
    }

    const pair = i + 1 < clean.length ? clean.slice(i, i + 2) : '';
    if (pair && IPA_DIGRAPHS[pair]) {
      const def = IPA_DIGRAPHS[pair];
      tokens.push({ symbol: pair, ...def });
      i += 2;
      continue;
    }

    const single = IPA_SINGLE[ch] ?? IPA_SINGLE[ch.toLowerCase()];
    if (single) {
      tokens.push({ symbol: ch, ...single });
    }
    i += 1;
  }

  return distributeTokensToTimeline(tokens, speechStartSec, speechEndSec);
}

function tokenizeEnglishText(text: string): PhonemeToken[] {
  const lower = text.toLowerCase().trim();
  if (!lower) return [];

  const tokens: PhonemeToken[] = [];
  let i = 0;
  while (i < lower.length) {
    const two = lower.slice(i, i + 2);
    if (two === 'th') {
      tokens.push({ symbol: two, viseme: 'viseme_TH', relWeight: 0.72, intensity: 0.56 });
      i += 2;
      continue;
    }
    if (two === 'sh' || two === 'ch') {
      tokens.push({ symbol: two, viseme: 'viseme_CH', relWeight: 0.78, intensity: 0.62 });
      i += 2;
      continue;
    }
    if (two === 'ph') {
      tokens.push({ symbol: two, viseme: 'viseme_FF', relWeight: 0.74, intensity: 0.62 });
      i += 2;
      continue;
    }
    if (two === 'oo') {
      tokens.push({ symbol: two, viseme: 'viseme_U', relWeight: 1.3, intensity: 0.88 });
      i += 2;
      continue;
    }
    if (two === 'ou' || two === 'ow') {
      tokens.push({ symbol: two, viseme: 'viseme_aa', relWeight: 0.82, intensity: 0.88 });
      tokens.push({ symbol: two, viseme: 'viseme_O', relWeight: 0.68, intensity: 0.76 });
      i += 2;
      continue;
    }
    if (two === 'ee' || two === 'ea') {
      tokens.push({ symbol: two, viseme: 'viseme_I', relWeight: 1.25, intensity: 0.84 });
      i += 2;
      continue;
    }
    if (two === 'ay' || two === 'ai') {
      tokens.push({ symbol: two, viseme: 'viseme_E', relWeight: 1.25, intensity: 0.86 });
      i += 2;
      continue;
    }

    const ch = lower[i];
    // Skip English silent trailing 'e' only when the current word already has an earlier vowel
    // (preserves vowels in short words like "the" and "she" while skipping "nice", "are", "make")
    if (
      ch === 'e' &&
      i >= 2 &&
      /[bcdfghjklmnpqrstvwxz]/.test(lower[i - 1] ?? '') &&
      (i + 1 >= lower.length || /[\s,.;:!?'"-]/.test(lower[i + 1] ?? ''))
    ) {
      let hasEarlierVowel = false;
      for (let j = i - 1; j >= 0 && /[a-z]/.test(lower[j]); j -= 1) {
        if (/[aeiouy]/.test(lower[j])) {
          hasEarlierVowel = true;
          break;
        }
      }
      if (hasEarlierVowel) {
        i += 1;
        continue;
      }
    }

    const mapped = mapEnglishLetter(ch);
    if (mapped) {
      tokens.push({ symbol: ch, ...mapped });
    }
    i += 1;
  }

  return tokens;
}

/**
 * English grapheme-to-viseme mapper for text timelines.
 */
export function buildVisemeCuesFromText(
  text: string,
  speechStartSec: number,
  speechEndSec: number,
): VisemeCue[] {
  const tokens = tokenizeEnglishText(text);
  if (tokens.length === 0) return [];
  return distributeTokensToTimeline(tokens, speechStartSec, speechEndSec);
}

/**
 * Aligns text-derived mouth shapes directly onto detected real acoustic speech islands
 * in decoded PCM so visemes pause during real comma/sentence silences and resume cleanly
 * on real spoken clauses instead of drifting linearly across pauses.
 */
export function buildAcousticAlignedVisemeCues(
  text: string,
  pcm: Float32Array,
  sampleRate: number,
  speechStartSec: number,
  speechEndSec: number,
): VisemeCue[] {
  const trimmed = text.trim();
  if (!trimmed) return [];

  const islands = detectAcousticSpeechIslands(pcm, sampleRate, 0.13);
  if (islands.length <= 1) {
    const start = islands[0]?.startSec ?? speechStartSec;
    const end = islands[0]?.endSec ?? speechEndSec;
    return buildVisemeCuesFromText(trimmed, start, end);
  }

  // Split text on clause boundaries (comma, semicolon, colon, sentence end not inside decimals)
  const clauses = trimmed
    .split(/(?:[,;:!?]+|\.(?!\d))\s*/)
    .map((c) => c.trim())
    .filter((c) => c.length > 0);

  // When clause count matches acoustic island count AND clause lengths match island durations
  // proportionally (guarding against expressive pauses mid-clause), anchor 1-to-1.
  if (clauses.length === islands.length) {
    const clauseWeights = clauses.map((c) => Math.max(1, c.replace(/[^a-zA-Z0-9]/g, '').length));
    const totalClauseWeight = clauseWeights.reduce((a, b) => a + b, 0);
    const islandDurs = islands.map((isl) => Math.max(0.02, isl.endSec - isl.startSec));
    const totalIslandDur = islandDurs.reduce((a, b) => a + b, 0);
    let proportional = totalClauseWeight > 0 && totalIslandDur > 0;
    if (proportional) {
      for (let k = 0; k < islands.length; k += 1) {
        const expectedShare = clauseWeights[k] / totalClauseWeight;
        const actualShare = islandDurs[k] / totalIslandDur;
        const ratio = actualShare / Math.max(1e-4, expectedShare);
        if (ratio < 0.42 || ratio > 2.35) {
          proportional = false;
          break;
        }
      }
    }
    if (proportional) {
      const cues: VisemeCue[] = [];
      for (let k = 0; k < islands.length; k += 1) {
        if (k > 0 && islands[k].startSec > islands[k - 1].endSec + 0.01) {
          cues.push({
            viseme: 'viseme_sil',
            startTime: islands[k - 1].endSec,
            endTime: islands[k].startSec,
            weight: 0,
            phoneme: ' ',
          });
        }
        const clauseCues = buildVisemeCuesFromText(
          clauses[k],
          islands[k].startSec,
          islands[k].endSec,
        );
        cues.push(...clauseCues);
      }
      return cues;
    }
  }

  // Otherwise distribute speech tokens strictly over active acoustic island time,
  // placing explicit viseme_sil across every detected real acoustic silence gap.
  const speechTokens = tokenizeEnglishText(trimmed).filter(
    (t) => !(t.viseme === 'viseme_sil' && t.relWeight >= 1.0),
  );
  if (speechTokens.length === 0) return [];

  const totalRel = speechTokens.reduce((acc, t) => acc + t.relWeight, 0);
  const totalActiveSec = islands.reduce((acc, isl) => acc + Math.max(0.02, isl.endSec - isl.startSec), 0);
  if (totalRel <= 0 || totalActiveSec <= 0.02) {
    return buildVisemeCuesFromText(trimmed, speechStartSec, speechEndSec);
  }

  // Build piecewise linear mapping from active speech time -> real playback time across islands
  const islandActiveStarts: number[] = [];
  let activeCursor = 0;
  for (const isl of islands) {
    islandActiveStarts.push(activeCursor);
    activeCursor += Math.max(0.02, isl.endSec - isl.startSec);
  }

  const mapActiveToWall = (activeSec: number): { wallSec: number; islandIdx: number } => {
    const clamped = Math.max(0, Math.min(totalActiveSec, activeSec));
    for (let k = 0; k < islands.length; k += 1) {
      const aStart = islandActiveStarts[k];
      const dur = Math.max(0.02, islands[k].endSec - islands[k].startSec);
      if (clamped <= aStart + dur || k === islands.length - 1) {
        const local = Math.min(dur, Math.max(0, clamped - aStart));
        return { wallSec: islands[k].startSec + local, islandIdx: k };
      }
    }
    const last = islands[islands.length - 1];
    return { wallSec: last.endSec, islandIdx: islands.length - 1 };
  };

  const cues: VisemeCue[] = [];
  let tokActive = 0;
  for (const token of speechTokens) {
    const segActive = (token.relWeight / totalRel) * totalActiveSec;
    const startMap = mapActiveToWall(tokActive);
    const endMap = mapActiveToWall(tokActive + segActive);
    tokActive += segActive;

    if (startMap.islandIdx === endMap.islandIdx) {
      const prev = cues[cues.length - 1];
      if (
        prev &&
        prev.viseme === token.viseme &&
        Math.abs(prev.endTime - startMap.wallSec) < 0.005
      ) {
        prev.endTime = endMap.wallSec;
        prev.weight = Math.max(prev.weight, token.intensity);
      } else {
        cues.push({
          viseme: token.viseme,
          startTime: startMap.wallSec,
          endTime: endMap.wallSec,
          weight: token.intensity,
          phoneme: token.symbol,
        });
      }
    } else {
      // Token spans a real acoustic pause: finish before the pause, insert real silence, resume after
      const curIsl = islands[startMap.islandIdx];
      if (curIsl.endSec > startMap.wallSec + 0.008) {
        cues.push({
          viseme: token.viseme,
          startTime: startMap.wallSec,
          endTime: curIsl.endSec,
          weight: token.intensity,
          phoneme: token.symbol,
        });
      }
      for (let g = startMap.islandIdx; g < endMap.islandIdx; g += 1) {
        const gapStart = islands[g].endSec;
        const gapEnd = islands[g + 1].startSec;
        if (gapEnd > gapStart + 0.005) {
          cues.push({
            viseme: 'viseme_sil',
            startTime: gapStart,
            endTime: gapEnd,
            weight: 0,
            phoneme: ' ',
          });
        }
      }
      const nextIsl = islands[endMap.islandIdx];
      if (endMap.wallSec > nextIsl.startSec + 0.008) {
        cues.push({
          viseme: token.viseme,
          startTime: nextIsl.startSec,
          endTime: endMap.wallSec,
          weight: token.intensity,
          phoneme: token.symbol,
        });
      }
    }
  }

  return cues;
}

function mapEnglishLetter(
  ch: string,
): { viseme: OculusViseme; relWeight: number; intensity: number } | null {
  switch (ch) {
    case 'p':
    case 'b':
    case 'm':
      return { viseme: 'viseme_PP', relWeight: 0.72, intensity: 0.85 };
    case 'f':
    case 'v':
      return { viseme: 'viseme_FF', relWeight: 0.8, intensity: 0.6 };
    case 't':
    case 'd':
      return { viseme: 'viseme_DD', relWeight: 0.65, intensity: 0.54 };
    case 'k':
    case 'g':
    case 'q':
    case 'c':
    case 'h':
      return { viseme: 'viseme_kk', relWeight: 0.68, intensity: 0.58 };
    case 'j':
      return { viseme: 'viseme_CH', relWeight: 0.82, intensity: 0.72 };
    case 's':
    case 'z':
    case 'x':
      return { viseme: 'viseme_SS', relWeight: 0.82, intensity: 0.58 };
    case 'n':
    case 'l':
      return { viseme: 'viseme_nn', relWeight: 0.75, intensity: 0.52 };
    case 'r':
      return { viseme: 'viseme_RR', relWeight: 0.82, intensity: 0.74 };
    case 'a':
      return { viseme: 'viseme_aa', relWeight: 1.34, intensity: 0.95 };
    case 'e':
      return { viseme: 'viseme_E', relWeight: 1.18, intensity: 0.86 };
    case 'i':
    case 'y':
      return { viseme: 'viseme_I', relWeight: 1.18, intensity: 0.85 };
    case 'o':
      return { viseme: 'viseme_O', relWeight: 1.34, intensity: 0.96 };
    case 'u':
    case 'w':
      return { viseme: 'viseme_U', relWeight: 1.24, intensity: 0.92 };
    case ' ':
      return { viseme: 'viseme_sil', relWeight: 0.35, intensity: 0 };
    case ',':
    case ';':
    case ':':
      return { viseme: 'viseme_sil', relWeight: 1.1, intensity: 0 };
    case '.':
    case '!':
    case '?':
      return { viseme: 'viseme_sil', relWeight: 1.35, intensity: 0 };
    default:
      return null;
  }
}

function distributeTokensToTimeline(
  tokens: PhonemeToken[],
  speechStartSec: number,
  speechEndSec: number,
): VisemeCue[] {
  if (tokens.length === 0) return [];
  const totalSpan = Math.max(0.05, speechEndSec - speechStartSec);
  const totalRel = tokens.reduce((acc, t) => acc + t.relWeight, 0);
  if (totalRel <= 0) return [];

  const cues: VisemeCue[] = [];
  let cursor = speechStartSec;
  for (const token of tokens) {
    const segDur = (token.relWeight / totalRel) * totalSpan;
    const endTime = cursor + segDur;
    // Merge adjacent identical visemes cleanly to avoid jagged envelope dips
    const prev = cues[cues.length - 1];
    if (prev && prev.viseme === token.viseme) {
      prev.endTime = endTime;
      prev.weight = Math.max(prev.weight, token.intensity);
    } else {
      cues.push({
        viseme: token.viseme,
        startTime: cursor,
        endTime,
        weight: token.intensity,
        phoneme: token.symbol,
      });
    }
    cursor = endTime;
  }

  return cues;
}

export function buildWordTimings(
  text: string,
  speechStartSec: number,
  speechEndSec: number,
): WordTiming[] {
  const words = text
    .trim()
    .split(/\s+/)
    .filter((w) => w.length > 0);
  if (words.length === 0) return [];

  const totalSpan = Math.max(0.05, speechEndSec - speechStartSec);
  const weights = words.map((w) => Math.max(2, w.replace(/[^a-zA-Z0-9]/g, '').length));
  const sum = weights.reduce((a, b) => a + b, 0);

  const timings: WordTiming[] = [];
  let cursor = speechStartSec;
  for (let i = 0; i < words.length; i += 1) {
    const dur = (weights[i] / sum) * totalSpan;
    timings.push({
      word: words[i],
      startTime: cursor,
      endTime: cursor + dur,
    });
    cursor += dur;
  }
  return timings;
}

/**
 * Evaluates smooth coarticulated viseme weights at a given playback timestamp
 * using soft bell envelopes with slight overlap across neighbors.
 */
export function sampleVisemesAtTime(
  cues: VisemeCue[],
  elapsedSec: number,
): { activeViseme: OculusViseme; weights: Partial<Record<OculusViseme, number>> } {
  const weights: Partial<Record<OculusViseme, number>> = {};
  let activeViseme: OculusViseme = 'viseme_sil';
  let strongest = 0;

  if (cues.length === 0) {
    return { activeViseme, weights };
  }

  const coarticulationPad = 0.022; // 22ms crisp coarticulation prevents simultaneous multi-vowel smearing
  for (let i = 0; i < cues.length; i += 1) {
    const cue = cues[i];
    if (cue.viseme === 'viseme_sil') continue;
    const mid = (cue.startTime + cue.endTime) * 0.5;
    const halfSpan = Math.max(0.032, (cue.endTime - cue.startTime) * 0.5 + coarticulationPad);
    const start = mid - halfSpan;
    const end = mid + halfSpan;
    if (elapsedSec < start || elapsedSec > end) continue;

    const span = Math.max(0.064, end - start);
    const norm = (elapsedSec - start) / span; // 0..1
    // Smooth cosine-bell envelope gives crisp articulation and distinct syllable peaks
    const sine = Math.sin(Math.PI * Math.min(1, Math.max(0, norm)));
    const envelope = Math.pow(sine, 0.95);
    const shaped = Math.min(1, envelope * cue.weight);

    if (shaped > 0.01) {
      weights[cue.viseme] = Math.max(weights[cue.viseme] ?? 0, shaped);
      if (shaped > strongest) {
        strongest = shaped;
        activeViseme = cue.viseme;
      }
    }
  }

  // Bilabial closure authority: when P/B/M peaks, close lips cleanly without harsh snap
  const pp = weights.viseme_PP ?? 0;
  if (pp > 0.38) {
    const suppress = 1 - Math.min(0.9, (pp - 0.34) * 1.45);
    for (const key of Object.keys(weights) as OculusViseme[]) {
      if (key !== 'viseme_PP') {
        weights[key] = (weights[key] ?? 0) * suppress;
      }
    }
    if (pp > 0.5) {
      activeViseme = 'viseme_PP';
    }
  }

  return { activeViseme, weights };
}
