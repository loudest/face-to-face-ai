import type { ZonosMoodPresetId, ZonosVoiceDesign } from '../core/types';

export interface ZonosAccentOption {
  id: string;
  label: string;
  tab: 'english' | 'world';
  regionLabel: string;
  range: [number, number];
  safe: [number, number];
  map: Record<string, number>;
  /** Normalized map coordinates (x, y in 0..100) for interactive English Accent Atlas. */
  mapPos?: { x: number; y: number };
}

export interface ZonosMoodPresetSpec {
  id: ZonosMoodPresetId;
  label: string;
  directionKey: string;
  defaultDose: number;
  maxDose: number;
  safeMax: number;
  /** Normalized pad coordinates matching Zyphra studio_bundle_mect60k_x10.json */
  valence: number;
  arousal: number;
}

export interface ZonosSliderSpec {
  key: keyof Pick<
    ZonosVoiceDesign,
    'projection' | 'pace' | 'chatty' | 'hesitation' | 'liveliness'
  >;
  label: string;
  poles: [string, string];
  range: [number, number];
  safe: [number, number];
  step: number;
}

export const ZONOS_ACCENT_OPTIONS: ZonosAccentOption[] = [
  // English accents (matches Zyphra ZONOS3-Mini Accent Atlas)
  {
    id: 'american',
    label: 'North America',
    tab: 'english',
    regionLabel: 'NORTH AMERICA',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_en.american': 1 },
    mapPos: { x: 25, y: 31 },
  },
  {
    id: 'scottish',
    label: 'Scotland',
    tab: 'english',
    regionLabel: 'BRITISH ISLES',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_en.scottish': 1 },
    mapPos: { x: 75, y: 20 },
  },
  {
    id: 'irish',
    label: 'Ireland',
    tab: 'english',
    regionLabel: 'BRITISH ISLES',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_en.irish': 1 },
    mapPos: { x: 65, y: 40 },
  },
  {
    id: 'welsh',
    label: 'Wales',
    tab: 'english',
    regionLabel: 'BRITISH ISLES',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_en.welsh': 1 },
    mapPos: { x: 75, y: 46 },
  },
  {
    id: 'british',
    label: 'England',
    tab: 'english',
    regionLabel: 'BRITISH ISLES',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_en.british': 1 },
    mapPos: { x: 85, y: 50 },
  },
  {
    id: 'indian',
    label: 'India',
    tab: 'english',
    regionLabel: 'SOUTH ASIA',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_en.indian': 1 },
    mapPos: { x: 46, y: 69 },
  },
  {
    id: 'australian',
    label: 'Australia',
    tab: 'english',
    regionLabel: 'AUSTRALIA',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_en.australian': 1 },
    mapPos: { x: 77, y: 80 },
  },
  // Other language accents (L1)
  {
    id: 'fra',
    label: 'French',
    tab: 'world',
    regionLabel: 'EUROPE',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_l1.fra': 1 },
  },
  {
    id: 'deu',
    label: 'German',
    tab: 'world',
    regionLabel: 'EUROPE',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_l1.deu': 1 },
  },
  {
    id: 'spa',
    label: 'Spanish',
    tab: 'world',
    regionLabel: 'EUROPE',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_l1.spa': 1 },
  },
  {
    id: 'por',
    label: 'Portuguese',
    tab: 'world',
    regionLabel: 'EUROPE',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_l1.por': 1 },
  },
  {
    id: 'pol',
    label: 'Polish',
    tab: 'world',
    regionLabel: 'EUROPE',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_l1.pol': 1 },
  },
  {
    id: 'hin',
    label: 'Hindi',
    tab: 'world',
    regionLabel: 'SOUTH ASIA',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_l1.hin': 1 },
  },
  {
    id: 'vie',
    label: 'Vietnamese',
    tab: 'world',
    regionLabel: 'EAST ASIA',
    range: [0, 2],
    safe: [0, 1.5],
    map: { 'accents_l1.vie': 1 },
  },
  {
    id: 'mandarin',
    label: 'Mandarin',
    tab: 'world',
    regionLabel: 'EAST ASIA',
    range: [0, 1.5],
    safe: [0, 1.5],
    map: { 'mandarin.cmn': 1, 'mandarin_hidden.cmn': 1 / 3 },
  },
];

export const ZONOS_TEXTURE_AXES: Array<{
  key: keyof Pick<ZonosVoiceDesign, 'deep' | 'bright' | 'husky' | 'raspy' | 'soft' | 'authority'>;
  label: string;
  directionKey: string;
}> = [
  { key: 'deep', label: 'Deep', directionKey: 'texture.deep' },
  { key: 'bright', label: 'Bright', directionKey: 'texture.shrill' },
  { key: 'husky', label: 'Husky', directionKey: 'texture.husky' },
  { key: 'raspy', label: 'Raspy', directionKey: 'texture.raspy' },
  { key: 'soft', label: 'Soft', directionKey: 'texture.soft' },
  { key: 'authority', label: 'Authority', directionKey: 'texture.authoritative' },
];

export const ZONOS_DELIVERY_SLIDERS: ZonosSliderSpec[] = [
  {
    key: 'projection',
    label: 'Projection',
    poles: ['whisper', 'loud'],
    range: [-3, 4],
    safe: [-1.5, 2],
    step: 0.1,
  },
  {
    key: 'pace',
    label: 'Pace',
    poles: ['slower', 'faster'],
    range: [-3, 3],
    safe: [-2, 2],
    step: 0.1,
  },
  {
    key: 'chatty',
    label: 'Read <-> chatty',
    poles: ['read', 'chatty'],
    range: [-5, 5],
    safe: [-4, 4],
    step: 0.1,
  },
  {
    key: 'hesitation',
    label: 'Hesitation',
    poles: ['fluent', 'hesitant'],
    range: [-8, 20],
    safe: [-8, 8],
    step: 0.5,
  },
  {
    key: 'liveliness',
    label: 'Liveliness',
    poles: ['flat', 'lively'],
    range: [-16, 16],
    safe: [-8, 8],
    step: 0.5,
  },
];

export const ZONOS_MOOD_PRESETS: ZonosMoodPresetSpec[] = [
  {
    id: 'angry',
    label: 'Angry',
    directionKey: 'emotions.angry',
    defaultDose: 4,
    maxDose: 6,
    safeMax: 4,
    valence: 0.21,
    arousal: 1.0,
  },
  {
    id: 'happy',
    label: 'Happy',
    directionKey: 'emotions.happy',
    defaultDose: 4,
    maxDose: 6,
    safeMax: 4,
    valence: 0.28,
    arousal: 0.86,
  },
  {
    id: 'scared',
    label: 'Scared',
    directionKey: 'emotions.scared',
    defaultDose: 12,
    maxDose: 14,
    safeMax: 12,
    valence: -0.09,
    arousal: 0.53,
  },
  {
    id: 'confused',
    label: 'Confused',
    directionKey: 'emotions.confused',
    defaultDose: 3,
    maxDose: 4,
    safeMax: 3,
    valence: -0.12,
    arousal: -0.15,
  },
  {
    id: 'calm',
    label: 'Calm',
    directionKey: 'emotions.serene',
    defaultDose: 4,
    maxDose: 8,
    safeMax: 6,
    valence: -0.28,
    arousal: -0.69,
  },
  {
    id: 'sad',
    label: 'Sad',
    directionKey: 'emotions.sad',
    defaultDose: 6,
    maxDose: 8,
    safeMax: 6,
    valence: -0.32,
    arousal: -0.74,
  },
];

export const ZONOS_STUDIO_PRESETS: Array<{
  id: string;
  label: string;
  patch: Partial<ZonosVoiceDesign>;
}> = [
  {
    id: 'chatty-podcaster',
    label: 'Chatty podcaster',
    patch: { mode: 'shape', chatty: 3, room: 1, liveliness: 4 },
  },
  {
    id: 'late-night-radio',
    label: 'Late-night radio',
    patch: { mode: 'shape', deep: 2, room: 3, pace: -0.8, projection: -0.6 },
  },
  {
    id: 'bbc-newsreader',
    label: 'BBC newsreader',
    patch: { mode: 'shape', accentId: 'british', accentStrength: 1.5, authority: 3, room: 2 },
  },
  {
    id: 'soft-irish',
    label: 'Soft-spoken Irish',
    patch: { mode: 'shape', gender: 1, accentId: 'irish', accentStrength: 1.5, soft: 3 },
  },
  {
    id: 'young-australian',
    label: 'Young Australian',
    patch: { mode: 'shape', age: -1.5, accentId: 'australian', accentStrength: 1.5, intonation: 1 },
  },
  {
    id: 'elderly-scottish',
    label: 'Scottish narrator',
    patch: { mode: 'shape', age: 1.5, accentId: 'scottish', accentStrength: 1.5, deep: 2, intonation: -1 },
  },
];

export const DEFAULT_ZONOS_VOICE_DESIGN: ZonosVoiceDesign = {
  mode: 'shape',
  gender: 0,
  age: 0,
  pitch: 0,
  intonation: 0,
  accentId: null,
  accentStrength: 0,
  deep: 0,
  bright: 0,
  husky: 0,
  raspy: 0,
  soft: 0,
  authority: 0,
  room: 0,
  projection: 0,
  pace: 0,
  chatty: 0,
  hesitation: 0,
  liveliness: 0,
  valence: 0,
  arousal: 0,
  moodPreset: null,
  moodDose: 0,
};

export const SARAH_DEFAULT_ZONOS_VOICE_DESIGN: ZonosVoiceDesign = {
  mode: 'shape',
  gender: -0.8,
  age: -1.1,
  pitch: -0.5,
  intonation: 0.9,
  accentId: 'australian',
  accentStrength: 1.45,
  deep: 0,
  bright: 0,
  husky: 0,
  raspy: 0,
  soft: 0,
  authority: 1.7,
  room: 3.8,
  projection: 1.4,
  pace: 1.4,
  chatty: 0,
  hesitation: -2,
  liveliness: 5,
  valence: 0,
  arousal: 0,
  moodPreset: null,
  moodDose: 0,
};

export const MARK_DEFAULT_ZONOS_VOICE_DESIGN: ZonosVoiceDesign = {
  mode: 'shape',
  gender: -0.9,
  age: 0.5,
  pitch: -0.2,
  intonation: 1.1,
  accentId: 'spa',
  accentStrength: 1.35,
  deep: 4,
  bright: 2,
  husky: 1.6,
  raspy: 1,
  soft: 1.4,
  authority: 3.6,
  room: 3.4,
  projection: 0.2,
  pace: 0,
  chatty: 3.2,
  hesitation: 1.5,
  liveliness: 4,
  valence: 1.6,
  arousal: 0.6,
  moodPreset: 'happy',
  moodDose: 1.5,
};

export const ANNA_DEFAULT_ZONOS_VOICE_DESIGN: ZonosVoiceDesign = {
  mode: 'shape',
  gender: 0.6,
  age: -1.9,
  pitch: -2,
  intonation: 0.3,
  accentId: 'welsh',
  accentStrength: 0.85,
  deep: 1.6,
  bright: 4.8,
  husky: 0,
  raspy: 0,
  soft: 1.8,
  authority: 2.4,
  room: 4,
  projection: 0,
  pace: 1.3,
  chatty: 3.3,
  hesitation: -4,
  liveliness: 0,
  valence: 0,
  arousal: 0,
  moodPreset: null,
  moodDose: 0,
};

export const KIARA_DEFAULT_ZONOS_VOICE_DESIGN: ZonosVoiceDesign = {
  mode: 'shape',
  gender: 0.55,
  age: -1.4,
  pitch: -1.4,
  intonation: 0.65,
  accentId: 'us',
  accentStrength: 0.6,
  deep: 2.2,
  bright: 2.8,
  husky: 1.6,
  raspy: 0,
  soft: 2.0,
  authority: 1.8,
  room: 3.0,
  projection: 0.5,
  pace: 0.6,
  chatty: 2.8,
  hesitation: -3.2,
  liveliness: 0.8,
  valence: 0.6,
  arousal: 0.2,
  moodPreset: null,
  moodDose: 0,
};

export function createDefaultZonosVoiceDesign(): ZonosVoiceDesign {
  return { ...DEFAULT_ZONOS_VOICE_DESIGN };
}

export function getDefaultZonosVoiceDesignForPersona(personaId?: string): ZonosVoiceDesign {
  const normalized = (personaId ?? '').trim().toLowerCase();
  if (normalized === 'sarah') {
    return { ...SARAH_DEFAULT_ZONOS_VOICE_DESIGN };
  }
  if (normalized === 'mark') {
    return { ...MARK_DEFAULT_ZONOS_VOICE_DESIGN };
  }
  if (normalized === 'anna') {
    return { ...ANNA_DEFAULT_ZONOS_VOICE_DESIGN };
  }
  if (normalized === 'kiara') {
    return { ...KIARA_DEFAULT_ZONOS_VOICE_DESIGN };
  }
  return createDefaultZonosVoiceDesign();
}

export function areZonosVoiceDesignsEqual(
  a: ZonosVoiceDesign,
  b: ZonosVoiceDesign,
): boolean {
  const eqNum = (x: number, y: number) => Math.abs(x - y) < 1e-4;
  return (
    a.mode === b.mode &&
    eqNum(a.gender, b.gender) &&
    eqNum(a.age, b.age) &&
    eqNum(a.pitch, b.pitch) &&
    eqNum(a.intonation, b.intonation) &&
    a.accentId === b.accentId &&
    eqNum(a.accentStrength, b.accentStrength) &&
    eqNum(a.deep, b.deep) &&
    eqNum(a.bright, b.bright) &&
    eqNum(a.husky, b.husky) &&
    eqNum(a.raspy, b.raspy) &&
    eqNum(a.soft, b.soft) &&
    eqNum(a.authority, b.authority) &&
    eqNum(a.room, b.room) &&
    eqNum(a.projection, b.projection) &&
    eqNum(a.pace, b.pace) &&
    eqNum(a.chatty, b.chatty) &&
    eqNum(a.hesitation, b.hesitation) &&
    eqNum(a.liveliness, b.liveliness) &&
    eqNum(a.valence, b.valence) &&
    eqNum(a.arousal, b.arousal) &&
    a.moodPreset === b.moodPreset &&
    eqNum(a.moodDose, b.moodDose)
  );
}

export function normalizeZonosVoiceDesign(
  raw?: Partial<ZonosVoiceDesign> | null,
): ZonosVoiceDesign {
  if (!raw || typeof raw !== 'object') {
    return createDefaultZonosVoiceDesign();
  }
  const num = (v: unknown, min: number, max: number, fallback = 0): number => {
    if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
    return Math.round(Math.min(max, Math.max(min, v)) * 100) / 100;
  };
  const validAccent =
    typeof raw.accentId === 'string' && ZONOS_ACCENT_OPTIONS.some((a) => a.id === raw.accentId)
      ? raw.accentId
      : null;
  const accentSpec = validAccent
    ? ZONOS_ACCENT_OPTIONS.find((a) => a.id === validAccent)
    : undefined;
  const validMood =
    typeof raw.moodPreset === 'string' &&
    ZONOS_MOOD_PRESETS.some((m) => m.id === raw.moodPreset)
      ? (raw.moodPreset as ZonosMoodPresetId)
      : null;
  const moodSpec = validMood
    ? ZONOS_MOOD_PRESETS.find((m) => m.id === validMood)
    : undefined;

  return {
    mode: raw.mode === 'keep' ? 'keep' : 'shape',
    gender: num(raw.gender, -3, 3),
    age: num(raw.age, -3, 3),
    pitch: num(raw.pitch, -3, 3),
    intonation: num(raw.intonation, -3, 3),
    accentId: validAccent,
    accentStrength: validAccent ? num(raw.accentStrength, 0, accentSpec?.range[1] ?? 2) : 0,
    deep: num(raw.deep, 0, 6),
    bright: num(raw.bright, 0, 6),
    husky: num(raw.husky, 0, 6),
    raspy: num(raw.raspy, 0, 6),
    soft: num(raw.soft, 0, 6),
    authority: num(raw.authority, 0, 6),
    room: num(raw.room, -4, 6),
    projection: num(raw.projection, -3, 4),
    pace: num(raw.pace, -3, 3),
    chatty: num(raw.chatty, -5, 5),
    hesitation: num(raw.hesitation, -8, 20),
    liveliness: num(raw.liveliness, -16, 16),
    valence: num(raw.valence, -6, 6),
    arousal: num(raw.arousal, -6, 6),
    moodPreset: validMood,
    moodDose: validMood ? num(raw.moodDose, 0, moodSpec?.maxDose ?? 8) : 0,
  };
}

/**
 * Converts a UI ZonosVoiceDesign into Zyphra ZONOS3-Mini steering doses (`<set>.<direction> -> float`).
 * When mode === 'keep' ("Keep as is"), raw speaker-embedding moves (WHO, Accent, Texture, Room)
 * are omitted so only Delivery and Mood steer the voice.
 */
export function computeZonosControls(design: ZonosVoiceDesign): Record<string, number> {
  const out: Record<string, number> = {};
  const add = (key: string, val: number) => {
    if (!Number.isFinite(val) || Math.abs(val) < 1e-4) return;
    out[key] = Math.round(((out[key] ?? 0) + val) * 10000) / 10000;
    if (Math.abs(out[key]) < 1e-4) delete out[key];
  };

  if (design.mode === 'shape') {
    // WHO (raw speaker embedding)
    add('identity.gender', design.gender);
    add('identity.age', design.age);
    add('pitch.pitch', design.pitch);
    add('pitch.pitch_range', design.intonation);

    // ACCENT (raw speaker embedding + mandarin hidden)
    if (design.accentId && design.accentStrength > 0) {
      const spec = ZONOS_ACCENT_OPTIONS.find((a) => a.id === design.accentId);
      if (spec) {
        for (const [dirId, weight] of Object.entries(spec.map)) {
          add(dirId, weight * design.accentStrength);
        }
      }
    }

    // TEXTURE (raw speaker embedding)
    for (const axis of ZONOS_TEXTURE_AXES) {
      add(axis.directionKey, design[axis.key]);
    }

    // ROOM (raw speaker embedding)
    add('room.clean', design.room);
  }

  // DELIVERY (Full AttnRes hidden-space L9.attn)
  if (design.projection < 0) {
    add('delivery.whisper', -design.projection);
  } else if (design.projection > 0) {
    add('delivery.loud', design.projection);
  }
  add('delivery.tempo', design.pace);
  add('delivery.conversational', design.chatty);
  add('disfluency.disfluent', design.hesitation);
  add('expressive.expressive', design.liveliness);

  // MOOD (Full AttnRes hidden-space L9.attn)
  add('mood.valence', design.valence);
  add('mood.arousal', design.arousal);
  if (design.moodPreset && design.moodDose > 0) {
    const mood = ZONOS_MOOD_PRESETS.find((m) => m.id === design.moodPreset);
    if (mood) {
      add(mood.directionKey, design.moodDose);
    }
  }

  return out;
}

const IDENTITY_CURVES: Record<string, [number, number][]> = {
  gender: [[0, 0.894], [1, 0.689], [2, 0.561], [3, 0.473]],
  age: [[0, 0.894], [1, 0.818], [2, 0.689], [3, 0.589]],
  pitch: [[0, 0.946], [1, 0.903], [2, 0.845], [3, 0.749]],
  intonation: [[0, 0.946], [1, 0.914], [2, 0.892], [3, 0.86]],
  deep: [[0, 0.946], [2, 0.901], [4, 0.808]],
  bright: [[0, 0.946], [2, 0.867], [4, 0.695]],
  husky: [[0, 0.946], [2, 0.905], [4, 0.85]],
  raspy: [[0, 0.946], [2, 0.852], [4, 0.643]],
  soft: [[0, 0.946], [2, 0.881], [4, 0.761]],
  authority: [[0, 0.946], [2, 0.875], [4, 0.765]],
  room: [[0, 0.946], [2, 0.904], [4, 0.86], [8, 0.685]],
  accent: [[0, 0.943], [1, 0.865], [1.5, 0.81], [2, 0.75]],
  projection: [[0, 0.946], [1, 0.901], [2, 0.816], [4, 0.667]],
  pace: [[0, 0.946], [1, 0.907], [2, 0.866], [4, 0.753]],
  chatty: [[0, 0.946], [1, 0.918], [2, 0.919], [4, 0.899]],
  hesitation: [[0, 0.946], [4, 0.918], [8, 0.911], [16, 0.88]],
  liveliness: [[0, 0.946], [4, 0.917], [8, 0.908], [16, 0.865]],
};

function piecewise(pts: [number, number][], x: number): number {
  if (x <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i += 1) {
    if (x <= pts[i][0]) {
      const t = (x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]);
      return pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1]);
    }
  }
  return pts[pts.length - 1][1];
}

export function estimateZonosIdentity(design: ZonosVoiceDesign): {
  score: number;
  label: 'Same person' | 'Close' | 'New person';
} {
  let k = 0.95;
  const apply = (curveKey: string, mag: number) => {
    if (mag <= 0) return;
    const c = IDENTITY_CURVES[curveKey];
    if (!c) return;
    k *= piecewise(c, mag) / (c[0][1] || 1);
  };

  if (design.mode === 'shape') {
    apply('gender', Math.abs(design.gender));
    apply('age', Math.abs(design.age));
    apply('pitch', Math.abs(design.pitch));
    apply('intonation', Math.abs(design.intonation));
    apply('deep', design.deep);
    apply('bright', design.bright);
    apply('husky', design.husky);
    apply('raspy', design.raspy);
    apply('soft', design.soft);
    apply('authority', design.authority);
    apply('room', Math.abs(design.room));
    if (design.accentId && design.accentStrength > 0) {
      apply('accent', design.accentStrength);
    }
  }
  apply('projection', Math.abs(design.projection));
  apply('pace', Math.abs(design.pace));
  apply('chatty', Math.abs(design.chatty));
  apply('hesitation', Math.abs(design.hesitation));
  apply('liveliness', Math.abs(design.liveliness));

  const score = Math.max(0, Math.min(1, k));
  const threshold = 0.72;
  const label: 'Same person' | 'Close' | 'New person' =
    score < threshold ? 'New person' : score >= threshold + 0.1 ? 'Same person' : 'Close';
  return { score, label };
}

export function countActiveZonosControls(design: ZonosVoiceDesign): number {
  return Object.keys(computeZonosControls(design)).length;
}

/**
 * Rolls a fresh synthetic voice character inside safe ranges (WHO + 1-2 texture/room + optional mild accent),
 * leaving Delivery and Mood neutral (matching Zyphra ZONOS3 Studio's Roll a voice behavior).
 */
export function rollZonosVoiceDesign(rng: () => number = Math.random): ZonosVoiceDesign {
  const next = createDefaultZonosVoiceDesign();
  const rnd = (lo: number, hi: number, scale = 0.5) =>
    Math.round((lo + (hi - lo) * rng()) * scale * 10) / 10;

  next.gender = rnd(-2, 2, 0.55);
  next.age = rnd(-2, 2, 0.55);
  next.pitch = rnd(-2, 2, 0.45);
  next.intonation = rnd(-2, 2, 0.5);

  const texturePool = [...ZONOS_TEXTURE_AXES];
  const picks = 1 + Math.floor(rng() * 2);
  for (let i = 0; i < picks; i += 1) {
    const idx = Math.floor(rng() * texturePool.length);
    const chosen = texturePool.splice(idx, 1)[0];
    if (chosen) {
      next[chosen.key] = rnd(0.5, 4, 0.55);
    }
  }

  if (rng() < 0.4) {
    next.room = rnd(-2, 4, 0.5);
  }
  if (rng() < 0.4) {
    const englishAccents = ZONOS_ACCENT_OPTIONS.filter((a) => a.tab === 'english');
    const accent = englishAccents[Math.floor(rng() * englishAccents.length)];
    if (accent) {
      next.accentId = accent.id;
      next.accentStrength = Math.round((0.35 + 0.65 * rng()) * 100) / 100;
    }
  }
  return next;
}
