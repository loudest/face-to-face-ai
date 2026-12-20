import type { EmotionState, GestureType, ParsedCueEvent } from './types';

const MOOD_MAP: Record<string, EmotionState> = {
  neutral: 'neutral',
  calm: 'neutral',
  relaxed: 'neutral',
  warm: 'warm',
  empathetic: 'warm',
  kind: 'warm',
  friendly: 'warm',
  encouraging: 'warm',
  curious: 'curious',
  interested: 'curious',
  intrigued: 'curious',
  attentive: 'curious',
  amused: 'amused',
  happy: 'amused',
  playful: 'amused',
  smiling: 'amused',
  cheerful: 'amused',
  thoughtful: 'thoughtful',
  reflective: 'thoughtful',
  thinking: 'thoughtful',
  focused: 'thoughtful',
  serious: 'thoughtful',
};

const GESTURE_MAP: Record<string, GestureType> = {
  nod: 'nod',
  nods: 'nod',
  agree: 'nod',
  tilt: 'tilt',
  headtilt: 'tilt',
  head_tilt: 'tilt',
  smile: 'smile',
  blink: 'blink',
};

const MAX_TAG_BUFFER_LENGTH = 36;
const KNOWN_PREFIXES = ['mood:', 'gesture:', 'emotion:', 'tone:'];

export interface CueParseOutput {
  cleanText: string;
  cues: ParsedCueEvent[];
}

interface ThinkBlockRule {
  open: string;
  closes: readonly string[];
}

const THINK_BLOCK_RULES: readonly ThinkBlockRule[] = [
  { open: '<think>', closes: ['</think>'] },
  { open: '<thinking>', closes: ['</thinking>'] },
  { open: '<thought>', closes: ['</thought>'] },
  { open: '<reasoning>', closes: ['</reasoning>'] },
  { open: '<|thought|>', closes: ['<|/thought|>', '<|thought|>', '<|end_of_thought|>'] },
  { open: '<|begin_of_thought|>', closes: ['<|end_of_thought|>'] },
  { open: '<|channel>thought', closes: ['<channel|>'] },
  { open: '<|channel|>thought', closes: ['<channel|>', '<|end|>', '<|channel|>final'] },
  { open: '<|channel|>analysis', closes: ['<|channel|>final', '<|end|>', '<channel|>'] },
];

const ORPHAN_CLOSE_TAGS: readonly string[] = [
  '</think>',
  '</thinking>',
  '</thought>',
  '</reasoning>',
  '<|/thought|>',
  '<|end_of_thought|>',
  '<channel|>',
  '<|channel|>final',
  '<|message|>',
];

const ALL_PREFIX_MARKERS: readonly string[] = [
  ...THINK_BLOCK_RULES.map((r) => r.open),
  ...ORPHAN_CLOSE_TAGS,
];

/**
 * Streaming filter that strips hidden chain-of-thought blocks across arbitrary
 * token boundaries (Qwen/DeepSeek `<think>`, Gemma 4 `<|channel>thought...<channel|>`
 * and `<|thought|>...<|/thought|>`, `<thought>`, `<|begin_of_thought|>`) plus stray
 * closing tags when a chat template prefilled the opening tag.
 */
export class ThinkBlockFilter {
  private activeCloses: readonly string[] | null = null;
  private tail = '';
  private _sawThinkBlock = false;

  public get sawThinkBlock(): boolean {
    return this._sawThinkBlock;
  }

  public get isInsideThinkBlock(): boolean {
    return this.activeCloses !== null;
  }

  public reset(): void {
    this.activeCloses = null;
    this.tail = '';
    this._sawThinkBlock = false;
  }

  public push(input: string): string {
    if (!input) return '';
    let buf = this.tail + input;
    this.tail = '';
    let out = '';

    while (buf.length > 0) {
      if (this.activeCloses) {
        const lower = buf.toLowerCase();
        let bestIdx = -1;
        let bestCloseLen = 0;
        for (const closeTag of this.activeCloses) {
          const idx = lower.indexOf(closeTag);
          if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
            bestIdx = idx;
            bestCloseLen = closeTag.length;
          }
        }
        if (bestIdx === -1) {
          const maxCloseLen = Math.max(...this.activeCloses.map((c) => c.length));
          this.tail = buf.slice(-(maxCloseLen - 1));
          return out;
        }
        buf = buf.slice(bestIdx + bestCloseLen);
        this.activeCloses = null;
        continue;
      }

      const lower = buf.toLowerCase();
      let bestIdx = -1;
      let bestOpenLen = 0;
      let bestCloses: readonly string[] | null = null;
      let isOrphanClose = false;

      for (const rule of THINK_BLOCK_RULES) {
        const idx = lower.indexOf(rule.open);
        if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
          bestIdx = idx;
          bestOpenLen = rule.open.length;
          bestCloses = rule.closes;
          isOrphanClose = false;
        }
      }

      for (const orphan of ORPHAN_CLOSE_TAGS) {
        const idx = lower.indexOf(orphan);
        if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
          bestIdx = idx;
          bestOpenLen = orphan.length;
          bestCloses = null;
          isOrphanClose = true;
        }
      }

      if (bestIdx === -1) {
        // Retain trailing partial opening or orphan-closing tag prefix (e.g. "<thi", "<|chan", "</th")
        const lastLt = buf.lastIndexOf('<');
        if (lastLt !== -1) {
          const tailLower = lower.slice(lastLt);
          if (ALL_PREFIX_MARKERS.some((marker) => marker.startsWith(tailLower))) {
            out += buf.slice(0, lastLt);
            this.tail = buf.slice(lastLt);
            return out;
          }
        }
        out += buf;
        return out;
      }

      out += buf.slice(0, bestIdx);
      buf = buf.slice(bestIdx + bestOpenLen);
      if (isOrphanClose) {
        this._sawThinkBlock = true;
      } else if (bestCloses) {
        this._sawThinkBlock = true;
        this.activeCloses = bestCloses;
      }
    }

    return out;
  }

  public flush(): string {
    const remaining = !this.activeCloses ? this.tail : '';
    this.tail = '';
    this.activeCloses = null;
    if (!remaining) return '';
    // Drop dangling partial think tag marker at stream end
    const lower = remaining.toLowerCase();
    if (
      lower.startsWith('<') &&
      ALL_PREFIX_MARKERS.some((marker) => marker.startsWith(lower))
    ) {
      return '';
    }
    return remaining;
  }
}

/**
 * Streaming parser that extracts inline LLM stage tags such as
 * [mood:warm] or [gesture:nod] across arbitrary token boundaries
 * and strips them completely before text reaches TTS or transcript display.
 */
export class CueTagParser {
  private pending = '';
  private readonly thinkFilter = new ThinkBlockFilter();

  public get sawThinkBlock(): boolean {
    return this.thinkFilter.sawThinkBlock;
  }

  public reset(): void {
    this.pending = '';
    this.thinkFilter.reset();
  }

  public push(token: string): CueParseOutput {
    if (!token) {
      return { cleanText: '', cues: [] };
    }

    const withoutThink = this.thinkFilter.push(token);
    if (!withoutThink) {
      return { cleanText: '', cues: [] };
    }

    this.pending += withoutThink;
    let cleanText = '';
    const cues: ParsedCueEvent[] = [];

    while (this.pending.length > 0) {
      const openIdx = this.pending.indexOf('[');
      if (openIdx === -1) {
        cleanText += this.pending;
        this.pending = '';
        break;
      }

      if (openIdx > 0) {
        cleanText += this.pending.slice(0, openIdx);
        this.pending = this.pending.slice(openIdx);
      }

      const closeIdx = this.pending.indexOf(']');
      if (closeIdx === -1) {
        const inner = this.pending.slice(1).toLowerCase();
        const couldBeCue =
          inner.length === 0 ||
          KNOWN_PREFIXES.some(
            (prefix) => prefix.startsWith(inner) || inner.startsWith(prefix),
          );

        if (!couldBeCue || this.pending.length > MAX_TAG_BUFFER_LENGTH) {
          // Not a cue tag; release the '[' and continue scanning
          cleanText += this.pending[0];
          this.pending = this.pending.slice(1);
          continue;
        }
        // Wait for more tokens to finish this potential tag
        break;
      }

      const rawTag = this.pending.slice(1, closeIdx).trim();
      const parsed = this.tryParseTag(rawTag);
      if (parsed) {
        if (parsed.event) {
          cues.push(parsed.event);
        }
        this.pending = this.pending.slice(closeIdx + 1);
      } else {
        // Keep ordinary bracketed text intact
        cleanText += this.pending.slice(0, closeIdx + 1);
        this.pending = this.pending.slice(closeIdx + 1);
      }
    }

    return { cleanText, cues };
  }

  public flush(): CueParseOutput {
    const flushedThink = this.thinkFilter.flush();
    if (flushedThink) {
      this.pending += flushedThink;
    }

    const remaining = this.pending;
    this.pending = '';
    if (!remaining) {
      return { cleanText: '', cues: [] };
    }
    // Discard dangling partial cue tag like "[mood:wa" at end of interrupted stream
    const lower = remaining.toLowerCase();
    if (
      lower.startsWith('[') &&
      KNOWN_PREFIXES.some((p) => lower.slice(1).startsWith(p) || p.startsWith(lower.slice(1)))
    ) {
      return { cleanText: '', cues: [] };
    }
    return { cleanText: remaining, cues: [] };
  }

  private tryParseTag(rawTag: string): { matched: true; event: ParsedCueEvent | null } | null {
    const colonIdx = rawTag.indexOf(':');
    if (colonIdx === -1) return null;

    const key = rawTag.slice(0, colonIdx).trim().toLowerCase();
    const val = rawTag.slice(colonIdx + 1).trim().toLowerCase();

    if (key === 'mood' || key === 'emotion' || key === 'tone') {
      const mood = MOOD_MAP[val] ?? null;
      return {
        matched: true,
        event: mood ? { type: 'mood', mood } : null,
      };
    }

    if (key === 'gesture') {
      const gesture = GESTURE_MAP[val] ?? null;
      return {
        matched: true,
        event: gesture ? { type: 'gesture', gesture } : null,
      };
    }

    return null;
  }
}

/**
 * Convenience helper to strip all cue tags and hidden thought blocks from a complete string.
 */
export function stripCueTags(text: string): string {
  const parser = new CueTagParser();
  const a = parser.push(text);
  const b = parser.flush();
  return (a.cleanText + b.cleanText).replace(/\s{2,}/g, ' ').trim();
}
