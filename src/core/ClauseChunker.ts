const ABBREVIATIONS = new Set([
  'mr',
  'mrs',
  'ms',
  'dr',
  'prof',
  'sr',
  'jr',
  'vs',
  'etc',
  'eg',
  'ie',
  'st',
  'fig',
]);

export interface ClauseChunkerConfig {
  /** Number of sentences in the very first chunk for fast time-to-first-audio (default: 1). */
  firstChunkSentences?: number;
  /** Number of complete sentences grouped into each subsequent chunk (default: 2 = every other sentence). */
  sentencesPerChunk?: number;
  /** Minimum characters before flushing the first chunk on a clause comma/semicolon. */
  firstChunkClauseMinChars?: number;
  /** Minimum characters before flushing the first chunk on a sentence period/exclamation/question. */
  minFirstSentenceChars?: number;
  /** Minimum characters before flushing subsequent chunks on sentence end. */
  minSentenceChars?: number;
  /** Maximum characters before forcing a split at the nearest sentence or word boundary. */
  maxChunkChars?: number;
}

/**
 * Standard persona-agnostic speech chunking configuration for 100% local in-browser
 * ZONOS3-Mini synthesis. Keeps complete multi-sentence replies and stories unified in
 * a single continuous synthesis pass (up to 1600 chars, ~100s of speech, safely inside
 * ZONOS3-Mini's 2000-frame / ~133s ceiling) so there are zero mid-story prosody resets
 * or fade-out / fade-in seams.
 */
export const STANDARD_SPEECH_CHUNKING_CONFIG: Readonly<Required<ClauseChunkerConfig>> = {
  firstChunkSentences: 100,
  sentencesPerChunk: 100,
  firstChunkClauseMinChars: 1600,
  minFirstSentenceChars: 1,
  minSentenceChars: 1,
  maxChunkChars: 1600,
};

/**
 * Compact sentence-level chunking for in-browser ZONOS3-Mini on mobile/iOS browsers.
 * Keeps each synthesis pass concise (~1-2 sentences, <= 240 chars, ~6-9 s) so stacked
 * hidden-space AttnRes voice steering never drifts into pitch/loudness runaway on long
 * replies, while also improving Time-to-First-Audio on mobile GPUs.
 */
export const MOBILE_ZONOS_SPEECH_CHUNKING_CONFIG: Readonly<Required<ClauseChunkerConfig>> = {
  firstChunkSentences: 1,
  sentencesPerChunk: 2,
  firstChunkClauseMinChars: 135,
  minFirstSentenceChars: 12,
  minSentenceChars: 16,
  maxChunkChars: 240,
};

/**
 * Short sentence-level chunking for browser SpeechSynthesis (especially iOS WebKit),
 * which silently drops or stalls on long utterances (> ~180-200 chars) and benefits from
 * immediate first-sentence Time-to-First-Audio.
 */
export const WEBSPEECH_CHUNKING_CONFIG: Readonly<Required<ClauseChunkerConfig>> = {
  firstChunkSentences: 1,
  sentencesPerChunk: 1,
  firstChunkClauseMinChars: 48,
  minFirstSentenceChars: 8,
  minSentenceChars: 12,
  maxChunkChars: 160,
};

/**
 * Incremental streaming sentence/clause chunker engineered to balance
 * Time-to-First-Audio (TTFA) with fluid multi-sentence natural prosody.
 */
export class ClauseChunker {
  private buffer = '';
  private emittedCount = 0;
  private readonly firstChunkSentences: number;
  private readonly sentencesPerChunk: number;
  private readonly firstChunkClauseMinChars: number;
  private readonly minFirstSentenceChars: number;
  private readonly minSentenceChars: number;
  private readonly maxChunkChars: number;

  constructor(config: ClauseChunkerConfig = {}) {
    this.sentencesPerChunk = Math.max(
      1,
      Math.floor(config.sentencesPerChunk ?? STANDARD_SPEECH_CHUNKING_CONFIG.sentencesPerChunk),
    );
    this.firstChunkSentences = Math.max(
      1,
      Math.floor(
        config.firstChunkSentences ??
          (this.sentencesPerChunk === 1 ? 1 : STANDARD_SPEECH_CHUNKING_CONFIG.firstChunkSentences),
      ),
    );
    this.firstChunkClauseMinChars =
      config.firstChunkClauseMinChars ??
      (this.sentencesPerChunk === 1 ? 34 : STANDARD_SPEECH_CHUNKING_CONFIG.firstChunkClauseMinChars);
    this.minFirstSentenceChars =
      config.minFirstSentenceChars ??
      (this.sentencesPerChunk === 1 ? 10 : STANDARD_SPEECH_CHUNKING_CONFIG.minFirstSentenceChars);
    this.minSentenceChars =
      config.minSentenceChars ??
      (this.sentencesPerChunk === 1 ? 16 : STANDARD_SPEECH_CHUNKING_CONFIG.minSentenceChars);
    this.maxChunkChars =
      config.maxChunkChars ??
      (this.sentencesPerChunk === 1 ? 185 : STANDARD_SPEECH_CHUNKING_CONFIG.maxChunkChars);
  }

  public reset(): void {
    this.buffer = '';
    this.emittedCount = 0;
  }

  public push(text: string): string[] {
    if (!text) return [];
    this.buffer += sanitizeForSpeech(text);
    const chunks: string[] = [];

    while (true) {
      const splitIndex = this.findSplitIndex();
      if (splitIndex === -1) break;

      const candidate = normalizeWhitespace(this.buffer.slice(0, splitIndex));
      this.buffer = this.buffer.slice(splitIndex).replace(/^\s+/, '');

      if (candidate.length > 0 && hasSpeakableContent(candidate)) {
        chunks.push(candidate);
        this.emittedCount += 1;
      }
    }

    return chunks;
  }

  public flush(): string[] {
    const remaining = normalizeWhitespace(this.buffer);
    this.buffer = '';
    if (remaining.length > 0 && hasSpeakableContent(remaining)) {
      this.emittedCount += 1;
      return [remaining];
    }
    return [];
  }

  private collectSentenceBoundaries(buf: string): number[] {
    const boundaries: number[] = [];
    let lastEnd = 0;

    let i = 0;
    while (i < buf.length - 1) {
      const ch = buf[i];

      if (ch === '\n') {
        const segment = buf.slice(lastEnd, i).trim();
        let end = i + 1;
        while (end < buf.length && (buf[end] === '\n' || buf[end] === ' ')) {
          end += 1;
        }
        if (segment.length >= 2 && hasSpeakableContent(segment)) {
          boundaries.push(i + 1);
          lastEnd = end;
        }
        i = end;
        continue;
      }

      if (ch === '!' || ch === '?' || ch === '.') {
        if (ch === '.') {
          const isEllipsis = buf[i + 1] === '.' || (i > 0 && buf[i - 1] === '.');
          const isDecimal = i > 0 && /\d/.test(buf[i - 1]) && /\d/.test(buf[i + 1]);
          if (isEllipsis || isDecimal) {
            i += 1;
            continue;
          }
          const prevWordMatch = buf.slice(0, i).match(/([A-Za-z]+)$/);
          const prevWord = prevWordMatch ? prevWordMatch[1].toLowerCase() : '';
          if (ABBREVIATIONS.has(prevWord)) {
            i += 1;
            continue;
          }
        }

        // Consume repeated terminal punctuation (e.g., "?!" or "!!")
        let end = i + 1;
        while (end < buf.length && (buf[end] === '.' || buf[end] === '!' || buf[end] === '?')) {
          end += 1;
        }
        // Consume immediately following closing quotes or parenthesis
        while (
          end < buf.length &&
          (buf[end] === '"' || buf[end] === "'" || buf[end] === ')')
        ) {
          end += 1;
        }

        // Require whitespace/newline after the sentence end so partial tokens/URLs never split early
        if (end < buf.length && (buf[end] === ' ' || buf[end] === '\n')) {
          const segment = buf.slice(lastEnd, end).trim();
          if (hasSpeakableContent(segment)) {
            boundaries.push(end);
            let nextStart = end;
            while (
              nextStart < buf.length &&
              (buf[nextStart] === ' ' || buf[nextStart] === '\n')
            ) {
              nextStart += 1;
            }
            lastEnd = nextStart;
            i = nextStart;
            continue;
          }
        }
      }

      i += 1;
    }

    return boundaries;
  }

  private findSplitIndex(): number {
    const buf = this.buffer;
    if (buf.length < 4) return -1;

    const boundaries = this.collectSentenceBoundaries(buf);
    const minLen =
      this.emittedCount === 0 ? this.minFirstSentenceChars : this.minSentenceChars;
    const targetSentences =
      this.emittedCount === 0 ? this.firstChunkSentences : this.sentencesPerChunk;

    // 1. Sentence-grouped mode (default: chunk 0 emits sentence 1 fast; chunks 1+ pair 2 sentences)
    if (this.sentencesPerChunk > 1) {
      if (boundaries.length >= targetSentences) {
        for (let idx = targetSentences - 1; idx < boundaries.length; idx += 1) {
          const end = boundaries[idx];
          if (buf.slice(0, end).trim().length >= minLen) {
            return end;
          }
        }
      }

      // Fast first-clause split on unusually long opening sentences (> firstChunkClauseMinChars)
      // so long story replies start speaking without waiting for a 30+ word opening sentence.
      if (
        this.emittedCount === 0 &&
        boundaries.length === 0 &&
        buf.length >= this.firstChunkClauseMinChars
      ) {
        for (let i = this.firstChunkClauseMinChars - 1; i < buf.length - 1; i += 1) {
          const ch = buf[i];
          const next = buf[i + 1];
          if ((ch === ',' || ch === ';' || ch === ':') && (next === ' ' || next === '\n')) {
            return i + 1;
          }
        }
      }

      // Safety ceiling for unusually long run-on passages before the target sentence ends
      if (buf.length >= this.maxChunkChars) {
        // Prefer splitting cleanly at the latest completed sentence boundary before maxChunkChars
        for (let idx = boundaries.length - 1; idx >= 0; idx -= 1) {
          if (boundaries[idx] <= this.maxChunkChars && boundaries[idx] >= 20) {
            return boundaries[idx];
          }
        }
        // Otherwise fall back to the last comma/semicolon/colon before maxChunkChars
        for (let i = Math.min(this.maxChunkChars, buf.length - 1) - 1; i >= 40; i -= 1) {
          const ch = buf[i];
          const next = buf[i + 1];
          if ((ch === ',' || ch === ';' || ch === ':') && (next === ' ' || next === '\n')) {
            return i + 1;
          }
        }
        const lastSpace = buf.lastIndexOf(' ', this.maxChunkChars);
        if (lastSpace > 20) {
          return lastSpace + 1;
        }
        return this.maxChunkChars;
      }

      return -1;
    }

    // Single-sentence / low-latency clause mode (sentencesPerChunk === 1)
    if (buf.length < 8) return -1;

    for (const end of boundaries) {
      const pieceLen = buf.slice(0, end).trim().length;
      if (pieceLen >= minLen) {
        return end;
      }
    }

    // 2. For long run-on clauses without a sentence boundary, split on comma/semicolon/colon
    const clauseThreshold =
      this.emittedCount === 0
        ? this.firstChunkClauseMinChars
        : Math.max(95, this.minSentenceChars);
    if (buf.length >= clauseThreshold) {
      for (let i = clauseThreshold - 1; i < buf.length - 1; i += 1) {
        const ch = buf[i];
        const next = buf[i + 1];
        if ((ch === ',' || ch === ';' || ch === ':') && (next === ' ' || next === '\n')) {
          return i + 1;
        }
      }
    }

    // 3. Hard ceiling so TTS never waits on an unusually long run-on sentence
    if (buf.length >= this.maxChunkChars) {
      const lastSpace = buf.lastIndexOf(' ', this.maxChunkChars);
      if (lastSpace > 20) {
        return lastSpace + 1;
      }
      return this.maxChunkChars;
    }

    return -1;
  }
}

function sanitizeForSpeech(input: string): string {
  // Normalize symbols, abbreviations, and markdown so Kokoro G2P produces fluid human prosody
  return input
    .replace(/[*_`~#]+/g, '')
    .replace(/\r/g, '')
    .replace(/[“”]/g, '"')
    .replace(/[‘’]/g, "'")
    .replace(/\.{3,}/g, ', ')
    .replace(/\s&\s/g, ' and ')
    .replace(/(\d)%/g, '$1 percent')
    .replace(/\be\.g\.,?/gi, 'for example,')
    .replace(/\bi\.e\.,?/gi, 'that is,')
    .replace(/\bvs\./gi, 'versus');
}

function normalizeWhitespace(input: string): string {
  return input.replace(/\s+/g, ' ').trim();
}

function hasSpeakableContent(text: string): boolean {
  return /[A-Za-z0-9]/.test(text);
}
