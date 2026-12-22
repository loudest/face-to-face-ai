import type { ParsedToolCall } from './types';

const MAX_TOOL_JSON_CHARS = 8_192;
const MAX_PENDING_TOOL_BUFFER_CHARS = 16_384;
const FORBIDDEN_PROTO_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function stripPrototypePollutionKeys(value: unknown, depth = 0): unknown {
  if (depth > 8 || value === null || typeof value !== 'object') {
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((item) => stripPrototypePollutionKeys(item, depth + 1));
  }
  const clean: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(value as Record<string, unknown>)) {
    if (FORBIDDEN_PROTO_KEYS.has(key)) continue;
    clean[key] = stripPrototypePollutionKeys(val, depth + 1);
  }
  return clean;
}

function tryParseJsonObject(raw: string): Record<string, unknown> {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > MAX_TOOL_JSON_CHARS) return {};
  try {
    const parsed = JSON.parse(trimmed) as unknown;
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return stripPrototypePollutionKeys(parsed) as Record<string, unknown>;
    }
  } catch {
    // Fallback for single-quoted or trailing-comma JSON emitted by small local LLMs
    try {
      const relaxed = trimmed
        .replace(/,\s*}/g, '}')
        .replace(/'([^'\\]*(\\.[^'\\]*)*)'/g, '"$1"');
      const parsed = JSON.parse(relaxed) as unknown;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return stripPrototypePollutionKeys(parsed) as Record<string, unknown>;
      }
    } catch {
      // Ignore unparseable JSON
    }
  }
  return {};
}

/**
 * Extracts a balanced JSON object starting at `startIdx` (which must point to '{').
 * Returns the end index (exclusive) or -1 if incomplete.
 */
function findBalancedJsonEnd(text: string, startIdx: number): number {
  let depth = 0;
  let inString = false;
  let escape = false;

  for (let i = startIdx; i < text.length; i += 1) {
    const ch = text[i];
    if (inString) {
      if (escape) {
        escape = false;
      } else if (ch === '\\') {
        escape = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === '{') {
      depth += 1;
    } else if (ch === '}') {
      depth -= 1;
      if (depth === 0) {
        return i + 1;
      }
    }
  }
  return -1;
}

export interface ToolCallParseOutput {
  /** Text guaranteed not to be part of a skill call, safe to forward to CueTagParser/TTS. */
  passthroughText: string;
  /** Complete skill call if one was detected. */
  toolCall: ParsedToolCall | null;
}

/**
 * Streaming parser that intercepts lightweight inline skill directives such as:
 *   [skill:safe_calculator {"expression": "142.5 * 0.18"}]
 *   [skill:clock_datetime {}]
 *   <tool_call>{"name": "clock_datetime", "arguments": {}}</tool_call>
 *
 * Normal conversational replies (e.g., "[mood:warm] Hey there!") pass through immediately
 * with zero added latency once the tag prefix is known not to be a skill invocation.
 */
export class ToolCallParser {
  private buffer = '';
  private detected: ParsedToolCall | null = null;

  public reset(): void {
    this.buffer = '';
    this.detected = null;
  }

  /**
   * Discards the most recently detected tool call while preserving any buffered
   * text that followed it in the same token chunk, then resumes draining.
   */
  public discardDetected(isFinal = false): ToolCallParseOutput {
    this.detected = null;
    return this.drain(isFinal);
  }

  public push(token: string): ToolCallParseOutput {
    if (!token || this.detected) {
      return { passthroughText: '', toolCall: null };
    }

    this.buffer += token;
    return this.drain(false);
  }

  public flush(): ToolCallParseOutput {
    if (this.detected) {
      this.buffer = '';
      return { passthroughText: '', toolCall: null };
    }
    return this.drain(true);
  }

  private drain(isFinal: boolean): ToolCallParseOutput {
    let passthroughText = '';

    while (this.buffer.length > 0) {
      const bracketIdx = this.buffer.indexOf('[');
      const xmlIdx = this.buffer.indexOf('<tool_call');

      let startIdx = -1;
      let kind: 'bracket' | 'xml' | null = null;
      if (bracketIdx !== -1 && (xmlIdx === -1 || bracketIdx < xmlIdx)) {
        startIdx = bracketIdx;
        kind = 'bracket';
      } else if (xmlIdx !== -1) {
        startIdx = xmlIdx;
        kind = 'xml';
      }

      if (startIdx === -1) {
        // Hold trailing partial "<tool_call" prefix if streaming
        if (!isFinal) {
          const partialXml = this.buffer.lastIndexOf('<');
          if (partialXml !== -1) {
            const tail = this.buffer.slice(partialXml).toLowerCase();
            if ('<tool_call>'.startsWith(tail)) {
              passthroughText += this.buffer.slice(0, partialXml);
              this.buffer = this.buffer.slice(partialXml);
              break;
            }
          }
        }
        passthroughText += this.buffer;
        this.buffer = '';
        break;
      }

      if (startIdx > 0) {
        passthroughText += this.buffer.slice(0, startIdx);
        this.buffer = this.buffer.slice(startIdx);
      }

      if (kind === 'xml') {
        const closeTag = '</tool_call>';
        const closeIdx = this.buffer.toLowerCase().indexOf(closeTag);
        if (closeIdx === -1) {
          if (isFinal || this.buffer.length > MAX_PENDING_TOOL_BUFFER_CHARS) {
            // Incomplete or oversized tag: drop silently so raw XML is never spoken or buffered unboundedly
            this.buffer = '';
          }
          break;
        }
        const openEnd = this.buffer.indexOf('>');
        const inner = openEnd !== -1 ? this.buffer.slice(openEnd + 1, closeIdx) : '';
        const raw = this.buffer.slice(0, closeIdx + closeTag.length);
        this.buffer = this.buffer.slice(closeIdx + closeTag.length);
        const parsed = tryParseJsonObject(inner);
        const skillId = String(parsed.name ?? parsed.skill ?? '').trim();
        const argsObj =
          parsed.arguments && typeof parsed.arguments === 'object' && !Array.isArray(parsed.arguments)
            ? (parsed.arguments as Record<string, unknown>)
            : parsed.args && typeof parsed.args === 'object' && !Array.isArray(parsed.args)
              ? (parsed.args as Record<string, unknown>)
              : {};
        if (skillId) {
          this.detected = { skillId, args: argsObj, raw };
          return { passthroughText, toolCall: this.detected };
        }
        continue;
      }

      // Bracket directive: check if it starts with "[skill:" or "[tool:"
      const lowerHead = this.buffer.slice(0, 8).toLowerCase();
      const couldBeSkill =
        '[skill:'.startsWith(lowerHead) ||
        lowerHead.startsWith('[skill:') ||
        '[tool:'.startsWith(lowerHead) ||
        lowerHead.startsWith('[tool:');

      if (!couldBeSkill) {
        // Not a skill tag (e.g. "[mood:warm]", "[gesture:nod]", "[2026]") -> release '[' immediately
        passthroughText += '[';
        this.buffer = this.buffer.slice(1);
        continue;
      }

      const headerMatch = this.buffer.match(/^\[\s*(?:skill|tool)\s*:\s*([a-z0-9_-]+)/i);
      if (!headerMatch) {
        if (isFinal) {
          this.buffer = '';
        }
        break;
      }

      const skillId = headerMatch[1].toLowerCase();
      let cursor = headerMatch[0].length;
      while (cursor < this.buffer.length && /\s/.test(this.buffer[cursor])) {
        cursor += 1;
      }

      if (cursor >= this.buffer.length) {
        if (isFinal) {
          this.buffer = '';
        }
        break;
      }

      let args: Record<string, unknown> = {};
      if (this.buffer[cursor] === '{') {
        const jsonEnd = findBalancedJsonEnd(this.buffer, cursor);
        if (jsonEnd === -1) {
          if (isFinal || this.buffer.length > MAX_PENDING_TOOL_BUFFER_CHARS) {
            this.buffer = '';
          }
          break;
        }
        args = tryParseJsonObject(this.buffer.slice(cursor, jsonEnd));
        cursor = jsonEnd;
        while (cursor < this.buffer.length && /\s/.test(this.buffer[cursor])) {
          cursor += 1;
        }
      }

      if (cursor >= this.buffer.length) {
        if (isFinal) {
          this.buffer = '';
        }
        break;
      }

      if (this.buffer[cursor] === ']') {
        const raw = this.buffer.slice(0, cursor + 1);
        this.buffer = this.buffer.slice(cursor + 1);
        this.detected = { skillId, args, raw };
        return { passthroughText, toolCall: this.detected };
      }

      // Unexpected token inside bracket: find closing ']' and strip safely
      const fallbackClose = this.buffer.indexOf(']', cursor);
      if (fallbackClose === -1) {
        if (isFinal) this.buffer = '';
        break;
      }
      this.buffer = this.buffer.slice(fallbackClose + 1);
    }

    return { passthroughText, toolCall: null };
  }
}

export function stripToolCallTags(text: string): string {
  return text
    .replace(/\[\s*(?:skill|tool)\s*:[a-z0-9_-]+(?:\s+\{[\s\S]*?\})?\s*\]/gi, '')
    .replace(/<\s*tool_call\s*>[\s\S]*?<\s*\/\s*tool_call\s*>/gi, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}
