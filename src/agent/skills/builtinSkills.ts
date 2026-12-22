import type { ActiveLocalReminder, IAgentSkill } from '../types';

export interface LocalMemoryItem {
  id: string;
  key: string;
  content: string;
  category: string;
  personaId: string;
  createdAt: number;
}

const MEMORY_STORAGE_KEY = 'face-to-face-agent-memory-v1';
const MAX_MEMORIES = 100;
const MAX_MEMORY_KEY_CHARS = 80;
const MAX_MEMORY_CONTENT_CHARS = 500;
const MAX_ACTIVE_REMINDERS = 25;
const MAX_REMINDER_LABEL_CHARS = 120;
const MAX_EXPR_DEPTH = 32;

// In-memory fallback store for SSR/Node/Vitest environments without window.localStorage
let fallbackMemories: LocalMemoryItem[] = [];
const activeReminders = new Map<
  string,
  { item: ActiveLocalReminder; timerId: ReturnType<typeof setTimeout> }
>();

function readMemories(): LocalMemoryItem[] {
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(MEMORY_STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw) as unknown;
      if (Array.isArray(parsed)) {
        const valid: LocalMemoryItem[] = [];
        for (const entry of parsed) {
          if (!entry || typeof entry !== 'object') continue;
          const item = entry as Partial<LocalMemoryItem>;
          if (
            typeof item.id !== 'string' ||
            typeof item.key !== 'string' ||
            typeof item.content !== 'string' ||
            typeof item.createdAt !== 'number' ||
            !Number.isFinite(item.createdAt)
          ) {
            continue;
          }
          valid.push({
            id: item.id.slice(0, 120),
            key: item.key.slice(0, MAX_MEMORY_KEY_CHARS),
            content: item.content.slice(0, MAX_MEMORY_CONTENT_CHARS),
            category: typeof item.category === 'string' ? item.category.slice(0, 40) : 'general',
            personaId: typeof item.personaId === 'string' ? item.personaId.slice(0, 40) : 'sarah',
            createdAt: item.createdAt,
          });
          if (valid.length >= MAX_MEMORIES) break;
        }
        return valid;
      }
    }
  } catch {
    // Fallback to in-memory store
  }
  return [...fallbackMemories];
}

function writeMemories(items: LocalMemoryItem[]): void {
  const capped = items.slice(-100);
  fallbackMemories = [...capped];
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(MEMORY_STORAGE_KEY, JSON.stringify(capped));
    }
  } catch {
    // Ignore quota errors
  }
}

export function listStoredMemories(): LocalMemoryItem[] {
  return readMemories();
}

export function clearStoredMemories(): void {
  writeMemories([]);
}

export function listActiveReminders(): ActiveLocalReminder[] {
  return Array.from(activeReminders.values()).map((entry) => ({ ...entry.item }));
}

export function clearAllLocalReminders(): void {
  for (const entry of activeReminders.values()) {
    clearTimeout(entry.timerId);
  }
  activeReminders.clear();
}

/**
 * Sandboxed recursive-descent arithmetic parser (zero eval / Function usage).
 * Supports +, -, *, /, %, ^, parentheses, pi, e, sqrt, abs, round, floor, ceil, sin, cos.
 */
export function evaluateSafeMathExpression(rawExpr: string): number {
  const expr = rawExpr
    .replace(/\u00d7/g, '*')
    .replace(/\u00f7/g, '/')
    .replace(/,/g, '')
    .trim();

  if (!expr || expr.length > 160) {
    throw new Error('Expression is empty or too long.');
  }

  let pos = 0;

  const skipSpaces = () => {
    while (pos < expr.length && /\s/.test(expr[pos])) pos += 1;
  };

  const guardDepth = (depth: number) => {
    if (depth > MAX_EXPR_DEPTH) {
      throw new Error('Expression nesting depth exceeds safe limit.');
    }
  };

  const parseExpression = (depth: number): number => {
    guardDepth(depth);
    let val = parseTerm(depth + 1);
    while (true) {
      skipSpaces();
      if (expr[pos] === '+') {
        pos += 1;
        val += parseTerm(depth + 1);
      } else if (expr[pos] === '-') {
        pos += 1;
        val -= parseTerm(depth + 1);
      } else {
        break;
      }
    }
    return val;
  };

  const parseTerm = (depth: number): number => {
    guardDepth(depth);
    let val = parsePower(depth + 1);
    while (true) {
      skipSpaces();
      if (expr[pos] === '*') {
        pos += 1;
        val *= parsePower(depth + 1);
      } else if (expr[pos] === '/') {
        pos += 1;
        const divisor = parsePower(depth + 1);
        if (divisor === 0) throw new Error('Division by zero.');
        val /= divisor;
      } else if (expr[pos] === '%') {
        pos += 1;
        const mod = parsePower(depth + 1);
        if (mod === 0) throw new Error('Modulo by zero.');
        val %= mod;
      } else {
        break;
      }
    }
    return val;
  };

  const parsePower = (depth: number): number => {
    guardDepth(depth);
    let base = parseUnary(depth + 1);
    skipSpaces();
    if (expr[pos] === '^') {
      pos += 1;
      const exp = parsePower(depth + 1);
      base = Math.pow(base, exp);
    }
    return base;
  };

  const parseUnary = (depth: number): number => {
    guardDepth(depth);
    skipSpaces();
    if (expr[pos] === '+') {
      pos += 1;
      return parseUnary(depth + 1);
    }
    if (expr[pos] === '-') {
      pos += 1;
      return -parseUnary(depth + 1);
    }
    return parsePrimary(depth + 1);
  };

  const parsePrimary = (depth: number): number => {
    guardDepth(depth);
    skipSpaces();
    if (expr[pos] === '(') {
      pos += 1;
      const inner = parseExpression(depth + 1);
      skipSpaces();
      if (expr[pos] !== ')') {
        throw new Error('Missing closing parenthesis.');
      }
      pos += 1;
      return inner;
    }

    // Identifier (constant or safe math function)
    const idMatch = expr.slice(pos).match(/^[A-Za-z]+/);
    if (idMatch) {
      const ident = idMatch[0].toLowerCase();
      pos += idMatch[0].length;
      if (ident === 'pi') return Math.PI;
      if (ident === 'e') return Math.E;

      skipSpaces();
      if (expr[pos] !== '(') {
        throw new Error(`Unsupported symbol "${ident}".`);
      }
      pos += 1;
      const arg = parseExpression(depth + 1);
      skipSpaces();
      if (expr[pos] !== ')') {
        throw new Error(`Missing closing parenthesis for ${ident}().`);
      }
      pos += 1;

      switch (ident) {
        case 'sqrt':
          if (arg < 0) throw new Error('Square root of negative number.');
          return Math.sqrt(arg);
        case 'abs':
          return Math.abs(arg);
        case 'round':
          return Math.round(arg);
        case 'floor':
          return Math.floor(arg);
        case 'ceil':
          return Math.ceil(arg);
        case 'sin':
          return Math.sin(arg);
        case 'cos':
          return Math.cos(arg);
        default:
          throw new Error(`Unsupported function "${ident}".`);
      }
    }

    // Number literal
    const numMatch = expr.slice(pos).match(/^(?:\d+(?:\.\d*)?|\.\d+)/);
    if (numMatch) {
      pos += numMatch[0].length;
      return Number(numMatch[0]);
    }

    throw new Error(`Unexpected token at position ${pos}.`);
  };

  const result = parseExpression(0);
  skipSpaces();
  if (pos < expr.length) {
    throw new Error(`Unexpected trailing input "${expr.slice(pos)}".`);
  }
  if (!Number.isFinite(result)) {
    throw new Error('Result is not a finite number.');
  }
  return result;
}

function tryUnitConversion(input: string): string | null {
  const m = input
    .trim()
    .toLowerCase()
    .match(/^(-?\d+(?:\.\d+)?)\s*(c|celsius|f|fahrenheit|km|mi|miles|kg|lb|lbs|cm|in|inches|l|gal)\s+(?:to|in)\s+(c|celsius|f|fahrenheit|km|mi|miles|kg|lb|lbs|cm|in|inches|l|gal)$/);
  if (!m) return null;

  const val = Number(m[1]);
  const norm = (u: string) => {
    if (u === 'celsius') return 'c';
    if (u === 'fahrenheit') return 'f';
    if (u === 'miles') return 'mi';
    if (u === 'lbs') return 'lb';
    if (u === 'inches') return 'in';
    return u;
  };
  const from = norm(m[2]);
  const to = norm(m[3]);
  const fmt = (n: number) => Number(n.toFixed(4)).toString();

  if (from === 'c' && to === 'f') return `${val} C = ${fmt((val * 9) / 5 + 32)} F`;
  if (from === 'f' && to === 'c') return `${val} F = ${fmt(((val - 32) * 5) / 9)} C`;
  if (from === 'km' && to === 'mi') return `${val} km = ${fmt(val * 0.621371)} miles`;
  if (from === 'mi' && to === 'km') return `${val} miles = ${fmt(val * 1.60934)} km`;
  if (from === 'kg' && to === 'lb') return `${val} kg = ${fmt(val * 2.20462)} lb`;
  if (from === 'lb' && to === 'kg') return `${val} lb = ${fmt(val * 0.453592)} kg`;
  if (from === 'cm' && to === 'in') return `${val} cm = ${fmt(val / 2.54)} inches`;
  if (from === 'in' && to === 'cm') return `${val} inches = ${fmt(val * 2.54)} cm`;
  if (from === 'l' && to === 'gal') return `${val} L = ${fmt(val * 0.264172)} gal`;
  if (from === 'gal' && to === 'l') return `${val} gal = ${fmt(val * 3.78541)} L`;
  return null;
}

export function createBuiltinSkills(): IAgentSkill[] {
  const clockDatetimeSkill: IAgentSkill = {
    id: 'clock_datetime',
    name: 'Local Clock & Calendar',
    description: 'Reads the exact local date, time, weekday, timezone, or calculates a date offset in days.',
    riskLevel: 'read',
    requiresApproval: false,
    enabledByDefault: true,
    parameters: {
      offsetDays: {
        type: 'number',
        description: 'Optional integer days to add or subtract from today (default 0).',
      },
    },
    async execute(args) {
      const offsetDays = typeof args.offsetDays === 'number' ? Math.round(args.offsetDays) : 0;
      const target = new Date(Date.now() + offsetDays * 86_400_000);
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || 'local';
      const formatted = target.toLocaleString(undefined, {
        weekday: 'long',
        year: 'numeric',
        month: 'long',
        day: 'numeric',
        hour: 'numeric',
        minute: '2-digit',
      });
      return {
        ok: true,
        summary:
          offsetDays === 0
            ? `Current local date and time is ${formatted} (${tz}).`
            : `${offsetDays > 0 ? `+${offsetDays}` : offsetDays} days from now is ${formatted} (${tz}).`,
        data: { formatted, timezone: tz, offsetDays },
      };
    },
  };

  const safeCalculatorSkill: IAgentSkill = {
    id: 'safe_calculator',
    name: 'Safe Calculator & Units',
    description: 'Evaluates exact arithmetic expressions (e.g. "142.5 * 0.18", "sqrt(144)") or unit conversions (e.g. "72 F to C", "10 km to mi").',
    riskLevel: 'read',
    requiresApproval: false,
    enabledByDefault: true,
    parameters: {
      expression: {
        type: 'string',
        description: 'Math expression or unit conversion string.',
        required: true,
      },
    },
    async execute(args) {
      const expr = String(args.expression ?? '').trim();
      const unitResult = tryUnitConversion(expr);
      if (unitResult) {
        return {
          ok: true,
          summary: unitResult,
          data: { expression: expr, result: unitResult },
        };
      }
      try {
        const value = evaluateSafeMathExpression(expr);
        const formatted = Number.isInteger(value) ? String(value) : Number(value.toFixed(6)).toString();
        return {
          ok: true,
          summary: `${expr} = ${formatted}`,
          data: { expression: expr, value, formatted },
        };
      } catch (err) {
        return {
          ok: false,
          summary: `Could not evaluate "${expr}": ${err instanceof Error ? err.message : String(err)}`,
        };
      }
    },
  };

  const memoryRecallSkill: IAgentSkill = {
    id: 'memory_recall',
    name: 'Recall Local Memory',
    description:
      'Searches or lists notes and preferences saved locally on this device. Call at most once when asked what you remember.',
    riskLevel: 'read',
    requiresApproval: false,
    enabledByDefault: true,
    parameters: {
      query: {
        type: 'string',
        description: 'Optional keyword to search saved memories. Omit to list the most recent memories.',
      },
    },
    async execute(args) {
      const memories = readMemories();
      if (memories.length === 0) {
        return {
          ok: true,
          summary: 'No local memories are saved on this device yet.',
          data: { count: 0, items: [] },
        };
      }
      const q = String(args.query ?? '').trim().toLowerCase();
      let matched = q
        ? memories.filter(
            (m) =>
              m.key.toLowerCase().includes(q) ||
              m.content.toLowerCase().includes(q) ||
              m.category.toLowerCase().includes(q),
          )
        : memories.slice(-8);

      // Token-level fallback when small LLMs pass a multi-word phrase like "favorite coffee"
      if (q && matched.length === 0) {
        const tokens = q
          .split(/[^a-z0-9]+/)
          .filter((t) => t.length >= 3);
        if (tokens.length > 0) {
          matched = memories.filter((m) => {
            const hay = `${m.key} ${m.content} ${m.category}`.toLowerCase();
            return tokens.some((t) => hay.includes(t));
          });
        }
      }

      if (matched.length === 0) {
        return {
          ok: true,
          summary: `No local memories matched "${q}".`,
          data: { count: 0, items: [] },
        };
      }
      const lines = matched.map((m) => `${m.key}: ${m.content}`);
      return {
        ok: true,
        summary: `Found ${matched.length} local memor${matched.length === 1 ? 'y' : 'ies'}: ${lines.join('; ')}.`,
        data: { count: matched.length, items: matched },
      };
    },
  };

  const memorySaveSkill: IAgentSkill = {
    id: 'memory_save',
    name: 'Save Local Memory',
    description: 'Saves or deletes a personal preference, fact, or note in local on-device storage.',
    riskLevel: 'write',
    requiresApproval: true,
    enabledByDefault: true,
    parameters: {
      key: {
        type: 'string',
        description: 'Short label for the memory (e.g. "coffee_preference", "project_note").',
        required: true,
      },
      content: {
        type: 'string',
        description: 'Concise note or preference to remember (omit when deleting).',
      },
      action: {
        type: 'string',
        description: 'Whether to save or delete this memory.',
        enum: ['save', 'delete'],
      },
    },
    async execute(args, ctx) {
      const action = String(args.action ?? 'save').toLowerCase();
      const key = String(args.key ?? '').trim().slice(0, MAX_MEMORY_KEY_CHARS);
      const content = String(args.content ?? '').trim().slice(0, MAX_MEMORY_CONTENT_CHARS);
      const memories = readMemories();

      if (action === 'delete') {
        const before = memories.length;
        const next = memories.filter((m) => m.key.toLowerCase() !== key.toLowerCase());
        writeMemories(next);
        const removed = before - next.length;
        return {
          ok: true,
          summary:
            removed > 0
              ? `Removed local memory "${key}".`
              : `No local memory named "${key}" was found.`,
          data: { removed },
        };
      }

      if (!content) {
        return {
          ok: false,
          summary: 'Cannot save an empty memory note.',
        };
      }

      const existingIdx = memories.findIndex((m) => m.key.toLowerCase() === key.toLowerCase());
      const item: LocalMemoryItem = {
        id: `mem-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        key,
        content,
        category: 'general',
        personaId: ctx.personaId,
        createdAt: Date.now(),
      };
      if (existingIdx !== -1) {
        memories[existingIdx] = item;
      } else {
        memories.push(item);
      }
      writeMemories(memories);
      return {
        ok: true,
        summary: `Saved local memory "${key}": ${content}`,
        data: { id: item.id, key, content },
      };
    },
  };

  const reminderTimerSkill: IAgentSkill = {
    id: 'reminder_timer',
    name: 'Local Timer & Reminder',
    description: 'Sets an in-app countdown timer or reminder on this device, lists active timers, or clears them.',
    riskLevel: 'write',
    requiresApproval: true,
    enabledByDefault: true,
    parameters: {
      action: {
        type: 'string',
        description: 'Operation: "set", "list", or "clear".',
        enum: ['set', 'list', 'clear'],
      },
      seconds: {
        type: 'number',
        description: 'Countdown duration in seconds (1 to 14400) when setting a timer.',
      },
      label: {
        type: 'string',
        description: 'Short reminder label (e.g. "Check tea", "Stand up and stretch").',
      },
    },
    async execute(args, ctx) {
      const action = String(args.action ?? 'set').toLowerCase();
      if (action === 'list') {
        const list = listActiveReminders();
        if (list.length === 0) {
          return { ok: true, summary: 'There are no active timers right now.' };
        }
        const now = Date.now();
        const desc = list.map((r) => {
          const remSec = Math.max(0, Math.round((r.fireAtMs - now) / 1000));
          return `${r.label} (${remSec}s remaining)`;
        });
        return { ok: true, summary: `Active timers: ${desc.join(', ')}.` };
      }

      if (action === 'clear') {
        const count = activeReminders.size;
        clearAllLocalReminders();
        return {
          ok: true,
          summary: count > 0 ? `Cleared ${count} active timer(s).` : 'No active timers to clear.',
        };
      }

      if (activeReminders.size >= MAX_ACTIVE_REMINDERS) {
        return {
          ok: false,
          summary: `Too many active timers (limit ${MAX_ACTIVE_REMINDERS}). Clear existing timers first.`,
        };
      }
      const rawSec = typeof args.seconds === 'number' ? args.seconds : 60;
      const seconds = Math.max(1, Math.min(14400, Math.round(rawSec)));
      const label =
        String(args.label ?? 'Reminder').trim().slice(0, MAX_REMINDER_LABEL_CHARS) || 'Reminder';
      const id = `rem-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      const now = Date.now();
      const item: ActiveLocalReminder = {
        id,
        label,
        createdAtMs: now,
        fireAtMs: now + seconds * 1000,
      };
      const timerId = setTimeout(() => {
        activeReminders.delete(id);
        ctx.onReminderTriggered(label);
      }, seconds * 1000);
      activeReminders.set(id, { item, timerId });

      const friendlyDur =
        seconds >= 60 && seconds % 60 === 0
          ? `${seconds / 60} minute${seconds === 60 ? '' : 's'}`
          : `${seconds} second${seconds === 1 ? '' : 's'}`;
      return {
        ok: true,
        summary: `Set a local timer for ${friendlyDur}: "${label}".`,
        data: { id, seconds, label },
      };
    },
  };

  const sessionUtilitySkill: IAgentSkill = {
    id: 'session_utility',
    name: 'Session Utility Action',
    description: 'Performs a guarded local session action: copy the conversation transcript to clipboard or clear the transcript.',
    riskLevel: 'sensitive',
    requiresApproval: true,
    enabledByDefault: true,
    parameters: {
      action: {
        type: 'string',
        description: 'Session action to perform.',
        required: true,
        enum: ['copy_transcript', 'clear_transcript'],
      },
    },
    async execute(args, ctx) {
      const action = String(args.action ?? '').toLowerCase();
      if (action === 'clear_transcript') {
        ctx.clearTranscript();
        return {
          ok: true,
          summary: 'Cleared the local conversation transcript and context.',
        };
      }
      if (action === 'copy_transcript') {
        const text = ctx.getTranscriptText();
        if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
          await navigator.clipboard.writeText(text);
          return {
            ok: true,
            summary: 'Copied the local conversation transcript to your clipboard.',
          };
        }
        return {
          ok: false,
          summary: 'Clipboard access is unavailable in this browser context.',
        };
      }
      return { ok: false, summary: `Unknown session action "${action}".` };
    },
  };

  return [
    clockDatetimeSkill,
    safeCalculatorSkill,
    memoryRecallSkill,
    memorySaveSkill,
    reminderTimerSkill,
    sessionUtilitySkill,
  ];
}
