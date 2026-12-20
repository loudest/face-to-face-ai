import type {
  ILLMProvider,
  LLMGenerateOptions,
  LLMGenerateResult,
  LLMInitConfig,
} from '../../core/interfaces';
import type { LLMModelId, LocalLLMEngine } from '../../core/types';
import { isLocalLlmEndpointsFeatureEnabled } from '../../core/FeatureFlags';

function assertLocalHostingForLocalEndpoints(): void {
  if (
    typeof window !== 'undefined' &&
    typeof window.location?.hostname === 'string' &&
    !isLocalLlmEndpointsFeatureEnabled(window.location.hostname)
  ) {
    throw new Error(
      'Ollama and LM Studio local endpoints are disabled when not hosted locally. Use WebLLM instead.',
    );
  }
}

export interface LocalEndpointConfig {
  engine: 'ollama' | 'lmstudio';
  baseUrl: string;
  modelName: string;
}

export interface DiscoveredLocalModel {
  id: string;
  label: string;
  sizeHint?: string;
}

function normalizeBaseUrl(raw: string, engine: 'ollama' | 'lmstudio'): string {
  const fallback = engine === 'ollama' ? 'http://127.0.0.1:11434' : 'http://127.0.0.1:1234';
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (!trimmed) return fallback;
  if (!/^https?:\/\//i.test(trimmed)) {
    return `http://${trimmed}`;
  }
  return trimmed;
}

function isLoopbackUrl(urlStr: string): boolean {
  try {
    const u = new URL(urlStr);
    if (u.protocol !== 'http:') return false;
    return (
      u.hostname === 'localhost' ||
      u.hostname === '127.0.0.1' ||
      u.hostname === '[::1]' ||
      u.hostname === '::1'
    );
  } catch {
    return false;
  }
}

/**
 * Enforces the 100% on-device privacy boundary: refuses any non-loopback endpoint URL
 * so local conversation transcripts never silently leave the user's machine.
 */
function assertLoopbackEndpoint(normalizedUrl: string): void {
  if (!isLoopbackUrl(normalizedUrl)) {
    throw new Error(
      `Blocked non-local LLM endpoint "${normalizedUrl}". Only http://127.0.0.1, http://localhost, or http://[::1] endpoints are permitted.`,
    );
  }
}

function sanitizeMessagesForStrictTemplate(
  messages: LLMGenerateOptions['messages'],
): LLMGenerateOptions['messages'] {
  const systemParts: string[] = [];
  const turns: LLMGenerateOptions['messages'] = [];

  for (const m of messages) {
    const content = m.content.trim();
    if (!content) continue;
    if (m.role === 'system') {
      systemParts.push(content);
      continue;
    }
    if (turns.length === 0 && m.role !== 'user') {
      continue;
    }
    const prev = turns[turns.length - 1];
    if (prev && prev.role === m.role) {
      prev.content = `${prev.content}\n${content}`;
    } else {
      turns.push({ role: m.role, content });
    }
  }

  const out: LLMGenerateOptions['messages'] = [];
  if (systemParts.length > 0) {
    out.push({ role: 'system', content: systemParts.join('\n\n') });
  }
  out.push(...turns);
  return out;
}

/**
 * Performs a request to a local Ollama or LM Studio server, automatically routing
 * loopback requests through the same-origin Vite local development proxy when available so
 * strict COOP/COEP headers and browser CORS policies work out of the box.
 */
async function fetchLocalEndpoint(
  engine: 'ollama' | 'lmstudio',
  baseUrl: string,
  endpointPath: string,
  init: RequestInit = {},
): Promise<Response> {
  assertLocalHostingForLocalEndpoints();
  const normalized = normalizeBaseUrl(baseUrl, engine);
  assertLoopbackEndpoint(normalized);
  const cleanPath = endpointPath.startsWith('/') ? endpointPath : `/${endpointPath}`;

  if (typeof window !== 'undefined') {
    const proxyUrl = `/local-proxy/${engine}${cleanPath}`;
    const headers = new Headers(init.headers ?? {});
    headers.set('X-Local-LLM-Target', normalized);
    try {
      const proxyResp = await fetch(proxyUrl, {
        ...init,
        headers,
      });
      // If the local Vite development proxy is active, it handles the request;
      // if a static host returns 404/405 for /local-proxy, fall through to direct fetch.
      if (proxyResp.status !== 404 && proxyResp.status !== 405) {
        return proxyResp;
      }
      const proxyHeader = proxyResp.headers.get('X-Local-LLM-Proxy');
      if (proxyHeader === '1') {
        return proxyResp;
      }
    } catch (err) {
      if (init.signal?.aborted) throw err;
      // Fall through to direct localhost fetch
    }
  }

  return fetch(`${normalized}${cleanPath}`, {
    ...init,
    mode: 'cors',
  });
}

async function readErrorDetail(resp: Response): Promise<string> {
  try {
    const text = await resp.text();
    try {
      const parsed = JSON.parse(text) as { error?: string | { message?: string } };
      if (typeof parsed.error === 'string') return parsed.error;
      if (parsed.error?.message) return parsed.error.message;
    } catch {
      // Plain text error body
    }
    return text.slice(0, 180).trim();
  } catch {
    return '';
  }
}

/**
 * Queries a local Ollama (/api/tags) or LM Studio (/v1/models) server for available models.
 */
export async function discoverLocalModels(
  engine: 'ollama' | 'lmstudio',
  baseUrl: string,
): Promise<DiscoveredLocalModel[]> {
  assertLocalHostingForLocalEndpoints();
  const normalized = normalizeBaseUrl(baseUrl, engine);

  if (engine === 'ollama') {
    const resp = await fetchLocalEndpoint('ollama', normalized, '/api/tags', {
      method: 'GET',
    });
    if (!resp.ok) {
      const detail = await readErrorDetail(resp);
      throw new Error(
        `Ollama unreachable at ${normalized} (HTTP ${resp.status}${detail ? `: ${detail}` : ''})`,
      );
    }
    const json = (await resp.json()) as {
      models?: { name?: string; model?: string; size?: number }[];
    };
    const list = json.models ?? [];
    return list
      .map((m) => {
        const id = m.name || m.model || '';
        const sizeGb =
          typeof m.size === 'number' && m.size > 0
            ? `${(m.size / 1e9).toFixed(1)} GB`
            : undefined;
        return {
          id,
          label: sizeGb ? `${id} (${sizeGb})` : id,
          sizeHint: sizeGb,
        };
      })
      .filter((m) => m.id.length > 0 && !/embed/i.test(m.id));
  }

  // LM Studio OpenAI-compatible /v1/models
  const resp = await fetchLocalEndpoint('lmstudio', normalized, '/v1/models', {
    method: 'GET',
  });
  if (!resp.ok) {
    const detail = await readErrorDetail(resp);
    throw new Error(
      `LM Studio unreachable at ${normalized} (HTTP ${resp.status}${detail ? `: ${detail}` : ''})`,
    );
  }
  const json = (await resp.json()) as {
    data?: { id?: string }[];
  };
  return (json.data ?? [])
    .map((m) => ({
      id: m.id ?? '',
      label: m.id ?? '',
    }))
    .filter((m) => m.id.length > 0 && !/embed/i.test(m.id));
}

/**
 * Localhost HTTP streaming LLM provider supporting both Ollama and LM Studio.
 * Implements ILLMProvider with instant AbortController cancellation for true barge-in.
 */
export class LocalEndpointLLMProvider implements ILLMProvider {
  public readonly name: string;

  private readonly engine: 'ollama' | 'lmstudio';
  private baseUrl: string;
  private modelName: string;
  private _isReady = false;
  private activeController: AbortController | null = null;

  constructor(config: LocalEndpointConfig) {
    this.engine = config.engine;
    this.baseUrl = normalizeBaseUrl(config.baseUrl, config.engine);
    this.modelName = config.modelName.trim();
    this.name =
      config.engine === 'ollama'
        ? 'Ollama (Local Server)'
        : 'LM Studio (Local Server)';
  }

  public get isReady(): boolean {
    return this._isReady;
  }

  public get loadedModelId(): LLMModelId | null {
    return null;
  }

  public get engineKind(): LocalLLMEngine {
    return this.engine;
  }

  public get activeModelName(): string {
    return this.modelName;
  }

  public configure(baseUrl: string, modelName: string): void {
    this.baseUrl = normalizeBaseUrl(baseUrl, this.engine);
    this.modelName = modelName.trim();
  }

  public async init(config: LLMInitConfig): Promise<void> {
    assertLocalHostingForLocalEndpoints();
    this._isReady = false;
    const label =
      this.engine === 'ollama' ? 'Ollama Local LLM' : 'LM Studio Local LLM';

    config.onProgress?.({
      modelKey: 'llm',
      label,
      modelId: this.modelName || `${this.engine} (auto)`,
      status: 'checking',
      progress: 0.25,
      message: `Connecting to ${this.baseUrl}...`,
      device: 'local-api',
    });

    try {
      const models = await discoverLocalModels(this.engine, this.baseUrl);
      if (models.length === 0 && !this.modelName) {
        throw new Error(
          this.engine === 'ollama'
            ? `Connected to Ollama at ${this.baseUrl}, but no models are installed. Run "ollama pull llama3.2" first.`
            : `Connected to LM Studio at ${this.baseUrl}, but no model is loaded. Load a model in LM Studio and enable the local server.`,
        );
      }

      if (!this.modelName && models.length > 0) {
        this.modelName = models[0].id;
      }

      this._isReady = true;
      config.onProgress?.({
        modelKey: 'llm',
        label,
        modelId: this.modelName,
        status: 'ready',
        progress: 1,
        message: `Connected to ${this.baseUrl} (${this.modelName})`,
        cached: true,
        device: 'local-api',
      });
    } catch (err) {
      const rawMsg = err instanceof Error ? err.message : String(err);
      const isPolicyBlock = /Blocked non-local/i.test(rawMsg);
      const helpHint =
        this.engine === 'ollama'
          ? `Make sure Ollama is running locally at ${this.baseUrl} ("ollama serve").`
          : `Make sure LM Studio's Local Server is started on ${this.baseUrl}.`;
      const fullError = isPolicyBlock ? rawMsg : `${rawMsg}. ${helpHint}`;

      config.onProgress?.({
        modelKey: 'llm',
        label,
        modelId: this.modelName || this.baseUrl,
        status: 'error',
        progress: 0,
        message: fullError,
        error: fullError,
        device: 'local-api',
      });
      throw new Error(fullError);
    }
  }

  public async generateStream(options: LLMGenerateOptions): Promise<LLMGenerateResult> {
    if (!this._isReady) {
      throw new Error(`${this.name} is not connected.`);
    }

    const t0 = performance.now();
    let ttftMs: number | null = null;
    let fullText = '';
    let tokensGenerated = 0;
    let aborted = false;

    const localAbort = new AbortController();
    this.activeController = localAbort;

    const onExternalAbort = () => {
      aborted = true;
      localAbort.abort('barge-in');
    };
    options.signal.addEventListener('abort', onExternalAbort, { once: true });

    try {
      const isOllamaNative = this.engine === 'ollama';
      const endpointPath = isOllamaNative ? '/api/chat' : '/v1/chat/completions';
      const safeMessages = sanitizeMessagesForStrictTemplate(options.messages);
      // Allow generous headroom so reasoning-capable local models (Gemma 4, Qwen 3/3.5/4, R1)
      // never exhaust max_tokens inside hidden thinking before emitting spoken content.
      const effectiveMaxTokens = Math.max(options.maxTokens ?? 512, 2048);

      type ReasoningMode = 'both' | 'template' | 'low' | 'ollama-no-think' | 'plain';

      const buildRequestBody = (mode: ReasoningMode): Record<string, unknown> => {
        if (isOllamaNative) {
          return {
            model: this.modelName,
            stream: true,
            ...(mode === 'ollama-no-think' ? { think: false } : {}),
            messages: safeMessages,
            options: {
              temperature: options.temperature ?? 0.68,
              num_predict: effectiveMaxTokens,
              top_p: 0.9,
            },
          };
        }

        const reasoningExtras: Record<string, unknown> =
          mode === 'both'
            ? {
                reasoning_effort: 'none',
                chat_template_kwargs: { enable_thinking: false },
              }
            : mode === 'template'
              ? { chat_template_kwargs: { enable_thinking: false } }
              : mode === 'low'
                ? { reasoning_effort: 'low' }
                : {};

        return {
          model: this.modelName,
          stream: true,
          ...reasoningExtras,
          messages: safeMessages,
          temperature: options.temperature ?? 0.68,
          max_tokens: effectiveMaxTokens,
          top_p: 0.9,
        };
      };

      const modesToTry: ReasoningMode[] = isOllamaNative
        ? ['ollama-no-think', 'plain']
        : ['both', 'template', 'low', 'plain'];

      let resp: Response | null = null;
      for (let mIdx = 0; mIdx < modesToTry.length; mIdx += 1) {
        resp = await fetchLocalEndpoint(this.engine, this.baseUrl, endpointPath, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(buildRequestBody(modesToTry[mIdx])),
          signal: localAbort.signal,
        });

        const hasNextMode = mIdx < modesToTry.length - 1;
        if (hasNextMode && (resp.status === 400 || resp.status === 422)) {
          const errPreview = await resp.clone().text().catch(() => '');
          if (
            /reasoning|think|chat_template|unknown|unrecognized|extra|invalid|unsupported/i.test(
              errPreview,
            )
          ) {
            continue;
          }
        }
        break;
      }

      if (!resp || !resp.ok || !resp.body) {
        const errText = resp ? await resp.text().catch(() => '') : '';
        throw new Error(
          `${this.name} request failed (${resp?.status ?? 'unknown'}): ${errText.slice(0, 180) || resp?.statusText || 'No response'}`,
        );
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      const processLine = (rawLine: string) => {
        const line = rawLine.trim();
        if (!line) return;

        let tokenDelta = '';
        if (isOllamaNative) {
          try {
            const parsed = JSON.parse(line) as {
              message?: { content?: string };
              done?: boolean;
            };
            tokenDelta = parsed.message?.content ?? '';
          } catch {
            // Ignore incomplete line
          }
        } else {
          // OpenAI-compatible SSE format ("data: {...}") used by LM Studio
          if (!line.startsWith('data:')) return;
          const payload = line.slice(5).trim();
          if (payload === '[DONE]') return;
          try {
            const parsed = JSON.parse(payload) as {
              choices?: { delta?: { content?: string } }[];
            };
            tokenDelta = parsed.choices?.[0]?.delta?.content ?? '';
          } catch {
            // Ignore keep-alive or partial chunk
          }
        }

        if (tokenDelta && !options.signal.aborted && !localAbort.signal.aborted) {
          if (ttftMs === null) {
            ttftMs = Math.round(performance.now() - t0);
          }
          tokensGenerated += 1;
          fullText += tokenDelta;
          options.onToken(tokenDelta, options.turnId);
        }
      };

      while (true) {
        if (options.signal.aborted || localAbort.signal.aborted) {
          aborted = true;
          try {
            await reader.cancel();
          } catch {
            // Ignore stream cancel errors
          }
          break;
        }

        const { value, done } = await reader.read();
        if (done) {
          buffer += decoder.decode();
          if (buffer.trim()) {
            for (const finalLine of buffer.split('\n')) {
              processLine(finalLine);
            }
          }
          break;
        }
        if (!value) continue;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const rawLine of lines) {
          processLine(rawLine);
        }
      }
    } catch (err) {
      if (options.signal.aborted || localAbort.signal.aborted) {
        aborted = true;
      } else {
        throw err;
      }
    } finally {
      options.signal.removeEventListener('abort', onExternalAbort);
      if (this.activeController === localAbort) {
        this.activeController = null;
      }
    }

    return {
      turnId: options.turnId,
      fullText,
      ttftMs,
      totalMs: Math.round(performance.now() - t0),
      tokensGenerated,
      aborted,
    };
  }

  public async interrupt(): Promise<void> {
    if (this.activeController) {
      this.activeController.abort('interrupt');
      this.activeController = null;
    }
  }

  public async resetChat(): Promise<void> {
    // Stateless REST endpoints use full message array from Orchestrator
  }

  public async dispose(): Promise<void> {
    const wasReady = this._isReady;
    await this.interrupt();
    this._isReady = false;

    if (wasReady && this.engine === 'ollama' && this.modelName) {
      const unloadCtrl = new AbortController();
      const timeoutId = globalThis.setTimeout(() => unloadCtrl.abort(), 2000);
      try {
        await fetchLocalEndpoint('ollama', this.baseUrl, '/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: this.modelName,
            messages: [],
            keep_alive: 0,
          }),
          signal: unloadCtrl.signal,
        });
      } catch {
        // Ignore unload errors if Ollama is already stopped
      } finally {
        globalThis.clearTimeout(timeoutId);
      }
    }
  }
}
