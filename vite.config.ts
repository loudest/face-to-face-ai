import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import type { Connect, Plugin } from 'vite';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

interface StaticAssetMapping {
  urlPrefix: string;
  sourceDir: string;
  filter: (fileName: string) => boolean;
}

const MAX_PROXY_BODY_BYTES = 32 * 1024 * 1024;

const ISOLATION_HEADERS: Record<string, string> = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'Referrer-Policy': 'no-referrer',
  'Permissions-Policy': 'microphone=(self), camera=(self), geolocation=(), payment=()',
};

const VAD_ORT_DIR = fs.existsSync(
  path.resolve(
    import.meta.dirname,
    'node_modules/@ricky0123/vad-web/node_modules/onnxruntime-web/dist',
  ),
)
  ? path.resolve(
      import.meta.dirname,
      'node_modules/@ricky0123/vad-web/node_modules/onnxruntime-web/dist',
    )
  : path.resolve(import.meta.dirname, 'node_modules/onnxruntime-web/dist');

const TRANSFORMERS_ORT_DIR = fs.existsSync(
  path.resolve(
    import.meta.dirname,
    'node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist',
  ),
)
  ? path.resolve(
      import.meta.dirname,
      'node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist',
    )
  : path.resolve(import.meta.dirname, 'node_modules/onnxruntime-web/dist');

const STATIC_ML_ASSETS: StaticAssetMapping[] = [
  {
    urlPrefix: '/vad/',
    sourceDir: path.resolve(import.meta.dirname, 'node_modules/@ricky0123/vad-web/dist'),
    filter: (name) =>
      name.endsWith('.onnx') ||
      name.endsWith('.worklet.js') ||
      name.endsWith('worklet.bundle.min.js'),
  },
  {
    urlPrefix: '/ort/',
    sourceDir: VAD_ORT_DIR,
    filter: (name) =>
      name.endsWith('.wasm') ||
      (name.startsWith('ort-wasm') && (name.endsWith('.mjs') || name.endsWith('.js'))),
  },
  {
    urlPrefix: '/ort-tf/',
    sourceDir: TRANSFORMERS_ORT_DIR,
    filter: (name) =>
      name.endsWith('.wasm') ||
      (name.startsWith('ort-wasm') && (name.endsWith('.mjs') || name.endsWith('.js'))),
  },
  {
    urlPrefix: '/mediapipe/wasm/',
    sourceDir: path.resolve(import.meta.dirname, 'node_modules/@mediapipe/tasks-vision/wasm'),
    filter: (name) => name.endsWith('.wasm') || name.endsWith('.js'),
  },
];

function mimeTypeForMlAsset(fileName: string): string {
  if (fileName.endsWith('.wasm')) return 'application/wasm';
  if (fileName.endsWith('.js') || fileName.endsWith('.mjs')) {
    return 'application/javascript; charset=utf-8';
  }
  return 'application/octet-stream';
}

/**
 * Serves ONNX Runtime WASM, Silero VAD models/worklets, and MediaPipe WASM in Vite dev mode
 * and copies them into dist/ during production builds so static hosts serve all assets same-origin
 * under strict COOP/COEP headers.
 */
function staticMlAssetsPlugin(): Plugin {
  let outDir = 'dist';

  return {
    name: 'static-ml-assets',
    configResolved(config) {
      outDir = config.build.outDir;
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!req.url || (req.method !== 'GET' && req.method !== 'HEAD')) {
          next();
          return;
        }
        const pathname = req.url.split('?')[0];
        for (const mapping of STATIC_ML_ASSETS) {
          if (!pathname.startsWith(mapping.urlPrefix)) continue;
          const rel = pathname.slice(mapping.urlPrefix.length);
          if (
            !rel ||
            rel.includes('/') ||
            rel.includes('\\') ||
            rel.includes('..') ||
            !mapping.filter(rel)
          ) {
            next();
            return;
          }
          const fullPath = path.join(mapping.sourceDir, rel);
          if (!fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) {
            next();
            return;
          }
          const stat = fs.statSync(fullPath);
          for (const [k, v] of Object.entries(ISOLATION_HEADERS)) {
            res.setHeader(k, v);
          }
          res.setHeader('Content-Type', mimeTypeForMlAsset(rel));
          res.setHeader('Content-Length', String(stat.size));
          res.setHeader('Cache-Control', 'no-cache');
          res.statusCode = 200;
          if (req.method === 'HEAD') {
            res.end();
          } else {
            fs.createReadStream(fullPath).pipe(res);
          }
          return;
        }
        next();
      });
    },
    closeBundle() {
      for (const mapping of STATIC_ML_ASSETS) {
        if (!fs.existsSync(mapping.sourceDir)) continue;
        const targetDir = path.resolve(
          import.meta.dirname,
          outDir,
          mapping.urlPrefix.replace(/^\/+/, ''),
        );
        fs.mkdirSync(targetDir, { recursive: true });
        for (const entry of fs.readdirSync(mapping.sourceDir)) {
          if (!mapping.filter(entry)) continue;
          const src = path.join(mapping.sourceDir, entry);
          const dst = path.join(targetDir, entry);
          if (fs.statSync(src).isFile()) {
            fs.copyFileSync(src, dst);
          }
        }
      }
    },
  };
}

type ProxyEngine = 'ollama' | 'lmstudio';

function parseLoopbackTarget(
  raw: string,
): { host: string; port: number } | { status: number; error: string } {
  let parsed: URL;
  try {
    parsed = new URL(raw.trim());
  } catch {
    return { status: 400, error: 'Invalid local endpoint URL.' };
  }
  if (parsed.username || parsed.password) {
    return { status: 400, error: 'Invalid local endpoint URL.' };
  }
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  const port = parsed.port ? Number(parsed.port) : 80;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return { status: 400, error: 'Invalid port in local endpoint URL.' };
  }
  if (parsed.protocol !== 'http:' || (host !== '127.0.0.1' && host !== 'localhost' && host !== '::1')) {
    return {
      status: 403,
      error: 'Local proxy only permits http://127.0.0.1 or http://localhost endpoints.',
    };
  }
  if (port < 1024) {
    return {
      status: 403,
      error: 'Local proxy only permits unprivileged loopback ports (1024-65535).',
    };
  }
  return { host, port };
}

const ALLOWED_PROXY_RESPONSE_CONTENT_TYPES = new Set([
  'application/json',
  'text/event-stream',
  'application/x-ndjson',
  'application/ndjson',
  'text/plain',
]);

function isLoopbackHostHeader(hostHeader: string | undefined): boolean {
  if (!hostHeader) return false;
  const trimmed = hostHeader.trim().toLowerCase();
  return /^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?$/.test(trimmed);
}

function sanitizeProxyContentType(raw: string | string[] | undefined): string {
  const first = Array.isArray(raw) ? raw[0] : raw;
  if (!first) return 'application/octet-stream';
  const mediaType = first.split(';')[0]?.trim().toLowerCase() ?? '';
  if (ALLOWED_PROXY_RESPONSE_CONTENT_TYPES.has(mediaType)) {
    return first;
  }
  return 'application/octet-stream';
}

function isAllowedProxyOperation(engine: ProxyEngine, method: string, upstreamPath: string): boolean {
  if (upstreamPath.includes('?') || upstreamPath.includes('#')) {
    return false;
  }
  let decoded: string;
  try {
    decoded = decodeURIComponent(upstreamPath);
  } catch {
    return false;
  }
  if (decoded.split('/').some((seg) => seg === '..')) {
    return false;
  }
  const m = method.toUpperCase();
  if (engine === 'ollama') {
    return (m === 'GET' && decoded === '/api/tags') || (m === 'POST' && decoded === '/api/chat');
  }
  return (
    (m === 'GET' && decoded === '/v1/models') ||
    (m === 'POST' && decoded === '/v1/chat/completions')
  );
}

function writeProxyJson(res: http.ServerResponse, status: number, payload: Record<string, string>): void {
  for (const [k, v] of Object.entries(ISOLATION_HEADERS)) {
    res.setHeader(k, v);
  }
  res.setHeader('X-Local-LLM-Proxy', '1');
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache');
  res.statusCode = status;
  res.end(JSON.stringify(payload));
}

function createLocalDevLlmProxyMiddleware(): Connect.NextHandleFunction {
  return (req, res, next) => {
    const rawUrl = req.url ?? '';
    const qIdx = rawUrl.indexOf('?');
    const pathname = qIdx === -1 ? rawUrl : rawUrl.slice(0, qIdx);
    const query = qIdx === -1 ? '' : rawUrl.slice(qIdx);

    let engine: ProxyEngine | null = null;
    let rest = '';
    if (pathname.startsWith('/local-proxy/ollama/')) {
      engine = 'ollama';
      rest = pathname.slice('/local-proxy/ollama/'.length);
    } else if (pathname.startsWith('/local-proxy/lmstudio/')) {
      engine = 'lmstudio';
      rest = pathname.slice('/local-proxy/lmstudio/'.length);
    } else {
      next();
      return;
    }

    if (!isLoopbackHostHeader(req.headers.host)) {
      writeProxyJson(res, 403, { error: 'Non-loopback Host header is blocked.' });
      return;
    }

    const sfs = String(req.headers['sec-fetch-site'] ?? '').trim().toLowerCase();
    if (sfs && sfs !== 'same-origin' && sfs !== 'none') {
      writeProxyJson(res, 403, { error: 'Cross-site proxy requests are blocked.' });
      return;
    }

    const origin = String(req.headers.origin ?? '').trim();
    if (origin) {
      const originCheck = parseLoopbackTarget(origin);
      if ('error' in originCheck) {
        writeProxyJson(res, 403, { error: 'Cross-origin proxy requests are blocked.' });
        return;
      }
    }

    const method = (req.method ?? 'GET').toUpperCase();
    const upstreamPath = `/${rest}`;
    if (query || !isAllowedProxyOperation(engine, method, upstreamPath)) {
      writeProxyJson(res, 403, { error: 'Proxy route, query string, or method is not permitted.' });
      return;
    }

    const defaultPort = engine === 'ollama' ? 11434 : 1234;
    const rawTarget = String(req.headers['x-local-llm-target'] ?? '').trim() || `http://127.0.0.1:${defaultPort}`;
    const target = parseLoopbackTarget(rawTarget);
    if ('error' in target) {
      writeProxyJson(res, target.status, { error: target.error });
      return;
    }

    const chunks: Buffer[] = [];
    let totalBytes = 0;
    let bodyTooLarge = false;

    req.on('data', (chunk: Buffer) => {
      if (bodyTooLarge) return;
      totalBytes += chunk.length;
      if (totalBytes > MAX_PROXY_BODY_BYTES) {
        bodyTooLarge = true;
        if (!res.headersSent) {
          writeProxyJson(res, 413, { error: 'Request body too large.' });
        }
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });

    req.on('end', () => {
      if (bodyTooLarge || res.writableEnded) {
        return;
      }

      const bodyBuf = chunks.length > 0 ? Buffer.concat(chunks) : undefined;
      const hosts = target.host === 'localhost' ? ['127.0.0.1', '::1'] : [target.host];
      let attempt = 0;
      let activeUpReq: http.ClientRequest | null = null;
      let clientClosed = false;

      req.on('close', () => {
        clientClosed = true;
        activeUpReq?.destroy();
      });

      const tryConnect = (): void => {
        if (clientClosed) return;
        const host = hosts[attempt];
        const headers: Record<string, string> = {};
        if (req.headers['content-type']) headers['content-type'] = String(req.headers['content-type']);
        if (req.headers.accept) headers.accept = String(req.headers.accept);
        if (req.headers.authorization) headers.authorization = String(req.headers.authorization);
        if (bodyBuf && bodyBuf.length > 0) headers['content-length'] = String(bodyBuf.length);

        const upReq = http.request(
          {
            hostname: host,
            port: target.port,
            path: upstreamPath,
            method,
            headers,
            timeout: 300_000,
          },
          (upRes) => {
            for (const [k, v] of Object.entries(ISOLATION_HEADERS)) {
              res.setHeader(k, v);
            }
            res.setHeader('X-Local-LLM-Proxy', '1');
            res.setHeader('Content-Type', sanitizeProxyContentType(upRes.headers['content-type']));
            res.setHeader('Cache-Control', 'no-cache');
            res.setHeader('X-Accel-Buffering', 'no');
            res.statusCode = upRes.statusCode ?? 502;
            res.flushHeaders();
            upRes.pipe(res);
          },
        );
        activeUpReq = upReq;

        upReq.on('timeout', () => {
          upReq.destroy(new Error('Local upstream request timed out.'));
        });

        upReq.on('error', () => {
          attempt += 1;
          if (!res.headersSent && attempt < hosts.length) {
            tryConnect();
            return;
          }
          if (!res.headersSent) {
            writeProxyJson(res, 502, { error: 'Local upstream service unavailable.' });
          } else {
            res.end();
          }
        });

        if (bodyBuf && bodyBuf.length > 0) {
          upReq.write(bodyBuf);
        }
        upReq.end();
      };

      tryConnect();
    });
  };
}

/**
 * Local-development-only loopback proxy for optional local Ollama / LM Studio servers
 * so strict COOP/COEP isolation headers work cleanly during `vite` / `vite preview`.
 */
function localDevLlmProxyPlugin(): Plugin {
  const middleware = createLocalDevLlmProxyMiddleware();
  return {
    name: 'local-dev-llm-proxy',
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [react(), staticMlAssetsPlugin(), localDevLlmProxyPlugin()],
  server: {
    host: 'localhost',
    port: 5173,
    headers: ISOLATION_HEADERS,
  },
  preview: {
    host: 'localhost',
    port: 5173,
    headers: ISOLATION_HEADERS,
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    include: [
      '@mlc-ai/web-llm',
      'loglevel',
      '@ricky0123/vad-web',
      '@mediapipe/tasks-vision',
    ],
    exclude: ['@huggingface/transformers'],
  },
  build: {
    target: 'es2022',
    sourcemap: false,
  },
});
