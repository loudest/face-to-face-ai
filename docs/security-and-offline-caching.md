# Security & Offline Caching

Face to Face is a 100% in-browser static web application. **Node.js (with Vite) is only used to host local development** (`make run` / `npm run dev`) and local previews (`make preview`). This guide details the required browser isolation headers, Vite local-dev proxy protections, static ML asset bundling, offline Browser Cache API storage, and hardware diagnostics.

## Cross-Origin Isolation & Security Headers

Multi-threaded ONNX Runtime WASM execution (used by Whisper when running on WASM) requires `window.crossOriginIsolated` and `SharedArrayBuffer`. Both the Vite local dev/preview server (`vite.config.ts`) and any production static host serving `dist/` should attach:

- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: require-corp`
- `Cross-Origin-Resource-Policy: same-origin`
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: no-referrer`
- `Permissions-Policy: microphone=(self), camera=(self), geolocation=(), payment=()`

### Recommended Static Host Content-Security-Policy (CSP)

When deploying the static `dist/` folder to a static web host (such as Cloudflare Pages, Netlify, Nginx, or Caddy), you can additionally configure this strict CSP:

```text
default-src 'self';
script-src 'self' 'wasm-unsafe-eval' blob:;
style-src 'self' 'unsafe-inline';
img-src 'self' data: blob:;
media-src 'self' blob:;
font-src 'self' data:;
worker-src 'self' blob:;
connect-src 'self' data: blob: https://huggingface.co https://*.hf.co https://cdn-lfs.huggingface.co https://cdn-lfs-us-1.huggingface.co https://cdn-lfs.hf.co https://raw.githubusercontent.com https://storage.googleapis.com;
object-src 'none';
base-uri 'self';
frame-ancestors 'none';
form-action 'self'
```

## Vite Local Development Proxy Hardening

Because `COEP: require-corp` blocks cross-origin fetches to local desktop LLM servers that do not emit `Cross-Origin-Resource-Policy: cross-origin`, `vite.config.ts` includes a **local-development-only** middleware (`localDevLlmProxyPlugin`) active only during `vite` and `vite preview`:

| Route | Allowed Operations | Default Upstream |
| :--- | :--- | :--- |
| `/local-proxy/ollama/*` | `GET /api/tags`, `POST /api/chat` | `http://127.0.0.1:11434` |
| `/local-proxy/lmstudio/*` | `GET /v1/models`, `POST /v1/chat/completions` | `http://127.0.0.1:1234` |

Guardrails enforced by the local dev proxy:
1. **Same-Origin Enforcement**: Rejects cross-site (`Sec-Fetch-Site` other than `same-origin`/`none`) and non-loopback `Origin` headers (`403`).
2. **Strict Route & Method Allowlist**: Blocks any route/method outside the four LLM discovery/chat endpoints and rejects path traversal (`..`).
3. **Loopback-Only Target Validation**: `X-Local-LLM-Target` must use `http://` on `127.0.0.1`, `localhost`, or `::1` with an unprivileged port (`1024-65535`) and no URL credentials. When targeting `localhost`, it tries `127.0.0.1` before `::1` for macOS IPv4 compatibility.
4. **Immediate Streaming & Abort Propagation**: Streams upstream bytes directly with `X-Accel-Buffering: no` and `X-Local-LLM-Proxy: 1`, caps request bodies at `32 MB`, and destroys the upstream socket immediately if the browser aborts (barge-in).

On static hosts where `/local-proxy/*` does not exist, `LocalEndpointLLMProvider` automatically falls back to direct loopback `fetch(..., { mode: 'cors' })` while enforcing the same loopback-only URL check client-side (`assertLoopbackEndpoint`).

## Same-Origin Static ML Asset Bundling

`staticMlAssetsPlugin` in `vite.config.ts` serves `/vad/`, `/ort/`, `/ort-tf/`, and `/mediapipe/wasm/` directly from `node_modules` during `vite` dev mode and copies them into `dist/` during `make build` so every ONNX, Silero VAD, and MediaPipe WASM file loads same-origin with `CORP: same-origin`.

Recommended static-host `Cache-Control` rules for `dist/`:
- `/assets/*`, `/vad/*`, `/ort/*`, `/ort-tf/*`, `/mediapipe/wasm/*`: `public, max-age=31536000, immutable`
- `/index.html`: `no-cache`
- `/avatars/*`: `public, max-age=300`

## Browser Offline Storage

After the initial model download, Face to Face reloads completely offline from local browser storage:

| Storage Mechanism | Store / Key Name | Contents |
| :--- | :--- | :--- |
| **Cache API** | WebLLM caches (`*webllm*`) | Quantized WebLLM model shards and WASM libraries |
| **Cache API** | Transformers.js caches (`*transformers*`) | Whisper ONNX encoder/decoder weights |
| **Cache API** | `zonos3-web-models-v6` | ~920 MB ZONOS3-Mini backbone, ZAC-1 codec shards, voice embeddings, and `steer.gguf` |
| **Cache API** | `face-to-face-mediapipe-models-v1` | SHA-256 verified MediaPipe `face_landmarker.task` (~3.7 MB) |
| **IndexedDB** | `face-to-face-avatars-v1` (`avatars` store) | User-uploaded custom GLB/VRM avatar blobs keyed by `personaId` |
| **`localStorage`** | `face-to-face-persona-settings-v1` | Persisted `PipelineSettings` (engines, models, voice shaper designs, VAD, guardrails) |
| **`localStorage`** | `face-to-face-agent-memory-v1` | Local notes saved by the `memory_save` skill (capped at 100 items) |
| **`localStorage`** | `face-to-face-settings-sections-expanded-v1`, `face-to-face-zonos-shaper-inline-v1` | UI drawer collapse preferences |

## Diagnostics & Cache Inspector

- **`src/core/HardwareDiagnostics.ts`**: Probes WebGPU adapter name, `shader-f16`, `maxBufferSize`, `crossOriginIsolated`, `SharedArrayBuffer`, `AudioContext`, `mediaDevices`, Web Speech support, CPU cores, and device memory, surfacing actionable warnings in **Pipeline Settings**.
- **`src/core/CacheInspector.ts`**: Reports `navigator.storage.estimate()` usage/quota, detects populated caches (`webllm`, `transformers`, `zonos`, `customAvatarsCount`), and provides `clearAllModelCaches()` to reset cached model weights cleanly.
