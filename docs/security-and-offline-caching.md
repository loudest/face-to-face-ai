# Security & Offline Caching

Face to Face is a 100% in-browser static web application. **Node.js (with Vite) is only used to host local development** (`make run` / `npm run dev`) and local previews (`make preview`). This guide details the required browser isolation headers, Vite local-dev proxy protections, static ML asset bundling, offline Browser Cache API storage, and hardware diagnostics.

## Cross-Origin Isolation & Security Headers

Multi-threaded ONNX Runtime WASM execution (used by Whisper when running on WASM) requires `window.crossOriginIsolated` and `SharedArrayBuffer`. Both the Vite local dev/preview server (`vite.config.ts`) and any production static host serving `dist/` should attach:

- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: require-corp`
- `Cross-Origin-Resource-Policy: same-origin`
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `X-Permitted-Cross-Domain-Policies: none`
- `Referrer-Policy: no-referrer`
- `Permissions-Policy: microphone=(self), camera=(self), geolocation=(), payment=()`
- `Content-Security-Policy: object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'; upgrade-insecure-requests`
- `Strict-Transport-Security: max-age=31536000; includeSubDomains` (for HTTPS production hosts)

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
1. **DNS Rebinding & Same-Origin Enforcement**: Requires a loopback `Host` header (`localhost`, `127.0.0.1`, or `[::1]`), rejects cross-site (`Sec-Fetch-Site` other than `same-origin`/`none`), and rejects non-loopback `Origin` headers (`403`).
2. **Strict Route, Query, & Method Allowlist**: Blocks any route/method outside the four LLM discovery/chat endpoints, rejects path traversal (`..`), and blocks arbitrary query strings (`?`) or fragments (`#`).
3. **Loopback-Only Target Validation**: `X-Local-LLM-Target` must use `http://` on `127.0.0.1`, `localhost`, or `::1` with an unprivileged port (`1024-65535`) and no URL credentials. When targeting `localhost`, it tries `127.0.0.1` before `::1` for macOS IPv4 compatibility.
4. **Response Content-Type Allowlist & Timeout Hygiene**: Only forwards expected local-LLM response media types (`application/json`, `text/event-stream`, `application/x-ndjson`, `application/ndjson`, `text/plain`), falling back to `application/octet-stream` with `X-Content-Type-Options: nosniff`. Destroys hung upstream sockets on timeout.
5. **Immediate Streaming & Abort Propagation**: Streams upstream bytes directly with `X-Accel-Buffering: no` and `X-Local-LLM-Proxy: 1`, returns `413` immediately and destroys the stream if request bodies exceed `32 MB`, and destroys the upstream socket immediately if the browser aborts (barge-in).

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
| **`localStorage`** | `face-to-face-persona-settings-v1` | Persisted `PipelineSettings` (engines, models, voice shaper designs, iOS audio route, VAD, webcam tracking toggles, guardrails) |
| **`localStorage`** | `face-to-face-agent-memory-v1` | Local notes saved by the `memory_save` skill (capped at 100 items) |
| **`localStorage`** | `face-to-face-settings-sections-expanded-v1`, `face-to-face-zonos-shaper-inline-v1`, `face-to-face-webcam-pip-width-v1` | UI drawer collapse and webcam preview width preferences |

## Client-Side Hardening & Input Validation

- **Fail-Closed Model Integrity & Origin Allowlist**: `MediaPipePresenceProvider` verifies the SHA-256 digest of `face_landmarker.task` via `crypto.subtle.digest` and fails closed if Web Crypto is unavailable or the digest mismatches. `zonos3-web/gpu/weights.ts` validates any `?models=` query parameter or configured `modelsBaseUrl` via `assertSafeZonosModelsBaseUrl()` (allowing only same-origin relative paths without `..`/`//` or HTTPS Hugging Face hosts without embedded credentials) and enforces strict byte ceilings on shards (`512 MB`), auxiliary assets (`128 MB`), and JSON manifests (`16 MB`).
- **Guardrails, Visual Prompt Sanitization & Parser Safety**: `GuardrailsEngine` caps scanned user input length (`16,000` chars) and custom rule length (`2,000` chars / `20` lines) against ReDoS and prompt-boundary abuse, redacts common secrets/PII (OpenAI/Anthropic keys, classic and fine-grained GitHub tokens, AWS `AKIA`/`ASIA` keys, JWTs, PEM private keys, SSNs, and Luhn-valid payment cards), and strips prototype-pollution keys (`__proto__`, `constructor`, `prototype`) from tool arguments. `ToolCallParser` bounds pending tag buffers (`16,384` chars) and JSON payloads (`8,192` chars) while stripping prototype-pollution keys. `buildVisualPresencePromptNote()` in `Orchestrator.ts` validates live camera emotions and deception labels against strict allowlists and strips control/bracket/tag characters before injecting visual cues into LLM prompts.
- **Hardened Local Settings Persistence**: `loadPersistedSettings()` in `src/App.tsx` rejects non-plain-object JSON from `localStorage`, strips prototype-pollution keys (`__proto__`, `constructor`, `prototype`), and clamps persisted numeric parameters (`ttsSpeed`, `vadPositiveThreshold`, `vadRedemptionMs`) to safe finite ranges.
- **Sandboxed Built-In Skills**: `evaluateSafeMathExpression` uses a recursive-descent parser with zero `eval`/`Function` usage and an explicit nesting depth cap (`32`). Local memory reads validate stored JSON schemas before use, and active local reminders are capped (`25` timers, `120`-char labels).
- **Custom Avatar Upload Validation**: `AvatarController.loadExternalModel` restricts external URLs to same-origin relative paths, `blob:`, `https:`, or loopback `http:` without embedded credentials, caps uploaded blobs at `100 MB`, verifies the `glTF` binary header (or JSON start) before loading, and always revokes temporary `blob:` URLs in `finally`.

## Diagnostics & Cache Inspector

- **`src/core/HardwareDiagnostics.ts`**: Probes WebGPU adapter name, `shader-f16`, `maxBufferSize`, `crossOriginIsolated`, `SharedArrayBuffer`, `AudioContext`, `mediaDevices`, Web Speech support, CPU cores, and device memory, surfacing actionable warnings in **Pipeline Settings**.
- **`src/core/CacheInspector.ts`**: Reports `navigator.storage.estimate()` usage/quota, detects populated caches (`webllm`, `transformers`, `zonos`, `customAvatarsCount`), and provides `clearAllModelCaches()` to reset cached model weights cleanly.

## Security Audit Recommendations

1. **Plan Major Dependency Upgrades (`npm audit`)**:
   - Upgrade `@ricky0123/vad-web` (`0.0.22` -> `0.0.31+`) to move off legacy `onnxruntime-web` / `onnx-proto` (`protobufjs` advisories), re-verifying `/vad/` and `/ort/` static asset paths in `vite.config.ts`.
   - Upgrade `@huggingface/transformers` (`3.8.1` -> `4.3.2+`) when ready to clear Node-only `sharp` / `tar` advisories (neither `sharp` nor `tar` is bundled into browser `dist/`).
   - Upgrade `vitest` (`3.2.7` -> `5.x`) to resolve dev-only `tinypool` and `@vitest/mocker` advisories.
2. **Enforce Full Static-Host CSP**: Layer the full `script-src` / `connect-src` CSP template above onto your edge host or WAF once verified against any edge-injected scripts (such as bot-management scripts) and model CDN redirects.
3. **Pin Model Revisions & Integrity Hashes**: Continue pinning third-party Hugging Face model URLs to immutable commit hashes (as done for `GEMMA4_E4B_PINNED_COMMIT`) and prefer SHA-256 verification for static `.wasm` and `.task` weights.
4. **Keep `make setup` Using `--ignore-scripts`**: Preserve `--ignore-scripts` in `Makefile` and `scripts/run-dev.sh` to block supply-chain postinstall execution during local development setup.
