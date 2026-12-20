# Setup & Development

This guide covers prerequisites, local development hosting, Makefile and npm scripts, static production bundling, and optional local LLM server configuration.

## Local-Only Hosting Model

Face to Face is a **100% client-side browser application** with no application backend server.

- **Node.js (with Vite) is only used to host local development** (`make run` / `npm run dev`), preview the built bundle locally (`make preview` / `npm run preview`), compile static assets into `dist/` (`make build`), and run unit tests (`make test`).
- No Rust, Go, Python, or custom server binary is required.
- For production or self-hosted deployments, serve the static `dist/` directory from any static web host configured with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers (see [Security & Offline Caching](security-and-offline-caching.md)).

## Prerequisites

- **Node.js v20+ / v22+**: Only required for hosting local development (Vite), building the static React/TypeScript bundle into `dist/`, and running Vitest.
- **Browser**: Chrome 113+ or Microsoft Edge 113+ with WebGPU and hardware acceleration enabled.
- **Memory / VRAM**:
  - **Default & Ultra-Light tiers** (`Llama-3.2-1B-Instruct-q4f16_1-MLC` default, `Qwen3.5-0.8B-q4f16_1-MLC`, `Qwen3.5-2B-q4f16_1-MLC`, `gemma-4-E2B-it-q4f16_1-MLC`): 8 GB+ RAM or unified memory (~2.3 GB total WebGPU memory for WebLLM + Whisper + ZONOS3-Mini).
  - **Quality tier** (`gemma-4-E4B-it-q4f16_1-MLC`, `Qwen3.5-4B-q4f16_1-MLC`, or `Llama-3.2-3B-Instruct-q4f16_1-MLC`): 16 GB unified memory or 6+ GB dedicated GPU VRAM recommended.
  - **Non-`shader-f16` GPUs**: FP32 compatibility builds (`gemma-4-E2B-it-q4f32_1-MLC`, `Qwen3.5-0.8B-q4f32_1-MLC`, `Qwen3.5-2B-q4f32_1-MLC`) are available in Pipeline Settings.
- **Audio**: Headphones are recommended for the cleanest hands-free barge-in, though Web Audio `echoCancellation`, `noiseSuppression`, and `autoGainControl` are enabled by default.

## First-Time Setup & Local Development Run

```bash
make run      # runs setup automatically if dependencies are missing, then starts Vite on http://localhost:5173
```

You can also run `make setup` explicitly at any time to install or refresh Node.js dev/build dependencies (`--ignore-scripts`).

Open `http://localhost:5173` in Chrome or Edge. Press `Ctrl+C` in the terminal to stop the dev server cleanly (or run `make stop` from another terminal).

To change the local development port:

```bash
WEB_PORT=8080 make run
```

## Makefile & npm Scripts

| Makefile Target | Equivalent npm Script | Purpose |
| :--- | :--- | :--- |
| `make setup` | `npm install --ignore-scripts` | Installs local development, build, and test dependencies into `node_modules/`. |
| `make run` / `make dev` / `make run-web` | `npm run dev` | Checks whether setup is complete (runs `make setup` automatically if missing) and starts the Vite local development server (`scripts/run-dev.sh`) on `http://localhost:$(WEB_PORT)`. |
| `make preview` | `npm run build && npm run preview` | Builds `dist/` and serves it locally via `vite preview` with COOP/COEP headers. |
| `make build` | `npm run build` | Runs `tsc -b --noEmit` and compiles the static bundle into `dist/`. |
| `make typecheck` | `npm run typecheck` | Runs TypeScript strict type-checking (`tsc -b --noEmit`). |
| `make test` | `npm run test` | Runs Vitest unit tests (`vitest run`). |
| `make stop` | *(none)* | Stops any local Vite dev server tracked in `.run/web.pid` or listening on `WEB_PORT`. |
| `make clean` | *(none)* | Stops any running local dev server and removes `dist/`, `.run/`, `logs/`, `*.log`, `*.tsbuildinfo`, and Vite/TypeScript caches (`node_modules/.vite`, `node_modules/.tmp`). |
| `make distclean` | *(none)* | Runs `make clean` and also removes `node_modules/` for a full reset (the next `make run` re-runs `make setup` automatically). |
| `make help` | *(none)* | Prints a summary of Makefile targets. |

> **macOS Homebrew Node guard:** Both `Makefile` and `scripts/run-dev.sh` automatically prepend `/opt/homebrew/Cellar/llhttp/9.4.*/lib` (or `/usr/local/...`) to `DYLD_FALLBACK_LIBRARY_PATH` on macOS when present, preventing dynamic library mismatches on Homebrew Node installs.

## Static Production Build & ML Asset Bundling

```bash
make build
```

During `vite build`, the custom plugin `staticMlAssetsPlugin` in `vite.config.ts` copies required local ML assets into `dist/` (and serves them directly from `node_modules` during `vite` dev mode) so browsers load everything same-origin under strict `COEP: require-corp` headers without external CDN CORP conflicts:

| Output Path in `dist/` | Source Package | Files Served / Copied |
| :--- | :--- | :--- |
| `/vad/` | `@ricky0123/vad-web/dist` | `.onnx`, `.worklet.js`, `worklet.bundle.min.js` |
| `/ort/` | `onnxruntime-web/dist` (VAD version) | `.wasm`, `ort-wasm*.{mjs,js}` |
| `/ort-tf/` | `onnxruntime-web/dist` (Transformers.js version) | `.wasm`, `ort-wasm*.{mjs,js}` |
| `/mediapipe/wasm/` | `@mediapipe/tasks-vision/wasm` | `.wasm`, `.js` |

## Optional Local LLM Servers (Ollama & LM Studio)

By default, Face to Face runs WebLLM directly in the browser on WebGPU. When hosted locally (`localhost` / `127.0.0.1`), you can optionally connect to a local desktop LLM server while keeping STT, TTS, VAD, and rendering in-browser (Ollama and LM Studio options are disabled and hidden on non-local remote hosts):

1. Start **Ollama** (`ollama serve`, default `http://127.0.0.1:11434`) or **LM Studio Local Server** (default `http://127.0.0.1:1234`).
2. Open **Pipeline Settings** (gear icon in the bottom call bar) -> **Local LLM Brain**, choose **Ollama** or **LM Studio**, and refresh the discovered model list.
3. During local development (`make run` or `make preview`), `localDevLlmProxyPlugin` in `vite.config.ts` routes `/local-proxy/ollama/*` and `/local-proxy/lmstudio/*` over loopback so strict COOP/COEP headers and browser CORS policies work out of the box. When served locally without the dev proxy, `LocalEndpointLLMProvider` automatically falls back to direct loopback `fetch(..., { mode: 'cors' })`.
