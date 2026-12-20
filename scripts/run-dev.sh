#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WEB_PORT="${WEB_PORT:-5173}"
OS_NAME="$(uname -s)"

# Auto-guard Homebrew Node on macOS if libllhttp 9.4 is needed by the local Node binary
if [ "$OS_NAME" = "Darwin" ]; then
  for candidate in /opt/homebrew/Cellar/llhttp/9.4.*/lib /usr/local/Cellar/llhttp/9.4.*/lib; do
    if [ -d "$candidate" ]; then
      export DYLD_FALLBACK_LIBRARY_PATH="${candidate}${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
      break
    fi
  done
fi

if ! command -v node >/dev/null 2>&1; then
  echo "[face-to-face] Error: Node.js is not installed. Install Node.js v20+ first." >&2
  exit 1
fi

setup_ready() {
  [ -f "$ROOT_DIR/node_modules/typescript/bin/tsc" ] &&
    [ -f "$ROOT_DIR/node_modules/vite/bin/vite.js" ] &&
    [ -f "$ROOT_DIR/node_modules/vitest/vitest.mjs" ] &&
    [ -f "$ROOT_DIR/node_modules/react/package.json" ] &&
    [ -f "$ROOT_DIR/node_modules/@mlc-ai/web-llm/package.json" ] &&
    [ -f "$ROOT_DIR/node_modules/@huggingface/transformers/package.json" ] &&
    [ -f "$ROOT_DIR/node_modules/@ricky0123/vad-web/package.json" ] &&
    [ -f "$ROOT_DIR/node_modules/@mediapipe/tasks-vision/package.json" ]
}

if ! setup_ready; then
  echo "[face-to-face] Setup pre-check: frontend dependencies missing, running setup first..."
  if ! command -v npm >/dev/null 2>&1; then
    echo "[face-to-face] Error: npm is not installed. Install Node.js v20+ with npm and run 'make setup' first." >&2
    exit 1
  fi
  node "$(command -v npm)" install --ignore-scripts
  if ! setup_ready; then
    echo "[face-to-face] Error: Setup did not install required frontend dependencies. Run 'make setup' manually to inspect the error." >&2
    exit 1
  fi
fi

WEB_PID=""
RUN_DIR="$ROOT_DIR/.run"
mkdir -p "$RUN_DIR"

cleanup() {
  echo ""
  echo "[face-to-face] Shutting down local dev server..."
  if [ -n "$WEB_PID" ] && kill -0 "$WEB_PID" 2>/dev/null; then
    kill "$WEB_PID" 2>/dev/null || true
    wait "$WEB_PID" 2>/dev/null || true
  fi
  rm -f "$RUN_DIR/web.pid"
}

trap cleanup EXIT INT TERM

echo "[face-to-face] Starting Vite local dev server on http://localhost:${WEB_PORT} ..."
node "$ROOT_DIR/node_modules/vite/bin/vite.js" \
  --host localhost \
  --port "$WEB_PORT" \
  --strictPort &
WEB_PID=$!
printf '%s\n' "$WEB_PID" > "$RUN_DIR/web.pid"

echo ""
echo "=============================================================="
echo "  Face to Face Web App : http://localhost:${WEB_PORT}"
echo "  Local Dev Host       : Node.js + Vite (dev only; app is 100% in-browser)"
echo "  Voice Synthesis      : ZONOS3-Mini (100% In-Browser WebGPU)"
echo "  Press Ctrl+C to stop cleanly."
echo "=============================================================="
echo ""

wait "$WEB_PID"
