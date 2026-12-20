.PHONY: run dev run-web preview setup ensure-setup build test typecheck stop clean distclean help

WEB_PORT ?= 5173

help:
	@echo "Face to Face - Makefile Targets"
	@echo "  make setup      Install Node.js dependencies for local development and static builds"
	@echo "  make run        Check setup (runs make setup if needed) and start Vite on http://localhost:$(WEB_PORT)"
	@echo "  make dev        Alias for make run"
	@echo "  make run-web    Alias for make run"
	@echo "  make preview    Build dist/ and preview the static bundle locally via Vite"
	@echo "  make build      Type-check and build the static frontend bundle into dist/"
	@echo "  make typecheck  Run TypeScript strict type-checking"
	@echo "  make test       Run frontend Vitest unit tests"
	@echo "  make stop       Stop any local Vite dev/preview server on WEB_PORT"
	@echo "  make clean      Stop dev server and remove build outputs, runtime files, and caches"
	@echo "  make distclean  Run make clean and also remove node_modules/ for a full reset"

NODE_GUARD := if [ "$$(uname -s)" = "Darwin" ]; then for c in /opt/homebrew/Cellar/llhttp/9.4.*/lib /usr/local/Cellar/llhttp/9.4.*/lib; do [ -d "$$c" ] && export DYLD_FALLBACK_LIBRARY_PATH="$$c$${DYLD_FALLBACK_LIBRARY_PATH:+:$$DYLD_FALLBACK_LIBRARY_PATH}" && break; done; fi
SETUP_READY := [ -f "./node_modules/typescript/bin/tsc" ] && [ -f "./node_modules/vite/bin/vite.js" ] && [ -f "./node_modules/vitest/vitest.mjs" ] && [ -f "./node_modules/react/package.json" ] && [ -f "./node_modules/@mlc-ai/web-llm/package.json" ] && [ -f "./node_modules/@huggingface/transformers/package.json" ] && [ -f "./node_modules/@ricky0123/vad-web/package.json" ] && [ -f "./node_modules/@mediapipe/tasks-vision/package.json" ]
CHECK_NODE_DEPS := if ! ($(SETUP_READY)); then echo "[face-to-face] Error: Frontend dependencies are not installed (node_modules missing). Run make setup first." >&2; exit 1; fi

setup:
	@bash -c '$(NODE_GUARD); if ! command -v node >/dev/null 2>&1; then echo "[face-to-face] Error: Node.js is not installed. Install Node.js v20+ first." >&2; exit 1; fi; node "$$(command -v npm)" install --ignore-scripts'

ensure-setup:
	@if ! ($(SETUP_READY)); then \
		echo "[face-to-face] Setup pre-check: dependencies missing, running make setup first..."; \
		$(MAKE) setup; \
	fi

run: ensure-setup
	@chmod +x scripts/run-dev.sh
	@WEB_PORT=$(WEB_PORT) ./scripts/run-dev.sh

dev: run

run-web: run

preview: build
	@bash -c '$(CHECK_NODE_DEPS); $(NODE_GUARD); node ./node_modules/vite/bin/vite.js preview --host localhost --port $(WEB_PORT) --strictPort'

typecheck:
	@bash -c '$(CHECK_NODE_DEPS); $(NODE_GUARD); node ./node_modules/typescript/bin/tsc -b --noEmit'

test:
	@bash -c '$(CHECK_NODE_DEPS); $(NODE_GUARD); node ./node_modules/vitest/vitest.mjs run'

build: typecheck
	@bash -c '$(CHECK_NODE_DEPS); $(NODE_GUARD); node ./node_modules/vite/bin/vite.js build'

stop:
	@bash -c ' \
	  stopped=0; \
	  if [ -f ".run/web.pid" ]; then \
	    pid=$$(tr -d "[:space:]" < ".run/web.pid"); \
	    if [ -n "$$pid" ] && kill -0 "$$pid" 2>/dev/null; then \
	      cmd=$$(ps -p "$$pid" -o args= 2>/dev/null || true); \
	      if printf "%s" "$$cmd" | grep -Eq "vite"; then \
	        kill "$$pid" 2>/dev/null || true; stopped=1; \
	      fi; \
	    fi; \
	    rm -f ".run/web.pid"; \
	  fi; \
	  if [ "$$stopped" = "0" ] && command -v lsof >/dev/null 2>&1; then \
	    for pid in $$(lsof -tiTCP:$(WEB_PORT) -sTCP:LISTEN 2>/dev/null || true); do \
	      cmd=$$(ps -p "$$pid" -o args= 2>/dev/null || true); \
	      if printf "%s" "$$cmd" | grep -Eq "vite"; then \
	        kill "$$pid" 2>/dev/null || true; \
	      fi; \
	    done; \
	  fi'
	@echo "Stopped Face to Face local dev server (port $(WEB_PORT))."

clean: stop
	@rm -rf dist .run logs node_modules/.vite node_modules/.tmp *.log *.tsbuildinfo
	@echo "Cleaned Face to Face build outputs, runtime files, and caches."

distclean: clean
	@rm -rf node_modules .venv-mlx
	@echo "Removed installed dependencies (node_modules/). Next 'make run' will run setup automatically."
