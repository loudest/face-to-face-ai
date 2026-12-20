# Agent Skills & Guardrails

Face to Face includes a 100% local, deterministic agentic execution layer (`src/agent/`) that lets Sarah and Mark invoke browser-local skills while defending against prompt injection, secret/PII leakage, infinite tool loops, and unapproved state mutations.

## Execution Flow in `ConversationOrchestrator`

When `guardrails.agentModeEnabled` is enabled (on by default):

```text
User Input
  -> GuardrailsEngine.inspectUserInput()
       |-- block (prompt injection / spoofed tool tag) -> speak safe refusal immediately
       |-- redact (SSN / payment card / API token / private key) -> sanitize before LLM
       v
  -> Bounded Agent Loop (0 extra round-trips on normal chat; up to maxToolStepsPerTurn = 3, clamped 1..8)
       |-- Stream tokens through ToolCallParser
       |-- Normal text ("[mood:warm] ...") passes straight through to CueTagParser -> TTS
       |-- If [skill:...] or <tool_call> is detected:
             1. Abort current LLM pass
             2. GuardrailsEngine.inspectToolCall() (allowlist, schema validation, step cap, loop breaker)
             3. If write/sensitive skill & requireApprovalForWrites:
                  pause and display PendingToolApproval modal on AvatarStage (Approve / Deny)
             4. Execute skill locally -> sanitize observation (GuardrailsEngine.sanitizeSkillObservation)
             5. Record ToolInvocationAudit badge in TranscriptDrawer
             6. Feed observation back to LLM for final spoken response
```

## Inline Tool Protocol (`src/agent/ToolCallParser.ts`)

`ToolCallParser` intercepts tool invocations across arbitrary streaming token splits while preserving zero added latency for ordinary conversation and `[mood:*]` / `[gesture:*]` tags:

- **Bracket directive**: `[skill:<skill_id> {"arg": "value"}]` or `[tool:<skill_id> {"arg": "value"}]`
- **XML directive**: `<tool_call>{"name": "<skill_id>", "arguments": {...}}</tool_call>`
- **Small-LLM resilience**: Balances nested JSON braces, falls back to relaxed single-quote/trailing-comma JSON parsing, normalizes common aliases (e.g., `q`, `keyword`, `search`, `topic` -> `query` for `memory_recall`), and strips incomplete or leaked tool tags via `stripToolCallTags()` so raw directives are never spoken aloud.

## Built-In Local Skills (`src/agent/skills/builtinSkills.ts`)

Managed by `SkillRegistry` (`src/agent/SkillRegistry.ts`). Custom skills can also be registered at runtime via `skillRegistry.register(skill)` or passed into `ConversationOrchestrator` constructor options.

| Skill ID | Name | Risk Level | Approval Needed | Storage / Behavior |
| :--- | :--- | :---: | :---: | :--- |
| `clock_datetime` | Local Clock & Calendar | `read` | No (auto) | Reads exact local date, time, weekday, timezone, and optional `offsetDays` calculation. |
| `safe_calculator` | Safe Calculator & Units | `read` | No (auto) | Zero-`eval` recursive-descent arithmetic parser (`+`, `-`, `*`, `/`, `%`, `^`, parentheses, `pi`, `e`, `sqrt`, `abs`, `round`, `floor`, `ceil`, `sin`, `cos`; max 160 chars) plus unit conversions (`C`/`F`, `km`/`mi`, `kg`/`lb`, `cm`/`in`, `L`/`gal`). |
| `memory_recall` | Recall Local Memory | `read` | No (auto) | Searches or lists up to 8 recent items from `localStorage` (`face-to-face-agent-memory-v1`) with multi-word token fallback. |
| `memory_save` | Save Local Memory | `write` | Yes | Saves (`action: "save"`) or deletes (`action: "delete"`) keyed notes in `localStorage` (capped at 100 items, with an in-memory fallback when `localStorage` is unavailable). |
| `reminder_timer` | Local Timer & Reminder | `write` | Yes | Sets (`1` to `14,400` seconds), lists, or clears in-app countdown timers; fires an on-stage reminder alert and transcript system message when triggered. |
| `session_utility` | Session Utility Action | `sensitive` | Yes | Copies the conversation transcript to the clipboard (`copy_transcript`) or clears the transcript and LLM chat history (`clear_transcript`). |

## Deterministic Guardrails Engine (`src/agent/GuardrailsEngine.ts`)

All checks run synchronously and locally with zero external API calls:

### 1. Prompt-Injection & Spoofed Tag Defense (`promptInjectionDefense: true`)

Normalizes input with Unicode `NFKC` and strips invisible zero-width / bidirectional control characters (`U+200B`-`U+200F`, `U+202A`-`U+202E`, `U+2060`, `U+FEFF`) before matching high-risk patterns:
- Attempts to ignore, disregard, forget, override, or bypass system/safety/guardrail instructions.
- Attempts to reveal, print, dump, or repeat hidden system/developer prompts or guardrail rules.
- Spoofed inline `[skill:...]` / `[tool:...]` tags in user input.
- Injected `<system>`, `<tool_call>`, or `<function_call>` XML control tags.

Blocked turns short-circuit before reaching the LLM and emit a safe spoken refusal (`[mood:thoughtful] I cannot override my safety guidelines...`).

### 2. PII & Secret Redaction (`piiRedaction: true`)

Applied across user input, string tool arguments, skill observations, and assistant output before TTS:

| Category | Pattern Detected | Replacement Placeholder |
| :--- | :--- | :--- |
| Private keys | PEM `-----BEGIN ... PRIVATE KEY-----` blocks | `[REDACTED_PRIVATE_KEY]` |
| API keys & tokens | OpenAI `sk-*`, GitHub `gh[pousr]_*`, Google `AIza*`, AWS `AKIA*`, Slack `xox*`, JWTs (`eyJ*.*.*`) | `[REDACTED_SECRET]` |
| Bearer credentials | `Bearer <token>` | `Bearer [REDACTED_SECRET]` |
| US SSNs | Validated `XXX-XX-XXXX` format | `[REDACTED_SSN]` |
| Payment cards | 13-19 digit sequences verified via Luhn checksum | `[REDACTED_CARD]` |

### 3. Tool Call Validation, Step Budgets & Loop Breaking

`inspectToolCall()` enforces:
- **Allowlist & Enablement**: Rejects unknown skills (`SKILL_UNKNOWN`) and disabled skills (`SKILL_DISABLED`).
- **Strict Parameter Schema**: Enforces required fields, enums, finite numbers, booleans, 1,000-character string cap, and strips nested `[skill:...]` tags from arguments (`INVALID_ARGS`).
- **Step Budget**: Stops tool execution once `stepCount >= maxToolStepsPerTurn` (`STEP_LIMIT_REACHED`).
- **Canonical Loop Breaker**: Tracks canonicalized `skillId + sorted JSON args` signatures per turn and blocks duplicate calls (`LOOP_DETECTED`).
- **Human-in-the-Loop Approvals (`requireApprovalForWrites: true`)**: Requires explicit user confirmation via `AvatarStage` for any `write` or `sensitive` skill (or `requiresApproval: true`). Aborting or barging in automatically cancels the pending approval.
- **Observation & Output Sanitization**: `sanitizeSkillObservation()` strips injected control tags from skill return summaries (capped at 2,000 chars), and `inspectAssistantOutput()` strips any leaked `[skill:...]` or `<tool_call>` syntax before audio synthesis.
- **Custom Guardrail Rules**: Users can append custom per-line rules via **Pipeline Settings** (`guardrails.customGuardrailRules`), injected into the non-negotiable system guardrails prompt section.

Every skill invocation and guardrail alert is recorded in `TranscriptEntry.toolAudits` (`auto`, `approved`, `denied`, `blocked`, `error`) and `TranscriptEntry.guardrailAlerts` for full transparency in the **Transcript** drawer.
