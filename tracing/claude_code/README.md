# Claude Code Tracing

Automatic [OpenInference](https://github.com/Arize-ai/openinference) tracing for the Claude Code CLI and the Claude Agent SDK. Spans are exported to [Arize AX](https://arize.com) or [Phoenix](https://github.com/Arize-ai/phoenix).

## Trace structure

Each user turn is represented as an `AGENT` with a separate `LLM` span for every model response. Tool calls are correlated by Claude's `tool_use_id` and parented to the model response that requested them. A subagent invocation is represented as an `AGENT` for the invoking Agent tool call, with the foreground subagent's own model and tool spans nested below it.

```text
Turn 1 (AGENT)
├── LLM call 1 (LLM)
│   └── Agent (AGENT)
│       └── Subagent: Explore (AGENT)
│           ├── LLM call 2 (LLM)
│           │   └── Grep (TOOL)
│           └── LLM call 3 (LLM)
└── LLM call 4 (LLM)
    └── Bash (TOOL)
```

All spans for a turn share one trace ID. Turns from the same Claude Code session share `session.id`. Token and cache usage is attached to the individual `LLM` call that reported it.

Transcript parsing and hook observations are fail-soft. Unknown or malformed records produce diagnostics where possible; missing parents, duplicate IDs, invalid timestamps, and interrupted exports do not prevent the remaining valid graph from being emitted. If the transcript is unavailable, the integration falls back to the legacy turn export instead of inventing model-call boundaries.

### Current limitations

- One foreground subagent is correlated into the main turn. Nested, background, cancelled, and concurrently running subagents are not yet reconstructed as complete subtrees.
- High-fidelity model/tool parenting depends on a readable Claude transcript. The no-transcript fallback remains intentionally less detailed.
- Unknown future Claude transcript schemas are handled fail-soft, but may produce partial graphs until fixtures and parser support are updated.

## Setup
The installer prompts for your backend (Phoenix or Arize AX) and project name, writes credentials to `~/.arize/harness/config.json`, and registers the hooks in `~/.claude/settings.json`.

Pass `--with-skills` to also copy the `manage-claude-code-tracing` skill into the current directory's `.agents/skills/` so Claude can help you manage the configuration interactively.

### Claude Code marketplace

The marketplace flow registers the hooks but skips the interactive wizard, so backend credentials and content-logging preferences must be set directly in `~/.claude/settings.json` under `env`:

```json
{
  "env": {
    "ARIZE_PROJECT_NAME": "claude-code",
    "ARIZE_API_KEY": "<your-arize-api-key>",
    "ARIZE_SPACE_ID": "<your-arize-space-id>",
    "ARIZE_LOG_PROMPTS": "true",
    "ARIZE_LOG_TOOL_DETAILS": "true",
    "ARIZE_LOG_TOOL_CONTENT": "true"
  }
}
```

For Phoenix, swap the Arize keys for `PHOENIX_ENDPOINT` (and optional `PHOENIX_API_KEY`). Each `ARIZE_LOG_*` flag accepts `"true"` or `"false"` — set to `"false"` to opt out per category. Env values take precedence over `~/.arize/harness/config.json`.

Install:

```bash
claude plugin marketplace add Arize-ai/coding-harness-tracing
claude plugin install claude-code-tracing@coding-harness-tracing
```

Uninstall:

```bash
claude plugin uninstall claude-code-tracing@coding-harness-tracing
claude plugin marketplace remove Arize-ai/coding-harness-tracing
```

### Remote setup

#### macOS / Linux

Install:

```bash
curl -sSL https://raw.githubusercontent.com/Arize-ai/coding-harness-tracing/main/install.sh | bash -s -- claude
```

Uninstall:

```bash
curl -sSL https://raw.githubusercontent.com/Arize-ai/coding-harness-tracing/main/install.sh | bash -s -- uninstall claude
```

#### Windows (PowerShell)

Install:

```powershell
iwr -useb https://raw.githubusercontent.com/Arize-ai/coding-harness-tracing/main/install.bat -OutFile $env:TEMP\install.bat
& $env:TEMP\install.bat claude
```

Uninstall:

```powershell
iwr -useb https://raw.githubusercontent.com/Arize-ai/coding-harness-tracing/main/install.bat -OutFile $env:TEMP\install.bat
& $env:TEMP\install.bat uninstall claude
```

### Local setup

```bash
git clone https://github.com/Arize-ai/coding-harness-tracing.git
cd coding-harness-tracing
```

**macOS / Linux**

Install:

```bash
./install.sh claude
```

Uninstall:

```bash
./install.sh uninstall claude
```

**Windows (PowerShell)**

Install:

```powershell
install.bat claude
```

Uninstall:

```powershell
install.bat uninstall claude
```

### Span attributes added by this fork

- `tracer.version`: version of the plugin that emitted the span (`plugin.json` on the plugin path, the installed package version otherwise). It is on every span, so which plugin version a user is running is one query away.
- Everything in `ARIZE_SPAN_ATTRIBUTES` (`k=v,k=v`), on every span, within the limits under *Reserved keys* below. See the environment variables table in the main README for why it exists next to `OTEL_RESOURCE_ATTRIBUTES`.
- `harness.*` on the turn's root span, from the turn context below.

## Turn context: flow and stage

A workspace can declare which flow and stage its work is in, and the plugin publishes that on the root span of each turn. The plugin knows nothing about any workflow: a hook of the workspace (not part of this plugin) writes a small file per session, and the plugin reads it when the turn closes (`Stop` and `StopFailure`).

**File:** `~/.arize/harness/turn-context/<session_id>.json` (directory overridable with `ARIZE_TURN_CONTEXT_DIR`). The key is only the session id Claude Code gives every hook, so the writer does not need the workspace root.

```json
{"v": 1, "updated_ms": 1765320000000,
 "attributes": {"harness.flujo": "asdd", "harness.etapa": "planificar",
                "harness.etapa_fuente": "lane:asdd-2-plan"}}
```

Write it atomically (a temp file in the same directory, then `os.replace`). Last writer wins.

**Attributes**

| Attribute | Values |
|-----------|--------|
| `harness.flujo` | `sdd`, `ftd`, `asdd` |
| `harness.etapa` | `abrir`, `especificar`, `planificar`, `implementar`, `verificar`, `pr`, `cerrar` |
| `harness.etapa_fuente` | the flow's own name for the stage, e.g. `opsx:apply`, `lane:asdd-3-tasks` (matches `^[a-z0-9:_-]{1,40}$`) |
| `harness.etapa_inicio` | set by the plugin, never by the writer: the stage the turn began in, only when it ended in a different one |

**What gets through.** Only keys matching `^harness\.[a-z_]{1,32}$`, with string values matching `^[a-z0-9:_-]{1,40}$` (a trailing newline does not match), at most 8 keys, and `harness.flujo`/`harness.etapa` inside the lists above. **A file with a single invalid entry is dropped whole**, valid entries included: the turn goes out without any `harness.*` from the context, because a half-declared stage misleads more than none. The same applies when the file is missing, older than 24 hours (`updated_ms`), larger than 8 KB, not version 1, not valid JSON, a symlink or not a regular file. None of these breaks the send.

**Which moment counts.** The plugin takes a dated snapshot of the file when a turn opens and another when its `Stop` arrives, and exports the turn from those, so what a later event writes (for example the stage command of the next prompt) never lands on the turn that already ended. A turn exported by the deferred `Stop` worker uses the snapshot its `Stop` took. A turn cut short with Esc, which has no `Stop`, is closed by the next prompt with the snapshot taken when it opened.

**Lifetime.** `SessionEnd` deletes the file only for reason `clear` or `logout`. On any other exit (including a normal one) it stays, so `claude --resume` finds the stage; it stops counting after 24 hours, and the periodic cleanup deletes files older than 7 days. The cleanup only touches `<session_id>.json` and a writer's `.<session_id>.json.tmp*` leftovers in the default directory, and does nothing when `ARIZE_TURN_CONTEXT_DIR` is set. Subagent events carry the parent's session id, so writers must ignore events that carry an `agent_id`.

**Reserved keys.** Attributes from `config.json`, `OTEL_RESOURCE_ATTRIBUTES` or `ARIZE_SPAN_ATTRIBUTES` cannot set `harness.*` or `tracer.version` on Claude Code spans (they are dropped), and are capped at 32 keys per span, 64 characters per key and 256 characters per string value.

## Default Settings

| Setting | Default |
|---------|---------|
| Harness key | `claude-code` |
| Project name | `claude-code` |
| Phoenix endpoint | `http://localhost:6006` |
| Arize AX endpoint | `otlp.arize.com:443` |
| Hook config file | `~/.claude/settings.json` |
| Hook events registered | `SessionStart`, `SessionEnd`, `UserPromptSubmit`, `UserPromptExpansion`, `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `Stop`, `StopFailure`, `SubagentStart`, `SubagentStop`, `Notification`, `PermissionRequest`, `PermissionDenied`, `PreCompact`, `PostCompact` |
| State directory | `~/.arize/harness/state/claude-code/` |
| Log file | `~/.arize/harness/logs/claude-code.log` |

## Content and privacy controls

The capture flags apply to every span in the high-fidelity tree:

| Flag | Protected content |
|------|-------------------|
| `ARIZE_LOG_PROMPTS` | Turn and model inputs/outputs, plus subagent prompts |
| `ARIZE_LOG_TOOL_DETAILS` | Commands, file paths, queries, and URLs extracted from tool inputs |
| `ARIZE_LOG_TOOL_CONTENT` | Tool arguments/results/errors and subagent output |

When a category is disabled, its values are replaced with redaction markers throughout the serialized OTLP payload, including error status messages. Defaults are unchanged by the high-fidelity renderer.

`ARIZE_TRACE_DEBUG=true` is different: it writes raw hook payloads under the harness state directory for troubleshooting. Treat those files as sensitive, enable the option only temporarily, and remove the debug directory when finished.

## Verifying tracing

Run any Claude Code session as you normally would (e.g. `claude` or `claude -p "hello"`). The installed hooks fire on every `SessionStart`, `UserPromptSubmit`, `PreToolUse`, etc.

- Errors and `ARIZE_VERBOSE=true` activity land in `~/.arize/harness/logs/claude-code.log`. To see routine hook activity (`session_start fired`, `emitted LLM span`, etc.), add `"ARIZE_VERBOSE": "true"` under `env` in `~/.claude/settings.json` and re-run a session.
- Confirm spans appear in your configured project in Arize AX or Phoenix.
- Set `"ARIZE_TRACE_ENABLED": "false"` under `env` to temporarily disable tracing without uninstalling, or `"ARIZE_DRY_RUN": "true"` to build spans without sending them.

See the [main README's Environment variables section](../../README.md#environment-variables) for the full list of runtime overrides.
