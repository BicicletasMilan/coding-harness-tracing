#!/usr/bin/env python3
"""Shared library for coding-harness-tracing: state management, file locking, and span building.

Provides FileLock (cross-platform file locking), StateManager (per-session
key-value state backed by JSON files), and OTLP span building functions.
Replaces the jq-based state functions in common.sh lines 46-109 and
build_span/build_multi_span from common.sh lines 277-317 / codex common.sh lines 110-145.
"""

import atexit
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import IO, NamedTuple, Optional, TextIO

from core.otlp_proto import otlp_json_to_protobuf

# ---------------------------------------------------------------------------
# Environment helper — reads tracing-related env vars with defaults
# ---------------------------------------------------------------------------


class _Env:
    """Lazy accessor for tracing-related environment variables.

    Property reads are live (not cached) so tests can monkeypatch os.environ.
    """

    @property
    def trace_enabled(self) -> bool:
        return os.environ.get("ARIZE_TRACE_ENABLED", "true").lower() == "true"

    @property
    def project_name(self) -> str:
        return os.environ.get("ARIZE_PROJECT_NAME", "")

    def get_user_id(self, service_name: str = "") -> str:
        """Resolve user id, checking highest precedence first and returning on
        the first hit:

        1. ``ARIZE_USER_ID`` env var (env always wins; an explicit empty value
           blanks it)
        2. ``harnesses.<service_name>.user_id`` in config.json (per-harness)
        3. top-level ``user_id`` in config.json (global)
        → ``""`` if none set
        """
        raw = os.environ.get("ARIZE_USER_ID")
        if raw is not None:
            return raw
        cfg = self._top_level_config
        if service_name:
            harnesses = cfg.get("harnesses")
            if isinstance(harnesses, dict):
                entry = harnesses.get(service_name)
                if isinstance(entry, dict) and entry.get("user_id"):
                    return str(entry["user_id"])
        val = cfg.get("user_id")
        return str(val) if val else ""

    @property
    def user_id(self) -> str:
        return self.get_user_id()

    def _resolve_target(self, harness_cfg: dict) -> str:
        """Resolve the backend target: env-derived wins over the config target.

        ``PHOENIX_ENDPOINT`` → phoenix; ``ARIZE_API_KEY``+``ARIZE_SPACE_ID`` →
        arize; otherwise ``harness_cfg['target']`` (``""`` if unset). Mirrors the
        precedence in :func:`resolve_backend` so project-name resolution stays in
        sync with the backend actually chosen.
        """
        if self.phoenix_endpoint:
            return "phoenix"
        if self.api_key and self.space_id:
            return "arize"
        return harness_cfg.get("target", "") if isinstance(harness_cfg, dict) else ""

    def project_name_for(self, service_name: str = "") -> str:
        """Resolve a harness's project name from env + config.json, target-aware.

        Determines the backend target (env-derived, else the config entry) and
        returns the framework-scoped env override (``PHOENIX_PROJECT`` /
        ``PHOENIX_PROJECT_NAME`` on Phoenix, ``ARIZE_PROJECT_NAME`` on Arize),
        else the config ``project_name``, else ``""``. Adapters supply their own
        fallback (service name or cwd basename) when this returns empty.
        """
        harness_cfg: dict = {}
        harnesses = self._top_level_config.get("harnesses")
        if isinstance(harnesses, dict):
            entry = harnesses.get(service_name)
            if isinstance(entry, dict):
                harness_cfg = entry
        target = self._resolve_target(harness_cfg)
        return resolve_project_name(target, harness_cfg)

    @property
    def verbose(self) -> bool:
        return os.environ.get("ARIZE_VERBOSE", "").lower() == "true"

    @property
    def dry_run(self) -> bool:
        return os.environ.get("ARIZE_DRY_RUN", "false").lower() == "true"

    @property
    def log_file(self) -> str:
        # Each harness adapter sets ARIZE_LOG_FILE to its per-harness path under
        # ~/.arize/harness/logs/ at import time; the env var also acts as the
        # explicit user override. Fall back to the shared kit log only when no
        # adapter has run (e.g. ad-hoc imports of core.common).
        override = os.environ.get("ARIZE_LOG_FILE")
        if override:
            return override
        from core.constants import LOG_DIR

        return str(LOG_DIR / "agent-kit.log")

    @property
    def phoenix_endpoint(self) -> str:
        return os.environ.get("PHOENIX_ENDPOINT", "")

    @property
    def phoenix_project_name(self) -> str:
        # Phoenix-native project override, consulted only on the Phoenix backend.
        # PHOENIX_PROJECT is the var users reach for; PHOENIX_PROJECT_NAME mirrors
        # the Phoenix SDK's own env var. PHOENIX_PROJECT wins if both are set.
        return os.environ.get("PHOENIX_PROJECT", "") or os.environ.get("PHOENIX_PROJECT_NAME", "")

    @property
    def phoenix_api_key(self) -> str:
        # Phoenix auth token. Prefer the dedicated PHOENIX_API_KEY (written by the
        # installers and documented in the README); fall back to ARIZE_API_KEY for
        # backward compatibility with configs that reused the Arize key.
        return os.environ.get("PHOENIX_API_KEY", "") or os.environ.get("ARIZE_API_KEY", "")

    @property
    def api_key(self) -> str:
        return os.environ.get("ARIZE_API_KEY", "")

    @property
    def space_id(self) -> str:
        return os.environ.get("ARIZE_SPACE_ID", "")

    @functools.cached_property
    def _top_level_config(self) -> dict:
        """Full top-level config.json mapping. Loaded once per process."""
        try:
            from core.config import load_config

            data = load_config()
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @functools.cached_property
    def _logging_config(self) -> dict:
        """Top-level `logging` block from config.json. Loaded once per process."""
        try:
            from core.config import load_config

            block = load_config().get("logging")
            return block if isinstance(block, dict) else {}
        except Exception:
            return {}

    # cached_property attributes that read config.json once per process. Kept in
    # one place so invalidate_caches() stays correct if a new cached read is added.
    _CACHED_CONFIG_PROPERTIES = ("_top_level_config", "_logging_config")

    def invalidate_caches(self) -> None:
        """Drop cached config reads so the next access reloads from disk.

        ``functools.cached_property`` stores its result in the instance
        ``__dict__``; popping the key forces recomputation. Used by tests (and
        any code that mutates config.json at runtime) to avoid serving stale
        config. Safe to call when nothing is cached.
        """
        for name in self._CACHED_CONFIG_PROPERTIES:
            self.__dict__.pop(name, None)

    def _resolve_log_flag(self, env_key: str, config_key: str, default: bool) -> bool:
        """env var > config.json `logging.<key>` > default."""
        raw = os.environ.get(env_key)
        if raw is not None:
            return raw.lower() == "true"
        val = self._logging_config.get(config_key)
        if isinstance(val, bool):
            return val
        return default

    @staticmethod
    def _parse_attribute_list(var: str) -> dict:
        """Parse an env var holding ``"k1=v1,k2=v2"`` into a dict of str->str.

        Splits on ',', then on the first '=' per token. Trims whitespace from
        key and value. Tokens with no '=' or an empty key are skipped silently
        (fail-soft). Returns {} when the env var is unset or empty.
        """
        raw = os.environ.get(var, "")
        result: dict = {}
        if not raw:
            return result
        for token in raw.split(","):
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            result[key] = value
        return result

    @staticmethod
    def _parse_otel_resource_attributes() -> dict:
        """Parse OTEL_RESOURCE_ATTRIBUTES ("k1=v1,k2=v2") into a dict of str->str."""
        return _Env._parse_attribute_list("OTEL_RESOURCE_ATTRIBUTES")

    @staticmethod
    def _parse_span_attributes() -> dict:
        """Parse ARIZE_SPAN_ATTRIBUTES ("k1=v1,k2=v2") into a dict of str->str.

        Same format as OTEL_RESOURCE_ATTRIBUTES. It exists because Claude Code
        does not pass ``OTEL_*`` variables to hook subprocesses (it reserves them
        for its own telemetry), so the former never reaches the plugin.
        """
        return _Env._parse_attribute_list("ARIZE_SPAN_ATTRIBUTES")

    def custom_attributes(self, service_name: str = "") -> dict:
        """Resolve custom span attributes for a harness.

        Layered, later wins:
          1. top-level ``attributes:`` in config.json (global — all harnesses)
          2. ``harnesses.<service_name>.attributes:`` in config.json (per-harness)
          3. ``OTEL_RESOURCE_ATTRIBUTES`` env var (env always wins)
          4. ``ARIZE_SPAN_ATTRIBUTES`` env var (same format; wins over 3, and
             unlike 3 it reaches Claude Code hooks)

        Config values keep their JSON type (an int stays an int, bool stays
        bool); env values are always strings. Returns a fresh dict every call.
        """
        cfg = self._top_level_config
        merged: dict = {}

        glob = cfg.get("attributes")
        if isinstance(glob, dict):
            merged.update(glob)

        if service_name:
            harnesses = cfg.get("harnesses")
            if isinstance(harnesses, dict):
                entry = harnesses.get(service_name)
                if isinstance(entry, dict):
                    per = entry.get("attributes")
                    if isinstance(per, dict):
                        merged.update(per)

        merged.update(self._parse_otel_resource_attributes())
        merged.update(self._parse_span_attributes())

        return merged

    @property
    def log_prompts(self) -> bool:
        return self._resolve_log_flag("ARIZE_LOG_PROMPTS", "prompts", True)

    @property
    def log_tool_details(self) -> bool:
        return self._resolve_log_flag("ARIZE_LOG_TOOL_DETAILS", "tool_details", True)

    @property
    def log_tool_content(self) -> bool:
        return self._resolve_log_flag("ARIZE_LOG_TOOL_CONTENT", "tool_content", True)


env = _Env()


def redact_content(allowed: bool, content: str) -> str:
    """Return content if logging is enabled, else a length-only placeholder.

    Used to keep size/debugging signal while stripping sensitive payloads
    (prompts, tool arguments, tool output) from exported spans.
    """
    text = content or ""
    if allowed:
        return text
    return f"<redacted ({len(text)} chars)>"


# ---------------------------------------------------------------------------
# ID and timestamp generation
# ---------------------------------------------------------------------------


def generate_trace_id() -> str:
    """Generate a 32-hex-char trace ID (replaces uuidgen | tr -d '-')."""
    return os.urandom(16).hex()


def generate_span_id() -> str:
    """Generate a 16-hex-char span ID (replaces uuidgen | tr -d '-' | cut -c1-16)."""
    return os.urandom(8).hex()


def get_timestamp_ms() -> int:
    """Current time in milliseconds since epoch (replaces date +%s%3N)."""
    return int(time.time() * 1000)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _is_verbose() -> bool:
    return os.environ.get("ARIZE_VERBOSE", "").lower() == "true"


def log(msg: str) -> None:
    """Verbose log — only written when ARIZE_VERBOSE=true. Goes to stderr."""
    if _is_verbose():
        print(f"[arize] {msg}", file=sys.stderr, flush=True)


def error(msg: str) -> None:
    """Error log — always written. Goes to stderr."""
    print(f"[arize:error] {msg}", file=sys.stderr, flush=True)


# Module-level handles for the active stderr redirect, read by
# restore_stderr_from_log_file(), original_stderr(), and flush_redirected_stderr().
_original_stderr: Optional[TextIO] = None
_redirected_log_fh: Optional[IO] = None


def redirect_stderr_to_log_file() -> None:
    """Tee ``sys.stderr`` to ``ARIZE_LOG_FILE`` (append, line-buffered).

    Each hook invocation is a separate process. Adapters should call this
    once at module import time so every entry point in the harness benefits
    without needing to wrap every function. With the redirect in place:

      - ``error(...)`` always writes → always lands in the log file.
      - ``log(...)`` writes only when ``ARIZE_VERBOSE=true`` → verbose
        noise lands in the file only when explicitly opted in.

    Idempotent: if a redirect is already active, this is a no-op. The original
    ``sys.stderr`` and the open file handle are stashed at module scope so
    ``restore_stderr_from_log_file()`` can reverse the redirect — useful in
    tests where adapter imports would otherwise leak stderr state across
    cases.

    Fail-soft: if the path can't be opened, stderr is left untouched and
    output falls back to whatever the host CLI does with hook stderr.
    No-op when ``ARIZE_LOG_FILE`` is unset.
    """
    global _original_stderr, _redirected_log_fh

    if _redirected_log_fh is not None:
        return  # already redirected

    log_file = os.environ.get("ARIZE_LOG_FILE")
    if not log_file:
        return
    try:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(path, "a", buffering=1, encoding="utf-8")
    except OSError:
        return

    _original_stderr = sys.stderr
    _redirected_log_fh = fh
    sys.stderr = fh
    # Restore on interpreter shutdown so atexit hooks (and any late prints)
    # don't write to an FD that's about to close.
    atexit.register(restore_stderr_from_log_file)


def original_stderr() -> TextIO:
    """The stream stderr would reach without the log redirect.

    While ``redirect_stderr_to_log_file()`` is active this is the stderr it
    replaced; otherwise it is ``sys.stderr``.
    """
    if _redirected_log_fh is not None and sys.stderr is _redirected_log_fh and _original_stderr is not None:
        return _original_stderr
    return sys.stderr


def flush_redirected_stderr() -> None:
    """Flush the stderr log redirect, if active, so another handle can append to the same file in order."""
    if _redirected_log_fh is None:
        return
    try:
        _redirected_log_fh.flush()
    except (OSError, ValueError):  # ValueError: already closed
        pass


def restore_stderr_from_log_file() -> None:
    """Reverse ``redirect_stderr_to_log_file()``. Idempotent.

    Restores the saved ``sys.stderr`` and closes the log file handle. Safe to
    call multiple times. No-op if no redirect is active.
    """
    global _original_stderr, _redirected_log_fh

    if _redirected_log_fh is None:
        return

    if _original_stderr is not None:
        sys.stderr = _original_stderr

    try:
        _redirected_log_fh.close()
    except OSError:
        pass

    _redirected_log_fh = None
    _original_stderr = None


def debug_dump(label: str, data: object) -> None:
    """Trace-level debug dump — only when ARIZE_TRACE_DEBUG=true.

    Writes JSON files to {STATE_DIR}/debug/{label}_{timestamp}.json.
    Used by Codex hooks for detailed payload inspection.
    """
    if os.environ.get("ARIZE_TRACE_DEBUG", "").lower() != "true":
        return
    try:
        from core.constants import STATE_BASE_DIR

        debug_dir = STATE_BASE_DIR / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        dump_file = debug_dir / f"{label}_{ts}.json"
        dump_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass  # debug dumps must never cause failures


# ---------------------------------------------------------------------------
# Target detection and span sending
# ---------------------------------------------------------------------------


def get_target() -> str:
    """Detect backend target from env vars.

    Returns "phoenix", "arize", or "none".
    """
    if env.phoenix_endpoint:
        return "phoenix"
    if env.api_key and env.space_id:
        return "arize"
    return "none"


def resolve_project_name(target: str, harness_cfg: dict, fallback: str = "") -> str:
    """Resolve the project name for a resolved backend target.

    The env override is framework-scoped so a value configured for one backend
    never leaks into another: the Phoenix backend honors ``PHOENIX_PROJECT``
    then ``PHOENIX_PROJECT_NAME``; the Arize backend honors
    ``ARIZE_PROJECT_NAME``. When the target is unknown, either generic var is
    accepted for backward compatibility.

    This is why, on the Phoenix backend, the ``ARIZE_PROJECT_NAME`` the Claude
    Code installer historically baked into ``settings.json`` is ignored — see
    GitHub issue #74.

    Precedence: framework env var > ``harness_cfg['project_name']`` > fallback.
    """
    if target == "phoenix":
        env_override = env.phoenix_project_name
    elif target == "arize":
        env_override = env.project_name
    else:
        env_override = env.project_name or env.phoenix_project_name
    cfg_val = harness_cfg.get("project_name", "") if isinstance(harness_cfg, dict) else ""
    return env_override or cfg_val or fallback


def resolve_backend(span_dict: dict) -> dict:
    """Resolve backend config for a span payload.

    Precedence per field: env var > harnesses.<service_name> in
    ~/.arize/harness/config.json > defaults. Used so marketplace-installed
    plugins (which skip the interactive wizard) can supply credentials
    purely via the runtime env block in ~/.claude/settings.json.

    Env vars consulted:
      - PHOENIX_ENDPOINT      → target=phoenix (overrides config target)
      - ARIZE_API_KEY         → target=arize when paired with ARIZE_SPACE_ID
      - ARIZE_SPACE_ID        → required for arize when env-only
      - ARIZE_PROJECT_NAME    → project_name override (Arize backend only)
      - PHOENIX_PROJECT /
        PHOENIX_PROJECT_NAME  → project_name override (Phoenix backend only)

    service_name is pulled from the span's resource attributes
    (resource.attributes[service.name]).

    Returns:
      {"target": "phoenix", "endpoint", "api_key", "project_name"} or
      {"target": "arize",   "endpoint", "api_key", "space_id", "project_name"}

    On any missing required field, logs a clear error via error() and
    returns {"target": "none", "project_name": project_name_or_""}.
    """
    _none = {"target": "none", "project_name": ""}

    # Extract service.name from span resource attributes
    service_name = ""
    for rs in span_dict.get("resourceSpans", []):
        for attr in rs.get("resource", {}).get("attributes", []):
            if attr.get("key") == "service.name":
                service_name = attr.get("value", {}).get("stringValue", "")
                break
        if service_name:
            break

    if not service_name:
        error("No service.name attribute found on span — cannot resolve harness config.")
        return _none

    # Load config (may be empty or missing the harness entry)
    try:
        from core.config import load_config

        cfg = load_config()
    except Exception:
        cfg = {}

    harness_cfg = cfg.get("harnesses", {}).get(service_name) or {}

    # Resolve target first: env-derived backend takes precedence over config target
    target = env._resolve_target(harness_cfg)

    # Resolve project_name (target-aware): framework env var > config > service_name.
    # Env override is framework-scoped so ARIZE_PROJECT_NAME can't shadow a Phoenix
    # project (and vice versa) — see resolve_project_name / issue #74.
    project_name = resolve_project_name(target, harness_cfg, service_name)

    if not target:
        error(
            f"No backend configured for harness '{service_name}': set "
            f"ARIZE_API_KEY+ARIZE_SPACE_ID (or PHOENIX_ENDPOINT) in env, "
            f"or add a 'harnesses.{service_name}' entry to ~/.arize/harness/config.json."
        )
        return {"target": "none", "project_name": project_name}

    if target == "phoenix":
        endpoint = env.phoenix_endpoint or harness_cfg.get("endpoint", "")
        if not endpoint:
            error(
                f"Incomplete phoenix config for harness '{service_name}': missing endpoint "
                f"(set PHOENIX_ENDPOINT in env or add 'endpoint' to config.json)."
            )
            return {"target": "none", "project_name": project_name}
        return {
            "target": "phoenix",
            "endpoint": endpoint,
            "api_key": env.phoenix_api_key or harness_cfg.get("api_key", ""),
            "project_name": project_name,
        }

    if target == "arize":
        endpoint = harness_cfg.get("endpoint", "") or "otlp.arize.com:443"
        api_key = env.api_key or harness_cfg.get("api_key", "")
        space_id = env.space_id or harness_cfg.get("space_id", "")

        missing = []
        if not api_key:
            missing.append("api_key (set ARIZE_API_KEY)")
        if not space_id:
            missing.append("space_id (set ARIZE_SPACE_ID)")
        if missing:
            error(
                f"Incomplete arize config for harness '{service_name}': missing "
                f"{', '.join(missing)} or add to config.json."
            )
            return {"target": "none", "project_name": project_name}
        return {
            "target": "arize",
            "endpoint": endpoint,
            "api_key": api_key,
            "space_id": space_id,
            "project_name": project_name,
        }

    error(f"Unknown target '{target}' for harness '{service_name}'. " f"Expected 'arize' or 'phoenix'.")
    return {"target": "none", "project_name": project_name}


# OTLP resource attribute Arize ingest maps to models.project_type.
# FromString accepts only application | harness | experiment.
ARIZE_PROJECT_TYPE_KEY = "arize.project.type"
ARIZE_PROJECT_TYPE_HARNESS = "harness"


def _inject_project_attr(span_dict: dict, key: str, value: str, per_span: bool = False) -> dict:
    """Return a copy of span_dict with {key: value} added as a resource
    attribute on every resource in resourceSpans.

    With per_span=True the attribute is also appended to each individual
    span's attributes (required by Arize AX, which reads the project off each
    span rather than the resource). Copies only the mutated path (payloads
    carry full prompt and tool output text, so a deep copy would be
    O(payload) per send); untouched span data is shared with the original,
    which is never mutated.
    """
    attr = {"key": key, "value": _to_otlp_attr_value(value)}

    def _with_attr(owner: dict) -> dict:
        return {**owner, "attributes": [*owner.get("attributes", []), attr]}

    new_resource_spans = []
    for rs in span_dict.get("resourceSpans", []):
        new_rs = {**rs, "resource": _with_attr(rs.get("resource", {}))}
        if per_span:
            new_rs["scopeSpans"] = [
                {**ss, "spans": [_with_attr(span) for span in ss.get("spans", [])]} for ss in rs.get("scopeSpans", [])
            ]
        new_resource_spans.append(new_rs)
    return {**span_dict, "resourceSpans": new_resource_spans}


def _inject_arize_project_name(span_dict: dict, project_name: str) -> dict:
    """Arize AX (not Phoenix) requires arize.project.name on each span, not just the resource."""
    return _inject_project_attr(
        span_dict,
        key="arize.project.name",
        value=project_name,
        per_span=True,
    )


def _inject_arize_project_type(span_dict: dict) -> dict:
    """Arize AX stores this resource attribute as models.project_type. Phoenix does not use it."""
    return _inject_project_attr(
        span_dict,
        key=ARIZE_PROJECT_TYPE_KEY,
        value=ARIZE_PROJECT_TYPE_HARNESS,
    )


def _inject_openinference_project_resource_attr(span_dict: dict, project_name: str) -> dict:
    """Phoenix routes OTLP-ingested spans to a project via this resource attribute."""
    return _inject_project_attr(
        span_dict,
        key="openinference.project.name",
        value=project_name,
    )


DEFAULT_SEND_TIMEOUT_S = 60.0


def _send_timeout() -> float:
    """Seconds to wait for the backend, from ARIZE_SEND_TIMEOUT (default 60)."""
    raw = os.environ.get("ARIZE_SEND_TIMEOUT", "")
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_SEND_TIMEOUT_S
    return value if value > 0 else DEFAULT_SEND_TIMEOUT_S


# ---------------------------------------------------------------------------
# Resilient delivery: circuit breaker, disk spool, background flusher
#
# Hooks are synchronous: Claude Code waits for each one. With the backend down,
# every send used to block the session for the whole timeout (twice, with the
# retry) and the spans were lost. Now a transport failure opens a per-backend
# circuit for a growing window; while it is open send_span never touches the
# network, it writes the span to a capped spool on disk. The first send after
# the window is the probe; once any send succeeds, a detached flusher drains
# the spool. State lives under ~/.arize/harness/ (core.constants.BASE_DIR).
# ---------------------------------------------------------------------------

# A failure faster than this on a closed circuit is a stale keep-alive socket
# reset, worth one retry. A slow one (timeout, 10 s TLS reset) is not retried.
_FAST_FAILURE_S = 2.0
_BACKOFF_BASE_S = 30.0
_BACKOFF_CAP_S = 600.0
# The probe after an open window, and every send within the cap window after a
# failure, gets a short timeout and no retry: a flapping backend costs a hook
# at most this long instead of the full send timeout.
_PROBE_TIMEOUT_S = 10.0
# Proxies in front of the backend answer 502/503/504 when it is down.
_GATEWAY_ERRORS = frozenset({502, 503, 504})

_SPOOL_MAX_FILES = 2000
_SPOOL_MAX_BYTES = 100 * 1024 * 1024
_SPOOL_MAX_AGE_S = 7 * 24 * 3600
_SPOOL_MAX_ENTRY_BYTES = 10 * 1024 * 1024
_SPOOL_VERSION = 2
_FLUSH_MAX_SECONDS = 300.0
_FLUSH_MAX_FILES = 500
_FLUSH_MAX_SERVER_ERRORS = 3
# An entry the backend answers with a 5xx this many times is poison: dropped.
_FLUSH_MAX_ATTEMPTS = 5
_FLUSH_LAUNCH_INTERVAL_S = 60.0
# Stop a run after this many consecutive 401/403/404: config, auth or proxy trouble, not the entries'.
_FLUSH_MAX_AUTH_ERRORS = 3
# ...but they are not kept at the head of the queue for ever either.
_FLUSH_MAX_AUTH_ATTEMPTS = 20
_AUTH_ERRORS = frozenset({401, 403, 404})
# Bodies up to this size get the short cautious timeout; larger ones get more time
# (the socket timeout covers each send, so a big body cannot finish in 10 s on a slow link).
_SMALL_BODY_BYTES = 256 * 1024
_BODY_BYTES_PER_S = 100_000
# The flusher learns its launcher's route digest through this env var.
_ROUTE_ENV = "ARIZE_SPOOL_ROUTE"
# HTTP 4xx the backend may accept later; every other 4xx is permanent.
_TRANSIENT_HTTP_4XX = frozenset({408, 425, 429})


class _PostResult(NamedTuple):
    """Outcome of one delivery: 2xx, an HTTP answer, or a transport failure.

    A gateway error (502/503/504) or a slow 5xx counts as a transport failure
    (the backend is not really answering) and also carries its ``http_status``.
    """

    ok: bool
    http_status: int = 0  # non-zero when the backend answered with a non-2xx
    transport_error: str = ""  # non-empty when the backend counts as unreachable

    @property
    def transport_failed(self) -> bool:
        return bool(self.transport_error)


class _Circuit(NamedTuple):
    failures: int = 0
    open_until: float = 0.0
    last_failure_at: float = 0.0


def _delivery_dir(name: str) -> Path:
    from core import constants

    return constants.BASE_DIR / name


def _atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` (0600) via a temp file in the same dir + os.replace."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass


# --- Circuit breaker ---


def _circuit_file(url: str) -> Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return _delivery_dir("circuit") / f"{digest}.json"


def _backoff_seconds(failures: int) -> float:
    return min(_BACKOFF_BASE_S * (2 ** max(failures - 1, 0)), _BACKOFF_CAP_S)


def _circuit_read(url: str) -> _Circuit:
    """The breaker state for ``url``; all zeros when closed, missing or unreadable."""
    try:
        data = json.loads(_circuit_file(url).read_text(encoding="utf-8"))
        failures = max(int(data.get("failures", 0)), 0)
        open_until = float(data.get("open_until", 0.0))
        last_failure_at = float(data.get("last_failure_at", 0.0))
    except (OSError, ValueError, TypeError, AttributeError):
        return _Circuit()
    # A clock set back must not keep the circuit open or cautious for longer than the cap.
    now = time.time()
    return _Circuit(failures, min(open_until, now + _BACKOFF_CAP_S), min(last_failure_at, now))


def _circuit_write(url: str, state: _Circuit) -> None:
    try:
        path = _circuit_file(url)
        _private_dir(path.parent)
        data = {"failures": state.failures, "open_until": state.open_until, "last_failure_at": state.last_failure_at}
        _atomic_write(path, json.dumps(data).encode("utf-8"))
    except Exception as e:  # never raise into the hook
        log(f"circuit state not saved: {e}")


def _circuit_delete(url: str) -> None:
    try:
        _circuit_file(url).unlink()
    except OSError:
        pass


def _circuit_open_for(url: str) -> float:
    """Seconds the circuit stays open for ``url``; 0 when closed or ready for a probe."""
    return max(_circuit_read(url).open_until - time.time(), 0.0)


def _circuit_record_failure(url: str, label: str, reason: str) -> None:
    now = time.time()
    failures = _circuit_read(url).failures + 1
    window = _backoff_seconds(failures)
    _circuit_write(url, _Circuit(failures, now + window, now))
    error(f"{label} unreachable ({reason}); spooling for {int(window)}s")


def _record_failure(url: str, label: str, reason: str, record: bool) -> None:
    if record:
        _circuit_record_failure(url, label, reason)
    else:
        log(f"{label} flush failed ({reason}); circuit left alone")


def _circuit_record_success(url: str, state: _Circuit, cautious: bool) -> None:
    """Close the window. Inside the cap window after a failure keep the marker and decay the count."""
    if cautious:
        _circuit_write(url, _Circuit(max(state.failures - 1, 0), 0.0, state.last_failure_at))
    elif state != _Circuit():
        _circuit_delete(url)


# --- Spool ---

# Entries are named <ns timestamp>-<route digest>-<pid>-r<random>[.a<attempts>].json, so a name sort
# is oldest first and a flusher can tell whose entry it is without opening it.
_ATTEMPTS_RE = re.compile(r"\.a(\d+)\.json$")
_ENTRY_NAME_RE = re.compile(r"^\d{20}-[0-9a-f]{8}-\d+-r[0-9a-f]{6}(\.a\d+)?\.json$")


def _route_digest(route: dict) -> str:
    key = "\0".join(str(route.get(k, "")) for k in ("target", "url", "space_id"))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def _entry_digest(path: Path) -> str:
    parts = path.name.split("-")
    return parts[1] if len(parts) >= 4 else ""


def _entry_attempts(path: Path) -> int:
    match = _ATTEMPTS_RE.search(path.name)
    return int(match.group(1)) if match else 0


def _entry_with_attempts(path: Path, attempts: int) -> Path:
    stem = _ATTEMPTS_RE.sub("", path.name)
    if stem.endswith(".json"):
        stem = stem[: -len(".json")]
    return path.with_name(f"{stem}.a{attempts}.json")


def _is_entry(path: Path) -> bool:
    return path.suffix == ".json" and not path.name.startswith(".")


def _spool_files(digests: Optional[frozenset] = None) -> list[Path]:
    """Spool entries, oldest first; with ``digests`` only those of the given routes."""
    try:
        return sorted(
            p
            for p in _delivery_dir("spool").iterdir()
            if _is_entry(p) and (digests is None or _entry_digest(p) in digests)
        )
    except OSError:
        return []


def _spool_nonempty(digest: Optional[str] = None) -> bool:
    """Whether the spool holds an entry (of the route with ``digest``, when given)."""
    try:
        return any(
            _is_entry(p) and (digest is None or _entry_digest(p) == digest) for p in _delivery_dir("spool").iterdir()
        )
    except OSError:
        return False


def _spool_prune(directory: Path) -> None:
    """Drop entries older than the max age, then the oldest beyond the file/size caps.

    Also drops entry files whose name is not in the current format (leftovers of
    earlier layouts, which no flusher would route). Only entries and orphaned
    ``*.tmp`` files are touched; the flush lock and the launch marker live in
    the same dir and must never be removed.
    """
    now = time.time()
    entries = []
    for p in directory.iterdir():
        try:
            st = p.stat()
        except OSError:
            continue
        if p.name.endswith(".tmp"):  # orphaned temp file of a crashed writer
            if now - st.st_mtime > 3600:
                p.unlink(missing_ok=True)
            continue
        if not _is_entry(p):
            continue
        if not _ENTRY_NAME_RE.match(p.name) or now - st.st_mtime > _SPOOL_MAX_AGE_S:
            p.unlink(missing_ok=True)
            continue
        entries.append((p, st.st_size))
    entries.sort(key=lambda e: e[0].name)
    total = sum(size for _, size in entries)
    while entries and (len(entries) > _SPOOL_MAX_FILES or total > _SPOOL_MAX_BYTES):
        path, size = entries.pop(0)
        path.unlink(missing_ok=True)
        total -= size


def _spool_span(span_dict: dict, route: dict) -> bool:
    """Save a span payload for later delivery. Returns True when it is on disk.

    The entry holds the span as received plus its non-secret routing (target,
    URL, project, space id) so it reaches the backend and project it was meant
    for whichever session flushes it. Credentials never reach the disk: the
    flusher takes them from its own env, and only for a matching target and
    URL. Files are 0600 in a 0700 dir. Without flock nothing could flush the
    spool, so nothing is spooled and the caller keeps its re-export path.
    """
    if _LOCK_IMPL != "fcntl":
        return False
    try:
        data = json.dumps({"v": _SPOOL_VERSION, "route": route, "span": span_dict}).encode("utf-8")
        if len(data) > _SPOOL_MAX_ENTRY_BYTES:
            error(f"span too large to spool ({len(data)} bytes); dropped")
            return False
        directory = _delivery_dir("spool")
        _private_dir(directory)
        name = f"{time.time_ns():020d}-{_route_digest(route)}-{os.getpid()}-r{os.urandom(3).hex()}.json"
        _atomic_write(directory / name, data)
    except Exception as e:  # disk full, permissions, ...: drop, never raise into the hook
        error(f"could not spool span, dropped: {e}")
        return False
    try:
        _spool_prune(directory)
    except Exception as e:  # the span is saved; a failed prune only logs
        log(f"spool prune failed: {e}")
    return True


def _try_flush_lock(path: Path):
    """Take the flusher's exclusive non-blocking lock; returns the open file or None.

    None also when flock is unavailable (Windows).
    """
    if _LOCK_IMPL != "fcntl":
        return None
    try:
        _private_dir(path.parent)
        fh = open(path, "a")
    except OSError:
        return None
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def _flush_lock_path() -> Path:
    return _delivery_dir("spool") / ".flush.lock"


def _launch_marker_path() -> Path:
    return _delivery_dir("spool") / ".last-launch"


def _service_name(span_dict: dict) -> str:
    try:
        for attr in span_dict["resourceSpans"][0]["resource"]["attributes"]:
            if attr.get("key") == "service.name":
                return str(attr.get("value", {}).get("stringValue", ""))
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    return ""


def _count_attempt(path: Path, limit: int, what: str) -> bool:
    """Bump the entry's attempt count; drop it at ``limit``. True when it was dropped."""
    attempts = _entry_attempts(path) + 1
    if attempts >= limit:
        error(f"spool: dropping {path.name} after {attempts} failed attempts ({what})")
        path.unlink(missing_ok=True)
        return True
    try:
        path.rename(_entry_with_attempts(path, attempts))
    except OSError:
        pass
    return False


def flush_spool(
    max_seconds: float = _FLUSH_MAX_SECONDS,
    max_files: int = _FLUSH_MAX_FILES,
    digests: Optional[frozenset] = None,
) -> int:
    """Send spooled spans oldest first; returns how many were delivered or dropped.

    One flusher runs at a time (flock). Each entry is sent to the target, URL
    and project stored with it. Credentials come from this process's env and
    are used only when the env resolves to the same target and URL; any other
    entry is skipped and left for a flusher that matches. With ``digests``
    only entries of those routes are even opened (the file name carries the
    route digest). Per entry: deleted after a 2xx or a permanent 4xx, and
    after ``_FLUSH_MAX_ATTEMPTS`` failed attempts; kept on a transient 4xx.
    What counts as an attempt: 5xx answers and gateway errors; transport
    exceptions only for a big entry (a small one's transport failure is the
    network, and already opens the circuit); 401/403/404 too, but they are
    not the entry's fault so they get ``_FLUSH_MAX_AUTH_ATTEMPTS``. A failure
    of a small entry (the live-send size class) opens the circuit like a
    live send and stops the run; a failure of a big one leaves the circuit
    alone, so one entry that never fits in the timeout cannot keep it
    flapping for live sends, and the run goes on with the next entry. The
    run also stops on a transient 4xx, after 3 consecutive 401/403/404 or a
    few consecutive 5xx, or when the time/file budget is spent (skipped
    entries do not count). Entries are sent with a size-scaled timeout.
    """
    lock = _try_flush_lock(_flush_lock_path())
    if lock is None:
        return 0
    done = 0
    attempted = 0
    server_errors = 0
    auth_errors = 0
    env_routes: dict = {}  # service name -> (route, api_key) or None, resolved once per run
    try:
        deadline = time.monotonic() + max_seconds
        for path in _spool_files(digests):
            if time.monotonic() >= deadline or attempted >= max_files:
                break
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                span, stored = entry["span"], entry["route"]
                url = stored["url"]
                target = stored["target"]
                project = stored["project"]
                if not (isinstance(span, dict) and isinstance(url, str) and isinstance(project, str)):
                    raise TypeError("bad entry")
            except FileNotFoundError:
                continue
            except (OSError, ValueError, KeyError, TypeError):
                error(f"dropping unreadable spool entry {path.name}")
                path.unlink(missing_ok=True)
                continue
            service = _service_name(span)
            if service not in env_routes:
                env_routes[service] = _resolve_route(span)
            resolved = env_routes[service]
            if resolved is None:
                continue
            env_route, api_key = resolved
            if (
                env_route["target"] != target
                or env_route["url"] != url
                or env_route["space_id"] != stored.get("space_id", "")
            ):
                log(f"spool: {path.name} is for another backend; left for a matching session")
                continue
            if _circuit_open_for(url) > 0:
                continue  # entries for another backend may still go
            try:
                request = _build_request(span, stored, api_key)
            except Exception as e:  # an entry that cannot be encoded never will be
                error(f"spool: dropping {path.name}, cannot encode it: {e}")
                path.unlink(missing_ok=True)
                continue
            attempted += 1
            small = len(request[1]) <= _SMALL_BODY_BYTES
            result = _post_otlp(*request, record_failure=small, scale_timeout=True)

            if result.ok:
                path.unlink(missing_ok=True)
                done += 1
                server_errors = auth_errors = 0
            elif result.transport_failed:
                # Small: the circuit is open now and the run stops; a bare transport error is the
                # network's, not the entry's. Big: the circuit is untouched, count it and go on.
                if not small or result.http_status:
                    done += _count_attempt(path, _FLUSH_MAX_ATTEMPTS, result.transport_error)
                if small:
                    break
            elif result.http_status in _AUTH_ERRORS:
                done += _count_attempt(path, _FLUSH_MAX_AUTH_ATTEMPTS, f"HTTP {result.http_status}")
                auth_errors += 1  # a wrong key or URL is not the entry's fault
                if auth_errors >= _FLUSH_MAX_AUTH_ERRORS:
                    error(f"spool: {auth_errors} HTTP {result.http_status} answers in a row; stopping")
                    break
            elif 400 <= result.http_status < 500:
                if result.http_status in _TRANSIENT_HTTP_4XX:
                    break
                path.unlink(missing_ok=True)  # the backend refuses it for good
                done += 1
            else:
                done += _count_attempt(path, _FLUSH_MAX_ATTEMPTS, f"HTTP {result.http_status}")
                server_errors += 1
                if server_errors >= _FLUSH_MAX_SERVER_ERRORS:
                    break
    finally:
        lock.close()
    if done:
        log(f"spool: flushed {done} span payload(s)")
    return done


def flush_spool_main() -> None:
    """Entry point of the detached flusher process. Never raises."""
    try:
        redirect_stderr_to_log_file()
        digest = os.environ.get(_ROUTE_ENV, "")
        flush_spool(digests=frozenset({digest}) if digest else None)
    except Exception as e:  # noqa: BLE001 - a detached worker must not crash noisily
        error(f"spool flush failed: {e}")


def _launch_flusher(digest: str = "") -> None:
    """Start a detached flusher unless one ran or started in the last minute. Never raises.

    ``digest`` is the launching session's route; the flusher then only touches entries of that route.
    """
    try:
        marker = _launch_marker_path()
        try:
            if 0 <= time.time() - marker.stat().st_mtime < _FLUSH_LAUNCH_INTERVAL_S:
                return  # (a negative age, a clock set back, allows the launch)
        except OSError:
            pass
        probe = _try_flush_lock(_flush_lock_path())
        if probe is None:  # running already, or flock unavailable
            return
        probe.close()
        _atomic_write(marker, b"")  # also moves its mtime when it exists
        # Same sys.path hygiene as the hook launchers: never import from the cwd.
        code = (
            "import sys; sys.path[:] = [p for p in sys.path if p not in ('', '.')]; "
            f"from {__name__} import flush_spool_main; flush_spool_main()"
        )
        child_env = dict(os.environ)
        if digest:
            child_env[_ROUTE_ENV] = digest
        subprocess.Popen(
            [sys.executable, "-c", code],
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception as e:  # noqa: BLE001
        log(f"could not start the spool flusher: {e}")


# --- Delivery ---


def _post_otlp(
    url: str,
    body: bytes,
    headers: dict,
    label: str,
    record_failure: bool = True,
    scale_timeout: bool = False,
) -> _PostResult:
    """POST an encoded OTLP payload and keep the circuit breaker up to date.

    The backend counts as unreachable, opening or extending the circuit, on a
    transport error, on a gateway error (502/503/504) and on any 5xx that took
    longer than the fast-failure threshold; any other HTTP answer means it is
    up. A whole turn goes out as one payload at Stop, so a stale keep-alive
    reset is retried once, but only when the circuit is closed, no failure is
    recent, and the failure was fast: a timeout or a slow handshake reset is
    not retried. After an open window the first call is the probe: it renews
    the window while it runs so concurrent hooks keep spooling instead of
    probing too. The probe, and every send within the cap window after a
    failure, gets a short timeout and no retry. A live send always keeps that
    cap (it spools on failure anyway); the flusher passes ``scale_timeout`` so
    a big body gets time for its size, up to the normal timeout.
    ``record_failure=False`` leaves the circuit alone on failure.
    """
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    timeout = _send_timeout()
    state = _circuit_read(url)
    half_open = state.open_until > 0
    cautious = half_open or (state.last_failure_at > 0 and time.time() - state.last_failure_at < _BACKOFF_CAP_S)
    if cautious:
        extra = max(len(body) - _SMALL_BODY_BYTES, 0) / _BODY_BYTES_PER_S if scale_timeout else 0.0
        timeout = min(timeout, _PROBE_TIMEOUT_S + extra)
    if half_open:
        _circuit_write(url, state._replace(open_until=time.time() + timeout + 1))
    for attempt in (1, 2):
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
            _circuit_record_success(url, state, cautious)
            if half_open:
                log(f"{label} reachable again")
            if 200 <= status < 300:
                return _PostResult(True)
            return _PostResult(False, http_status=status)
        except urllib.error.HTTPError as e:
            slow = time.monotonic() - started >= _FAST_FAILURE_S
            try:
                detail = e.read().decode("utf-8", errors="replace")
            except Exception:
                detail = ""
            error(f"{label} send failed: HTTP {e.code}: {detail or e.reason}")
            if e.code in _GATEWAY_ERRORS or (e.code >= 500 and slow):
                reason = f"HTTP {e.code}"
                _record_failure(url, label, reason, record_failure)
                return _PostResult(False, http_status=e.code, transport_error=reason)
            _circuit_record_success(url, state, cautious)
            return _PostResult(False, http_status=e.code)
        except Exception as e:
            if attempt == 1 and not cautious and time.monotonic() - started < _FAST_FAILURE_S:
                log(f"{label} send retry after: {e}")
                continue
            reason = str(e) or type(e).__name__
            _record_failure(url, label, reason, record_failure)
            return _PostResult(False, transport_error=reason)
    return _PostResult(False, transport_error="unknown")


def _extract_span_name(span_dict: dict) -> str:
    """Extract the first span name from an OTLP payload."""
    try:
        return span_dict["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["name"]
    except (KeyError, IndexError, TypeError):
        return "unknown"


def _resolve_route(span_dict: dict) -> Optional[tuple[dict, str]]:
    """Resolve this process's backend into ``(route, api_key)``; None (logged) if there is none.

    ``route`` is everything needed to deliver except the credential: target,
    OTLP URL, project name and space id. It is what the spool stores.
    """
    backend = resolve_backend(span_dict)
    target = backend["target"]

    if target == "phoenix":
        endpoint = backend["endpoint"]
        # Tolerate endpoints configured as the full OTLP URL (Phoenix's
        # PHOENIX_COLLECTOR_ENDPOINT convention) — avoid /v1/traces/v1/traces.
        endpoint = endpoint.rstrip("/")
        if endpoint.endswith("/v1/traces"):
            endpoint = endpoint[: -len("/v1/traces")]
        route = {
            "target": "phoenix",
            "url": f"{endpoint}/v1/traces",
            "project": backend["project_name"],
            "space_id": "",
        }
        return route, backend.get("api_key", "")
    if target == "arize":
        endpoint = backend.get("endpoint", "otlp.arize.com:443")
        # Normalize endpoint to HTTPS URL for HTTP/JSON transport
        if endpoint.startswith("http://") or endpoint.startswith("https://"):
            url = f"{endpoint.rstrip('/')}/v1/traces"
        else:
            url = f"https://{endpoint}/v1/traces"
        route = {
            "target": "arize",
            "url": url,
            "project": backend["project_name"],
            "space_id": backend.get("space_id", ""),
        }
        return route, backend["api_key"]
    error("No backend configured (set PHOENIX_ENDPOINT or ARIZE_API_KEY+ARIZE_SPACE_ID)")
    return None


def _build_request(span_dict: dict, route: dict, api_key: str) -> tuple[str, bytes, dict, str]:
    """Build ``(url, body, headers, label)`` for a route and a credential."""
    url = route["url"]
    project = route["project"]
    if route["target"] == "phoenix":
        # Phoenix's OTLP HTTP endpoint only accepts binary protobuf.
        payload = _inject_openinference_project_resource_attr(span_dict, project_name=project)
        headers = {"Content-Type": "application/x-protobuf"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return url, otlp_json_to_protobuf(payload), headers, "Phoenix"

    # Inject arize.project.name into span attributes (required by Arize)
    arize_payload = _inject_arize_project_name(span_dict, project_name=project)
    arize_payload = _inject_arize_project_type(arize_payload)
    headers = {
        "Content-Type": "application/json",
        "authorization": f"Bearer {api_key}",
        "space_id": route["space_id"],
    }
    return url, json.dumps(arize_payload).encode("utf-8"), headers, "Arize"


def send_span(span_dict: dict) -> bool:
    """Send a span payload directly to the configured backend.

    Backend is resolved per harness via ``resolve_backend()``, which checks
    env vars (ARIZE_API_KEY+ARIZE_SPACE_ID, PHOENIX_ENDPOINT,
    ARIZE_PROJECT_NAME) before falling back to
    ``~/.arize/harness/config.json``. If neither path yields a complete
    backend, the span is dropped and an error is logged.

    When the backend is unreachable (transport failure, gateway error, or its
    circuit is open after one) the span is written to the disk spool with its
    routing, and a detached flusher delivers it once the backend answers again.

    Never raises. Returns True when the span was delivered **or durably
    spooled**, False when it was neither (no backend, an HTTP error from the
    backend, a spool that could not be written, or no flock to flush with).

    Spooled counts as True on purpose: callers treat False as "not exported,
    keep the pending state and export it again later" (Claude Code keeps the
    turn's buffered state and re-exports it at the next Stop, async-subagent
    descriptors stay until they export). A spooled span is already queued for
    delivery with its original ids and timestamps, so False would export it a
    second time and duplicate the turn; True lets the caller acknowledge it.
    """
    try:
        if env.dry_run:
            log(f"[dry-run] would send span: {_extract_span_name(span_dict)}")
            return True

        if env.verbose:
            log(f"span payload: {json.dumps(span_dict)}")

        resolved = _resolve_route(span_dict)
        if resolved is None:
            return False
        route, api_key = resolved
        url = route["url"]
        # Encode first: a span that cannot be encoded is not worth spooling (the flusher could never send it).
        request = _build_request(span_dict, route, api_key)

        if _circuit_open_for(url) > 0:
            log(f"{route['target']} circuit open; spooling span")
            return _spool_span(span_dict, route)

        result = _post_otlp(*request)
        if result.ok:
            digest = _route_digest(route)
            if _spool_nonempty(digest):
                _launch_flusher(digest)
            return True
        if result.transport_failed:
            return _spool_span(span_dict, route)
        return False
    except Exception as e:
        error(f"send_span failed: {e}")
        return False


# --- Platform-specific lock implementation detection ---
try:
    import fcntl

    _LOCK_IMPL = "fcntl"
except ImportError:
    try:
        import msvcrt

        _LOCK_IMPL = "msvcrt"
    except ImportError:
        _LOCK_IMPL = "mkdir"


class FileLock:
    """Cross-platform file lock.

    Uses fcntl.flock on Unix, msvcrt.locking on Windows.
    Falls back to mkdir-based locking if neither is available.

    Usage:
        with FileLock(Path("/path/to/.lock"), timeout=3.0):
            # exclusive access

    The lock_path can be a file or directory path:
    - fcntl/msvcrt mode: creates/opens lock_path as a file
    - mkdir fallback: creates lock_path as a directory (matches bash behavior)
    """

    def __init__(self, lock_path: Path, timeout: float = 3.0, *, break_on_timeout: bool = True) -> None:
        self.lock_path = Path(lock_path)
        self.timeout = timeout
        self.break_on_timeout = break_on_timeout
        self._fd: Optional[IO[str]] = None
        self._method = _LOCK_IMPL

    def __enter__(self) -> "FileLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)

        if self._method == "fcntl":
            self._acquire_fcntl()
        elif self._method == "msvcrt":
            self._acquire_msvcrt()
        else:
            self._acquire_mkdir()
        return self

    def __exit__(self, *args) -> None:
        if self._method == "fcntl":
            self._release_fcntl()
        elif self._method == "msvcrt":
            self._release_msvcrt()
        else:
            self._release_mkdir()

    def _acquire_fcntl(self) -> None:
        self._fd = open(self.lock_path, "w")
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except (OSError, BlockingIOError):
                if time.monotonic() >= deadline:
                    self._fd.close()
                    self._fd = None
                    if not self.break_on_timeout:
                        raise TimeoutError(f"timed out acquiring lock: {self.lock_path}")
                    # Force-acquire: remove and reopen the lock inode.
                    try:
                        self.lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    self._fd = open(self.lock_path, "w")
                    fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                time.sleep(0.1)

    def _release_fcntl(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._fd.close()
            except OSError:
                pass
            self._fd = None

    def _acquire_msvcrt(self) -> None:
        self._fd = open(self.lock_path, "w")
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                msvcrt.locking(self._fd.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                return
            except (OSError, IOError):
                if time.monotonic() >= deadline:
                    self._fd.close()
                    self._fd = None
                    if not self.break_on_timeout:
                        raise TimeoutError(f"timed out acquiring lock: {self.lock_path}")
                    try:
                        self.lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    self._fd = open(self.lock_path, "w")
                    msvcrt.locking(self._fd.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                    return
                time.sleep(0.1)

    def _release_msvcrt(self) -> None:
        if self._fd is not None:
            try:
                msvcrt.locking(self._fd.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
            except OSError:
                pass
            try:
                self._fd.close()
            except OSError:
                pass
            self._fd = None

    def _acquire_mkdir(self) -> None:
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self.lock_path.mkdir()
                return
            except FileExistsError:
                if time.monotonic() >= deadline:
                    if not self.break_on_timeout:
                        raise TimeoutError(f"timed out acquiring lock: {self.lock_path}")
                    # Force-acquire: remove and recreate (matches bash lines 67-70)
                    try:
                        shutil.rmtree(self.lock_path)
                    except OSError:
                        pass
                    try:
                        self.lock_path.mkdir()
                    except FileExistsError:
                        pass
                    return
                time.sleep(0.1)

    def _release_mkdir(self) -> None:
        try:
            self.lock_path.rmdir()
        except OSError:
            pass


class StateManager:
    """Per-session key-value state backed by a JSON file.

    All values are stored as strings (matching bash behavior where jq
    reads/writes everything as string arguments via --arg).

    The state_file and lock_path are set by the adapter when resolving
    the session (e.g., state_<session_id>.json with .lock_<session_id>).
    """

    def __init__(
        self,
        state_dir: Path,
        state_file: "Path | None" = None,
        lock_path: "Path | None" = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_file = Path(state_file) if state_file is not None else None
        self._lock_path = Path(lock_path) if lock_path is not None else None

    def init_state(self) -> None:
        """Create state directory and file.

        If file doesn't exist, create with empty dict.
        If file exists but is corrupted, overwrite with empty dict.
        Matches bash init_state() at common.sh:49-59.
        """
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if self.state_file is None:
            return
        if not self.state_file.exists():
            self._write({})
        else:
            # Validate existing file; overwrite if corrupted
            try:
                data = self._read()
                if not isinstance(data, dict):
                    self._write({})
            except Exception:
                self._write({})

    def get(self, key: str) -> "str | None":
        """Read a value by key. Returns None if key missing or file missing.

        Does NOT acquire lock (read-only, matches bash get_state which
        doesn't call _lock_state).
        """
        data = self._read_safe()
        val = data.get(key)
        if val is None:
            return None
        return str(val)

    def set(self, key: str, value: str) -> None:
        """Set a key-value pair. Acquires lock.

        Value is always stored as string (matches bash: jq --arg v "$2").
        Uses atomic write: write to .tmp.{pid} then rename.
        """
        if self.state_file is None:
            return
        try:
            with self._lock():
                data = self._read_safe()
                data[key] = str(value)
                self._write(data)
        except Exception as e:
            error(f"set_state failed for key={key}: {e}")

    def delete(self, key: str) -> None:
        """Remove a key. No-op if missing. Acquires lock."""
        if self.state_file is None:
            return
        try:
            with self._lock():
                data = self._read_safe()
                data.pop(key, None)
                self._write(data)
        except Exception as e:
            error(f"del_state failed for key={key}: {e}")

    def increment(self, key: str) -> None:
        """Increment a numeric string value. Acquires lock.

        Missing key treated as "0" -> becomes "1".
        Non-numeric value treated as 0 -> becomes "1".
        Matches bash inc_state() at common.sh:101-108.
        """
        if self.state_file is None:
            return
        try:
            with self._lock():
                data = self._read_safe()
                current = data.get(key, "0")
                try:
                    num = int(current)
                except (ValueError, TypeError):
                    num = 0
                data[key] = str(num + 1)
                self._write(data)
        except Exception as e:
            error(f"inc_state failed for key={key}: {e}")

    def _lock(self) -> FileLock:
        """Return a FileLock for this state file."""
        if self._lock_path is not None:
            return FileLock(self._lock_path)
        if self.state_file is None:
            raise RuntimeError("StateManager has neither lock_path nor state_file")
        return FileLock(self.state_file.with_suffix(".lock"))

    def _read_safe(self) -> dict:
        """Read state file, return {} on any error (missing, corrupt, permission)."""
        try:
            return self._read()
        except Exception:
            return {}

    def _read(self) -> dict:
        """Read state file, raise on error."""
        if self.state_file is None:
            return {}
        text = self.state_file.read_text(encoding="utf-8")
        data = json.loads(text)
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError(f"State file is not a mapping: {type(data)}")
        return data

    def _write(self, data: dict) -> None:
        """Write dict to state file atomically via tmp+rename."""
        if self.state_file is None:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(f".tmp.{os.getpid()}")
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self.state_file)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise


# ── OTLP Span Building ────────────────────────────────────────────────────

# Map string kind names to OTLP SpanKind integer values.
# Case-insensitive lookup (caller passes "LLM", "TOOL", etc.)
SPAN_KIND_MAP: dict = {
    # kind 1 = SPAN_KIND_INTERNAL (used for LLM, CHAIN, TOOL, INTERNAL in OpenInference)
    "": 1,
    "llm": 1,
    "chain": 1,
    "tool": 1,
    "internal": 1,
    "span_kind_internal": 1,
    # kind 2 = SPAN_KIND_SERVER
    "server": 2,
    "span_kind_server": 2,
    # kind 3 = SPAN_KIND_CLIENT
    "client": 3,
    "span_kind_client": 3,
    # kind 4 = SPAN_KIND_PRODUCER
    "producer": 4,
    "span_kind_producer": 4,
    # kind 5 = SPAN_KIND_CONSUMER
    "consumer": 5,
    "span_kind_consumer": 5,
    # kind 0 = SPAN_KIND_UNSPECIFIED
    "unspecified": 0,
    "span_kind_unspecified": 0,
}


def _resolve_kind(kind: str) -> int:
    """Resolve a span kind string to an OTLP SpanKind integer.

    Case-insensitive lookup in SPAN_KIND_MAP. If not found and numeric, parse
    as int. Otherwise default to 1 (SPAN_KIND_INTERNAL).
    """
    lookup = SPAN_KIND_MAP.get(kind.lower())
    if lookup is not None:
        return lookup
    # Numeric string (matches bash: if [[ "$kind" =~ ^[0-9]+$ ]])
    try:
        return int(kind)
    except (ValueError, TypeError):
        return 1


def _to_otlp_attr_value(value) -> dict:
    """Convert a Python value to OTLP attribute value dict.

    Matches the jq type-detection logic in build_span:
    - bool → {"boolValue": v}          (check BEFORE int — bool is subclass of int)
    - int → {"intValue": v}
    - float with no fractional part → {"intValue": int(v)}   (matches jq: floor == value)
    - float with fractional part → {"doubleValue": v}
    - everything else → {"stringValue": str(v)}
    """
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": value}
    if isinstance(value, float):
        if value == int(value):
            return {"intValue": int(value)}
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def _attrs_to_otlp(attrs: dict) -> list:
    """Convert a flat Python dict to OTLP attribute list.

    Input:  {"session.id": "abc", "llm.token_count.prompt": 100}
    Output: [{"key": "session.id", "value": {"stringValue": "abc"}},
             {"key": "llm.token_count.prompt", "value": {"intValue": 100}}]
    """
    return [{"key": k, "value": _to_otlp_attr_value(v)} for k, v in attrs.items()]


class _SpanPolicy(NamedTuple):
    defaults: dict  # added to every span unless the caller already set the key
    reserved_keys: (
        tuple  # custom attributes (config, OTEL_RESOURCE_ATTRIBUTES, ARIZE_SPAN_ATTRIBUTES) may not set these
    )
    reserved_prefixes: tuple  # ... nor any key starting with one of these
    max_custom_keys: int  # custom attributes kept per span (the first ones, in layer order)
    max_value_len: int  # longer custom string values are cut
    max_key_len: int  # custom attributes with a longer key are dropped


_SPAN_POLICIES: "dict[str, _SpanPolicy]" = {}


def register_span_policy(
    service_name: str,
    defaults: "dict | None" = None,
    reserved_keys: tuple = (),
    reserved_prefixes: tuple = (),
    max_custom_keys: int = 32,
    max_value_len: int = 256,
    max_key_len: int = 64,
) -> None:
    """Shape what build_span puts on every span built for ``service_name``. Other services are untouched.

    A harness calls this once at import. The Claude plugin stamps ``tracer.version`` and keeps
    ``harness.*`` for the plugin itself: those keys come from the session's turn context and the
    plugin, so a user-supplied attribute (which also reaches child spans) cannot impersonate them.
    """
    _SPAN_POLICIES[service_name] = _SpanPolicy(
        dict(defaults or {}), reserved_keys, reserved_prefixes, max_custom_keys, max_value_len, max_key_len
    )


def _custom_span_attributes(policy: "_SpanPolicy | None", custom: dict) -> dict:
    if policy is None:
        return custom
    kept: dict = {}
    for k, v in custom.items():
        if not isinstance(k, str) or len(k) > policy.max_key_len:
            continue
        if k in policy.reserved_keys or k.startswith(policy.reserved_prefixes):
            continue
        if isinstance(v, str) and len(v) > policy.max_value_len:
            v = v[: policy.max_value_len]
        kept[k] = v
        if len(kept) >= policy.max_custom_keys:
            break
    return kept


def build_span(
    name: str,
    kind: str,
    span_id: str,
    trace_id: str,
    parent_span_id: str = "",
    start_ms: "int | str" = 0,
    end_ms: "int | str" = 0,
    attrs: "dict | None" = None,
    service_name: str = "coding-harness-tracing",
    scope_name: str = "coding-harness-tracing",
    status_code: int = 1,
    status_message: str = "",
) -> dict:
    """Build an OTLP JSON span payload.

    Returns a dict matching the exact structure produced by core/common.sh:build_span().

    Timestamp handling: start_ms and end_ms are in milliseconds. The OTLP format
    requires nanoseconds as strings. Bash appends "000000" (line 312):
        "startTimeUnixNano":"${start}000000"
    Python does the same: f"{int(start_ms)}000000"

    If end_ms is empty/None/0, defaults to start_ms (matches bash: end="${7:-$start}").
    """
    attrs = {} if attrs is None else dict(attrs)
    policy = _SPAN_POLICIES.get(service_name)
    for k, v in _custom_span_attributes(policy, env.custom_attributes(service_name)).items():
        attrs.setdefault(k, v)
    if policy is not None:
        for k, v in policy.defaults.items():
            attrs.setdefault(k, v)

    start = int(start_ms) if start_ms else 0
    end = int(end_ms) if end_ms else start

    kind_value = _resolve_kind(kind or "")

    status: dict = {"code": status_code}
    if status_message:
        status["message"] = status_message

    span_obj = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": kind_value,
        "startTimeUnixNano": f"{start}000000",
        "endTimeUnixNano": f"{end}000000",
        "attributes": _attrs_to_otlp(attrs),
        "status": status,
    }

    # parentSpanId only included if non-empty (matches bash conditional)
    if parent_span_id:
        span_obj["parentSpanId"] = parent_span_id

    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": service_name}}]},
                "scopeSpans": [{"scope": {"name": scope_name}, "spans": [span_obj]}],
            }
        ]
    }


def build_multi_span(
    span_payloads: list,
    service_name: str = "coding-harness-tracing",
    scope_name: str = "coding-harness-tracing",
) -> dict:
    """Merge multiple build_span() outputs into a single resourceSpans payload.

    Extracts the span object from each payload's
    resourceSpans[0].scopeSpans[0].spans[0] and combines them under
    one resource/scope envelope.

    Returns {} if no valid spans found (matches bash: echo "{}"; return 1).
    """
    spans = []
    for payload in span_payloads:
        try:
            span = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
            spans.append(span)
        except (KeyError, IndexError, TypeError):
            continue

    if not spans:
        return {}

    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": service_name}}]},
                "scopeSpans": [{"scope": {"name": scope_name}, "spans": spans}],
            }
        ]
    }
