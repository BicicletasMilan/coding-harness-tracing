"""Flow and stage of the turn, declared by a hook of the workspace and published on the turn's root span.

A writer (a hook of the workspace profile or of the harness; none lives in this
plugin) keeps one small file per session::

    ~/.arize/harness/turn-context/<session_id>.json   (ARIZE_TURN_CONTEXT_DIR overrides the directory)

    {"v": 1, "updated_ms": 1765320000000,
     "attributes": {"harness.flujo": "asdd", "harness.etapa": "planificar",
                    "harness.etapa_fuente": "lane:asdd-2-plan"}}

When the turn closes, the plugin reads it and puts the attributes on the root
span. The plugin knows nothing about the workflows: it only lets through what
passes a closed vocabulary, so a writer that gets it wrong cannot publish
anything from the project. A file that is missing, older than 24 h, broken, or
with any value outside the vocabulary adds nothing, and never breaks the send.

Standard library only: hooks run from the plugin tree with no installed packages.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

import core.constants as constants

CONTEXT_VERSION = 1
MAX_AGE_MS = 24 * 60 * 60 * 1000  # a context older than this is ignored
GC_AGE_S = 7 * 24 * 60 * 60  # files older than this are deleted by the periodic gc
MAX_FILE_BYTES = 8 * 1024
MAX_KEYS = 8
MAX_FUTURE_MS = 5 * 60 * 1000  # tolerated clock skew between the writer and this hook

KEY_FLUJO = "harness.flujo"
KEY_ETAPA = "harness.etapa"
KEY_ETAPA_INICIO = "harness.etapa_inicio"
KEY_ETAPA_FUENTE = "harness.etapa_fuente"

FLUJOS = frozenset({"sdd", "ftd", "asdd"})
ETAPAS = frozenset({"abrir", "especificar", "planificar", "implementar", "verificar", "pr", "cerrar"})
# Keys whose value must be one of a closed set. Any other ``harness.*`` key only has to match _VALUE_RE.
_CLOSED = {KEY_FLUJO: FLUJOS, KEY_ETAPA: ETAPAS, KEY_ETAPA_INICIO: ETAPAS}

_KEY_RE = re.compile(r"^harness\.[a-z_]{1,32}$")
_VALUE_RE = re.compile(r"^[a-z0-9:_-]{1,40}$")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def turn_context_dir() -> Path:
    override = os.environ.get("ARIZE_TURN_CONTEXT_DIR", "")
    return Path(override).expanduser() if override else constants.BASE_DIR / "turn-context"


def _context_file(session_id: str) -> Optional[Path]:
    """The session's file, or None when the id could not be a plain file name (never builds a path from it)."""
    if not isinstance(session_id, str) or not _SESSION_ID_RE.match(session_id) or ".." in session_id:
        return None
    return turn_context_dir() / f"{session_id}.json"


def _validated(attributes) -> dict:
    """The attributes when every one passes the vocabulary; {} when any does not."""
    if not isinstance(attributes, dict) or not attributes or len(attributes) > MAX_KEYS:
        return {}
    for key, value in attributes.items():
        if not isinstance(key, str) or not _KEY_RE.match(key):
            return {}
        if not isinstance(value, str) or not _VALUE_RE.match(value):
            return {}
        closed = _CLOSED.get(key)
        if closed is not None and value not in closed:
            return {}
    return dict(attributes)


def turn_context_attrs(session_id: str, now_ms: Optional[int] = None) -> dict:
    """``harness.*`` attributes declared for this session, or {} (never raises)."""
    try:
        path = _context_file(session_id)
        if path is None or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("v") != CONTEXT_VERSION:
            return {}
        updated_ms = data.get("updated_ms")
        if isinstance(updated_ms, bool) or not isinstance(updated_ms, int):
            return {}
        now = int(time.time() * 1000) if now_ms is None else now_ms
        if now - updated_ms > MAX_AGE_MS or updated_ms - now > MAX_FUTURE_MS:
            return {}
        return _validated(data.get("attributes"))
    except Exception:
        return {}


def current_stage(session_id: str, now_ms: Optional[int] = None) -> str:
    """The declared ``harness.etapa`` now ("" when there is none)."""
    return turn_context_attrs(session_id, now_ms).get(KEY_ETAPA, "")


def root_attrs_for_turn(session_id: str, start_stage: str = "") -> dict:
    """Attributes for the turn's root span: the declared context plus the stage the turn began in, when it differs.

    ``harness.etapa_inicio`` is computed here, from the stage recorded when the
    turn opened, so a writer's own value for it never reaches the span.
    """
    attrs = turn_context_attrs(session_id)
    attrs.pop(KEY_ETAPA_INICIO, None)
    stage = attrs.get(KEY_ETAPA, "")
    if stage and start_stage and start_stage in ETAPAS and start_stage != stage:
        attrs[KEY_ETAPA_INICIO] = start_stage
    return attrs


def delete_turn_context(session_id: str) -> None:
    """Remove the session's file (at SessionEnd). Never raises."""
    try:
        path = _context_file(session_id)
        if path is not None:
            path.unlink(missing_ok=True)
    except Exception:
        pass


def gc_turn_context_files(now_s: Optional[float] = None) -> None:
    """Remove context files (and leftover temp files of an interrupted write) older than 7 days. Never raises."""
    try:
        directory = turn_context_dir()
        if not directory.is_dir():
            return
        cutoff = (time.time() if now_s is None else now_s) - GC_AGE_S
        for path in directory.iterdir():
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink(missing_ok=True)
            except OSError:
                continue
    except Exception:
        pass
