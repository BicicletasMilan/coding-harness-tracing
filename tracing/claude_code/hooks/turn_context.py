"""Flow and stage of the turn, declared by a hook of the workspace and published on the turn's root span.

A writer (a hook of the workspace profile or of the harness; none lives in this
plugin) keeps one small file per session::

    ~/.arize/harness/turn-context/<session_id>.json   (ARIZE_TURN_CONTEXT_DIR overrides the directory)

    {"v": 1, "updated_ms": 1765320000000,
     "attributes": {"harness.flujo": "asdd", "harness.etapa": "planificar",
                    "harness.etapa_fuente": "lane:asdd-2-plan"}}

The plugin reads it at the moments the turn opens and closes and puts the
attributes on the root span. It knows nothing about the workflows: it only lets
through what passes a closed vocabulary, so a writer that gets it wrong cannot
publish anything from the project. A file that is missing, older than 24 h,
broken, a symlink, or with any value outside the vocabulary adds nothing, and
never breaks the send.

A reading is a *snapshot* ({"updated_ms", "attributes"}): the turn that closes
must not pick up what a later event wrote, so the plugin takes one when the turn
opens and one when Stop arrives, and exports from those.

Standard library only: hooks run from the plugin tree with no installed packages.
"""

import json
import os
import re
import stat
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

# fullmatch everywhere: "$" would let a trailing newline through.
_KEY_RE = re.compile(r"harness\.[a-z_]{1,32}")
_VALUE_RE = re.compile(r"[a-z0-9:_-]{1,40}")
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
# What a writer leaves behind when interrupted between the temp file and os.replace.
_TEMP_NAME_RE = re.compile(r"\.[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.json\.tmp[A-Za-z0-9._-]{0,32}")


def default_turn_context_dir() -> Path:
    return constants.BASE_DIR / "turn-context"


def turn_context_dir() -> Path:
    override = os.environ.get("ARIZE_TURN_CONTEXT_DIR", "")
    return Path(override).expanduser() if override else default_turn_context_dir()


def _valid_session_id(session_id) -> bool:
    return isinstance(session_id, str) and _SESSION_ID_RE.fullmatch(session_id) is not None and ".." not in session_id


def _context_file(session_id: str) -> Optional[Path]:
    """The session's file, or None when the id could not be a plain file name (never builds a path from it)."""
    if not _valid_session_id(session_id):
        return None
    return turn_context_dir() / f"{session_id}.json"


def _validated(attributes) -> dict:
    """The attributes when every one passes the vocabulary; {} when any does not."""
    if not isinstance(attributes, dict) or not attributes or len(attributes) > MAX_KEYS:
        return {}
    for key, value in attributes.items():
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            return {}
        if not isinstance(value, str) or not _VALUE_RE.fullmatch(value):
            return {}
        closed = _CLOSED.get(key)
        if closed is not None and value not in closed:
            return {}
    return dict(attributes)


def _read_regular_file(path: Path) -> bytes:
    """Up to MAX_FILE_BYTES+1 bytes of a regular file; refuses symlinks and anything that is not a regular file.

    O_NONBLOCK keeps a FIFO from blocking the hook; the fstat then rejects it.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")
        return os.read(fd, MAX_FILE_BYTES + 1)
    finally:
        os.close(fd)


def snapshot_from(data, now_ms: Optional[int] = None) -> dict:
    """A snapshot ({"updated_ms", "attributes"}) from decoded file contents, or {} when anything is off."""
    if not isinstance(data, dict) or data.get("v", CONTEXT_VERSION) != CONTEXT_VERSION:
        return {}
    updated_ms = data.get("updated_ms")
    if isinstance(updated_ms, bool) or not isinstance(updated_ms, int):
        return {}
    now = int(time.time() * 1000) if now_ms is None else now_ms
    if now - updated_ms > MAX_AGE_MS or updated_ms - now > MAX_FUTURE_MS:
        return {}
    attributes = _validated(data.get("attributes"))
    return {"updated_ms": updated_ms, "attributes": attributes} if attributes else {}


def read_snapshot(session_id: str, now_ms: Optional[int] = None, not_after_ms: Optional[int] = None) -> dict:
    """The session's declared context now, or {} (never raises).

    ``not_after_ms``: a file written after that moment belongs to a later event
    than the one being exported, so it is ignored.
    """
    try:
        path = _context_file(session_id)
        if path is None:
            return {}
        raw = _read_regular_file(path)
        if len(raw) > MAX_FILE_BYTES:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or data.get("v") != CONTEXT_VERSION:
            return {}
        snap = snapshot_from(data, now_ms)
        if snap and not_after_ms is not None and snap["updated_ms"] > not_after_ms:
            return {}
        return snap
    except Exception:
        return {}


def turn_context_attrs(session_id: str, now_ms: Optional[int] = None) -> dict:
    """``harness.*`` attributes declared for this session, or {} (never raises)."""
    return dict(read_snapshot(session_id, now_ms).get("attributes", {}))


def clean_snapshot(snapshot, now_ms: Optional[int] = None) -> dict:
    """Re-validate a snapshot that came back from the session state or a worker payload ({} when it is not one)."""
    if not isinstance(snapshot, dict):
        return {}
    try:
        return snapshot_from(
            {"updated_ms": snapshot.get("updated_ms"), "attributes": snapshot.get("attributes")}, now_ms
        )
    except Exception:
        return {}


def encode_snapshot(snapshot: dict) -> str:
    return json.dumps(snapshot, sort_keys=True) if snapshot else ""


def decode_snapshot(raw) -> dict:
    try:
        return clean_snapshot(json.loads(raw)) if isinstance(raw, str) and raw else {}
    except ValueError:
        return {}


def stage_of(snapshot: dict) -> str:
    """The declared ``harness.etapa`` of a snapshot ("" when there is none)."""
    return (snapshot or {}).get("attributes", {}).get(KEY_ETAPA, "")


def root_attrs_for_turn(closing: dict, opening: Optional[dict] = None) -> dict:
    """Attributes for the turn's root span, from the snapshot taken when it closed and the one taken when it opened.

    ``harness.etapa_inicio`` is computed here: the stage the turn opened in,
    only when it closed in another. A writer's own value for it never reaches the span.
    """
    attrs = dict((closing or {}).get("attributes", {}))
    attrs.pop(KEY_ETAPA_INICIO, None)
    stage, start = attrs.get(KEY_ETAPA, ""), stage_of(opening or {})
    if stage and start and start != stage:
        attrs[KEY_ETAPA_INICIO] = start
    return attrs


def delete_turn_context(session_id: str) -> None:
    """Remove the session's file. Never raises."""
    try:
        path = _context_file(session_id)
        if path is not None:
            path.unlink(missing_ok=True)
    except Exception:
        pass


def _is_ours(name: str) -> bool:
    """A name this contract produces: ``<session_id>.json`` or a writer's temp file."""
    if name.endswith(".json"):
        return _valid_session_id(name[: -len(".json")])
    return _TEMP_NAME_RE.fullmatch(name) is not None


def gc_turn_context_files(now_s: Optional[float] = None) -> None:
    """Remove context files (and temp files of an interrupted write) older than 7 days. Never raises.

    Only the default directory is cleaned, and only names the contract produces:
    ARIZE_TURN_CONTEXT_DIR can point anywhere, and what else lives there is not ours to delete.
    """
    try:
        if os.environ.get("ARIZE_TURN_CONTEXT_DIR", ""):
            return
        directory = default_turn_context_dir()
        if not directory.is_dir():
            return
        cutoff = (time.time() if now_s is None else now_s) - GC_AGE_S
        for path in directory.iterdir():
            try:
                if not _is_ours(path.name):
                    continue
                info = path.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff:
                    path.unlink(missing_ok=True)
            except OSError:
                continue
    except Exception:
        pass
