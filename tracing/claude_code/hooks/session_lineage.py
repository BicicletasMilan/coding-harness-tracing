"""Link a Claude Code session to the one that launched it and to its terminal.

Everything here is best effort: any failure leaves the attribute out and never
raises, and nothing is printed. The result is detected once at SessionStart and
copied onto every turn's root span (``session_lineage_attributes``), so a
consumer can join sessions without searching for the SessionStart span.

Attributes (omitted when unknown):

``session.messaging_socket``  this session's own ``CLAUDE_CODE_MESSAGING_SOCKET``.
                              A turn that arrives as a ``<cross-session-message>``
                              carries the sender's socket (``turn.origin_from``).
``session.attended``          ``CLAUDE_CODE_SESSION_ATTENDED`` (a person is at it).
``session.hc_terminal``       ``HC_TERMINAL_ID`` (the hc terminal that runs it).
``session.hc_parent_terminal`` ``parent`` of ``hc get <terminal>``: the terminal
                              that created this one. A terminal made by ``hc run``
                              does not inherit the creator's session environment, so
                              this is the only link to the orchestrator.
``session.parent_id`` / ``session.is_child``  set when the ``claude`` process was
                              launched from another session's tools (``claude -p``
                              from a Bash call). Claude Code puts the launcher's
                              ``CLAUDE_CODE_SESSION_ID`` in the child's initial
                              ``/proc/<pid>/environ``, while the hook environment
                              already holds the child's own values.

The ``/proc`` reads, the environment and ``hc`` are injectable so tests can
simulate them. ``/proc`` is Linux only; elsewhere the process walk is skipped.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, Mapping, Optional

HC_TIMEOUT_S = 1.0
MAX_PARENT_HOPS = 10

_LINEAGE_STATE_KEY = "session_lineage"
_HC_ID_RE = re.compile(r"^[\w][\w./-]{0,63}$")
_SOCKET_RE = re.compile(r"^/(?:[\w.-]+/)*[\w.-]+\.sock$")
_SESSION_ID_RE = re.compile(r"^[\w-]{1,128}$")


def _read_proc_environ(pid: int) -> Optional[Dict[str, str]]:
    """The INITIAL environment of *pid* (``/proc/<pid>/environ``); None when unreadable."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as fh:
            raw = fh.read()
    except OSError:
        return None
    env: Dict[str, str] = {}
    for item in raw.split(b"\0"):
        key, sep, value = item.partition(b"=")
        if sep:
            env[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    return env


def _read_ppid(pid: int) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read().decode("utf-8", "replace")
        # ``comm`` is parenthesised and may hold spaces: the fields start after the last ``)``.
        return int(stat.rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _read_comm(pid: int) -> Optional[str]:
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _read_exe(pid: int) -> Optional[str]:
    try:
        return os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return None


def _hc_get(terminal_id: str) -> Optional[dict]:
    """``hc get <terminal> --json`` parsed; None when hc is missing, slow, failing or unparsable."""
    hc = shutil.which("hc")
    if not hc:
        return None
    try:
        result = subprocess.run(
            [hc, "get", terminal_id, "--json"],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=HC_TIMEOUT_S,
            check=False,
        )
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout.decode("utf-8", "replace"))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return data if isinstance(data, dict) else None


def find_launcher_session(
    own_session_id: str,
    *,
    environ: Mapping[str, str],
    start_pid: Optional[int] = None,
    read_environ: Callable[[int], Optional[Dict[str, str]]] = _read_proc_environ,
    read_ppid: Callable[[int], Optional[int]] = _read_ppid,
    read_comm: Callable[[int], Optional[str]] = _read_comm,
    read_exe: Callable[[int], Optional[str]] = _read_exe,
    max_hops: int = MAX_PARENT_HOPS,
) -> Optional[str]:
    """Walk up from this process to the first ``claude`` and return its launcher's session id.

    Returns ``""`` when that ``claude`` is a top-level one (it has no
    ``CLAUDE_CODE_SESSION_ID`` of its own in its initial environment, or it equals
    this session's), and None when no ``claude`` was found or ``/proc`` is unreadable.
    """
    execpath = environ.get("CLAUDE_CODE_EXECPATH", "")
    pid = os.getpid() if start_pid is None else start_pid
    for _ in range(max_hops):
        if pid <= 1:
            return None
        comm = read_comm(pid)
        if comm is None:
            return None
        exe = read_exe(pid)
        if comm == "claude" or (execpath and exe == execpath):
            initial = read_environ(pid)
            if initial is None:
                return None
            launcher = initial.get("CLAUDE_CODE_SESSION_ID", "")
            if launcher and launcher != own_session_id and _SESSION_ID_RE.match(launcher):
                return launcher
            return ""
        parent = read_ppid(pid)
        if parent is None:
            return None
        pid = parent
    return None


def detect_session_lineage(
    session_id: str,
    *,
    environ: Optional[Mapping[str, str]] = None,
    platform: Optional[str] = None,
    hc_get: Callable[[str], Optional[dict]] = _hc_get,
    **proc_readers: Any,
) -> Dict[str, Any]:
    """The ``session.*`` lineage attributes for this session; unknown ones are left out."""
    attrs: Dict[str, Any] = {}
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform

    try:
        socket_path = environ.get("CLAUDE_CODE_MESSAGING_SOCKET", "")
        if _SOCKET_RE.match(socket_path):
            attrs["session.messaging_socket"] = socket_path
        attended = environ.get("CLAUDE_CODE_SESSION_ATTENDED", "").strip()
        if attended in ("0", "1"):
            attrs["session.attended"] = attended == "1"
    except Exception:
        pass

    try:
        terminal = environ.get("HC_TERMINAL_ID", "")
        if _HC_ID_RE.match(terminal):
            attrs["session.hc_terminal"] = terminal
            data = hc_get(terminal)
            parent = data.get("parent") if data else None
            if isinstance(parent, str) and _HC_ID_RE.match(parent):
                attrs["session.hc_parent_terminal"] = parent
    except Exception:
        pass

    try:
        if platform.startswith("linux") and session_id:
            launcher = find_launcher_session(session_id, environ=environ, **proc_readers)
            if launcher is not None:
                attrs["session.is_child"] = bool(launcher)
                if launcher:
                    attrs["session.parent_id"] = launcher
    except Exception:
        pass

    return attrs


def record_session_lineage(state: Any, session_id: str) -> None:
    """Detect the lineage and store it in the session state; never raises."""
    try:
        state.set(_LINEAGE_STATE_KEY, json.dumps(detect_session_lineage(session_id)))
    except Exception:
        pass


def session_lineage_attributes(state: Any) -> Dict[str, Any]:
    """The lineage attributes cached at session start; {} when absent or unreadable."""
    try:
        attrs = json.loads(state.get(_LINEAGE_STATE_KEY) or "{}")
    except (TypeError, ValueError):
        return {}
    return attrs if isinstance(attrs, dict) else {}
