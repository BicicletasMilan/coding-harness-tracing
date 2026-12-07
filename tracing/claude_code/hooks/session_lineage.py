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
``session.hc_terminal``       ``HC_TERMINAL_ID`` (the hc terminal that runs it). Omitted when
                              the environment was inherited from another session.
``session.hc_parent_terminal`` ``parent`` of ``hc get <terminal>``: the terminal
                              that created this one. A terminal made by ``hc run``
                              does not inherit the creator's session environment, so
                              this is the only link to the orchestrator.
``session.inherited_session_id``  the other session's id found in the ``claude`` process's
                              initial environment when no ``claude`` above it confirms a
                              launcher (``is_child`` stays false, no ``parent_id``).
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
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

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


_VERSIONED_BINARY_RE = re.compile(r"^\d+(?:\.\d+)+")


def _is_claude_process(comm: Optional[str], exe: Optional[str], execpath: str) -> bool:
    """A Claude Code process: ``comm`` is ``claude``, or its binary sits beside ``CLAUDE_CODE_EXECPATH``.

    The directory match is limited to version-named binaries (``.../versions/2.1.337``): a
    launcher installed as ``/usr/bin/claude`` must not make every binary in ``/usr/bin`` count.
    """
    if comm == "claude":
        return True
    if not execpath or not exe:
        return False
    if exe == execpath:
        return True
    return os.path.dirname(exe) == os.path.dirname(execpath) and bool(_VERSIONED_BINARY_RE.match(os.path.basename(exe)))


def find_launcher(
    own_session_id: str,
    *,
    environ: Mapping[str, str],
    start_pid: Optional[int] = None,
    read_environ: Optional[Callable[[int], Optional[Dict[str, str]]]] = None,
    read_ppid: Optional[Callable[[int], Optional[int]]] = None,
    read_comm: Optional[Callable[[int], Optional[str]]] = None,
    read_exe: Optional[Callable[[int], Optional[str]]] = None,
    max_hops: int = MAX_PARENT_HOPS,
) -> Optional[Tuple[str, str, str]]:
    """Walk up from this process to the first ``claude``: ``(launcher, inherited, initial_socket)``.

    ``inherited`` is the ``CLAUDE_CODE_SESSION_ID`` in that ``claude``'s INITIAL environment
    when it names another session (``""`` otherwise). ``launcher`` equals ``inherited`` only
    when another ``claude`` process also runs above it (same hop limit), else ``""``: a tmux or
    herdr server started from a session's Bash keeps that session's id in its environment, and
    a ``claude -p`` started with ``setsid`` or ``( ... &)`` loses its ancestry, so in both the
    id is inherited but the launcher is not confirmed. ``initial_socket`` is the
    ``CLAUDE_CODE_MESSAGING_SOCKET`` of that initial environment (``""`` when absent).

    Returns None when no ``claude`` is found or ``/proc`` cannot be read up to it; an unreadable
    ``/proc`` above it counts as not confirmed.
    """
    read_environ = read_environ or _read_proc_environ
    read_ppid = read_ppid or _read_ppid
    read_comm = read_comm or _read_comm
    read_exe = read_exe or _read_exe
    execpath = environ.get("CLAUDE_CODE_EXECPATH", "")

    def is_claude(pid: int) -> Optional[bool]:
        comm = read_comm(pid)
        if comm is None:
            return None
        return _is_claude_process(comm, read_exe(pid), execpath)

    pid = os.getpid() if start_pid is None else start_pid
    for _ in range(max_hops):
        if pid <= 1:
            return None
        found = is_claude(pid)
        if found is None:
            return None
        if found:
            break
        parent = read_ppid(pid)
        if parent is None:
            return None
        pid = parent
    else:
        return None

    initial = read_environ(pid)
    if initial is None:
        return None
    socket_path = initial.get("CLAUDE_CODE_MESSAGING_SOCKET", "")
    launcher = initial.get("CLAUDE_CODE_SESSION_ID", "")
    if not (launcher and launcher != own_session_id and _SESSION_ID_RE.match(launcher)):
        return "", "", socket_path

    # The id could be stale: confirm that a live ``claude`` is above this one.
    above = read_ppid(pid)
    for _ in range(max_hops):
        if above is None:
            return "", launcher, socket_path
        if above <= 1:
            return "", launcher, socket_path
        found = is_claude(above)
        if found is None:
            return "", launcher, socket_path
        if found:
            return launcher, launcher, socket_path
        above = read_ppid(above)
    return "", launcher, socket_path


def detect_session_lineage(
    session_id: str,
    *,
    environ: Optional[Mapping[str, str]] = None,
    platform: Optional[str] = None,
    hc_get: Optional[Callable[[str], Optional[dict]]] = None,
    **proc_readers: Any,
) -> Dict[str, Any]:
    """The ``session.*`` lineage attributes for this session; unknown ones are left out.

    A ``claude`` whose initial environment carries ANOTHER session's id inherited its
    environment, ``HC_TERMINAL_ID`` included, so the terminal attributes would describe the
    other session's terminal: they are omitted and ``hc`` is not called, launcher confirmed
    or not. When the launcher is confirmed by a ``claude`` above it, ``session.parent_id`` and
    ``session.is_child=true`` are set. When it is not (``setsid``, ``( ... &)``, a tmux pane
    whose server was started from a session), ``session.is_child`` stays false and the foreign
    id goes in ``session.inherited_session_id``: the ETL decides, with a time window, whether
    it is a child. Likewise a messaging socket equal to the one in the ``claude``
    process's initial environment is the launcher's, not this session's, and is dropped.

    The ETL must compare terminals by their ``tNN`` part only (``turn.origin_from`` can be
    ``machine/tNN``) and always join on ``user.id`` plus a time window: ``tNN`` ids and
    ``.../cc-socks/<pid>.sock`` paths repeat across machines and over time.
    """
    attrs: Dict[str, Any] = {}
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    hc_get = hc_get or _hc_get

    is_child = False
    inherits_session = False
    initial_socket = ""
    try:
        if platform.startswith("linux") and session_id:
            found = find_launcher(session_id, environ=environ, **proc_readers)
            if found is not None:
                launcher, inherited, initial_socket = found
                is_child = bool(launcher)
                inherits_session = bool(inherited)
                attrs["session.is_child"] = is_child
                if is_child:
                    attrs["session.parent_id"] = launcher
                elif inherited:
                    attrs["session.inherited_session_id"] = inherited
    except Exception:
        pass

    try:
        socket_path = environ.get("CLAUDE_CODE_MESSAGING_SOCKET", "")
        if _SOCKET_RE.match(socket_path) and socket_path != initial_socket:
            attrs["session.messaging_socket"] = socket_path
        attended = environ.get("CLAUDE_CODE_SESSION_ATTENDED", "").strip()
        if attended in ("0", "1"):
            attrs["session.attended"] = attended == "1"
    except Exception:
        pass

    if not inherits_session:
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

    return attrs


def record_session_lineage(state: Any, session_id: str) -> None:
    """Detect the lineage and store it in the session state; never raises.

    On failure the previous lineage is deleted, so that a resumed session does not keep
    the one of an earlier SessionStart.
    """
    try:
        state.set(_LINEAGE_STATE_KEY, json.dumps(detect_session_lineage(session_id)))
    except Exception:
        try:
            state.delete(_LINEAGE_STATE_KEY)
        except Exception:
            pass


def session_lineage_attributes(state: Any) -> Dict[str, Any]:
    """The lineage attributes cached at session start; {} when absent or unreadable."""
    try:
        attrs = json.loads(state.get(_LINEAGE_STATE_KEY) or "{}")
    except (TypeError, ValueError):
        return {}
    return attrs if isinstance(attrs, dict) else {}
