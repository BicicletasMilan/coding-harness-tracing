"""Classify who started a turn (``turn.origin``) from its raw prompt.

Pure and stdlib-only. The prompt is read here but never returned: ``detail``
carries only routing identifiers (command name, session name, worker id), never
message content.
"""

import json
import re
from typing import Dict, Optional, Tuple

ORIGIN_COMMAND = "command"
ORIGIN_SUBAGENT_HANDBACK = "subagent_handback"
ORIGIN_TASK_NOTIFICATION = "task_notification"
ORIGIN_CROSS_SESSION = "cross_session"
ORIGIN_ORCHESTRATOR = "orchestrator"
ORIGIN_AUTOMATION = "automation"
ORIGIN_HUMAN = "human"

# CLAUDE_CODE_ENTRYPOINT values for non-interactive runs: ``sdk-cli`` is
# ``claude -p``; ``sdk-ts`` / ``sdk-py`` are the Agent SDKs.
_AUTOMATION_ENTRYPOINT_PREFIXES = ("sdk",)

_TAG_ATTR_RE = re.compile(r"""([A-Za-z_][\w-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
# Without a UserPromptExpansion event the name comes from text a person typed, so
# only command-shaped names count (lowercase words joined by ``:``, ``-`` or ``_``,
# at most 40 characters): ``/s3cr3t-token`` or a path is not echoed into the detail.
_SLASH_COMMAND_RE = re.compile(r"/([a-z]+(?:[:_-][a-z]+)*)(?=\s|$)")
_MAX_COMMAND_NAME = 40
_COMMAND_NAME_TAG_RE = re.compile(r"<command-name>\s*/?([\w:.-]{0,60})\s*</command-name>")
_HC_WORKER_RE = re.compile(r"<hc>\s*(t[0-9a-z]+)(?=\s|<|$)")
# The sender's messaging socket in ``from="uds:/run/user/1000/cc-socks/123.sock"``.
# A strict path shape: anything else (a name, a URL, ``..`` segments) is dropped.
_SOCKET_PATH_RE = re.compile(r"^/(?:[\w.-]+/)*[\w.-]+\.sock$")


def _tag_attrs(prompt: str) -> Dict[str, str]:
    """Attributes of the opening tag at the start of *prompt*."""
    end = prompt.find(">")
    head = prompt[: end if end != -1 else len(prompt)]
    return {m.group(1): (m.group(2) if m.group(2) is not None else m.group(3)) for m in _TAG_ATTR_RE.finditer(head)}


def _is_json_object(prompt: str) -> bool:
    if not prompt.startswith("{"):
        return False
    try:
        return isinstance(json.loads(prompt), dict)
    except (ValueError, RecursionError):
        return False


def classify_turn_origin(
    prompt: Optional[str],
    *,
    had_expansion: bool = False,
    entrypoint: Optional[str] = None,
    command_name: Optional[str] = None,
) -> Tuple[str, str]:
    """Return ``(origin, detail)`` for a turn; ``detail`` is ``""`` when none applies.

    *prompt* must be the raw (unredacted) prompt. Precedence: slash command,
    then the tag-marked machine senders, then non-interactive session or JSON
    prompt (automation), then ``human``.
    """
    text = (prompt or "").lstrip()
    entrypoint = (entrypoint or "").strip().lower()

    if had_expansion:
        return ORIGIN_COMMAND, (command_name or "").strip()
    if text.startswith("<command-name>"):
        match = _COMMAND_NAME_TAG_RE.match(text)
        return ORIGIN_COMMAND, (match.group(1) if match else "")
    if text.startswith("/"):
        match = _SLASH_COMMAND_RE.match(text)
        if match and len(match.group(1)) <= _MAX_COMMAND_NAME:
            return ORIGIN_COMMAND, match.group(1)

    if text.startswith("<agent-message"):
        return ORIGIN_SUBAGENT_HANDBACK, _tag_attrs(text).get("from", "")
    if text.startswith("<task-notification"):
        return ORIGIN_TASK_NOTIFICATION, ""
    if text.startswith("<cross-session-message"):
        attrs = _tag_attrs(text)
        name, mode = attrs.get("from-name", ""), attrs.get("from-mode", "")
        return ORIGIN_CROSS_SESSION, ":".join(part for part in (name, mode) if part)
    if text.startswith("<hc>"):
        match = _HC_WORKER_RE.match(text)
        return ORIGIN_ORCHESTRATOR, (match.group(1) if match else "")

    if entrypoint.startswith(_AUTOMATION_ENTRYPOINT_PREFIXES) or _is_json_object(text):
        return ORIGIN_AUTOMATION, ""
    return ORIGIN_HUMAN, ""


def cross_session_origin_from(prompt: Optional[str]) -> str:
    """Socket path of the session that sent a ``<cross-session-message>``, else ``""``.

    Matches the ``session.messaging_socket`` of the sender, so a consumer can join
    the turn to the sending session. Only a well-formed ``uds:`` socket path counts.
    """
    text = (prompt or "").lstrip()
    if not text.startswith("<cross-session-message"):
        return ""
    sender = _tag_attrs(text).get("from", "")
    if not sender.startswith("uds:"):
        return ""
    path = sender[len("uds:") :]
    if ".." in path or not _SOCKET_PATH_RE.match(path):
        return ""
    return path
