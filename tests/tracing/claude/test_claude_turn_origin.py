"""turn.origin classification, its span wiring, and the hook registrations behind it."""

import json
from pathlib import Path
from unittest import mock

import pytest

from core.common import StateManager
from core.hook_table import EVENT_HOOKS
from tracing.claude_code.hooks.handlers import (
    _handle_notification,
    _handle_permission_denied,
    _handle_session_start,
    _handle_stop,
    _handle_stop_failure,
    _handle_user_prompt_expansion,
)
from tracing.claude_code.hooks.turn_origin import classify_turn_origin, hc_sender_terminal

HOOKS_JSON = Path(__file__).parents[3] / "tracing" / "claude_code" / "hooks" / "hooks.json"
FIXTURE = Path(__file__).parent / "fixtures" / "main_tool_cycle.jsonl"

CROSS = (
    '<cross-session-message from-name="odoo-project-ae" from-mode="prompting" id="x1">'
    "run the thing</cross-session-message>"
)
HC = "<hc>t15q t84590-1a2b is blocked (permission). See: hc read t15q</hc>"
TICKET = '{"ticket": {"id": 7, "title": "algo"}}'


# ---------------------------------------------------------------------------
# classify_turn_origin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt, kwargs, expected",
    [
        ("/review PR-42", {}, ("command", "review")),
        ("/my-plugin:example-skill arg1", {}, ("command", "my-plugin:example-skill")),
        ("/clear", {}, ("command", "clear")),
        ("<command-name>/commit</command-name>\n<command-args></command-args>", {}, ("command", "commit")),
        ("texto ya expandido de la skill", {"had_expansion": True, "command_name": "deploy"}, ("command", "deploy")),
        ("texto ya expandido de la skill", {"had_expansion": True}, ("command", "")),
        ('<agent-message from="Explore">found 3 files</agent-message>', {}, ("subagent_handback", "Explore")),
        ("<task-notification><task-id>b1</task-id></task-notification>", {}, ("task_notification", "")),
        (CROSS, {}, ("cross_session", "odoo-project-ae:prompting")),
        ('<cross-session-message from-name="solo">hola</cross-session-message>', {}, ("cross_session", "solo")),
        (HC, {}, ("orchestrator", "t15q")),
        ('<hc from="t32">texto</hc>', {}, ("orchestrator", "t32")),
        ('<hc from="t3 lead" reach="hc send t3 when done or stuck">Review x.rs</hc>', {}, ("orchestrator", "t3")),
        ('<hc from="ralph/t4k">hola</hc>', {}, ("orchestrator", "ralph/t4k")),
        ('<hc from="t7 t82703-sale">hola</hc>', {}, ("orchestrator", "t7")),
        ("<hc from='t9b'>comilla simple</hc>", {}, ("orchestrator", "t9b")),
        ("<hc>t9z</hc>", {}, ("orchestrator", "t9z")),
        (TICKET, {}, ("automation", "")),
        ("arregla el bug de las ventas", {"entrypoint": "sdk-cli"}, ("automation", "")),
        ("arregla el bug de las ventas", {"entrypoint": "sdk-py"}, ("automation", "")),
        ("arregla el bug de las ventas", {"entrypoint": "cli"}, ("human", "")),
        ("arregla el bug de las ventas", {"entrypoint": "claude-vscode"}, ("human", "")),
        ("arregla el bug de las ventas", {}, ("human", "")),
        ("<ide_opened_file>a.py</ide_opened_file> mira esto", {}, ("human", "")),
        ("<ide_selection>x = 1</ide_selection> por que falla", {}, ("human", "")),
        ("<pasted_content id=1>log</pasted_content> que significa", {}, ("human", "")),
        ('<pasted_content id=1>\n<hc from="t32">texto largo</hc></pasted_content>', {}, ("orchestrator", "t32")),
        ("<pasted_content id=2 lines=40>  <hc>t15q is blocked</hc>", {}, ("orchestrator", "t15q")),
        ('<pasted_content id=3><hc from="t3 lead" reach="x">Review</hc>', {}, ("orchestrator", "t3")),
        ('<pasted_content id=4>mira: <hc from="t32">x</hc></pasted_content>', {}, ("human", "")),
        # Claude Code closes a paste with </pasted_content id="..."> (the id repeats on the closing tag).
        ('\n\n<pasted_content id="a1">\n<hc from="t7">x</hc>\n</pasted_content id="a1">\n', {}, ("orchestrator", "t7")),
        # A person commenting after (or before) a pasted hc message wrote that prompt.
        ('<pasted_content id=1><hc from="t7">x</hc></pasted_content> ¿por qué dice esto?', {}, ("human", "")),
        (
            '<pasted_content id="a1">\n<hc from="t7">x</hc>\n</pasted_content id="a1">\n\n¿por qué dice esto?',
            {},
            ("human", ""),
        ),
        ('<hc from="t7">x</hc> mira esto', {}, ("human", "")),
        ("<hc>t15q is blocked</hc> y esto?", {}, ("human", "")),
        ('<hc from="t7">sin cierre, mira esto', {}, ("human", "")),
        ("", {}, ("human", "")),
        (None, {}, ("human", "")),
    ],
)
def test_classify_turn_origin(prompt, kwargs, expected):
    assert classify_turn_origin(prompt, **kwargs) == expected


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("<hc>Please review this</hc>", ("orchestrator", "")),
        ("<hc>Please review this", ("orchestrator", "")),
        ("<hc>T15Q blocked</hc>", ("orchestrator", "")),
        ("/s3cr3t-token-abc resto", ("human", "")),
        ("/Tokens_AND_Digits123 resto", ("human", "")),
        ("/" + "a" * 41 + " resto", ("human", "")),
        ("/tmp esta lleno", ("command", "tmp")),
        ("<command-name>/commit</command-name>", ("command", "commit")),
    ],
)
def test_detail_only_carries_routing_ids(prompt, expected):
    assert classify_turn_origin(prompt) == expected


def test_classify_does_not_mistake_paths_or_broken_json_for_machines():
    assert classify_turn_origin("/etc/hosts tiene un error")[0] == "human"
    assert classify_turn_origin("{no es json")[0] == "human"
    assert classify_turn_origin("[1, 2]")[0] == "human"


@pytest.mark.parametrize(
    "prompt",
    [
        '<hc from="">vacio</hc>',
        '<hc from="t32;rm -rf /">x</hc>',
        '<hc from="../../etc/passwd">x</hc>',
        '<hc from="Orquestador">x</hc>',
        '<hc from="secreto t3">x</hc>',
        "<hc from=t32>sin comillas</hc>",
        "<hc >sin from</hc>",
        '<hcx from="t3">otra etiqueta</hcx>',
    ],
)
def test_invalid_hc_sender_gives_empty_detail(prompt):
    origin, detail = classify_turn_origin(prompt)
    assert detail == ""
    assert hc_sender_terminal(prompt) == ""
    assert origin == ("orchestrator" if prompt.startswith(("<hc ", "<hc>")) else "human")


def test_pasted_hc_message_is_orchestrator_not_human():
    """A long ``hc send`` reaches Claude Code wrapped in ``<pasted_content ...>``.

    Treating every pasted block as a person's prompt counted those machine turns as
    human (113 turns in 34 sessions in one review). Only a block whose content starts
    with an hc tag is reclassified; any other pasted content is still a person's.
    """
    wrapped = '<pasted_content id=1 lines=30>\n<hc from="t32">texto</hc>'
    assert classify_turn_origin(wrapped) == ("orchestrator", "t32")
    assert hc_sender_terminal(wrapped) == "t32"
    assert classify_turn_origin("<pasted_content id=1>log de error</pasted_content> por que")[0] == "human"
    assert classify_turn_origin("<pasted_content id=1>\nTraceback...\n</pasted_content>")[0] == "human"


def test_hc_sender_terminal_only_for_from_messages():
    assert hc_sender_terminal('<hc from="t32">x</hc>') == "t32"
    assert hc_sender_terminal('<hc from="t3 lead" reach="x">x</hc>') == "t3"
    assert hc_sender_terminal("<hc>t15q is blocked</hc>") == ""  # a note about a child, not a sender
    assert hc_sender_terminal("hola") == ""
    assert hc_sender_terminal(None) == ""


def test_tagged_sender_wins_over_automation_entrypoint():
    assert classify_turn_origin(HC, entrypoint="sdk-cli") == ("orchestrator", "t15q")


def test_detail_never_carries_message_text():
    for prompt in (CROSS, HC, '<agent-message from="Plan">secreto</agent-message>', "/review secreto"):
        _, detail = classify_turn_origin(prompt)
        assert "secreto" not in detail and "run the thing" not in detail and "blocked" not in detail


# ---------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _enable_logging(monkeypatch):
    monkeypatch.setenv("ARIZE_LOG_PROMPTS", "true")
    monkeypatch.setenv("ARIZE_LOG_TOOL_DETAILS", "true")
    monkeypatch.setenv("ARIZE_LOG_TOOL_CONTENT", "true")
    monkeypatch.delenv("CLAUDE_CODE_ENTRYPOINT", raising=False)


@pytest.fixture
def state(tmp_path):
    sm = StateManager(state_dir=tmp_path, state_file=tmp_path / "state.json", lock_path=tmp_path / ".lock")
    sm.init_state()
    sm.set("session_id", "test-session-123")
    sm.set("project_name", "test-project")
    sm.set("trace_count", "1")
    sm.set("user_id", "test-user")
    return sm


@pytest.fixture
def mock_resolve(state):
    with mock.patch("tracing.claude_code.hooks.handlers.resolve_session", return_value=state) as m:
        yield m


@pytest.fixture
def captured_spans():
    sent = []
    with mock.patch("tracing.claude_code.hooks.handlers.send_span", side_effect=lambda s: sent.append(s) or True):
        yield sent


def _spans(payload):
    return payload["resourceSpans"][0]["scopeSpans"][0]["spans"]


def _attrs(span):
    return {a["key"]: next(iter(a["value"].values())) for a in span["attributes"]}


def _open_turn(state, prompt):
    state.set("current_trace_id", "a" * 32)
    state.set("current_trace_span_id", "b" * 16)
    state.set("current_trace_start_time", "1767268800000")
    state.set("current_trace_prompt", prompt)
    state.set("trace_start_line", "0")


def _stop_legacy():
    with mock.patch("tracing.claude_code.hooks.handlers.resolve_transcript_path", return_value=None):
        _handle_stop({"session_id": "test-session-123"})


def _stop_high_fidelity():
    with mock.patch("tracing.claude_code.hooks.handlers.resolve_transcript_path", return_value=FIXTURE):
        _handle_stop({"session_id": "test-session-123", "transcript_path": str(FIXTURE)})


@pytest.mark.parametrize("stop", [_stop_legacy, _stop_high_fidelity], ids=["legacy", "high_fidelity"])
class TestRootSpanOrigin:
    def test_human_turn(self, stop, mock_resolve, captured_spans, state):
        _open_turn(state, "hola")
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin"] == "human"
        assert "turn.origin_detail" not in root
        assert "session.entrypoint" not in root

    def test_cross_session_turn_with_detail_and_entrypoint(self, stop, mock_resolve, captured_spans, state):
        state.set("session_entrypoint", "cli")
        _open_turn(state, CROSS)
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin"] == "cross_session"
        assert root["turn.origin_detail"] == "odoo-project-ae:prompting"
        assert root["session.entrypoint"] == "cli"
        assert all("run the thing" not in str(v) for k, v in root.items() if k.startswith(("turn.", "session.")))

    def test_pending_expansion_makes_a_command_turn(self, stop, mock_resolve, captured_spans, state):
        _open_turn(state, "/my-plugin:deploy ahora")
        _handle_user_prompt_expansion(
            {
                "expansion_type": "slash_command",
                "command_name": "my-plugin:deploy",
                "command_source": "plugin",
                "prompt": "/my-plugin:deploy ahora",
            }
        )
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin"] == "command"
        assert root["turn.origin_detail"] == "my-plugin:deploy"
        assert root["command.name"] == "my-plugin:deploy"

    def test_sdk_entrypoint_makes_automation(self, stop, mock_resolve, captured_spans, state):
        state.set("session_entrypoint", "sdk-cli")
        _open_turn(state, "limpia los logs")
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin"] == "automation"
        assert root["session.entrypoint"] == "sdk-cli"

    def test_origin_ignores_prompt_redaction(self, stop, monkeypatch, mock_resolve, captured_spans, state):
        monkeypatch.setenv("ARIZE_LOG_PROMPTS", "false")
        _open_turn(state, HC)
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin"] == "orchestrator"
        assert root["turn.origin_detail"] == "t15q"


@pytest.mark.parametrize("stop", [_stop_legacy, _stop_high_fidelity], ids=["legacy", "high_fidelity"])
class TestHcSenderOrigin:
    def test_hc_message_carries_the_sender_as_origin_from(self, stop, mock_resolve, captured_spans, state):
        _open_turn(state, '<hc from="t3 lead" reach="hc send t3 when done">Review x.rs</hc>')
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin"] == "orchestrator"
        assert root["turn.origin_detail"] == "t3"
        assert root["turn.origin_from"] == "t3"
        assert all("Review x.rs" not in str(v) for v in root.values() if not str(v).startswith("<"))

    def test_pasted_hc_message(self, stop, mock_resolve, captured_spans, state):
        _open_turn(state, '<pasted_content id=1>\n<hc from="t32">largo</hc>')
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin"] == "orchestrator"
        assert root["turn.origin_from"] == "t32"

    def test_child_note_has_no_origin_from(self, stop, mock_resolve, captured_spans, state):
        _open_turn(state, HC)
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin_detail"] == "t15q"
        assert "turn.origin_from" not in root

    def test_invalid_sender_has_no_origin_from(self, stop, mock_resolve, captured_spans, state):
        _open_turn(state, '<hc from="x;y">hola</hc>')
        stop()
        root = _attrs(_spans(captured_spans[0])[0])
        assert root["turn.origin"] == "orchestrator"
        assert "turn.origin_detail" not in root and "turn.origin_from" not in root


def _expand(name, prompt, args=""):
    _handle_user_prompt_expansion(
        {
            "expansion_type": "slash_command",
            "command_name": name,
            "command_args": args,
            "command_source": "user",
            "prompt": prompt,
        }
    )


@pytest.mark.parametrize("stop", [_stop_legacy, _stop_high_fidelity], ids=["legacy", "high_fidelity"])
def test_mid_turn_expansion_waits_for_the_next_turn(stop, mock_resolve, captured_spans, state):
    """A queued /deploy typed while turn N runs belongs to the next turn, not to N."""
    _open_turn(state, "revisa los logs")
    _expand("deploy", "/deploy prod", args="prod")

    stop()

    first = _attrs(_spans(captured_spans[0])[0])
    assert first["turn.origin"] == "human"
    assert not any(key.startswith("command.") for key in first)
    assert state.get("pending_command_name") == "deploy"  # kept, not wiped by turn N's export
    assert state.get("pending_command_args") == "prod"

    _open_turn(state, "/deploy prod")
    stop()

    second = _attrs(_spans(captured_spans[1])[0])
    assert second["turn.origin"] == "command"
    assert second["turn.origin_detail"] == "deploy"
    assert second["command.name"] == "deploy"
    assert second["command.args"] == "prod"
    assert second["command.source"] == "user"
    assert state.get("pending_command_name") is None


def test_expansion_waits_for_a_deferred_stop(mock_resolve, state):
    with mock.patch("tracing.claude_code.hooks.handlers._wait_for_deferred_stop") as wait:
        _expand("deploy", "/deploy")
    wait.assert_called_once_with(state)


def test_new_expansion_replaces_the_previous_pending_one(mock_resolve, state):
    _expand("review", "/review PR-1", args="PR-1")
    _expand("commit", "/commit")
    assert state.get("pending_command_name") == "commit"
    assert state.get("pending_command_args") is None


def test_stop_failure_carries_turn_origin(mock_resolve, captured_spans, state):
    state.set("session_entrypoint", "cli")
    _open_turn(state, HC)
    _handle_stop_failure({"session_id": "test-session-123", "error": "rate_limit", "error_details": "x"})
    root = _attrs(_spans(captured_spans[0])[0])
    assert root["turn.origin"] == "orchestrator"
    assert root["turn.origin_detail"] == "t15q"
    assert root["session.entrypoint"] == "cli"


def test_session_start_records_entrypoint(monkeypatch, mock_resolve, state):
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "sdk-ts")
    _handle_session_start({"session_id": "test-session-123", "source": "startup"})
    assert state.get("session_entrypoint") == "sdk-ts"


def test_session_start_without_entrypoint_leaves_state_empty(mock_resolve, state):
    _handle_session_start({"session_id": "test-session-123", "source": "startup"})
    assert state.get("session_entrypoint") is None


# ---------------------------------------------------------------------------
# notification_type, permission denied, registrations
# ---------------------------------------------------------------------------


def _notify(state, captured_spans, payload):
    state.set("current_trace_id", "t" * 32)
    state.set("current_trace_span_id", "s" * 16)
    _handle_notification({"message": "m", **payload})
    span = _spans(captured_spans[-1])[0]
    return span["name"], _attrs(span)["notification.type"]


@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"notification_type": "permission_prompt"}, "permission_prompt"),
        ({"notification_type": "idle_prompt"}, "idle_prompt"),
        ({"notification_type": "elicitation_dialog", "type": "info"}, "elicitation_dialog"),
        ({"type": "success"}, "success"),
        ({}, "info"),
    ],
)
def test_notification_type_field(mock_resolve, captured_spans, state, payload, expected):
    name, kind = _notify(state, captured_spans, payload)
    assert kind == expected
    assert name == f"Notification: {expected}"


def test_permission_denied_records_reason(mock_resolve, captured_spans, state):
    state.set("current_trace_id", "t" * 32)
    state.set("current_trace_span_id", "s" * 16)
    _handle_permission_denied(
        {"tool_name": "Bash", "tool_input": {"command": "rm -rf /tmp/x"}, "reason": "[Irreversible Local Destruction]"}
    )
    assert _attrs(_spans(captured_spans[0])[0])["permission.denied_reason"] == "[Irreversible Local Destruction]"


@pytest.mark.parametrize(
    "event, hook_name",
    [
        ("UserPromptExpansion", "user-prompt-expansion"),
        ("PermissionDenied", "permission-denied"),
    ],
)
def test_hooks_json_registers_event(event, hook_name):
    hooks = json.loads(HOOKS_JSON.read_text(encoding="utf-8"))["hooks"]
    commands = [entry["command"] for matcher in hooks[event] for entry in matcher["hooks"]]
    assert any(command.endswith(f"arize-hook-{hook_name}") for command in commands)
    assert hook_name in EVENT_HOOKS["claude"]
