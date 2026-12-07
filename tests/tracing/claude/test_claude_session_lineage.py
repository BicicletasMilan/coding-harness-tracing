"""Session lineage (``session.*``) detection, its SessionStart wiring and the root-span copies."""

import json
import stat
import textwrap
from pathlib import Path
from unittest import mock

import pytest

from core.common import StateManager
from tracing.claude_code.hooks import session_lineage
from tracing.claude_code.hooks.handlers import _handle_session_start, _handle_stop, _handle_stop_failure
from tracing.claude_code.hooks.session_lineage import detect_session_lineage, find_launcher, session_lineage_attributes
from tracing.claude_code.hooks.turn_origin import cross_session_origin_from

FIXTURE = Path(__file__).parent / "fixtures" / "main_tool_cycle.jsonl"
EXEC = "/home/u/.local/share/claude/versions/2.1.337"
OWN = "11111111-aaaa-bbbb-cccc-000000000001"
MOTHER = "22222222-aaaa-bbbb-cccc-000000000002"
OWN_SOCKET = "/run/user/1000/cc-socks/300.sock"
MOTHER_SOCKET = "/run/user/1000/cc-socks/100.sock"

HOOK_ENV = {
    "CLAUDE_CODE_MESSAGING_SOCKET": OWN_SOCKET,
    "CLAUDE_CODE_SESSION_ATTENDED": "0",
    "CLAUDE_CODE_EXECPATH": EXEC,
    "HC_TERMINAL_ID": "t4r",
}


class FakeProc:
    """A tiny process table: pid -> (comm, exe, ppid, initial environ or None)."""

    def __init__(self, table):
        self.table = table

    def readers(self):
        return {
            "read_comm": lambda pid: self.table[pid][0] if pid in self.table else None,
            "read_exe": lambda pid: self.table[pid][1] if pid in self.table else None,
            "read_ppid": lambda pid: self.table[pid][2] if pid in self.table else None,
            "read_environ": lambda pid: self.table[pid][3] if pid in self.table else None,
        }


def _top_level_table():
    return {
        500: ("python3", "/usr/bin/python3", 400, {}),
        400: ("sh", "/usr/bin/dash", 300, {}),
        300: ("claude", EXEC, 200, {"HC_TERMINAL_ID": "t4r"}),
        200: ("bash", "/usr/bin/bash", 1, {}),
    }


def _child_table():
    """claude -p (300) launched from the Bash (200) of another claude (100)."""
    return {
        500: ("python3", "/usr/bin/python3", 400, {}),
        400: ("sh", "/usr/bin/dash", 300, {}),
        300: (
            "claude",
            EXEC,
            200,
            {
                "CLAUDE_CODE_SESSION_ID": MOTHER,
                "CLAUDE_CODE_MESSAGING_SOCKET": MOTHER_SOCKET,
                "CLAUDE_CODE_CHILD_SESSION": "1",
                "HC_TERMINAL_ID": "t4r",
            },
        ),
        200: ("bash", "/usr/bin/bash", 100, {}),
        100: ("claude", EXEC, 50, {"HC_TERMINAL_ID": "t4r"}),
        50: ("bash", "/usr/bin/bash", 1, {}),
    }


def _multiplexer_table():
    """A claude in a tmux/herdr pane: the server, started from a session's Bash, kept that id."""
    table = _top_level_table()
    table[300] = (
        "claude",
        EXEC,
        200,
        {"CLAUDE_CODE_SESSION_ID": MOTHER, "CLAUDE_CODE_MESSAGING_SOCKET": MOTHER_SOCKET, "HC_TERMINAL_ID": "t4r"},
    )
    table[200] = ("bash", "/usr/bin/bash", 150, {})
    table[150] = ("tmux: server", "/usr/bin/tmux", 1, {"CLAUDE_CODE_SESSION_ID": MOTHER})
    return table


def _detect(table=None, hc=lambda terminal: {"parent": "t1x"}, environ=None, platform="linux"):
    proc = FakeProc(table if table is not None else _top_level_table())
    return detect_session_lineage(
        OWN,
        environ=HOOK_ENV if environ is None else environ,
        platform=platform,
        hc_get=hc,
        start_pid=500,
        **proc.readers(),
    )


# ---------------------------------------------------------------------------
# detect_session_lineage
# ---------------------------------------------------------------------------


def test_top_level_session():
    assert _detect() == {
        "session.messaging_socket": OWN_SOCKET,
        "session.attended": False,
        "session.hc_terminal": "t4r",
        "session.hc_parent_terminal": "t1x",
        "session.is_child": False,
    }


def test_claude_p_child_with_a_launcher():
    attrs = _detect(_child_table())
    assert attrs["session.is_child"] is True
    assert attrs["session.parent_id"] == MOTHER
    # The hook sees the child's OWN socket, never the launcher's initial one.
    assert attrs["session.messaging_socket"] == OWN_SOCKET
    assert attrs["session.messaging_socket"] != MOTHER_SOCKET


def test_child_does_not_take_the_launchers_terminal():
    """HC_TERMINAL_ID is inherited by a claude -p child: it would name the launcher's terminal."""
    hc = mock.Mock(return_value={"parent": "t1x"})
    attrs = _detect(_child_table(), hc=hc)
    assert attrs["session.is_child"] is True
    assert "session.hc_terminal" not in attrs
    assert "session.hc_parent_terminal" not in attrs
    hc.assert_not_called()


def _assert_inherited_not_child(attrs):
    assert attrs["session.is_child"] is False
    assert "session.parent_id" not in attrs
    assert attrs["session.inherited_session_id"] == MOTHER
    assert "session.hc_terminal" not in attrs and "session.hc_parent_terminal" not in attrs
    assert attrs["session.messaging_socket"] == OWN_SOCKET


def test_multiplexer_pane_claude_is_inherited_not_child():
    """A claude in a tmux pane carries the id (and the HC terminal) of the session that started
    the server, but no claude runs above it: not confirmed as a child, terminal omitted."""
    hc = mock.Mock(return_value={"parent": "t1x"})
    _assert_inherited_not_child(_detect(_multiplexer_table(), hc=hc))
    hc.assert_not_called()


def _detached_child_table():
    """claude -p started with setsid or ( ... &): its parent is init, the launcher is out of reach."""
    table = _child_table()
    table[300] = (*table[300][:2], 1, table[300][3])
    return table


def test_detached_claude_p_is_inherited_not_child():
    hc = mock.Mock(return_value={"parent": "t1x"})
    _assert_inherited_not_child(_detect(_detached_child_table(), hc=hc))
    hc.assert_not_called()


def test_clean_top_level_has_its_terminal_and_no_inherited_id():
    attrs = _detect(_top_level_table())
    assert attrs["session.hc_terminal"] == "t4r"
    assert attrs["session.hc_parent_terminal"] == "t1x"
    assert "session.inherited_session_id" not in attrs and "session.parent_id" not in attrs


def test_confirmed_child_has_no_inherited_session_id():
    attrs = _detect(_child_table())
    assert attrs["session.parent_id"] == MOTHER
    assert "session.inherited_session_id" not in attrs


def test_launcher_must_have_a_claude_above_within_the_hop_limit():
    table = _child_table()
    # Eleven shells between the child and the claude above it: past the limit of 10 hops it is not confirmed.
    chain = {200 + i: ("sh", "/bin/sh", 201 + i, {}) for i in range(0, 11)}
    chain[211] = ("claude", EXEC, 1, {})
    table[300] = (*table[300][:2], 200, table[300][3])
    table.update(chain)
    _assert_inherited_not_child(_detect(table))
    table[205] = ("claude", EXEC, 206, {})  # within the limit
    assert _detect(table)["session.is_child"] is True


def test_unreadable_proc_above_the_claude_is_not_confirmed():
    table = _child_table()
    del table[200]
    _assert_inherited_not_child(_detect(table))


def test_mother_found_by_a_version_named_binary_beside_execpath():
    table = _child_table()
    table[100] = ("node", "/home/u/.local/share/claude/versions/2.1.300", 50, {})
    assert _detect(table)["session.is_child"] is True


def test_binary_beside_a_launcher_execpath_is_not_a_claude():
    """With EXECPATH=/usr/bin/claude, bash in /usr/bin must not count as the claude above."""
    table = _child_table()
    env = {**HOOK_ENV, "CLAUDE_CODE_EXECPATH": "/usr/bin/claude"}
    table[100] = ("bash", "/usr/bin/bash", 50, {})
    _assert_inherited_not_child(_detect(table, environ=env))


def test_hook_socket_equal_to_the_initial_one_is_dropped():
    """If the hook environment still carries the launcher's socket, it is not this session's."""
    env = {**HOOK_ENV, "CLAUDE_CODE_MESSAGING_SOCKET": MOTHER_SOCKET}
    attrs = _detect(_child_table(), environ=env)
    assert attrs["session.is_child"] is True
    assert "session.messaging_socket" not in attrs


def test_launcher_equal_to_own_session_is_not_a_child():
    table = _child_table()
    table[300] = ("claude", EXEC, 200, {"CLAUDE_CODE_SESSION_ID": OWN})
    attrs = _detect(table)
    assert attrs["session.is_child"] is False
    assert "session.parent_id" not in attrs


def test_claude_found_by_exe_when_comm_differs():
    table = _child_table()
    table[300] = ("node", EXEC, 200, table[300][3])
    assert _detect(table)["session.parent_id"] == MOTHER


def test_other_binary_named_like_neither_is_skipped():
    table = _child_table()
    table[400] = ("claude-helper", "/usr/bin/other", 300, {"CLAUDE_CODE_SESSION_ID": "ignored"})
    assert _detect(table)["session.parent_id"] == MOTHER


def test_no_hc_on_path(monkeypatch):
    monkeypatch.setattr(session_lineage.shutil, "which", lambda name: None)
    proc = FakeProc(_top_level_table())
    attrs = detect_session_lineage(OWN, environ=HOOK_ENV, platform="linux", start_pid=500, **proc.readers())
    assert attrs["session.hc_terminal"] == "t4r"
    assert "session.hc_parent_terminal" not in attrs


def test_no_hc_terminal_does_not_call_hc():
    hc = mock.Mock()
    env = {k: v for k, v in HOOK_ENV.items() if k != "HC_TERMINAL_ID"}
    attrs = _detect(hc=hc, environ=env)
    hc.assert_not_called()
    assert "session.hc_terminal" not in attrs and "session.hc_parent_terminal" not in attrs


@pytest.mark.parametrize("answer", [None, {}, {"parent": None}, {"parent": 7}, {"parent": "t1 x;rm"}])
def test_hc_get_without_a_usable_parent(answer):
    attrs = _detect(hc=lambda terminal: answer)
    assert attrs["session.hc_terminal"] == "t4r"
    assert "session.hc_parent_terminal" not in attrs


def test_hc_get_raising_is_swallowed():
    def boom(terminal):
        raise RuntimeError("hc exploded")

    attrs = _detect(hc=boom)
    assert "session.hc_parent_terminal" not in attrs
    assert attrs["session.messaging_socket"] == OWN_SOCKET
    assert attrs["session.is_child"] is False


def _fake_hc(tmp_path, monkeypatch, body):
    script = tmp_path / "hc"
    script.write_text("#!/bin/sh\n" + textwrap.dedent(body))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(tmp_path))


def test_real_hc_get_parses_parent(tmp_path, monkeypatch):
    _fake_hc(tmp_path, monkeypatch, """echo '{"address":"t4r","parent":"t1x"}'""")
    assert session_lineage._hc_get("t4r") == {"address": "t4r", "parent": "t1x"}


def test_real_hc_get_that_hangs_is_cut_off(tmp_path, monkeypatch):
    _fake_hc(tmp_path, monkeypatch, "exec /bin/sleep 5\n")
    monkeypatch.setattr(session_lineage, "HC_TIMEOUT_S", 0.2)
    assert session_lineage._hc_get("t4r") is None


@pytest.mark.parametrize("body", ["exit 3", "echo not json", "echo '[1, 2]'"])
def test_real_hc_get_failures(tmp_path, monkeypatch, body):
    _fake_hc(tmp_path, monkeypatch, body)
    assert session_lineage._hc_get("t4r") is None


def test_unreadable_proc_omits_parent_fields():
    proc = FakeProc(_child_table())
    readers = proc.readers()
    readers["read_environ"] = lambda pid: None
    attrs = detect_session_lineage(
        OWN, environ=HOOK_ENV, platform="linux", hc_get=lambda t: None, start_pid=500, **readers
    )
    assert "session.is_child" not in attrs and "session.parent_id" not in attrs
    assert attrs["session.messaging_socket"] == OWN_SOCKET


def test_unreadable_comm_stops_the_walk():
    table = _child_table()
    del table[400]  # the walk loses 400's comm
    assert "session.is_child" not in _detect(table)


def test_hop_limit_without_a_claude():
    table = {pid: ("sh", "/bin/sh", pid - 1, {}) for pid in range(2, 60)}
    assert find_launcher(OWN, environ=HOOK_ENV, start_pid=58, **FakeProc(table).readers()) is None


def test_reader_raising_is_swallowed():
    def boom(pid):
        raise PermissionError("denied")

    attrs = detect_session_lineage(
        OWN, environ=HOOK_ENV, platform="linux", hc_get=lambda t: None, start_pid=500, read_comm=boom
    )
    assert "session.is_child" not in attrs
    assert attrs["session.hc_terminal"] == "t4r"


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_non_linux_skips_the_process_walk(platform):
    reader = mock.Mock()
    attrs = detect_session_lineage(
        OWN,
        environ=HOOK_ENV,
        platform=platform,
        hc_get=lambda t: None,
        start_pid=500,
        read_comm=reader,
        read_environ=reader,
    )
    reader.assert_not_called()
    assert "session.is_child" not in attrs and "session.parent_id" not in attrs
    assert attrs["session.messaging_socket"] == OWN_SOCKET


def test_empty_environment():
    assert _detect(environ={}) == {"session.is_child": False}


@pytest.mark.parametrize(
    "env, key",
    [
        ({"CLAUDE_CODE_MESSAGING_SOCKET": "relative/x.sock"}, "session.messaging_socket"),
        ({"CLAUDE_CODE_MESSAGING_SOCKET": "/run/x.txt"}, "session.messaging_socket"),
        ({"CLAUDE_CODE_SESSION_ATTENDED": "maybe"}, "session.attended"),
        ({"HC_TERMINAL_ID": "t4 r"}, "session.hc_terminal"),
    ],
)
def test_malformed_environment_values_are_dropped(env, key):
    assert key not in _detect(environ=env)


def test_attended_session():
    assert _detect(environ={"CLAUDE_CODE_SESSION_ATTENDED": "1"})["session.attended"] is True


# ---------------------------------------------------------------------------
# wiring: SessionStart and the three root-span paths
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ARIZE_LOG_PROMPTS", "true")
    monkeypatch.delenv("CLAUDE_CODE_ENTRYPOINT", raising=False)


@pytest.fixture
def state(tmp_path):
    sm = StateManager(state_dir=tmp_path, state_file=tmp_path / "state.json", lock_path=tmp_path / ".lock")
    sm.init_state()
    sm.set("session_id", OWN)
    sm.set("project_name", "p")
    sm.set("trace_count", "1")
    sm.set("user_id", "u")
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


def _root(captured):
    span = captured[0]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    return {a["key"]: next(iter(a["value"].values())) for a in span["attributes"]}


LINEAGE = {
    "session.messaging_socket": OWN_SOCKET,
    "session.attended": False,
    "session.hc_terminal": "t4r",
    "session.hc_parent_terminal": "t1x",
    "session.parent_id": MOTHER,
    "session.is_child": True,
}


def _open_turn(state, prompt="hola"):
    state.set("current_trace_id", "a" * 32)
    state.set("current_trace_span_id", "b" * 16)
    state.set("current_trace_start_time", "1767268800000")
    state.set("current_trace_prompt", prompt)
    state.set("trace_start_line", "0")
    state.set("session_lineage", json.dumps(LINEAGE))


def _stop_legacy():
    with mock.patch("tracing.claude_code.hooks.handlers.resolve_transcript_path", return_value=None):
        _handle_stop({"session_id": OWN})


def _stop_high_fidelity():
    with mock.patch("tracing.claude_code.hooks.handlers.resolve_transcript_path", return_value=FIXTURE):
        _handle_stop({"session_id": OWN, "transcript_path": str(FIXTURE)})


def _stop_failure():
    _handle_stop_failure({"session_id": OWN, "error": "rate_limit", "error_details": "x"})


@pytest.mark.parametrize(
    "stop", [_stop_legacy, _stop_high_fidelity, _stop_failure], ids=["legacy", "high_fidelity", "stop_failure"]
)
def test_root_span_carries_the_lineage(stop, mock_resolve, captured_spans, state):
    _open_turn(state)
    stop()
    root = _root(captured_spans)
    for key, value in LINEAGE.items():
        assert root[key] == value, key


@pytest.mark.parametrize(
    "stop", [_stop_legacy, _stop_high_fidelity, _stop_failure], ids=["legacy", "high_fidelity", "stop_failure"]
)
def test_root_span_without_lineage_has_no_session_lineage_keys(stop, mock_resolve, captured_spans, state):
    _open_turn(state)
    state.delete("session_lineage")
    stop()
    root = _root(captured_spans)
    assert not any(
        k.startswith(("session.messaging", "session.hc", "session.is_child", "session.parent")) for k in root
    )


@pytest.mark.parametrize("raw", ["not json", "[1]", ""])
def test_unreadable_cached_lineage_is_empty(state, raw):
    state.set("session_lineage", raw)
    assert session_lineage_attributes(state) == {}


def test_session_start_stores_the_lineage(mock_resolve, state):
    with mock.patch.object(session_lineage, "detect_session_lineage", return_value=LINEAGE) as detect:
        _handle_session_start({"session_id": OWN, "source": "startup"})
    detect.assert_called_once_with(OWN)
    assert session_lineage_attributes(state) == LINEAGE


def test_session_start_survives_a_detection_crash(mock_resolve, state):
    with mock.patch.object(session_lineage, "detect_session_lineage", side_effect=RuntimeError("boom")):
        _handle_session_start({"session_id": OWN, "source": "startup"})
    assert session_lineage_attributes(state) == {}


def test_session_start_recomputes_on_resume(mock_resolve, state):
    with mock.patch.object(session_lineage, "detect_session_lineage", return_value={"session.is_child": False}):
        _handle_session_start({"session_id": OWN, "source": "startup"})
    with mock.patch.object(session_lineage, "detect_session_lineage", return_value=LINEAGE):
        _handle_session_start({"session_id": OWN, "source": "resume"})
    assert session_lineage_attributes(state) == LINEAGE


def test_session_start_failure_drops_the_previous_lineage(mock_resolve, state):
    state.set("session_lineage", json.dumps(LINEAGE))
    with mock.patch.object(session_lineage, "detect_session_lineage", side_effect=RuntimeError("boom")):
        _handle_session_start({"session_id": OWN, "source": "resume"})
    assert state.get("session_lineage") is None


def test_session_start_prints_nothing(monkeypatch, mock_resolve, state, capsys):
    """Runs the real detection against injected doubles, never the machine's /proc or hc."""
    proc = FakeProc(_child_table())
    for name, reader in proc.readers().items():
        monkeypatch.setattr(session_lineage, "_" + name.replace("read_environ", "read_proc_environ"), reader)
    monkeypatch.setattr(session_lineage.os, "getpid", lambda: 500)
    monkeypatch.setattr(session_lineage, "_hc_get", mock.Mock(return_value={"parent": "t1x"}))
    for key, value in HOOK_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(session_lineage.sys, "platform", "linux")
    _handle_session_start({"session_id": OWN, "source": "startup"})
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    stored = session_lineage_attributes(state)
    assert stored["session.parent_id"] == MOTHER and stored["session.messaging_socket"] == OWN_SOCKET


# ---------------------------------------------------------------------------
# turn.origin_from
# ---------------------------------------------------------------------------


def _cross(sender):
    return f'<cross-session-message from="{sender}" from-name="odoo-project-10" from-mode="prompting">hola</cross-session-message>'


@pytest.mark.parametrize(
    "prompt, expected",
    [
        (_cross("uds:/run/user/1000/cc-socks/1227576.sock"), "/run/user/1000/cc-socks/1227576.sock"),
        (_cross("uds:relative/x.sock"), ""),
        (_cross("uds:/run/user/1000/cc-socks/../../etc/x.sock"), ""),
        (_cross("uds:/run/user/1000/x.sock; rm -rf /"), ""),
        (_cross("uds:/run/user/1000/cc-socks/x.txt"), ""),
        (_cross("uds:"), ""),
        (_cross("https://example.com/a.sock"), ""),
        (_cross("bridge:session_01abc"), ""),
        ('<cross-session-message from-name="solo">hola</cross-session-message>', ""),
        ("hola /run/user/1000/a.sock", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_cross_session_origin_from(prompt, expected):
    assert cross_session_origin_from(prompt) == expected


@pytest.mark.parametrize(
    "stop", [_stop_legacy, _stop_high_fidelity, _stop_failure], ids=["legacy", "high_fidelity", "stop_failure"]
)
def test_origin_from_on_a_cross_session_root_span(stop, mock_resolve, captured_spans, state):
    _open_turn(state, _cross("uds:/run/user/1000/cc-socks/1227576.sock"))
    stop()
    root = _root(captured_spans)
    assert root["turn.origin"] == "cross_session"
    assert root["turn.origin_from"] == "/run/user/1000/cc-socks/1227576.sock"
    assert root["turn.origin_detail"] == "odoo-project-10:prompting"


def test_invalid_origin_from_leaves_the_attribute_out(mock_resolve, captured_spans, state):
    _open_turn(state, _cross("uds:../evil"))
    _stop_legacy()
    root = _root(captured_spans)
    assert root["turn.origin"] == "cross_session"
    assert "turn.origin_from" not in root


def test_origin_from_only_for_cross_session_turns(mock_resolve, captured_spans, state):
    # A person pasting the tag text after other words is not a cross-session turn.
    _open_turn(state, "mira esto " + _cross("uds:/run/user/1000/cc-socks/1.sock"))
    _stop_legacy()
    assert "turn.origin_from" not in _root(captured_spans)
