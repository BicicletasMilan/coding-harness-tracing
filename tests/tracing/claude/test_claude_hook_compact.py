#!/usr/bin/env python3
"""Tests for PreCompact / PostCompact hook handlers."""

import re
from unittest import mock

import pytest

from core.common import StateManager
from tracing.claude_code.hooks.handlers import (
    _COMPACT_KEYS,
    _DEFERRED_STOP_KEY,
    _handle_post_compact,
    _handle_pre_compact,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _enable_logging(monkeypatch):
    """Opt in to all logging so assertions see raw content."""
    monkeypatch.setenv("ARIZE_LOG_PROMPTS", "true")
    monkeypatch.setenv("ARIZE_LOG_TOOL_DETAILS", "true")
    monkeypatch.setenv("ARIZE_LOG_TOOL_CONTENT", "true")


@pytest.fixture
def state(tmp_path):
    """Create a StateManager with a temp state file, pre-initialized."""
    sf = tmp_path / "state_test.json"
    lp = tmp_path / ".lock_test"
    sm = StateManager(state_dir=tmp_path, state_file=sf, lock_path=lp)
    sm.init_state()
    sm.set("session_id", "test-session-123")
    sm.set("project_name", "test-project")
    sm.set("trace_count", "0")
    sm.set("tool_count", "0")
    sm.set("user_id", "test-user")
    return sm


@pytest.fixture
def mock_resolve(state):
    """Mock resolve_session to return the test state fixture."""
    with mock.patch("tracing.claude_code.hooks.handlers.resolve_session", return_value=state) as m:
        yield m


@pytest.fixture
def captured_spans():
    """Mock send_span and collect all payloads sent."""
    sent = []
    with mock.patch("tracing.claude_code.hooks.handlers.send_span", side_effect=lambda s: sent.append(s)):
        yield sent


def _extract_span(captured_spans, idx=0):
    """Extract the inner span dict from the OTLP envelope."""
    return captured_spans[idx]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]


def _extract_attrs(span):
    """Flatten OTLP attributes to {key: value} with string/int extraction."""
    result = {}
    for a in span["attributes"]:
        v = a["value"]
        result[a["key"]] = v.get("stringValue", v.get("intValue"))
    return result


# ---------------------------------------------------------------------------
# PreCompact tests
# ---------------------------------------------------------------------------


class TestPreCompact:
    def test_pre_compact_records_start_time(self, mock_resolve, captured_spans, state):
        _handle_pre_compact({"trigger": "manual"})
        value = state.get("compact_start_time")
        assert value is not None
        assert value.isdigit()

    def test_pre_compact_records_trigger(self, mock_resolve, captured_spans, state):
        _handle_pre_compact({"trigger": "manual"})
        assert state.get("compact_trigger") == "manual"

    def test_pre_compact_emits_no_span(self, mock_resolve, captured_spans, state):
        _handle_pre_compact({"trigger": "auto"})
        assert len(captured_spans) == 0


# ---------------------------------------------------------------------------
# PostCompact tests
# ---------------------------------------------------------------------------


class TestPostCompact:
    def test_post_compact_emits_chain_span(self, mock_resolve, captured_spans, state):
        state.set("current_trace_id", "t" * 32)
        state.set("compact_start_time", "5000")
        state.set("compact_trigger", "manual")
        _handle_post_compact({})
        assert len(captured_spans) == 1
        span = _extract_span(captured_spans)
        attrs = _extract_attrs(span)
        assert attrs["openinference.span.kind"] == "CHAIN"
        assert attrs["compact.trigger"] == "manual"
        assert span["name"] == "Compact (manual)"

    def test_post_compact_uses_recorded_start_time(self, mock_resolve, captured_spans, state):
        state.set("current_trace_id", "t" * 32)
        state.set("compact_start_time", "5000")
        state.set("compact_trigger", "manual")
        _handle_post_compact({})
        span = _extract_span(captured_spans)
        assert span["startTimeUnixNano"] == "5000000000"

    def test_post_compact_attaches_to_current_turn(self, mock_resolve, captured_spans, state):
        state.set("current_trace_id", "t" * 32)
        state.set("compact_trace_id", "t" * 32)
        state.set("compact_parent_span_id", "s" * 16)
        state.set("compact_start_time", "5000")
        _handle_post_compact({})
        span = _extract_span(captured_spans)
        assert span["traceId"] == "t" * 32
        assert span["parentSpanId"] == "s" * 16

    def test_post_compact_without_active_turn_is_standalone(self, mock_resolve, captured_spans, state):
        """No current_trace_id: the span is a root span in a new trace, and pending state is cleaned up."""
        state.set("compact_start_time", "5000")
        state.set("compact_trigger", "auto")
        _handle_post_compact({})
        assert len(captured_spans) == 1
        span = _extract_span(captured_spans)
        assert not span.get("parentSpanId")
        assert re.fullmatch(r"[0-9a-f]{32}", span["traceId"])
        assert state.get("compact_start_time") is None
        assert state.get("compact_trigger") is None

    def test_post_compact_cleans_up_state(self, mock_resolve, captured_spans, state):
        state.set("current_trace_id", "t" * 32)
        state.set("compact_start_time", "5000")
        state.set("compact_trigger", "auto")
        _handle_post_compact({})
        assert state.get("compact_start_time") is None
        assert state.get("compact_trigger") is None

    def test_post_compact_no_session_id_returns_early(self, mock_resolve, captured_spans, state):
        state.delete("session_id")
        _handle_post_compact({})
        assert len(captured_spans) == 0

    def test_post_compact_falls_back_to_payload_trigger(self, mock_resolve, captured_spans, state):
        state.set("current_trace_id", "t" * 32)
        state.set("compact_start_time", "5000")
        _handle_post_compact({"trigger": "auto"})
        span = _extract_span(captured_spans)
        attrs = _extract_attrs(span)
        assert attrs["compact.trigger"] == "auto"


# ---------------------------------------------------------------------------
# Full PreCompact -> PostCompact flow (task 86695: events registered in hooks.json)
# ---------------------------------------------------------------------------

# Payloads as documented at https://code.claude.com/docs/en/hooks
_PRE = {
    "manual": {"hook_event_name": "PreCompact", "trigger": "manual", "custom_instructions": "keep the schema"},
    "auto": {"hook_event_name": "PreCompact", "trigger": "auto", "custom_instructions": None},
}
_POST = {
    "manual": {"hook_event_name": "PostCompact", "trigger": "manual", "compact_summary": "SECRET SUMMARY"},
    "auto": {"hook_event_name": "PostCompact", "trigger": "auto", "compact_summary": "SECRET SUMMARY"},
}


class TestCompactFlow:
    @pytest.mark.parametrize("trigger", ["manual", "auto"])
    def test_span_for_each_trigger(self, mock_resolve, captured_spans, state, trigger):
        state.set("current_trace_id", "t" * 32)
        state.set("current_trace_span_id", "s" * 16)
        _handle_pre_compact(_PRE[trigger])
        assert captured_spans == []
        _handle_post_compact(_POST[trigger])
        assert len(captured_spans) == 1
        span = _extract_span(captured_spans)
        attrs = _extract_attrs(span)
        assert span["name"] == f"Compact ({trigger})"
        # Only an automatic compaction belongs to the live turn.
        if trigger == "auto":
            assert span["traceId"] == "t" * 32
            assert span["parentSpanId"] == "s" * 16
        else:
            assert span["traceId"] != "t" * 32
            assert not span.get("parentSpanId")
        assert attrs.pop("tracer.version")  # every Claude span says which plugin emitted it
        assert attrs == {
            "session.id": "test-session-123",
            "openinference.span.kind": "CHAIN",
            "compact.trigger": trigger,
            "user.id": "test-user",
        }
        for key in _COMPACT_KEYS:
            assert state.get(key) is None

    @pytest.mark.parametrize("trigger", ["manual", "auto"])
    def test_summary_and_instructions_not_exported(self, mock_resolve, captured_spans, state, trigger):
        """compact_summary / custom_instructions carry conversation content: never in the span."""
        state.set("current_trace_id", "t" * 32)
        _handle_pre_compact(_PRE[trigger])
        _handle_post_compact(_POST[trigger])
        raw = repr(captured_spans)
        assert "SECRET SUMMARY" not in raw
        assert "keep the schema" not in raw

    @pytest.mark.parametrize("trigger", ["manual", "auto"])
    def test_no_open_turn_is_standalone(self, mock_resolve, captured_spans, state, trigger):
        _handle_pre_compact(_PRE[trigger])
        _handle_post_compact(_POST[trigger])
        assert len(captured_spans) == 1
        span = _extract_span(captured_spans)
        attrs = _extract_attrs(span)
        assert not span.get("parentSpanId")
        assert re.fullmatch(r"[0-9a-f]{32}", span["traceId"])
        assert attrs["session.id"] == "test-session-123"
        assert attrs["user.id"] == "test-user"
        assert attrs["compact.trigger"] == trigger
        for key in _COMPACT_KEYS:
            assert state.get(key) is None

    def test_auto_mid_turn_is_parented_to_turn(self, mock_resolve, captured_spans, state):
        state.set("current_trace_id", "t" * 32)
        state.set("current_trace_span_id", "s" * 16)
        _handle_pre_compact(_PRE["auto"])
        assert state.get("compact_trace_id") == "t" * 32
        assert state.get("compact_parent_span_id") == "s" * 16
        _handle_post_compact(_POST["auto"])
        span = _extract_span(captured_spans)
        assert span["traceId"] == "t" * 32
        assert span["parentSpanId"] == "s" * 16

    def test_manual_after_deferred_stop_is_standalone(self, mock_resolve, captured_spans, state):
        """A deferred Stop keeps current_trace_id of a finished turn: /compact must not join it."""
        state.set("current_trace_id", "t" * 32)
        state.set("current_trace_span_id", "s" * 16)
        state.set(_DEFERRED_STOP_KEY, "9999999999999")
        _handle_pre_compact(_PRE["manual"])
        assert state.get("compact_trace_id") is None
        _handle_post_compact(_POST["manual"])
        span = _extract_span(captured_spans)
        assert span["traceId"] != "t" * 32
        assert not span.get("parentSpanId")

    def test_auto_with_deferred_stop_is_standalone(self, mock_resolve, captured_spans, state):
        state.set("current_trace_id", "t" * 32)
        state.set("current_trace_span_id", "s" * 16)
        state.set(_DEFERRED_STOP_KEY, "9999999999999")
        _handle_pre_compact(_PRE["auto"])
        _handle_post_compact(_POST["auto"])
        span = _extract_span(captured_spans)
        assert span["traceId"] != "t" * 32
        assert not span.get("parentSpanId")

    def test_auto_with_stale_trace_is_standalone(self, mock_resolve, captured_spans, state):
        """The turn changed between PreCompact and PostCompact: do not parent under the new one."""
        state.set("current_trace_id", "a" * 32)
        state.set("current_trace_span_id", "s" * 16)
        _handle_pre_compact(_PRE["auto"])
        state.set("current_trace_id", "b" * 32)
        state.set("current_trace_span_id", "u" * 16)
        _handle_post_compact(_POST["auto"])
        span = _extract_span(captured_spans)
        assert span["traceId"] not in ("a" * 32, "b" * 32)
        assert not span.get("parentSpanId")

    def test_pre_compact_clears_stale_keys(self, mock_resolve, captured_spans, state):
        state.set("compact_trace_id", "z" * 32)
        state.set("compact_parent_span_id", "z" * 16)
        state.set("compact_trigger", "auto")
        state.set("compact_start_time", "1")
        _handle_pre_compact({"hook_event_name": "PreCompact", "trigger": "manual"})
        assert state.get("compact_trace_id") is None
        assert state.get("compact_parent_span_id") is None
        assert state.get("compact_trigger") == "manual"
        assert state.get("compact_start_time") != "1"

    def test_user_prompt_submit_clears_compact_keys(self, mock_resolve, captured_spans, state):
        from tracing.claude_code.hooks.handlers import _handle_user_prompt_submit

        for key in _COMPACT_KEYS:
            state.set(key, "x")
        with mock.patch("tracing.claude_code.hooks.handlers.ensure_session_initialized"):
            _handle_user_prompt_submit({"prompt": "hi", "prompt_id": "p1"})
        for key in _COMPACT_KEYS:
            assert state.get(key) is None

    @pytest.mark.parametrize("raw", ["weird", "AUTO", 5])
    def test_unknown_trigger_is_bounded(self, mock_resolve, captured_spans, state, raw):
        _handle_pre_compact({"trigger": raw})
        assert state.get("compact_trigger") == "unknown"
        _handle_post_compact({"trigger": raw})
        span = _extract_span(captured_spans)
        assert span["name"] == "Compact (unknown)"
        assert _extract_attrs(span)["compact.trigger"] == "unknown"

    def test_empty_payloads(self, mock_resolve, captured_spans, state):
        """Payloads without any field: the handlers neither raise nor invent a trigger."""
        state.set("current_trace_id", "t" * 32)
        _handle_pre_compact({})
        assert state.get("compact_trigger") is None
        _handle_post_compact({})
        assert len(captured_spans) == 1
        span = _extract_span(captured_spans)
        assert _extract_attrs(span)["compact.trigger"] == "unknown"
        assert span["name"] == "Compact (unknown)"

    def test_post_compact_without_pre_compact(self, mock_resolve, captured_spans, state):
        """PreCompact missed (e.g. venv bootstrapping): span still emitted, start = now."""
        state.set("current_trace_id", "t" * 32)
        _handle_post_compact(_POST["auto"])
        span = _extract_span(captured_spans)
        assert int(span["startTimeUnixNano"]) <= int(span["endTimeUnixNano"])


class TestCompactEntryPoints:
    """The entry points run as hooks: PreCompact stdout becomes compaction instructions."""

    def test_pre_compact_writes_nothing_to_stdout(self, mock_resolve, captured_spans, state, capsys, monkeypatch):
        import io

        from tracing.claude_code.hooks import handlers

        monkeypatch.setattr(handlers, "check_requirements", lambda: True)
        monkeypatch.setattr("sys.stdin", io.StringIO('{"trigger": "auto", "custom_instructions": null}'))
        handlers.pre_compact()
        assert capsys.readouterr().out == ""

    def test_post_compact_writes_nothing_to_stdout(self, mock_resolve, captured_spans, state, capsys, monkeypatch):
        import io

        from tracing.claude_code.hooks import handlers

        state.set("current_trace_id", "t" * 32)
        monkeypatch.setattr(handlers, "check_requirements", lambda: True)
        monkeypatch.setattr("sys.stdin", io.StringIO('{"trigger": "auto", "compact_summary": "x"}'))
        handlers.post_compact()
        assert capsys.readouterr().out == ""
        assert len(captured_spans) == 1

    def test_entry_points_swallow_errors(self, capsys, monkeypatch):
        """A failing handler must exit 0 with empty stdout: exit 2 would block compaction."""
        import io

        from tracing.claude_code.hooks import handlers

        monkeypatch.setattr(handlers, "check_requirements", lambda: True)
        monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
        with mock.patch.object(handlers, "_handle_pre_compact", side_effect=RuntimeError("boom")):
            handlers.pre_compact()
        out = capsys.readouterr()
        assert out.out == ""
        assert "boom" in out.err
