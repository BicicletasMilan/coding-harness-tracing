"""Flow and stage declared by a workspace hook: the reader, its vocabulary, and its wiring into the root span."""

import json
import os
import time
from pathlib import Path
from unittest import mock

import pytest

from core.common import StateManager
from tracing.claude_code.hooks import turn_context as tc
from tracing.claude_code.hooks.handlers import (
    _handle_session_end,
    _handle_stop,
    _handle_stop_failure,
    _handle_user_prompt_submit,
)

FIXTURE = Path(__file__).parent / "fixtures" / "main_tool_cycle.jsonl"
SID = "test-session-123"
GOOD = {"harness.flujo": "asdd", "harness.etapa": "planificar", "harness.etapa_fuente": "lane:asdd-2-plan"}


@pytest.fixture(autouse=True)
def ctx_dir(tmp_path, monkeypatch):
    d = tmp_path / "turn-context"
    monkeypatch.setenv("ARIZE_TURN_CONTEXT_DIR", str(d))
    return d


def write_ctx(ctx_dir, attributes=None, *, session=SID, updated_ms=None, v=1, raw=None):
    ctx_dir.mkdir(parents=True, exist_ok=True)
    path = ctx_dir / f"{session}.json"
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
    else:
        body = {"v": v, "updated_ms": int(time.time() * 1000) if updated_ms is None else updated_ms}
        body["attributes"] = GOOD if attributes is None else attributes
        path.write_text(json.dumps(body), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------


class TestReader:
    def test_valid_file_passes(self, ctx_dir):
        write_ctx(ctx_dir)
        assert tc.turn_context_attrs(SID) == GOOD

    def test_missing_file(self):
        assert tc.turn_context_attrs(SID) == {}

    def test_missing_directory(self, ctx_dir):
        assert not ctx_dir.exists()
        assert tc.turn_context_attrs(SID) == {}

    def test_other_session_is_not_read(self, ctx_dir):
        write_ctx(ctx_dir, session="otra-sesion")
        assert tc.turn_context_attrs(SID) == {}
        assert tc.turn_context_attrs("otra-sesion") == GOOD

    def test_old_file_is_ignored(self, ctx_dir):
        now = 1_800_000_000_000
        write_ctx(ctx_dir, updated_ms=now - tc.MAX_AGE_MS - 1)
        assert tc.turn_context_attrs(SID, now_ms=now) == {}

    def test_file_just_inside_24h_passes(self, ctx_dir):
        now = 1_800_000_000_000
        write_ctx(ctx_dir, updated_ms=now - tc.MAX_AGE_MS)
        assert tc.turn_context_attrs(SID, now_ms=now) == GOOD

    def test_timestamp_far_in_the_future_is_ignored(self, ctx_dir):
        now = 1_800_000_000_000
        write_ctx(ctx_dir, updated_ms=now + 3_600_000)
        assert tc.turn_context_attrs(SID, now_ms=now) == {}

    @pytest.mark.parametrize(
        "raw",
        ["", "{", "not json", "[]", "null", '"x"', '{"v": 1}', '{"v": 1, "updated_ms": "x", "attributes": {}}'],
    )
    def test_broken_file_adds_nothing(self, ctx_dir, raw):
        write_ctx(ctx_dir, raw=raw)
        assert tc.turn_context_attrs(SID) == {}

    def test_binary_garbage_adds_nothing(self, ctx_dir):
        ctx_dir.mkdir(parents=True)
        (ctx_dir / f"{SID}.json").write_bytes(b"\xff\xfe\x00\x01")
        assert tc.turn_context_attrs(SID) == {}

    def test_huge_file_is_ignored(self, ctx_dir):
        write_ctx(ctx_dir, raw=" " * (tc.MAX_FILE_BYTES + 1))
        assert tc.turn_context_attrs(SID) == {}

    def test_unknown_version(self, ctx_dir):
        write_ctx(ctx_dir, v=2)
        assert tc.turn_context_attrs(SID) == {}

    def test_bool_timestamp_is_not_a_number(self, ctx_dir):
        write_ctx(ctx_dir, raw=json.dumps({"v": 1, "updated_ms": True, "attributes": GOOD}))
        assert tc.turn_context_attrs(SID) == {}

    @pytest.mark.parametrize(
        "attrs",
        [
            {"harness.etapa": "dormir"},  # outside the closed stage list
            {"harness.flujo": "waterfall"},  # outside the closed flow list
            {"harness.etapa_inicio": "x"},
            {"harness.etapa": "Planificar"},  # case matters
            {"harness.etapa": "planificar", "harness.flujo": "ftd", "harness.etapa_fuente": "a b"},  # space
            {"harness.etapa_fuente": "/home/miller/secreto"},  # a path is not vocabulary
            {"harness.etapa_fuente": "x" * 41},
            {"harness.etapa_fuente": ""},
            {"harness.etapa": 3},
            {"harness.etapa": None},
            {"harness.etapa": ["pr"]},
            {"turn.origin": "human"},  # not harness.*
            {"harnessx.etapa": "pr"},
            {"harness.Etapa": "pr"},
            {"harness." + "a" * 33: "pr"},
            {"harness.": "pr"},
            {"rutavity.perfil": "smart"},
            {},
            [],
            "harness.etapa=pr",
            None,
        ],
    )
    def test_outside_the_vocabulary_adds_nothing(self, ctx_dir, attrs):
        """One bad entry drops the whole file: a half-declared stage would mislead more than none."""
        write_ctx(ctx_dir, raw=json.dumps({"v": 1, "updated_ms": int(time.time() * 1000), "attributes": attrs}))
        assert tc.turn_context_attrs(SID) == {}

    def test_one_bad_entry_drops_the_valid_ones_too(self, ctx_dir):
        write_ctx(ctx_dir, attributes={**GOOD, "harness.etapa": "dormir"})
        assert tc.turn_context_attrs(SID) == {}

    def test_more_than_eight_keys(self, ctx_dir):
        write_ctx(ctx_dir, attributes={f"harness.k{c}": "x" for c in "abcdefghi"})
        assert tc.turn_context_attrs(SID) == {}
        write_ctx(ctx_dir, attributes={f"harness.k{c}": "x" for c in "abcdefgh"})
        assert len(tc.turn_context_attrs(SID)) == 8

    def test_unknown_harness_key_only_needs_to_match_the_pattern(self, ctx_dir):
        write_ctx(ctx_dir, attributes={**GOOD, "harness.cambio": "cambio-86941"})
        assert tc.turn_context_attrs(SID)["harness.cambio"] == "cambio-86941"

    @pytest.mark.parametrize("stage", sorted(tc.ETAPAS))
    @pytest.mark.parametrize("flow", sorted(tc.FLUJOS))
    def test_whole_vocabulary_passes(self, ctx_dir, flow, stage):
        write_ctx(ctx_dir, attributes={"harness.flujo": flow, "harness.etapa": stage})
        assert tc.turn_context_attrs(SID) == {"harness.flujo": flow, "harness.etapa": stage}

    @pytest.mark.parametrize("sid", ["../x", "a/b", "..", "", "a\x00b", ".oculto", "x" * 200, None, 7])
    def test_session_id_never_builds_an_arbitrary_path(self, ctx_dir, sid, tmp_path):
        write_ctx(ctx_dir, session="x")
        (tmp_path / "x.json").write_text(
            json.dumps({"v": 1, "updated_ms": int(time.time() * 1000), "attributes": GOOD})
        )
        assert tc.turn_context_attrs(sid) == {}
        tc.delete_turn_context(sid)
        assert (tmp_path / "x.json").exists()

    def test_never_raises(self, ctx_dir):
        write_ctx(ctx_dir)
        with mock.patch.object(tc, "_validated", side_effect=PermissionError("no")):
            assert tc.turn_context_attrs(SID) == {}


class TestRootAttrs:
    def test_etapa_inicio_only_when_the_turn_began_elsewhere(self, ctx_dir):
        write_ctx(ctx_dir)
        assert "harness.etapa_inicio" not in tc.root_attrs_for_turn(SID, "planificar")
        assert "harness.etapa_inicio" not in tc.root_attrs_for_turn(SID, "")
        assert tc.root_attrs_for_turn(SID, "abrir")["harness.etapa_inicio"] == "abrir"

    def test_a_start_stage_outside_the_vocabulary_is_dropped(self, ctx_dir):
        write_ctx(ctx_dir)
        assert "harness.etapa_inicio" not in tc.root_attrs_for_turn(SID, "dormir")

    def test_the_writers_etapa_inicio_is_not_trusted(self, ctx_dir):
        write_ctx(ctx_dir, attributes={**GOOD, "harness.etapa_inicio": "cerrar"})
        assert "harness.etapa_inicio" not in tc.root_attrs_for_turn(SID, "")

    def test_nothing_declared_nothing_added(self):
        assert tc.root_attrs_for_turn(SID, "abrir") == {}


class TestCleanup:
    def test_delete(self, ctx_dir):
        path = write_ctx(ctx_dir)
        other = write_ctx(ctx_dir, session="otra")
        tc.delete_turn_context(SID)
        assert not path.exists() and other.exists()
        tc.delete_turn_context(SID)  # already gone: no error

    def test_gc_removes_only_files_older_than_seven_days(self, ctx_dir):
        old, fresh, tmp = write_ctx(ctx_dir, session="vieja"), write_ctx(ctx_dir, session="nueva"), ctx_dir / "x.tmp"
        tmp.write_text("{")
        eight_days = time.time() - 8 * 86400
        for p in (old, tmp):
            os.utime(p, (eight_days, eight_days))
        tc.gc_turn_context_files()
        assert not old.exists() and not tmp.exists() and fresh.exists()

    def test_gc_without_directory(self):
        tc.gc_turn_context_files()


# ---------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def state(tmp_path):
    sm = StateManager(state_dir=tmp_path, state_file=tmp_path / "state.json", lock_path=tmp_path / ".lock")
    sm.init_state()
    sm.set("session_id", SID)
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


def _attrs(payload, index=0):
    span = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][index]
    return {a["key"]: next(iter(a["value"].values())) for a in span["attributes"]}


def _open_turn(state, prompt="hola"):
    state.set("current_trace_id", "a" * 32)
    state.set("current_trace_span_id", "b" * 16)
    state.set("current_trace_start_time", "1767268800000")
    state.set("current_trace_prompt", prompt)
    state.set("trace_start_line", "0")


def _stop_legacy():
    with mock.patch("tracing.claude_code.hooks.handlers.resolve_transcript_path", return_value=None):
        _handle_stop({"session_id": SID})


def _stop_high_fidelity():
    with mock.patch("tracing.claude_code.hooks.handlers.resolve_transcript_path", return_value=FIXTURE):
        _handle_stop({"session_id": SID, "transcript_path": str(FIXTURE)})


def _stop_failure():
    _handle_stop_failure({"session_id": SID, "error": "rate_limit", "error_details": "x"})


STOPS = [_stop_legacy, _stop_high_fidelity, _stop_failure]
STOP_IDS = ["legacy", "high_fidelity", "failure"]


@pytest.mark.parametrize("stop", STOPS, ids=STOP_IDS)
class TestRootSpan:
    def test_declared_context_lands_on_the_root_span(self, stop, ctx_dir, mock_resolve, captured_spans, state):
        write_ctx(ctx_dir)
        _open_turn(state)
        stop()
        root = _attrs(captured_spans[0])
        for key, value in GOOD.items():
            assert root[key] == value
        assert "harness.etapa_inicio" not in root

    @pytest.mark.parametrize(
        "make",
        [
            lambda d: None,  # no file
            lambda d: write_ctx(d, updated_ms=1),  # old
            lambda d: write_ctx(d, raw="{roto"),  # broken
            lambda d: write_ctx(d, attributes={"harness.etapa": "dormir"}),  # outside the vocabulary
            lambda d: write_ctx(d, session="otra-sesion"),  # another session
        ],
        ids=["absent", "old", "broken", "outside-vocabulary", "other-session"],
    )
    def test_nothing_usable_adds_nothing_and_still_sends(
        self, stop, make, ctx_dir, mock_resolve, captured_spans, state
    ):
        make(ctx_dir)
        _open_turn(state)
        stop()
        assert len(captured_spans) >= 1
        root = _attrs(captured_spans[0])
        assert not [k for k in root if k.startswith("harness.")]
        assert root["turn.origin"] == "human"

    def test_an_unreadable_context_never_breaks_the_send(self, stop, ctx_dir, mock_resolve, captured_spans, state):
        write_ctx(ctx_dir)
        _open_turn(state)
        with mock.patch.object(tc, "_validated", side_effect=RuntimeError("boom")):
            stop()
        assert len(captured_spans) >= 1
        assert not [k for k in _attrs(captured_spans[0]) if k.startswith("harness.")]

    def test_a_turn_that_changes_stage_carries_where_it_began(self, stop, ctx_dir, mock_resolve, captured_spans, state):
        write_ctx(ctx_dir, attributes={"harness.flujo": "ftd", "harness.etapa": "abrir"})
        _open_turn(state)
        state.set("turn_start_etapa", "abrir")
        write_ctx(ctx_dir, attributes={"harness.flujo": "ftd", "harness.etapa": "implementar"})
        stop()
        root = _attrs(captured_spans[0])
        assert root["harness.etapa"] == "implementar"
        assert root["harness.etapa_inicio"] == "abrir"

    def test_only_the_root_span_carries_it(self, stop, ctx_dir, mock_resolve, captured_spans, state):
        write_ctx(ctx_dir)
        _open_turn(state)
        stop()
        spans = captured_spans[0]["resourceSpans"][0]["scopeSpans"][0]["spans"]
        for index in range(1, len(spans)):
            assert not [k for k in _attrs(captured_spans[0], index) if k.startswith("harness.")]


def test_every_span_of_the_turn_carries_the_span_attributes_and_the_version(
    ctx_dir, monkeypatch, mock_resolve, captured_spans, state
):
    monkeypatch.setenv("ARIZE_SPAN_ATTRIBUTES", "rutavity.perfil=smart")
    write_ctx(ctx_dir)
    _open_turn(state)
    _stop_high_fidelity()
    spans = captured_spans[0]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) > 1
    for index in range(len(spans)):
        attrs = _attrs(captured_spans[0], index)
        assert attrs["rutavity.perfil"] == "smart"
        assert attrs["tracer.version"]


class TestTurnStart:
    def _submit(self, state, ctx_dir):
        with mock.patch("tracing.claude_code.hooks.handlers.ensure_session_initialized"):
            _handle_user_prompt_submit({"session_id": SID, "prompt": "sigue", "prompt_id": "p1"})

    def test_the_stage_at_the_start_is_remembered(self, ctx_dir, mock_resolve, state):
        write_ctx(ctx_dir, attributes={"harness.flujo": "sdd", "harness.etapa": "especificar"})
        self._submit(state, ctx_dir)
        assert state.get("turn_start_etapa") == "especificar"

    def test_no_declared_stage_clears_the_previous_one(self, ctx_dir, mock_resolve, state):
        state.set("turn_start_etapa", "cerrar")
        self._submit(state, ctx_dir)
        assert not state.get("turn_start_etapa")

    def test_end_to_end_across_two_turns(self, ctx_dir, mock_resolve, captured_spans, state):
        write_ctx(ctx_dir, attributes={"harness.flujo": "ftd", "harness.etapa": "abrir"})
        self._submit(state, ctx_dir)
        write_ctx(ctx_dir, attributes={"harness.flujo": "ftd", "harness.etapa": "implementar"})
        _stop_legacy()
        first = _attrs(captured_spans[0])
        assert (first["harness.etapa"], first["harness.etapa_inicio"]) == ("implementar", "abrir")
        self._submit(state, ctx_dir)
        _stop_legacy()
        second = _attrs(captured_spans[1])
        assert second["harness.etapa"] == "implementar"
        assert "harness.etapa_inicio" not in second


class TestSessionEnd:
    def test_the_file_goes_with_the_session(self, ctx_dir, mock_resolve, state):
        path = write_ctx(ctx_dir)
        other = write_ctx(ctx_dir, session="otra")
        _handle_session_end({"session_id": SID})
        assert not path.exists() and other.exists()
