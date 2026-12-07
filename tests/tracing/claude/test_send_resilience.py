"""The Claude Code hooks treat a spooled span as sent, so a turn is never exported twice."""

import json
from unittest import mock

import core.common as common
from tracing.claude_code.hooks import handlers


def _span():
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "claude-code"}}]},
                "scopeSpans": [
                    {
                        "scope": {"name": "s"},
                        "spans": [
                            {
                                "name": "Turn 1",
                                "traceId": "a" * 32,
                                "spanId": "b" * 16,
                                "startTimeUnixNano": "1",
                                "endTimeUnixNano": "2",
                            }
                        ],
                    }
                ],
            }
        ]
    }


def test_hook_send_span_reports_spooled_as_sent_and_keeps_ids(monkeypatch):
    monkeypatch.setattr(
        common,
        "resolve_backend",
        lambda s: {"target": "phoenix", "endpoint": "http://p:1", "api_key": "", "project_name": "x"},
    )
    with mock.patch("core.common.urllib.request.urlopen", side_effect=OSError("tls reset")) as urlopen:
        # Callers do `if send_span(payload) is False: keep pending state`.
        assert handlers.send_span(_span()) is True
        assert handlers.send_span(_span()) is True  # circuit open: no network
    assert urlopen.call_count == 2  # first send + its fast retry, none for the second
    spooled = [json.loads(p.read_text())["span"] for p in common._spool_files()]
    assert len(spooled) == 2
    assert spooled[0]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["spanId"] == "b" * 16


def test_hook_send_span_http_error_still_reports_failure(monkeypatch):
    import io
    import urllib.error

    monkeypatch.setattr(
        common,
        "resolve_backend",
        lambda s: {"target": "phoenix", "endpoint": "http://p:1", "api_key": "", "project_name": "x"},
    )
    err = urllib.error.HTTPError("http://p:1/v1/traces", 500, "boom", {}, io.BytesIO(b""))
    with mock.patch("core.common.urllib.request.urlopen", side_effect=err):
        assert handlers.send_span(_span()) is False
    assert common._spool_files() == []
