"""Circuit breaker, disk spool and background flusher of core.common.send_span."""

import io
import json
import os
import stat
import sys
import time
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

import core.common as common
from core.common import send_span

URL = "http://phoenix:6006/v1/traces"
PHOENIX = {"target": "phoenix", "endpoint": "http://phoenix:6006", "api_key": "sk-secret-key", "project_name": "p"}


def _span(name="Turn 1"):
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "claude-code"}}]},
                "scopeSpans": [
                    {
                        "scope": {"name": "t"},
                        "spans": [
                            {
                                "name": name,
                                "traceId": "a" * 32,
                                "spanId": "b" * 16,
                                "startTimeUnixNano": "1000000000",
                                "endTimeUnixNano": "2000000000",
                            }
                        ],
                    }
                ],
            }
        ]
    }


def _ok():
    resp = mock.MagicMock()
    resp.status = 200
    resp.__enter__ = mock.Mock(return_value=resp)
    resp.__exit__ = mock.Mock(return_value=False)
    return resp


def _http_error(code):
    return urllib.error.HTTPError(URL, code, "err", {}, io.BytesIO(b"nope"))


@pytest.fixture
def urlopen(monkeypatch):
    monkeypatch.delenv("ARIZE_DRY_RUN", raising=False)
    monkeypatch.delenv("ARIZE_SEND_TIMEOUT", raising=False)
    monkeypatch.setattr(common, "resolve_backend", lambda span: dict(PHOENIX))
    with mock.patch("core.common.urllib.request.urlopen") as m:
        yield m


@pytest.fixture
def popen(monkeypatch):
    with mock.patch("core.common.subprocess.Popen") as m:
        yield m


def _spool():
    return common._spool_files()


def _expire_circuit():
    """Move the open window into the past, as if the backoff had elapsed."""
    failures, _ = common._circuit_read(URL)
    common._circuit_write(URL, failures, time.time() - 1)


class TestCircuitBreaker:
    def test_transport_error_opens_the_circuit_and_spools(self, urlopen, popen):
        urlopen.side_effect = OSError("tls reset")
        # Fast failure on a closed circuit: retried once, then spooled.
        assert send_span(_span()) is True
        assert urlopen.call_count == 2
        assert common._circuit_open_for(URL) > 0
        assert len(_spool()) == 1

    def test_open_circuit_skips_the_network(self, urlopen, popen):
        urlopen.side_effect = OSError("tls reset")
        send_span(_span("one"))
        urlopen.reset_mock()
        assert send_span(_span("two")) is True
        assert send_span(_span("three")) is True
        urlopen.assert_not_called()
        assert len(_spool()) == 3

    def test_http_error_does_not_open_the_circuit(self, urlopen, popen):
        urlopen.side_effect = _http_error(500)
        assert send_span(_span()) is False
        assert common._circuit_open_for(URL) == 0
        assert common._circuit_read(URL) == (0, 0.0)
        assert _spool() == []
        assert urlopen.call_count == 1

    def test_slow_failure_is_not_retried(self, urlopen, popen, monkeypatch):
        monkeypatch.setattr(common, "_FAST_FAILURE_S", 0.05)

        def slow(*a, **k):
            time.sleep(0.1)
            raise TimeoutError("handshake reset")

        urlopen.side_effect = slow
        assert send_span(_span()) is True
        assert urlopen.call_count == 1
        assert common._circuit_open_for(URL) > 0

    def test_fast_failure_is_retried_once(self, urlopen, popen):
        urlopen.side_effect = [OSError("stale keep-alive"), _ok()]
        assert send_span(_span()) is True
        assert urlopen.call_count == 2
        assert common._circuit_read(URL) == (0, 0.0)
        assert _spool() == []

    def test_backoff_doubles_and_is_capped(self):
        assert [common._backoff_seconds(n) for n in (1, 2, 3, 4)] == [30, 60, 120, 240]
        assert common._backoff_seconds(5) == 480
        assert common._backoff_seconds(6) == 600
        assert common._backoff_seconds(50) == 600

    def test_probe_after_window_has_no_retry_and_short_timeout(self, urlopen, popen):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        failures_before, _ = common._circuit_read(URL)
        _expire_circuit()
        urlopen.reset_mock()
        assert send_span(_span()) is True
        assert urlopen.call_count == 1  # half-open: no retry
        assert urlopen.call_args.kwargs["timeout"] == common._PROBE_TIMEOUT_S
        failures_after, open_until = common._circuit_read(URL)
        assert failures_after == failures_before + 1
        assert open_until > time.time()

    def test_probe_lease_makes_concurrent_hooks_spool(self, urlopen, popen):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        _expire_circuit()
        seen = {}

        def probe(*a, **k):
            # While the probe runs, another hook sees an open circuit.
            seen["open_for"] = common._circuit_open_for(URL)
            return _ok()

        urlopen.side_effect = probe
        send_span(_span())
        assert seen["open_for"] > 0

    def test_success_after_probe_closes_the_circuit(self, urlopen, popen):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        _expire_circuit()
        urlopen.side_effect = None
        urlopen.return_value = _ok()
        assert send_span(_span()) is True
        assert common._circuit_read(URL) == (0, 0.0)

    def test_open_log_line_once_per_window(self, urlopen, popen, capsys):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        for _ in range(3):
            send_span(_span())
        err = capsys.readouterr().err
        assert err.count("unreachable") == 1
        assert "spooling for 30s" in err

    def test_state_file_failure_never_raises(self, urlopen, popen, monkeypatch):
        urlopen.side_effect = OSError("down")
        monkeypatch.setattr(common, "_atomic_write", mock.Mock(side_effect=OSError("disk full")))
        assert send_span(_span()) is False  # circuit not saved and spool not written: neither delivered nor queued

    def test_corrupt_state_file_means_closed(self, urlopen, popen):
        path = common._circuit_file(URL)
        path.parent.mkdir(parents=True)
        path.write_text("{not json")
        urlopen.return_value = _ok()
        assert send_span(_span()) is True
        assert urlopen.call_count == 1


class TestSpool:
    def test_spool_has_no_secrets_and_private_modes(self, urlopen, popen):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        (path,) = _spool()
        content = path.read_text()
        assert "sk-secret-key" not in content
        assert "Authorization" not in content
        assert json.loads(content)["span"] == _span()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]

    def test_file_cap_drops_oldest(self, urlopen, popen, monkeypatch):
        monkeypatch.setattr(common, "_SPOOL_MAX_FILES", 3)
        urlopen.side_effect = OSError("down")
        for i in range(5):
            send_span(_span(f"s{i}"))
        names = [
            json.loads(p.read_text())["span"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["name"] for p in _spool()
        ]
        assert names == ["s2", "s3", "s4"]

    def test_size_cap_drops_oldest(self, urlopen, popen, monkeypatch):
        urlopen.side_effect = OSError("down")
        send_span(_span("first"))
        size = _spool()[0].stat().st_size
        monkeypatch.setattr(common, "_SPOOL_MAX_BYTES", size * 2 + 10)
        for i in range(3):
            send_span(_span(f"x{i}"))
        assert 1 <= len(_spool()) <= 2

    def test_old_entries_are_pruned(self, urlopen, popen):
        urlopen.side_effect = OSError("down")
        send_span(_span("old"))
        (old,) = _spool()
        week_and_a_bit = time.time() - common._SPOOL_MAX_AGE_S - 60
        os.utime(old, (week_and_a_bit, week_and_a_bit))
        send_span(_span("new"))
        assert old not in _spool()
        assert len(_spool()) == 1

    def test_oversized_payload_is_not_spooled(self, urlopen, popen, monkeypatch):
        monkeypatch.setattr(common, "_SPOOL_MAX_BYTES", 100)
        urlopen.side_effect = OSError("down")
        assert send_span(_span()) is False
        assert _spool() == []

    def test_spool_failure_returns_false(self, urlopen, popen, monkeypatch):
        urlopen.side_effect = OSError("down")
        monkeypatch.setattr(common, "_private_dir", mock.Mock(side_effect=PermissionError("denied")))
        assert send_span(_span()) is False


@pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
class TestFlusher:
    def _fill(self, names):
        for n in names:
            assert common._spool_span(_span(n))
            time.sleep(0.002)

    def _sent_names(self, urlopen):
        return [call.args[0].data for call in urlopen.call_args_list]

    def test_flushes_oldest_first_and_deletes_on_2xx(self, urlopen):
        self._fill(["a", "b", "c"])
        urlopen.return_value = _ok()
        with mock.patch(
            "core.common.otlp_json_to_protobuf",
            side_effect=lambda p: p["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["name"].encode(),
        ):
            assert common.flush_spool() == 3
        assert self._sent_names(urlopen) == [b"a", b"b", b"c"]
        assert _spool() == []

    def test_resolves_credentials_at_flush_time(self, urlopen, monkeypatch):
        self._fill(["a"])
        monkeypatch.setattr(common, "resolve_backend", lambda span: dict(PHOENIX, api_key="rotated-key"))
        urlopen.return_value = _ok()
        common.flush_spool()
        assert urlopen.call_args.args[0].get_header("Authorization") == "Bearer rotated-key"

    def test_deletes_on_permanent_4xx(self, urlopen):
        self._fill(["a", "b"])
        urlopen.side_effect = [_http_error(400), _ok()]
        assert common.flush_spool() == 2
        assert _spool() == []

    def test_keeps_on_5xx(self, urlopen):
        self._fill(["a"])
        urlopen.side_effect = _http_error(503)
        assert common.flush_spool() == 0
        assert len(_spool()) == 1

    def test_5xx_does_not_block_later_files_until_limit(self, urlopen):
        self._fill(["bad", "good"])
        urlopen.side_effect = [_http_error(500), _ok()]
        assert common.flush_spool() == 1
        assert len(_spool()) == 1

    def test_keeps_429(self, urlopen):
        self._fill(["a", "b"])
        urlopen.side_effect = _http_error(429)
        assert common.flush_spool() == 0
        assert urlopen.call_count == 1
        assert len(_spool()) == 2

    def test_stops_at_first_transport_failure_and_opens_circuit(self, urlopen):
        self._fill(["a", "b", "c"])
        urlopen.side_effect = [_ok(), OSError("reset"), OSError("reset")]
        assert common.flush_spool() == 1
        assert urlopen.call_count == 3  # a, then b with its fast-failure retry; c never tried
        assert len(_spool()) == 2
        assert common._circuit_open_for(URL) > 0

    def test_open_circuit_stops_flush_without_network(self, urlopen):
        self._fill(["a"])
        common._circuit_write(URL, 1, time.time() + 100)
        assert common.flush_spool() == 0
        urlopen.assert_not_called()

    def test_respects_the_lock(self, urlopen):
        self._fill(["a"])
        held = common._try_flush_lock(common._flush_lock_path())
        assert held is not None
        try:
            urlopen.return_value = _ok()
            assert common.flush_spool() == 0
            urlopen.assert_not_called()
        finally:
            held.close()
        assert common.flush_spool() == 1

    def test_file_budget(self, urlopen):
        self._fill(["a", "b", "c"])
        urlopen.return_value = _ok()
        assert common.flush_spool(max_files=2) == 2
        assert len(_spool()) == 1

    def test_unreadable_entry_is_dropped(self, urlopen):
        directory = common._delivery_dir("spool")
        common._private_dir(directory)
        (directory / "00000000000000000001-1-aa.json").write_text("garbage")
        urlopen.return_value = _ok()
        common.flush_spool()
        assert _spool() == []

    def test_flush_spool_main_never_raises(self, monkeypatch):
        monkeypatch.setattr(common, "flush_spool", mock.Mock(side_effect=RuntimeError("boom")))
        common.flush_spool_main()


class TestFlusherLaunch:
    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="launch needs fcntl.flock")
    def test_success_with_spool_launches_detached_flusher(self, urlopen, popen):
        common._spool_span(_span("pending"))
        urlopen.return_value = _ok()
        assert send_span(_span()) is True
        popen.assert_called_once()
        args, kwargs = popen.call_args
        assert args[0][0] == sys.executable
        assert "flush_spool_main" in args[0][2]
        assert kwargs["start_new_session"] is True
        assert kwargs["stdin"] == kwargs["stdout"] == kwargs["stderr"] == common.subprocess.DEVNULL

    def test_success_with_empty_spool_does_not_launch(self, urlopen, popen):
        urlopen.return_value = _ok()
        assert send_span(_span()) is True
        popen.assert_not_called()

    def test_http_error_does_not_launch(self, urlopen, popen):
        common._spool_span(_span("pending"))
        urlopen.side_effect = _http_error(500)
        send_span(_span())
        popen.assert_not_called()

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="launch needs fcntl.flock")
    def test_no_second_flusher_while_one_runs(self, urlopen, popen):
        common._spool_span(_span("pending"))
        urlopen.return_value = _ok()
        held = common._try_flush_lock(common._flush_lock_path())
        try:
            send_span(_span())
        finally:
            held.close()
        popen.assert_not_called()

    def test_without_fcntl_flush_is_skipped(self, urlopen, popen, monkeypatch):
        monkeypatch.setattr(common, "_LOCK_IMPL", "mkdir")
        common._spool_span(_span("pending"))
        urlopen.return_value = _ok()
        assert send_span(_span()) is True
        popen.assert_not_called()
        assert common.flush_spool() == 0
        assert len(_spool()) == 1

    def test_popen_failure_never_raises(self, urlopen, popen):
        common._spool_span(_span("pending"))
        popen.side_effect = OSError("no fork")
        urlopen.return_value = _ok()
        assert send_span(_span()) is True


def test_no_real_home_is_touched(tmp_path):
    # The autouse fixture points BASE_DIR at a temp dir.
    assert str(common._delivery_dir("spool")).startswith(str(tmp_path))
    assert Path.home() / ".arize" / "harness" / "spool" != common._delivery_dir("spool")
