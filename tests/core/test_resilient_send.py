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
ROUTE = {"target": "phoenix", "url": URL, "project": "p", "space_id": ""}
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


def _names():
    return [
        json.loads(p.read_text())["span"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["name"] for p in _spool()
    ]


def _expire_circuit():
    """Move the open window into the past, as if the backoff had elapsed."""
    state = common._circuit_read(URL)
    common._circuit_write(URL, state._replace(open_until=time.time() - 1))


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
        assert common._circuit_read(URL) == common._Circuit()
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
        assert common._circuit_read(URL) == common._Circuit()
        assert _spool() == []

    def test_backoff_doubles_and_is_capped(self):
        assert [common._backoff_seconds(n) for n in (1, 2, 3, 4)] == [30, 60, 120, 240]
        assert common._backoff_seconds(5) == 480
        assert common._backoff_seconds(6) == 600
        assert common._backoff_seconds(50) == 600

    def test_probe_after_window_has_no_retry_and_short_timeout(self, urlopen, popen):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        failures_before = common._circuit_read(URL).failures
        _expire_circuit()
        urlopen.reset_mock()
        assert send_span(_span()) is True
        assert urlopen.call_count == 1  # half-open: no retry
        assert urlopen.call_args.kwargs["timeout"] == common._PROBE_TIMEOUT_S
        after = common._circuit_read(URL)
        assert after.failures == failures_before + 1
        assert after.open_until > time.time()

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
        state = common._circuit_read(URL)
        assert (state.failures, state.open_until) == (0, 0.0)
        assert common._circuit_open_for(URL) == 0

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
        entry = json.loads(content)
        assert entry["span"] == _span()
        assert entry["route"] == ROUTE
        assert "api_key" not in entry["route"]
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
        for n in ("n0", "n1", "n2"):
            assert common._spool_span(_span(n), ROUTE)
        size = _spool()[0].stat().st_size
        monkeypatch.setattr(common, "_SPOOL_MAX_BYTES", size * 2 + 10)
        assert common._spool_span(_span("n3"), ROUTE)
        assert _names() == ["n2", "n3"]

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
        monkeypatch.setattr(common, "_SPOOL_MAX_ENTRY_BYTES", 100)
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
            assert common._spool_span(_span(n), ROUTE)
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
        common._circuit_write(URL, common._Circuit(1, time.time() + 100, time.time()))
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
        common._spool_span(_span("pending"), ROUTE)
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
        common._spool_span(_span("pending"), ROUTE)
        urlopen.side_effect = _http_error(500)
        send_span(_span())
        popen.assert_not_called()

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="launch needs fcntl.flock")
    def test_no_second_flusher_while_one_runs(self, urlopen, popen):
        common._spool_span(_span("pending"), ROUTE)
        urlopen.return_value = _ok()
        held = common._try_flush_lock(common._flush_lock_path())
        try:
            send_span(_span())
        finally:
            held.close()
        popen.assert_not_called()

    def test_without_fcntl_nothing_is_spooled(self, urlopen, popen, monkeypatch):
        monkeypatch.setattr(common, "_LOCK_IMPL", "mkdir")
        urlopen.side_effect = OSError("down")
        # Nothing could flush the spool, so the caller keeps its re-export path.
        assert send_span(_span()) is False
        assert send_span(_span()) is False  # circuit open: no network, still not spooled
        assert urlopen.call_count == 2
        assert _spool() == []
        assert common.flush_spool() == 0
        popen.assert_not_called()

    def test_popen_failure_never_raises(self, urlopen, popen):
        common._spool_span(_span("pending"), ROUTE)
        popen.side_effect = OSError("no fork")
        urlopen.return_value = _ok()
        assert send_span(_span()) is True


def test_no_real_home_is_touched(tmp_path):
    # The autouse fixture points BASE_DIR at a temp dir.
    assert str(common._delivery_dir("spool")).startswith(str(tmp_path))
    assert Path.home() / ".arize" / "harness" / "spool" != common._delivery_dir("spool")


def _spool_with_route(name, route):
    assert common._spool_span(_span(name), route)
    time.sleep(0.002)


def _json_bodies(monkeypatch):
    """Make the Phoenix body the payload JSON, so a test can read the project off it."""
    monkeypatch.setattr(common, "otlp_json_to_protobuf", lambda payload: json.dumps(payload).encode())


def _project_of(request):
    payload = json.loads(request.data)
    attrs = payload["resourceSpans"][0]["resource"]["attributes"]
    return [a["value"]["stringValue"] for a in attrs if a["key"] == "openinference.project.name"][0]


@pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
class TestRouting:
    """Finding 1: a spooled span goes to the target, URL and project it was stored with."""

    def test_entry_stores_routing_without_credentials(self, urlopen, popen):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        entry = json.loads(_spool()[0].read_text())
        assert entry["route"] == ROUTE
        assert "sk-secret-key" not in _spool()[0].read_text()

    def test_flushed_to_the_stored_project_not_the_flushers(self, urlopen, monkeypatch):
        _json_bodies(monkeypatch)
        _spool_with_route("a", dict(ROUTE, project="repo-A"))
        # This flusher's env says project repo-B.
        monkeypatch.setattr(common, "resolve_backend", lambda span: dict(PHOENIX, project_name="repo-B"))
        urlopen.return_value = _ok()
        assert common.flush_spool() == 1
        assert _project_of(urlopen.call_args.args[0]) == "repo-A"
        assert _spool() == []

    def test_two_projects_each_land_in_their_own(self, urlopen, monkeypatch):
        _json_bodies(monkeypatch)
        _spool_with_route("a", dict(ROUTE, project="repo-A"))
        _spool_with_route("b", dict(ROUTE, project="repo-B"))
        urlopen.return_value = _ok()
        common.flush_spool()
        assert [_project_of(c.args[0]) for c in urlopen.call_args_list] == ["repo-A", "repo-B"]

    def test_entry_for_another_backend_is_skipped_and_kept(self, urlopen, monkeypatch):
        _json_bodies(monkeypatch)
        other = dict(ROUTE, url="http://elsewhere:6006/v1/traces", project="other")
        _spool_with_route("foreign", other)
        _spool_with_route("mine", ROUTE)
        urlopen.return_value = _ok()
        assert common.flush_spool() == 1  # `continue`, not `break`: the later matching entry still goes
        assert [c.args[0].full_url for c in urlopen.call_args_list] == [URL]
        assert _names() == ["foreign"]
        # A flusher whose env resolves to that backend (and carries its credential) delivers it.
        monkeypatch.setattr(
            common,
            "resolve_backend",
            lambda span: {
                "target": "phoenix",
                "endpoint": "http://elsewhere:6006",
                "api_key": "other-key",
                "project_name": "zzz",
            },
        )
        urlopen.reset_mock()
        assert common.flush_spool() == 1
        req = urlopen.call_args.args[0]
        assert req.full_url == "http://elsewhere:6006/v1/traces"
        assert req.get_header("Authorization") == "Bearer other-key"
        assert _project_of(req) == "other"  # stored project, not the env's
        assert _spool() == []

    def test_target_mismatch_is_skipped(self, urlopen):
        _spool_with_route("a", dict(ROUTE, target="arize", space_id="s"))
        urlopen.return_value = _ok()
        assert common.flush_spool() == 0
        urlopen.assert_not_called()
        assert len(_spool()) == 1

    def test_arize_entry_keeps_its_space_id(self, urlopen, monkeypatch):
        arize = {
            "target": "arize",
            "endpoint": "otlp.arize.com:443",
            "api_key": "ak",
            "space_id": "space-1",
            "project_name": "env-proj",
        }
        monkeypatch.setattr(common, "resolve_backend", lambda span: dict(arize))
        urlopen.side_effect = OSError("down")
        send_span(_span())
        urlopen.reset_mock()
        urlopen.side_effect = None
        urlopen.return_value = _ok()
        monkeypatch.setattr(common, "resolve_backend", lambda span: dict(arize, project_name="other-env"))
        _expire_circuit_for("https://otlp.arize.com:443/v1/traces")
        assert common.flush_spool() == 1
        req = urlopen.call_args.args[0]
        assert req.get_header("Space_id") == "space-1"
        assert "env-proj" in req.data.decode()

    def test_skipped_entries_do_not_use_the_file_budget(self, urlopen):
        for i in range(3):
            _spool_with_route(f"f{i}", dict(ROUTE, url="http://elsewhere:6006/v1/traces"))
        _spool_with_route("mine", ROUTE)
        urlopen.return_value = _ok()
        assert common.flush_spool(max_files=1) == 1

    def test_unroutable_head_does_not_block(self, urlopen, monkeypatch):
        _spool_with_route("a", ROUTE)
        monkeypatch.setattr(common, "resolve_backend", lambda span: {"target": "none", "project_name": ""})
        assert common.flush_spool() == 0
        urlopen.assert_not_called()
        assert len(_spool()) == 1  # kept, skipped with `continue`

    def test_entry_without_route_is_dropped(self, urlopen):
        directory = common._delivery_dir("spool")
        common._private_dir(directory)
        (directory / "00000000000000000001-1-aa.json").write_text(json.dumps({"v": 1, "span": _span()}))
        common.flush_spool()
        assert _spool() == []


def _expire_circuit_for(url):
    state = common._circuit_read(url)
    common._circuit_write(url, state._replace(open_until=time.time() - 1))


class TestLockSurvivesPrune:
    """Finding 2."""

    def test_prune_never_removes_the_lock_or_launch_marker(self, tmp_path):
        directory = common._delivery_dir("spool")
        common._private_dir(directory)
        lock, marker, tmp = directory / ".flush.lock", directory / ".last-launch", directory / ".x.1.tmp"
        old = time.time() - 10 * 24 * 3600
        for f in (lock, marker, tmp):
            f.write_text("")
            os.utime(f, (old, old))
        common._spool_prune(directory)
        assert lock.exists() and marker.exists()
        assert not tmp.exists()  # orphaned temp files are pruned

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="needs fcntl.flock")
    def test_a_spool_write_after_an_hour_does_not_let_two_flushers_run(self, urlopen, popen):
        held = common._try_flush_lock(common._flush_lock_path())
        old = time.time() - 7200
        os.utime(common._flush_lock_path(), (old, old))
        try:
            assert common._spool_span(_span(), ROUTE)  # prunes
            assert common._flush_lock_path().exists()
            assert common._try_flush_lock(common._flush_lock_path()) is None
        finally:
            held.close()


@pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
class TestPoisonAndLaunchLimit:
    """Finding 3."""

    def _poisoned_backend(self, urlopen, monkeypatch):
        _json_bodies(monkeypatch)

        def answer(req, timeout=None):
            if b"poison" in req.data:
                raise _http_error(500)
            return _ok()

        urlopen.side_effect = answer

    def test_poison_head_is_dropped_after_n_attempts_and_does_not_block(self, urlopen, monkeypatch, capsys):
        self._poisoned_backend(urlopen, monkeypatch)
        _spool_with_route("poison", ROUTE)
        _spool_with_route("good", ROUTE)
        assert common.flush_spool() == 1  # good goes out on the first run
        assert _names() == ["poison"]
        assert common._entry_attempts(_spool()[0]) == 1
        for expected in (2, 3, 4):
            common.flush_spool()
            assert common._entry_attempts(_spool()[0]) == expected
        assert common.flush_spool() == 1  # the 5th attempt drops it
        assert _spool() == []
        assert "dropping" in capsys.readouterr().err

    def test_attempt_counter_in_the_name_keeps_order(self):
        path = Path("/x/00000000000000000001-abcd1234-1-raa11bb.json")
        bumped = common._entry_with_attempts(path, 1)
        assert bumped.name == "00000000000000000001-abcd1234-1-raa11bb.a1.json"
        assert common._entry_attempts(bumped) == 1
        assert common._entry_with_attempts(bumped, 2).name == "00000000000000000001-abcd1234-1-raa11bb.a2.json"
        assert common._entry_attempts(path) == 0
        assert common._entry_digest(path) == "abcd1234"

    def test_launch_is_rate_limited_to_one_per_minute(self, urlopen, popen):
        common._spool_span(_span("pending"), ROUTE)
        urlopen.return_value = _ok()
        send_span(_span())
        send_span(_span())
        send_span(_span())
        assert popen.call_count == 1
        marker = common._launch_marker_path()
        old = time.time() - common._FLUSH_LAUNCH_INTERVAL_S - 1
        os.utime(marker, (old, old))
        send_span(_span())
        assert popen.call_count == 2


class TestGatewayErrors:
    """Finding 4."""

    @pytest.mark.parametrize("code", [502, 503, 504])
    def test_gateway_error_opens_the_circuit_and_spools(self, urlopen, popen, code):
        urlopen.side_effect = _http_error(code)
        assert send_span(_span()) is True
        assert urlopen.call_count == 1  # an HTTP answer is not retried
        assert common._circuit_open_for(URL) > 0
        assert len(_spool()) == 1
        urlopen.reset_mock()
        assert send_span(_span()) is True
        urlopen.assert_not_called()

    def test_slow_500_opens_the_circuit(self, urlopen, popen, monkeypatch):
        monkeypatch.setattr(common, "_FAST_FAILURE_S", 0.05)

        def slow(*a, **k):
            time.sleep(0.1)
            raise _http_error(500)

        urlopen.side_effect = slow
        assert send_span(_span()) is True
        assert common._circuit_open_for(URL) > 0

    def test_fast_500_does_not(self, urlopen, popen):
        urlopen.side_effect = _http_error(500)
        assert send_span(_span()) is False
        assert common._circuit_open_for(URL) == 0
        assert _spool() == []

    def test_flusher_stops_on_gateway_error_and_counts_an_attempt(self, urlopen):
        for n in ("a", "b"):
            common._spool_span(_span(n), ROUTE)
            time.sleep(0.002)
        urlopen.side_effect = _http_error(503)
        if common._LOCK_IMPL == "fcntl":
            assert common.flush_spool() == 0
            assert urlopen.call_count == 1
            assert [common._entry_attempts(p) for p in _spool()] == [1, 0]
            assert common._circuit_open_for(URL) > 0


class TestSpoolPruneFailure:
    """Finding 5."""

    def test_prune_failure_after_the_write_still_returns_true(self, monkeypatch):
        if common._LOCK_IMPL != "fcntl":
            pytest.skip("spooling needs fcntl")
        monkeypatch.setattr(common, "_spool_prune", mock.Mock(side_effect=OSError("boom")))
        assert common._spool_span(_span(), ROUTE) is True
        assert len(_spool()) == 1


class TestFlapping:
    """Finding 6."""

    def _flap(self, urlopen):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        _expire_circuit()
        urlopen.side_effect = None
        urlopen.return_value = _ok()
        send_span(_span())  # probe succeeds, circuit closes
        urlopen.reset_mock()

    def test_marker_survives_a_successful_probe_and_count_decays(self, urlopen, popen):
        urlopen.side_effect = OSError("down")
        send_span(_span())
        send_span(_span())
        _expire_circuit()
        urlopen.reset_mock()
        urlopen.side_effect = None
        urlopen.return_value = _ok()
        send_span(_span())
        state = common._circuit_read(URL)
        assert state.open_until == 0 and state.last_failure_at > 0
        assert state.failures == 0  # 1 failure, decayed by the success

    def test_send_soon_after_a_flap_uses_probe_timeout_and_no_retry(self, urlopen, popen):
        self._flap(urlopen)
        urlopen.return_value = _ok()
        send_span(_span())
        assert urlopen.call_args.kwargs["timeout"] == common._PROBE_TIMEOUT_S
        urlopen.reset_mock()
        urlopen.side_effect = OSError("down again")
        assert send_span(_span()) is True
        assert urlopen.call_count == 1  # a fast failure is not retried within the cap window
        assert common._circuit_read(URL).failures == 1

    def test_normal_timeout_again_after_the_cap_window(self, urlopen, popen):
        self._flap(urlopen)
        state = common._circuit_read(URL)
        common._circuit_write(URL, state._replace(last_failure_at=time.time() - common._BACKOFF_CAP_S - 5))
        urlopen.return_value = _ok()
        send_span(_span())
        assert urlopen.call_args.kwargs["timeout"] == 60.0
        assert not common._circuit_file(URL).exists()  # marker expired and cleaned up


class TestNoFlock:
    """Finding 7 (also covered in TestFlusherLaunch)."""

    def test_spool_span_refuses_without_flock(self, monkeypatch):
        monkeypatch.setattr(common, "_LOCK_IMPL", "mkdir")
        assert common._spool_span(_span(), ROUTE) is False
        assert _spool() == []


def _encode_fails_for(monkeypatch, bad_name):
    def encode(payload):
        name = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["name"]
        if name == bad_name:
            raise ValueError("Invalid Unix nanosecond timestamp")
        return name.encode()

    monkeypatch.setattr(common, "otlp_json_to_protobuf", encode)


class TestUnencodableSpan:
    """B1."""

    def test_open_circuit_does_not_spool_an_unencodable_span(self, urlopen, popen, monkeypatch):
        _encode_fails_for(monkeypatch, "bad")
        common._circuit_write(URL, common._Circuit(1, time.time() + 100, time.time()))
        assert send_span(_span("bad")) is False
        assert _spool() == []
        assert send_span(_span("good")) is True  # encodable spans still spool
        assert len(_spool()) == 1

    def test_closed_circuit_still_returns_false(self, urlopen, popen, monkeypatch):
        _encode_fails_for(monkeypatch, "bad")
        assert send_span(_span("bad")) is False
        urlopen.assert_not_called()

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    def test_flusher_drops_an_unencodable_entry_and_goes_on(self, urlopen, monkeypatch, capsys):
        _spool_with_route("bad", ROUTE)
        _spool_with_route("good", ROUTE)
        _encode_fails_for(monkeypatch, "bad")
        urlopen.return_value = _ok()
        assert common.flush_spool() == 1
        assert _spool() == []
        assert urlopen.call_count == 1
        assert "cannot encode" in capsys.readouterr().err


def _recent_failure():
    common._circuit_write(URL, common._Circuit(1, 0.0, time.time()))


class TestBigBodies:
    """B2 (a), (b), (c)."""

    def test_flusher_timeout_scales_with_body_size(self, urlopen):
        _recent_failure()
        urlopen.return_value = _ok()
        timeouts = []
        for size in (1000, 1_000_000, 500_000_000):
            common._post_otlp(URL, b"x" * size, {}, "Phoenix", scale_timeout=True)
            timeouts.append(urlopen.call_args.kwargs["timeout"])
        small, big, huge = timeouts
        assert small == common._PROBE_TIMEOUT_S
        assert common._PROBE_TIMEOUT_S < big < 60.0
        assert huge == 60.0  # never above the normal timeout

    def test_live_sends_keep_the_probe_cap_whatever_the_size(self, urlopen):
        _recent_failure()
        urlopen.return_value = _ok()
        for size in (1000, 5_000_000, 500_000_000):
            common._post_otlp(URL, b"x" * size, {}, "Phoenix")
            assert urlopen.call_args.kwargs["timeout"] == common._PROBE_TIMEOUT_S

    def test_send_span_of_a_huge_span_under_a_recent_failure_uses_the_cap(self, urlopen, popen, monkeypatch):
        monkeypatch.setattr(common, "otlp_json_to_protobuf", lambda payload: b"x" * 5_000_000)
        _recent_failure()
        urlopen.return_value = _ok()
        send_span(_span())
        assert urlopen.call_args.kwargs["timeout"] == common._PROBE_TIMEOUT_S

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    def test_flusher_passes_the_scale_flag(self, urlopen, monkeypatch):
        monkeypatch.setattr(common, "_SMALL_BODY_BYTES", 10)
        monkeypatch.setattr(common, "_BODY_BYTES_PER_S", 10)
        _recent_failure()
        _spool_with_route("big", ROUTE)
        urlopen.return_value = _ok()
        common.flush_spool()
        assert urlopen.call_args.kwargs["timeout"] > common._PROBE_TIMEOUT_S

    def test_closed_circuit_uses_the_normal_timeout(self, urlopen):
        urlopen.return_value = _ok()
        common._post_otlp(URL, b"x" * 1_000_000, {}, "Phoenix")
        assert urlopen.call_args.kwargs["timeout"] == 60.0

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    @pytest.mark.parametrize("failure", [OSError("slow link"), _http_error(504)])
    def test_flusher_counts_transport_and_gateway_failures_and_drops(self, urlopen, monkeypatch, capsys, failure):
        monkeypatch.setattr(common, "_SMALL_BODY_BYTES", 10)  # every entry is "big": the circuit stays out of it
        _spool_with_route("stuck", ROUTE)
        urlopen.side_effect = failure
        for expected in (1, 2, 3, 4):
            assert common.flush_spool() == 0
            assert common._entry_attempts(_spool()[0]) == expected
        assert common.flush_spool() == 1
        assert _spool() == []
        assert "failed attempts" in capsys.readouterr().err

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    def test_big_entry_failure_does_not_open_the_circuit(self, urlopen, monkeypatch):
        monkeypatch.setattr(common, "_SMALL_BODY_BYTES", 10)
        _spool_with_route("big", ROUTE)
        urlopen.side_effect = OSError("slow link")
        common.flush_spool()
        assert common._circuit_read(URL) == common._Circuit()
        assert urlopen.call_count == 2  # fast failure on a closed circuit: one retry, then stop
        assert common._entry_attempts(_spool()[0]) == 1

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    def test_small_entry_failure_opens_the_circuit(self, urlopen):
        _spool_with_route("small", ROUTE)
        urlopen.side_effect = OSError("down")
        common.flush_spool()
        assert common._circuit_open_for(URL) > 0
        # A bare transport error of a small entry is the network's fault: no attempt counted (S5).
        assert common._entry_attempts(_spool()[0]) == 0

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    def test_small_entry_http_answered_failures_count(self, urlopen):
        _spool_with_route("small", ROUTE)
        urlopen.side_effect = _http_error(503)
        common.flush_spool()
        assert common._circuit_open_for(URL) > 0
        assert common._entry_attempts(_spool()[0]) == 1

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    def test_network_blips_never_drop_a_small_entry(self, urlopen):
        _spool_with_route("small", ROUTE)
        urlopen.side_effect = OSError("blip")
        for _ in range(common._FLUSH_MAX_ATTEMPTS + 2):
            _expire_circuit()
            common.flush_spool()
        assert len(_spool()) == 1
        assert common._entry_attempts(_spool()[0]) == 0

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    def test_big_entry_transport_failure_goes_on_to_the_next_entry(self, urlopen, monkeypatch):
        _json_bodies(monkeypatch)
        monkeypatch.setattr(common, "_SMALL_BODY_BYTES", 10)

        def answer(req, timeout=None):
            if b"stuck" in req.data:
                raise OSError("slow link")
            return _ok()

        urlopen.side_effect = answer
        _spool_with_route("stuck", ROUTE)
        _spool_with_route("fine", ROUTE)
        assert common.flush_spool() == 1  # continue, not break
        assert _names() == ["stuck"]
        assert common._entry_attempts(_spool()[0]) == 1
        assert common._circuit_read(URL) == common._Circuit()

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
    def test_big_entry_failures_still_respect_the_time_budget(self, urlopen, monkeypatch):
        monkeypatch.setattr(common, "_SMALL_BODY_BYTES", 10)
        for n in "abc":
            _spool_with_route(n, ROUTE)
        urlopen.side_effect = OSError("slow link")
        common.flush_spool(max_seconds=0)
        assert urlopen.call_count == 0


class TestEntryNames:
    """S1."""

    @pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="spooling needs fcntl")
    def test_random_part_that_looks_like_a_counter_is_not_one(self, monkeypatch):
        monkeypatch.setattr(common.os, "urandom", lambda n: bytes.fromhex("a12345"))
        assert common._spool_span(_span(), ROUTE)
        (path,) = _spool()
        assert path.name.endswith("-ra12345.json")
        assert common._entry_attempts(path) == 0
        bumped = common._entry_with_attempts(path, 3)
        assert common._entry_attempts(bumped) == 3
        assert common._entry_with_attempts(bumped, 4).name.count(".a") == 1

    def test_names_sort_oldest_first_and_carry_the_digest(self):
        if common._LOCK_IMPL != "fcntl":
            pytest.skip("spooling needs fcntl")
        _spool_with_route("a", ROUTE)
        _spool_with_route("b", ROUTE)
        files = _spool()
        assert _names() == ["a", "b"]
        assert {common._entry_digest(p) for p in files} == {common._route_digest(ROUTE)}


@pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
class TestAuthErrors:
    """S2."""

    def test_three_401_in_a_row_stop_the_run_and_keep_the_entries(self, urlopen):
        for n in "abcd":
            _spool_with_route(n, ROUTE)
        urlopen.side_effect = _http_error(401)
        assert common.flush_spool() == 0
        assert urlopen.call_count == 3
        assert len(_spool()) == 4

    def test_a_single_403_is_kept_and_the_run_goes_on(self, urlopen):
        _spool_with_route("a", ROUTE)
        _spool_with_route("b", ROUTE)
        urlopen.side_effect = [_http_error(403), _ok()]
        assert common.flush_spool() == 1
        assert _names() == ["a"]

    def test_success_resets_the_streak(self, urlopen):
        for n in "abcde":
            _spool_with_route(n, ROUTE)
        urlopen.side_effect = [_http_error(401), _http_error(404), _ok(), _http_error(401), _http_error(401)]
        assert common.flush_spool() == 1
        assert urlopen.call_count == 5
        assert _names() == ["a", "b", "d", "e"]

    @pytest.mark.parametrize("code", [400, 413, 422])
    def test_other_4xx_drop_the_entry(self, urlopen, code):
        _spool_with_route("a", ROUTE)
        urlopen.side_effect = _http_error(code)
        assert common.flush_spool() == 1
        assert _spool() == []


@pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
class TestRouteDigest:
    """S3."""

    FOREIGN = dict(ROUTE, url="http://elsewhere:6006/v1/traces")

    def test_foreign_entries_are_skipped_without_being_read(self, urlopen):
        _spool_with_route("foreign", self.FOREIGN)
        _spool_with_route("mine", ROUTE)
        foreign = [p for p in _spool() if common._entry_digest(p) == common._route_digest(self.FOREIGN)][0]
        foreign.write_text("garbage")  # would be dropped as unreadable if it were opened
        urlopen.return_value = _ok()
        assert common.flush_spool(digests=frozenset({common._route_digest(ROUTE)})) == 1
        assert [p.name for p in _spool()] == [foreign.name]
        assert foreign.read_text() == "garbage"

    def test_foreign_only_spool_does_not_launch_a_flusher(self, urlopen, popen):
        _spool_with_route("foreign", self.FOREIGN)
        urlopen.return_value = _ok()
        assert send_span(_span()) is True
        popen.assert_not_called()
        assert not common._launch_marker_path().exists()

    def test_launch_tells_the_flusher_its_route(self, urlopen, popen):
        _spool_with_route("mine", ROUTE)
        urlopen.return_value = _ok()
        send_span(_span())
        env = popen.call_args.kwargs["env"]
        assert env[common._ROUTE_ENV] == common._route_digest(ROUTE)

    def test_flusher_main_only_considers_that_route(self, monkeypatch):
        flush = mock.Mock()
        monkeypatch.setattr(common, "flush_spool", flush)
        monkeypatch.setenv(common._ROUTE_ENV, "abc12345")
        common.flush_spool_main()
        flush.assert_called_once_with(digests=frozenset({"abc12345"}))

    def test_nonempty_checks_the_route(self):
        _spool_with_route("foreign", self.FOREIGN)
        assert common._spool_nonempty()
        assert not common._spool_nonempty(common._route_digest(ROUTE))
        assert common._spool_nonempty(common._route_digest(self.FOREIGN))


@pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="launch needs fcntl.flock")
def test_clock_set_back_allows_the_launch(urlopen, popen):
    _spool_with_route("pending", ROUTE)
    urlopen.return_value = _ok()
    send_span(_span())
    assert popen.call_count == 1
    marker = common._launch_marker_path()
    future = time.time() + 3600  # the clock was set back: the marker is "from the future"
    os.utime(marker, (future, future))
    send_span(_span())
    assert popen.call_count == 2


@pytest.mark.skipif(common._LOCK_IMPL != "fcntl", reason="flush needs fcntl.flock")
class TestAuthAttemptCap:
    """Nit 1."""

    def test_401_entries_are_dropped_after_the_higher_cap(self, urlopen, capsys):
        _spool_with_route("a", ROUTE)
        urlopen.side_effect = _http_error(401)
        for expected in range(1, common._FLUSH_MAX_AUTH_ATTEMPTS):
            assert common.flush_spool() == 0
            assert common._entry_attempts(_spool()[0]) == expected
        assert common.flush_spool() == 1
        assert _spool() == []
        assert "failed attempts" in capsys.readouterr().err

    def test_the_cap_is_higher_than_the_normal_one(self):
        assert common._FLUSH_MAX_AUTH_ATTEMPTS > common._FLUSH_MAX_ATTEMPTS


class TestPruneOldFormats:
    """Nit 3."""

    def test_prune_drops_names_not_in_the_current_format(self):
        directory = common._delivery_dir("spool")
        common._private_dir(directory)
        old = [
            "00000000000000000001-1-aa.json",  # first layout: no digest, no "r"
            "00000000000000000001-1-aa-a2.json",  # first layout with a counter
            "00000000000000000001-abcd1234-1-ra1b2c3-a2.json",  # an unreleased counter format
            "garbage.json",
        ]
        for name in old:
            (directory / name).write_text("{}")
        if common._LOCK_IMPL == "fcntl":
            assert common._spool_span(_span("keep"), ROUTE)  # prunes
        else:
            common._spool_prune(directory)
        assert not [p for p in directory.iterdir() if p.name in old]

    def test_prune_keeps_current_names_including_counters(self):
        if common._LOCK_IMPL != "fcntl":
            pytest.skip("spooling needs fcntl")
        assert common._spool_span(_span("a"), ROUTE)
        (path,) = _spool()
        bumped = path.rename(common._entry_with_attempts(path, 2))
        common._spool_prune(path.parent)
        assert bumped.exists()
