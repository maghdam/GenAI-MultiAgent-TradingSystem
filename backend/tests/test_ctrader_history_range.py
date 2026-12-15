"""One-window history probe: mocked transport only, no broker credentials."""
from datetime import datetime, timezone
import hashlib
import json
from types import SimpleNamespace

import pytest
from ctrader_open_api.messages.OpenApiMessages_pb2 import (
    ProtoOAGetTrendbarsReq, ProtoOAGetTrendbarsRes,
)
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import ProtoOATrendbarPeriod

from scripts import research_ctrader_history_range as probe

START = "2025-10-19T00:00:00Z"
END = "2025-10-20T00:00:00Z"
ACCOUNT = 123
SID = 456
NOW = datetime(2025, 12, 5, tzinfo=timezone.utc)


def window():
    return probe.validate_window("US30", START, END, ACCOUNT, now=NOW)


def response(*, has_more=False, symbol_id=True):
    # SDK 0.9.2 requires the legacy response timestamp; newer schemas may
    # make it optional. Use genuine protobuf messages for transport tests.
    result = ProtoOAGetTrendbarsRes(ctidTraderAccountId=ACCOUNT,
                                  period=ProtoOATrendbarPeriod.M5)
    if "timestamp" in result.DESCRIPTOR.fields_by_name:
        result.timestamp = int(window()[1].timestamp()*1000)-1
    if symbol_id:
        result.symbolId = SID
    if has_more is not None and "hasMore" in result.DESCRIPTOR.fields_by_name:
        result.hasMore = has_more
    start, _ = window()
    minute = int(start.timestamp() / 60)
    for offset in (10, 0):
        result.trendbar.add(utcTimestampInMinutes=minute+offset, low=4000000000,
                           deltaOpen=100000, deltaHigh=300000,
                           deltaClose=200000, volume=10)
    assert result.IsInitialized(), result.FindInitializationErrors()
    return result


class FakeClient:
    def __init__(self, result):
        self.result = result
        self.requests = []
        self.after = lambda: None
        self.fail = False

    def send(self, request, **kwargs):
        self.requests.append((request, kwargs))
        return self

    def addCallbacks(self, ok, err):
        if self.fail:
            err(None)
        else:
            ok(self.result)
        self.after()


def fake_ctd(result):
    client = FakeClient(result)
    return SimpleNamespace(
        client=client, CLIENT_HOST_TYPE="demo",
        is_demo_account_confirmed=lambda: True,
        get_active_account_id=lambda: ACCOUNT,
        get_active_host_type=lambda: "demo",
        is_account_switch_in_progress=lambda: False,
        is_symbol_metadata_ready=lambda: True,
        get_available_accounts=lambda: [
            {"account_id": ACCOUNT, "account_type": "demo", "is_live": False,
             "active": True, "broker_title": "Synthetic broker"}
        ],
        symbol_name_to_id={"US30": SID}, symbol_map={SID: "US30"},
        reactor=SimpleNamespace(running=True, callFromThread=lambda fn: fn()),
        Protobuf=SimpleNamespace(extract=lambda message: message),
    )


def test_one_exact_request_and_provenance():
    ctd = fake_ctd(response())
    start, end = window()
    result = probe._request_once(ctd, ACCOUNT, "US30", start, end)
    assert len(ctd.client.requests) == 1
    req, opts = ctd.client.requests[0]
    assert isinstance(req, ProtoOAGetTrendbarsReq)
    assert req.ctidTraderAccountId == ACCOUNT and req.symbolId == SID
    assert req.period == ProtoOATrendbarPeriod.M5
    assert req.fromTimestamp == int(start.timestamp()*1000)
    assert req.toTimestamp == int(end.timestamp()*1000)-1
    assert not req.HasField("count")
    assert opts["responseTimeoutInSeconds"] == 10
    assert result["account_type"] == "demo"
    assert result["provider_symbol_id"] == SID
    assert result["broker_title"] == "Synthetic broker"
    assert result["observed_bars"] == 2
    assert result["unobserved_nominal_slots"] == 286
    assert result["rows"][0] == [start.isoformat(), 40001.0, 40003.0, 40000.0, 40002.0, 10]
    assert result["rows"][1][0] > result["rows"][0][0]
    assert result["coverage_verified"] is False
    assert result["session_calendar_verified"] is False
    supports_flag = "hasMore" in ProtoOAGetTrendbarsRes.DESCRIPTOR.fields_by_name
    assert result["provider_has_more_supported"] is supports_flag
    assert result["provider_has_more"] is (False if supports_flag else None)
    canonical = json.dumps(result["rows"], separators=(",", ":")).encode()
    assert result["data_sha256"] == hashlib.sha256(canonical).hexdigest()


@pytest.mark.parametrize("changes,reason", [
    ({"symbol": "../US30"}, "invalid_symbol"),
    ({"account_id": 0}, "invalid_demo_account"),
    ({"start": "2025-10-19T00:01:00Z"}, "invalid_utc_m5_boundary"),
    ({"start": "2025-10-19T00:00:00"}, "invalid_utc_m5_boundary"),
    ({"start": "2025-10-19T00:00:00+01:00"}, "invalid_utc_m5_boundary"),
    ({"end": START}, "invalid_window_length"),
    ({"end": "2025-10-20T00:05:00Z"}, "invalid_window_length"),
    ({"start": "2025-12-06T00:00:00Z", "end": "2025-12-06T01:00:00Z"},
     "window_not_completed_or_out_of_protocol_range"),
])
def test_window_validation(changes, reason):
    args = dict(symbol="US30", start=START, end=END, account_id=ACCOUNT, now=NOW)
    with pytest.raises(probe.HistoryProbeError, match=reason):
        probe.validate_window(**{**args, **changes})


@pytest.mark.parametrize("change,reason", [
    ("live", "confirmed_demo_session_required"),
    ("wrong_account", "confirmed_demo_session_required"),
    ("directory", "confirmed_demo_directory_required"),
    ("unknown_symbol", "exact_symbol_metadata_required"),
    ("switching", "confirmed_demo_session_required"),
])
def test_preflight_denies_without_sending(change, reason):
    ctd = fake_ctd(response())
    if change == "live":
        ctd.get_active_host_type = lambda: "live"
    elif change == "wrong_account":
        ctd.get_active_account_id = lambda: ACCOUNT + 1
    elif change == "directory":
        ctd.get_available_accounts = lambda: []
    elif change == "unknown_symbol":
        ctd.symbol_name_to_id.clear()
    else:
        ctd.is_account_switch_in_progress = lambda: True
    with pytest.raises(probe.HistoryProbeError, match=reason):
        probe._request_once(ctd, ACCOUNT, "US30", *window())
    assert ctd.client.requests == []


@pytest.mark.parametrize("change,reason", [
    ("wrong_account", "provider_response_identity_mismatch"),
    ("wrong_symbol", "provider_response_identity_mismatch"),
    ("wrong_period", "provider_response_identity_mismatch"),
    ("truncated", "provider_response_truncated_or_oversized"),
    ("oversized", "provider_response_truncated_or_oversized"),
    ("uninitialized", "unexpected_provider_response"),
    ("out_of_range", "invalid_provider_bar_outside_window"),
    ("before_range", "invalid_provider_bar_outside_window"),
    ("off_grid", "invalid_provider_bar_off_grid"),
    ("duplicate", "invalid_provider_bar_duplicate"),
    ("invalid_high", "invalid_provider_bar_ohlc"),
    ("missing_low", "invalid_provider_bar_missing_fields"),
    ("missing_timestamp", "invalid_provider_bar_missing_fields"),
    ("wrong_response", "unexpected_provider_response"),
    ("error", "provider_request_failed"),
    ("session_change", "demo_session_changed"),
])
def test_response_denials_no_fallback(change, reason, monkeypatch):
    res = response()
    if change == "wrong_account":
        res.ctidTraderAccountId = ACCOUNT + 1
    elif change == "wrong_symbol":
        res.symbolId = SID + 1
    elif change == "wrong_period":
        res.period = ProtoOATrendbarPeriod.M1
    elif change == "truncated":
        if "hasMore" in res.DESCRIPTOR.fields_by_name:
            res.hasMore = True
        else:
            # Exercise the rejection path even on the legacy installed SDK.
            monkeypatch.setattr(probe, "_provider_has_more", lambda _: True)
    elif change == "oversized":
        for _ in range(287):
            res.trendbar.add().CopyFrom(res.trendbar[0])
    elif change == "uninitialized":
        res.ClearField("ctidTraderAccountId")
    elif change == "out_of_range":
        res.trendbar[0].utcTimestampInMinutes = int(window()[1].timestamp()/60)
    elif change == "before_range":
        res.trendbar[0].utcTimestampInMinutes = int(window()[0].timestamp()/60)-5
    elif change == "missing_low":
        res.trendbar[0].ClearField("low")
    elif change == "missing_timestamp":
        res.trendbar[0].ClearField("utcTimestampInMinutes")
    elif change == "off_grid":
        res.trendbar[0].utcTimestampInMinutes += 1
    elif change == "duplicate":
        res.trendbar[0].utcTimestampInMinutes = res.trendbar[1].utcTimestampInMinutes
    elif change == "invalid_high":
        res.trendbar[0].deltaHigh = 0
    elif change == "wrong_response":
        res = object()
    ctd = fake_ctd(res)
    if change == "error":
        ctd.client.fail = True
    elif change == "session_change":
        ctd.client.after = lambda: setattr(ctd, "get_active_account_id", lambda: ACCOUNT + 1)
        reason = "confirmed_demo_session_required"
    with pytest.raises(probe.HistoryProbeError, match=reason):
        probe._request_once(ctd, ACCOUNT, "US30", *window())
    assert len(ctd.client.requests) == 1


@pytest.mark.parametrize("supported,present,value,expected", [
    (False, False, False, None),
    (True, False, False, None),
    (True, True, False, False),
    (True, True, True, True),
])
def test_optional_provider_flag(supported, present, value, expected):
    def has_field(name):
        assert supported and name == "hasMore"
        return present

    msg = SimpleNamespace(
        DESCRIPTOR=SimpleNamespace(fields_by_name={"hasMore": object()} if supported else {}),
        HasField=has_field,
    )
    if supported:
        msg.hasMore = value
    assert probe._provider_has_more(msg) is expected


def test_full_count_response_spilling_before_window_is_rejected(receipt_dir, monkeypatch):
    # Reproduce the reported 288-bar response spanning a 25-hour range.
    # The missing hour is synthetic, not a claim about the provider session.
    res = response()
    res.ClearField("trendbar")
    minute = int(window()[0].timestamp()/60)
    for offset in range(-60, 1440, 5):
        if 60 <= offset < 120:
            continue
        res.trendbar.add(utcTimestampInMinutes=minute+offset, low=4000000000,
                         deltaOpen=100000, deltaHigh=300000,
                         deltaClose=200000, volume=10)
    assert len(res.trendbar) == 288
    ctd = fake_ctd(res)
    monkeypatch.setattr(probe, "_connect_demo", lambda *args: ctd)
    path = receipt_dir / "receipt.json"
    assert probe.main(["--symbol", "US30", "--start", START, "--end", END,
                       "--account-id", str(ACCOUNT), "--output", str(path),
                       "--fetch-demo-history"]) == 2
    assert len(ctd.client.requests) == 1
    assert not path.exists()
    assert not list(receipt_dir.iterdir())


def test_empty_response_not_calendar_evidence():
    res = response(has_more=None, symbol_id=False)
    res.ClearField("trendbar")
    result = probe._request_once(fake_ctd(res), ACCOUNT, "US30", *window())
    assert result["observed_bars"] == 0
    assert result["unobserved_nominal_slots"] == 288
    assert result["provider_has_more"] is None
    assert result["response_symbol_id_present"] is False
    assert result["coverage_verified"] is False


@pytest.fixture
def receipt_dir(tmp_path):
    # The suite's autouse isolated_v2_db fixture owns tmp_path/tradeagent.
    directory = tmp_path / "receipts"
    directory.mkdir()
    return directory


def test_cli_requires_opt_in_and_writes_only_new_receipt(receipt_dir, monkeypatch):
    calls = []
    ctd = fake_ctd(response())
    monkeypatch.setattr(probe, "_connect_demo", lambda *args: calls.append(args) or ctd)
    path = receipt_dir / "receipt.json"
    args = ["--symbol", "US30", "--start", START, "--end", END,
            "--account-id", str(ACCOUNT), "--output", str(path)]
    assert probe.main(args) == 2
    assert not calls and not path.exists()
    assert probe.main(args + ["--fetch-demo-history"]) == 0
    assert calls == [(ACCOUNT, "US30")]
    raw = path.read_bytes()
    assert json.loads(raw)["observed_bars"] == 2
    assert probe.main(args + ["--fetch-demo-history"]) == 2
    assert path.read_bytes() == raw
    assert len(calls) == 1
    assert list(receipt_dir.iterdir()) == [path]


def test_receipt_inside_repo_denied(monkeypatch, tmp_path):
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    with pytest.raises(probe.HistoryProbeError, match="receipt_requires_existing_directory_outside_repository"):
        probe._output_path(tmp_path / "receipt.json")


def test_publication_failure_leaves_no_partial_receipt(receipt_dir, monkeypatch):
    def fail(*args):
        raise OSError("hard links unavailable")
    monkeypatch.setattr(probe.os, "link", fail)
    with pytest.raises(OSError):
        probe._publish(receipt_dir / "receipt.json", {"rows": []})
    assert not list(receipt_dir.iterdir())


def m15_response():
    result = response()
    result.period = ProtoOATrendbarPeriod.M15
    result.trendbar[0].utcTimestampInMinutes = int(window()[0].timestamp()/60) + 15
    return result


def m15_client(result):
    ctd = fake_ctd(result)
    ctd.symbol_name_to_id = {"US500": SID}
    ctd.symbol_map = {SID: "US500"}
    return ctd


def test_m15_cli_requests_native_period_and_publishes_receipt(receipt_dir, monkeypatch):
    ctd = m15_client(m15_response())
    calls = []
    monkeypatch.setattr(probe, "_connect_demo", lambda *args: calls.append(args) or ctd)
    path = receipt_dir / "m15.json"
    args = ["--symbol", "US500", "--timeframe", "M15", "--start", START,
            "--end", END, "--account-id", str(ACCOUNT), "--output", str(path)]
    assert probe.main(args) == 2
    assert not calls and not path.exists()
    assert probe.main(args + ["--fetch-demo-history"]) == 0
    assert calls == [(ACCOUNT, "US500")]
    assert len(ctd.client.requests) == 1
    req, _ = ctd.client.requests[0]
    assert req.period == ProtoOATrendbarPeriod.M15
    assert req.fromTimestamp == int(window()[0].timestamp()*1000)
    assert req.toTimestamp == int(window()[1].timestamp()*1000)-1
    assert not req.HasField("count")
    data = json.loads(path.read_bytes())
    assert data["timeframe"] == "M15" and data["symbol"] == "US500"
    assert data["nominal_calendar_slots"] == 96
    assert data["observed_bars"] == 2 and data["unobserved_nominal_slots"] == 94
    assert data["coverage_verified"] is data["session_calendar_verified"] is False
    from scripts import research_provider_history_store as store
    raw = path.read_bytes()
    validated, _ = store.validate_receipt_bytes(raw, store.digest(raw), timeframe="M15")
    assert validated == data


@pytest.mark.parametrize("timeframe,start,end,reason", [
    ("M1", START, END, "unsupported_timeframe"),
    ("M15", "2025-10-19T00:05:00Z", END, "invalid_utc_m15_boundary"),
    ("M15", START, "2025-10-19T00:10:00Z", "invalid_utc_m15_boundary"),
    ("M15", START, "2025-10-20T00:15:00Z", "invalid_window_length"),
    ("M15", "2025-12-06T00:00:00Z", "2025-12-06T00:15:00Z",
     "window_not_completed_or_out_of_protocol_range"),
])
def test_selected_timeframe_window_validation(timeframe, start, end, reason):
    with pytest.raises(probe.HistoryProbeError, match=reason):
        probe.validate_window("US500", start, end, ACCOUNT, now=NOW, timeframe=timeframe)


@pytest.mark.parametrize("change,reason", [
    ("wrong_period", "provider_response_identity_mismatch"),
    ("off_grid", "invalid_provider_bar_off_grid"),
    ("outside_window", "invalid_provider_bar_outside_window"),
    ("oversized", "provider_response_truncated_or_oversized"),
])
def test_m15_response_denied_without_fallback(change, reason):
    res = m15_response()
    if change == "wrong_period":
        res.period = ProtoOATrendbarPeriod.M5
    elif change == "off_grid":
        res.trendbar[0].utcTimestampInMinutes += 5
    elif change == "outside_window":
        res.trendbar[0].utcTimestampInMinutes = int(window()[1].timestamp()/60)
    else:
        for _ in range(95):
            res.trendbar.add().CopyFrom(res.trendbar[0])
    ctd = m15_client(res)
    with pytest.raises(probe.HistoryProbeError, match=reason):
        probe._request_once(ctd, ACCOUNT, "US500", *window(), timeframe="M15")
    assert len(ctd.client.requests) == 1
