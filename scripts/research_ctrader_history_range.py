"""Operator-only, one-window cTrader Demo historical research acquisition.

No backend app/engine, runtime cache, MCP registration or trading calls.
Receipt contains account identity and raw market observations: keep local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

UTC = timezone.utc
ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tradeagent.ctrader_history_probe.v1"
STEP = timedelta(minutes=5)
TIMEFRAME_MINUTES = {"M5": 5, "M15": 15}
MAX_WINDOW = timedelta(days=1)


class HistoryProbeError(ValueError):
    """Fixed error code; no credentials or upstream exception dumps."""


def _step(timeframe):
    if type(timeframe) is not str or timeframe not in TIMEFRAME_MINUTES:
        raise HistoryProbeError("unsupported_timeframe")
    return timedelta(minutes=TIMEFRAME_MINUTES[timeframe])


def _utc_boundary(value, *, timeframe="M5"):
    _step(timeframe)
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if (stamp.utcoffset() != timedelta(0) or stamp.second or stamp.microsecond
            or stamp.minute % TIMEFRAME_MINUTES[timeframe] or stamp.year < 1970):
            raise ValueError()
        return stamp.astimezone(UTC)
    except (AttributeError, TypeError, ValueError):
        raise HistoryProbeError(f"invalid_utc_{timeframe.lower()}_boundary") from None


def validate_window(symbol, start, end, account_id, *, now=None, timeframe="M5"):
    step = _step(timeframe)
    if type(symbol) is not str or not re.fullmatch(r"[A-Z0-9._-]{2,32}", symbol):
        raise HistoryProbeError("invalid_symbol")
    if type(account_id) is not int or not 0 < account_id <= 2**63 - 1:
        raise HistoryProbeError("invalid_demo_account")
    start, end = (_utc_boundary(start, timeframe=timeframe),
                  _utc_boundary(end, timeframe=timeframe))
    if not step <= end - start <= MAX_WINDOW:
        raise HistoryProbeError("invalid_window_length")
    if end > (now or datetime.now(UTC)) or int(end.timestamp()*1000) > 2147483646000:
        raise HistoryProbeError("window_not_completed_or_out_of_protocol_range")
    return start, end


def _demo_identity(ctd, account_id, symbol):
    if (not ctd.is_demo_account_confirmed() or ctd.get_active_account_id() != account_id
        or ctd.get_active_host_type() != "demo" or ctd.CLIENT_HOST_TYPE != "demo"
        or ctd.is_account_switch_in_progress() or not ctd.is_symbol_metadata_ready()):
        raise HistoryProbeError("confirmed_demo_session_required")
    matches = [row for row in ctd.get_available_accounts()
               if row.get("account_id") == account_id and row.get("account_type") == "demo"
               and row.get("is_live") is False and row.get("active") is True]
    if len(matches) != 1:
        raise HistoryProbeError("confirmed_demo_directory_required")
    sid = ctd.symbol_name_to_id.get(symbol)
    if type(sid) is not int or sid <= 0 or str(ctd.symbol_map.get(sid, "")).upper() != symbol:
        raise HistoryProbeError("exact_symbol_metadata_required")
    return ctd.client, sid, matches[0].get("broker_title")


def _provider_has_more(response):
    # The pinned SDK 0.9.2 predates this optional response field.
    # Unknown is not false and does not establish complete coverage.
    if "hasMore" not in response.DESCRIPTOR.fields_by_name:
        return None
    return response.hasMore if response.HasField("hasMore") else None


def _request_once(ctd, account_id, symbol, start, end, *, expected_identity=None, timeframe="M5"):
    step = _step(timeframe)
    # Direct callers receive the same bounded-window checks as the CLI.
    start, end = validate_window(symbol, start.isoformat(), end.isoformat(),
                                 account_id, timeframe=timeframe)
    from ctrader_open_api.messages.OpenApiMessages_pb2 import (
        ProtoOAGetTrendbarsReq, ProtoOAGetTrendbarsRes,
    )
    from ctrader_open_api.messages.OpenApiModelMessages_pb2 import ProtoOATrendbarPeriod

    client, sid, broker_title = _demo_identity(ctd, account_id, symbol)
    if expected_identity is not None and (client, sid, broker_title) != expected_identity:
        raise HistoryProbeError("demo_session_changed")
    if not getattr(ctd.reactor, "running", False):
        raise HistoryProbeError("demo_reactor_not_running")
    count = (end - start) // step
    request = ProtoOAGetTrendbarsReq(
        ctidTraderAccountId=account_id, symbolId=sid, period=ProtoOATrendbarPeriod.Value(timeframe),
        fromTimestamp=int(start.timestamp()*1000), toTimestamp=int(end.timestamp()*1000)-1,
        # Range-only request: count asks for bars backward from toTimestamp
        # and field evidence showed it can extend before fromTimestamp.
        # Keep the nominal slot count as a local response limit instead.
    )
    event = threading.Event()
    box = {}

    def succeeded(message):
        try:
            box["response"] = ctd.Protobuf.extract(message)
        except Exception:
            box["error"] = "provider_response_decode_failed"
        finally:
            event.set()

    def failed(_):
        box["error"] = "provider_request_failed"
        event.set()

    def send():
        if event.is_set():
            return
        try:
            if _demo_identity(ctd, account_id, symbol) != (client, sid, broker_title):
                raise HistoryProbeError("demo_session_changed")
            client.send(request, responseTimeoutInSeconds=10).addCallbacks(succeeded, failed)
        except HistoryProbeError as exc:
            box["error"] = str(exc)
            event.set()
        except Exception:
            failed(None)

    ctd.reactor.callFromThread(send)
    if not event.wait(12):
        event.set()
        raise HistoryProbeError("provider_request_timeout")
    if "error" in box:
        raise HistoryProbeError(box["error"])
    if _demo_identity(ctd, account_id, symbol) != (client, sid, broker_title):
        raise HistoryProbeError("demo_session_changed")
    response = box.get("response")
    if not isinstance(response, ProtoOAGetTrendbarsRes) or not response.IsInitialized():
        raise HistoryProbeError("unexpected_provider_response")
    if (response.ctidTraderAccountId != account_id or response.period != request.period
        or (response.HasField("symbolId") and response.symbolId != sid)):
        raise HistoryProbeError("provider_response_identity_mismatch")
    has_more = _provider_has_more(response)
    if has_more is True or len(response.trendbar) > count:
        raise HistoryProbeError("provider_response_truncated_or_oversized")
    rows = []
    seen = set()
    for bar in response.trendbar:
        if not bar.HasField("utcTimestampInMinutes") or not bar.HasField("low"):
            raise HistoryProbeError("invalid_provider_bar_missing_fields")
        stamp = datetime.fromtimestamp(bar.utcTimestampInMinutes * 60, UTC)
        opening, high, low, close = (
            (bar.low + bar.deltaOpen)/100_000, (bar.low + bar.deltaHigh)/100_000,
            bar.low/100_000, (bar.low + bar.deltaClose)/100_000,
        )
        if not start <= stamp < end:
            raise HistoryProbeError("invalid_provider_bar_outside_window")
        if (stamp - start) % step != timedelta(0):
            raise HistoryProbeError("invalid_provider_bar_off_grid")
        if stamp in seen:
            raise HistoryProbeError("invalid_provider_bar_duplicate")
        if not 0 < low <= min(opening, close) <= max(opening, close) <= high:
            raise HistoryProbeError("invalid_provider_bar_ohlc")
        if bar.volume < 0:
            raise HistoryProbeError("invalid_provider_bar_volume")
        seen.add(stamp)
        rows.append([stamp.isoformat(), opening, high, low, close, bar.volume])
    rows.sort(key=lambda row: row[0])
    canonical = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    return {
        "schema": SCHEMA, "provider": "ctrader_open_api", "account_type": "demo",
        "account_id": account_id, "broker_title": broker_title,
        "symbol": symbol, "provider_symbol_id": sid, "timeframe": timeframe,
        "response_symbol_id_present": response.HasField("symbolId"),
        "provider_has_more_supported": "hasMore" in response.DESCRIPTOR.fields_by_name,
        "requested_start_utc": start.isoformat(), "requested_end_exclusive_utc": end.isoformat(),
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "nominal_calendar_slots": count, "observed_bars": len(rows),
        "unobserved_nominal_slots": count - len(rows), "provider_has_more": has_more,
        "first_bar_utc": rows[0][0] if rows else None, "last_bar_utc": rows[-1][0] if rows else None,
        "data_sha256": hashlib.sha256(canonical).hexdigest(), "rows": rows,
        "coverage_verified": False, "session_calendar_verified": False,
        "warning": "Provider observation only. Empty intervals may be closures or lack ticks. "
                   "A missing or unsupported hasMore flag cannot rule out truncation. "
                   "No proof of complete market coverage, historical legacy-cache identity or "
                   "bid/ask convention. Not imported into TradeAgent; no strategy or trade.",
    }


def _output_path(value):
    path = Path(value).expanduser()
    if path.is_symlink() or path.exists():
        raise HistoryProbeError("receipt_path_already_exists")
    path = path.resolve()
    if path.is_relative_to(ROOT.resolve()) or not path.parent.is_dir() or path.suffix != ".json":
        raise HistoryProbeError("receipt_requires_existing_directory_outside_repository")
    return path


def _publish(path, result):
    raw = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".history-", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _connect_demo(account_id, symbol):
    # This executable is deliberately separate from backend.app and engine.
    # Configure only the process-local Demo target before importing the client.
    os.environ["CTRADER_ACCOUNT_ID"] = str(account_id)
    os.environ["CTRADER_HOST_TYPE"] = "demo"
    from twisted.internet import endpoints, ssl
    if not hasattr(endpoints, "CertificateOptions"):
        endpoints.CertificateOptions = ssl.CertificateOptions
    from backend import ctrader_client as ctd
    ctd.configure_target_account(account_id, "demo")
    threading.Thread(target=ctd.init_client, daemon=True).start()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            _demo_identity(ctd, account_id, symbol)
            return ctd
        except HistoryProbeError:
            time.sleep(0.25)
    raise HistoryProbeError("demo_session_not_ready")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", choices=tuple(TIMEFRAME_MINUTES), default="M5")
    parser.add_argument("--start", required=True, help="UTC inclusive selected timeframe boundary")
    parser.add_argument("--end", required=True, help="UTC exclusive selected timeframe boundary, max 24h")
    parser.add_argument("--account-id", required=True, type=int, help="Explicit Demo account ID, local only")
    parser.add_argument("--output", required=True, help="New local JSON file outside the repository")
    parser.add_argument("--fetch-demo-history", action="store_true",
                        help="Explicitly authorize one historical read via a new Demo session")
    args = parser.parse_args(argv)
    try:
        start, end = validate_window(args.symbol, args.start, args.end, args.account_id,
                                     timeframe=args.timeframe)
        path = _output_path(args.output)
        if not args.fetch_demo_history:
            raise HistoryProbeError("explicit_demo_history_opt_in_required")
        ctd = _connect_demo(args.account_id, args.symbol)
        result = _request_once(ctd, args.account_id, args.symbol, start, end,
                               timeframe=args.timeframe)
        _publish(path, result)
        print("HISTORY PROBE COMPLETED:",
              result["observed_bars"], "observed /", result["nominal_calendar_slots"],
              "nominal slots; data_sha256=", result["data_sha256"])
        return 0
    except HistoryProbeError as exc:
        print("BLOCKED:", exc, file=sys.stderr)
        return 2
    except Exception:
        print("BLOCKED: history_probe_failed", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
