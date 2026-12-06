"""Offline §50 plan-only tests with synthetic dedicated stores."""
from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pytest

from scripts import research_history_backfill_plan as planner
from scripts import research_provider_history_store as history


def receipt(start="2026-10-19T00:00:00+00:00",
            end="2026-10-20T00:00:00+00:00", *, account=123, empty=False, sid=456):
    rows = [] if empty else [[start, 1.0, 2.0, 1.0, 2.0, 1]]
    count = (datetime.fromisoformat(end)-datetime.fromisoformat(start))//history.STEP
    return dict(schema=history.SCHEMA, provider="ctrader_open_api", account_type="demo",
                account_id=account, provider_symbol_id=sid, symbol="US30", timeframe="M5",
                broker_title=None, response_symbol_id_present=True,
                provider_has_more_supported=False, provider_has_more=None,
                requested_start_utc=start, requested_end_exclusive_utc=end,
                fetched_at_utc="2026-12-06T12:00:00+00:00",
                nominal_calendar_slots=count, observed_bars=len(rows),
                unobserved_nominal_slots=count-len(rows),
                first_bar_utc=start if rows else None, last_bar_utc=start if rows else None,
                data_sha256=history.digest(history.canonical(rows)), rows=rows,
                coverage_verified=False, session_calendar_verified=False)


def add(store, data):
    raw = history.canonical(data)
    history.validate_receipt_bytes(raw, history.digest(raw))
    history.import_receipt(store, data, raw)
    return raw


@pytest.fixture
def inputs(tmp_path):
    directory = tmp_path / "history"
    directory.mkdir()
    store = directory / "history.sqlite3"
    path = directory / "anchor.json"
    raw = add(store, receipt())
    path.write_bytes(raw)
    return path, history.digest(raw), store


def test_exact_gap_and_determinism(inputs, capsys):
    path, sha, store = inputs
    before = store.read_bytes(), path.read_bytes()
    plan = planner.make_plan(*inputs)
    assert plan == planner.make_plan(*inputs)
    assert plan["total_windows"] == 15
    assert plan["pending_windows"] == 14
    assert plan["imported_request_windows"] == 1
    assert plan["nominal_slots"] == 3916
    assert plan["pending_nominal_slots"] == 3628
    windows = plan["windows"]
    assert windows[0]["start_utc"] == "2026-10-16T20:30:00+00:00"
    assert windows[-1]["end_exclusive_utc"] == "2026-10-30T10:50:00+00:00"
    assert all(a["end_exclusive_utc"] == b["start_utc"] for a,b in zip(windows, windows[1:]))
    assert all(1 <= w["nominal_slots"] <= 288 for w in windows)
    assert all(datetime.fromisoformat(w["end_exclusive_utc"]) < planner.HOLDOUT_FIRST for w in windows)
    assert plan["coverage_verified"] is False
    assert planner.main(["--anchor-receipt", str(path), "--expected-receipt-sha256", sha,
                         "--store", str(store)]) == 0
    assert json.loads(capsys.readouterr().out) == plan
    assert (store.read_bytes(), path.read_bytes()) == before


def test_scope_isolation_and_outside_gap(inputs):
    _, _, store = inputs
    before = planner.make_plan(*inputs)
    add(store, receipt("2026-10-20T00:00:00+00:00", "2026-10-21T00:00:00+00:00", account=124))
    add(store, receipt("2026-10-20T00:00:00+00:00", "2026-10-21T00:00:00+00:00", sid=457))
    add(store, receipt("2026-11-19T00:00:00+00:00", "2026-11-20T00:00:00+00:00"))
    assert planner.make_plan(*inputs) == before


def test_partial_and_empty_imported_requests(inputs):
    add(inputs[2], receipt("2026-10-20T01:00:00+00:00", "2026-10-20T02:00:00+00:00", empty=True))
    plan = planner.make_plan(*inputs)
    assert plan["total_windows"] == 17
    assert plan["imported_request_windows"] == 2
    assert plan["empty_imported_receipt_count"] == 1
    assert plan["pending_nominal_slots"] == 3616
    assert not plan["coverage_verified"]


def test_overlapping_receipts_split_and_preserve_evidence(inputs):
    add(inputs[2], receipt("2026-10-19T12:00:00+00:00", "2026-10-20T12:00:00+00:00", empty=True))
    plan = planner.make_plan(*inputs)
    both = [w for w in plan["windows"] if len(w["receipt_sha256"]) == 2]
    assert len(both) == 1
    assert both[0]["nominal_slots"] == 144
    assert plan["pending_nominal_slots"] == 3484


def test_crossing_boundary_denied(inputs):
    add(inputs[2], receipt("2026-10-16T20:00:00+00:00", "2026-10-16T21:00:00+00:00"))
    with pytest.raises(history.ImportDenied, match="receipt_crosses_gap_boundary"):
        planner.make_plan(*inputs)


def test_tampered_observation_denied(inputs):
    with sqlite3.connect(inputs[2]) as db:
        db.execute("UPDATE bars SET volume=2")
    with pytest.raises(history.ImportDenied, match="stored_observation_or_link_conflict"):
        planner.make_plan(*inputs)


def test_missing_link_denied(inputs):
    with sqlite3.connect(inputs[2]) as db:
        db.execute("DELETE FROM receipt_bars")
    with pytest.raises(history.ImportDenied, match="stored_observation_or_link_conflict"):
        planner.make_plan(*inputs)


def test_wrong_hash_and_missing_store(inputs):
    path, _, store = inputs
    with pytest.raises(history.ImportDenied, match="receipt_hash_mismatch"):
        planner.make_plan(path, "0"*64, store)
    missing = store.with_name("absent.sqlite3")
    with pytest.raises(history.ImportDenied, match="history_store_required"):
        planner.make_plan(path, inputs[1], missing)
    assert not missing.exists()


def test_future_and_unrelated_store(inputs):
    with pytest.raises(history.ImportDenied, match="gap_not_completed"):
        planner.make_plan(*inputs, now=planner.GAP_START)
    unrelated = inputs[2].with_name("unrelated.sqlite3")
    with sqlite3.connect(unrelated) as db:
        db.execute("CREATE TABLE market_bars(id INTEGER)")
    before = unrelated.read_bytes()
    with pytest.raises(history.ImportDenied, match="unrecognized_history_store"):
        planner.make_plan(inputs[0], inputs[1], unrelated)
    assert unrelated.read_bytes() == before


def test_unimported_anchor(inputs):
    path, _, store = inputs
    raw = history.canonical(receipt(account=999))
    path.write_bytes(raw)
    with pytest.raises(history.ImportDenied, match="anchor_scope_not_found"):
        planner.make_plan(path, history.digest(raw), store)
