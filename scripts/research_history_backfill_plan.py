"""Plan-only backfill for the pinned §47 US30 M5 development discontinuity.

Reads a local pinned receipt and the dedicated history store in read-only mode.
No provider, runtime cache, holdout, credentials, execution or writes.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import sqlite3
import sys

from scripts import research_provider_history_store as history

# §47 observed endpoints are not missing slots. Exclude both observations.
GAP_START = datetime(2026, 10, 16, 20, 30, tzinfo=timezone.utc)
GAP_END = datetime(2026, 10, 30, 10, 50, tzinfo=timezone.utc)
DEVELOPMENT_LAST = datetime(2026, 11, 18, 7, 5, tzinfo=timezone.utc)
HOLDOUT_FIRST = datetime(2026, 11, 18, 7, 10, tzinfo=timezone.utc)
MAX_RECEIPTS = 128
MAX_WINDOWS = 64
SCHEMA = "tradeagent.history_backfill_plan.v1"
require = history.require


def scope_key(data):
    return tuple(data[k] for k in ("provider", "account_type", "account_id",
                                  "provider_symbol_id", "timeframe", "symbol"))


def verified_intervals(db, anchor, anchor_sha):
    require(db.execute("PRAGMA application_id").fetchone()[0] == history.APP_ID
            and db.execute("PRAGMA user_version").fetchone()[0] == history.VERSION,
            "unrecognized_history_store")
    key = scope_key(anchor)
    scope = db.execute("""SELECT id FROM scopes WHERE provider=? AND account_type=?
        AND account_id=? AND provider_symbol_id=? AND timeframe=? AND symbol=?""",
        key).fetchall()
    require(len(scope) == 1, "anchor_scope_not_found")
    scope_id = scope[0][0]
    metadata = db.execute("""SELECT sha256, data_sha256, start_utc, end_utc,
        fetched_at_utc, broker_title FROM receipts WHERE scope_id=?
        ORDER BY start_utc, end_utc, sha256 LIMIT ?""",
        (scope_id, MAX_RECEIPTS + 1)).fetchall()
    require(len(metadata) <= MAX_RECEIPTS, "receipt_limit_exceeded")
    intervals = []
    anchor_found = False
    for sha, row_sha, start_text, end_text, fetched, broker in metadata:
        start, end = history.utc(start_text), history.utc(end_text)
        require(start < end, "invalid_stored_window")
        if end <= GAP_START or start >= GAP_END:
            continue
        # Never load raw observations beyond the authorized development gap.
        require(GAP_START <= start < end <= GAP_END, "receipt_crosses_gap_boundary")
        size, = db.execute("SELECT length(raw) FROM receipts WHERE sha256=?", (sha,)).fetchone()
        require(type(size) is int and 0 < size <= history.MAX_BYTES, "invalid_stored_receipt_size")
        raw, = db.execute("SELECT raw FROM receipts WHERE sha256=?", (sha,)).fetchone()
        data, _ = history.validate_receipt_bytes(raw, sha)
        require(scope_key(data) == key and (row_sha, start_text, end_text, fetched, broker) ==
                (data["data_sha256"], data["requested_start_utc"],
                 data["requested_end_exclusive_utc"], data["fetched_at_utc"],
                 data["broker_title"] or None), "stored_receipt_metadata_conflict")
        rows = db.execute("""SELECT b.bar_time, b.open, b.high, b.low, b.close, b.volume
            FROM receipt_bars AS l JOIN bars AS b
            ON b.scope_id=l.scope_id AND b.bar_time=l.bar_time
            WHERE l.receipt_sha256=? AND l.scope_id=? ORDER BY b.bar_time LIMIT 289""",
            (sha, scope_id)).fetchall()
        link_count, = db.execute("SELECT count(*) FROM receipt_bars WHERE receipt_sha256=?",
                                 (sha,)).fetchone()
        require(link_count == len(rows) == len(data["rows"])
                and history.digest(history.canonical(rows)) == row_sha,
                "stored_observation_or_link_conflict")
        intervals.append((start, end, sha, len(rows)))
        anchor_found |= sha == anchor_sha
    require(anchor_found, "anchor_receipt_not_imported_in_gap")
    return intervals


def make_plan(anchor_path, anchor_sha, store_path, *, now=None):
    anchor, _ = history.load_receipt(anchor_path, anchor_sha)
    require(anchor["symbol"] == "US30", "unsupported_gap_symbol")
    now = now or datetime.now(timezone.utc)
    require(GAP_START < GAP_END <= DEVELOPMENT_LAST < HOLDOUT_FIRST
            and GAP_END <= now, "gap_not_completed_or_development_only")
    require(store_path.is_file() and store_path.suffix == ".sqlite3", "history_store_required")
    with closing(sqlite3.connect(store_path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        intervals = verified_intervals(db, anchor, anchor_sha)

    # Split at UTC midnight and every receipt boundary. Each subwindow is
    # either fully represented by an imported request or not yet represented.
    boundaries = {GAP_START, GAP_END}
    day = GAP_START.replace(hour=0, minute=0) + timedelta(days=1)
    while day < GAP_END:
        boundaries.add(day)
        day += timedelta(days=1)
    for start, end, _, _ in intervals:
        boundaries.update((start, end))
    boundaries = sorted(boundaries)
    require(len(boundaries)-1 <= MAX_WINDOWS, "plan_window_limit_exceeded")
    windows = []
    for start, end in zip(boundaries, boundaries[1:]):
        require(history.STEP <= end-start <= timedelta(days=1), "invalid_plan_window")
        evidence = sorted(sha for a, b, sha, _ in intervals if a <= start < end <= b)
        windows.append({
            "start_utc": start.isoformat(), "end_exclusive_utc": end.isoformat(),
            "nominal_slots": (end-start)//history.STEP,
            "status": "imported_request" if evidence else "no_imported_receipt",
            "receipt_sha256": evidence,
        })
    pending = [w for w in windows if w["status"] == "no_imported_receipt"]
    result = {
        "schema": SCHEMA, "mode": "plan_only", "provider": "ctrader_open_api",
        "account_type": "demo", "symbol": "US30", "timeframe": "M5",
        "anchor_receipt_sha256": anchor_sha,
        "gap_start_utc": GAP_START.isoformat(), "gap_end_exclusive_utc": GAP_END.isoformat(),
        "development_last_utc": DEVELOPMENT_LAST.isoformat(),
        "holdout_first_utc": HOLDOUT_FIRST.isoformat(),
        "total_windows": len(windows), "pending_windows": len(pending),
        "imported_request_windows": len(windows)-len(pending),
        "nominal_slots": sum(w["nominal_slots"] for w in windows),
        "pending_nominal_slots": sum(w["nominal_slots"] for w in pending),
        "imported_receipt_count": len(intervals),
        "empty_imported_receipt_count": sum(n == 0 for _, _, _, n in intervals),
        "coverage_verified": False, "session_calendar_verified": False,
        "windows": windows,
    }
    # Stable for an unchanged verified store, not a provider authorization.
    result["plan_sha256"] = history.digest(history.canonical(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-receipt", required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    parser.add_argument("--store", required=True)
    args = parser.parse_args(argv)
    try:
        result = make_plan(history.safe_path(args.anchor_receipt),
                           args.expected_receipt_sha256, history.safe_path(args.store))
        print(json.dumps(result, sort_keys=True))
        return 0
    except history.ImportDenied as exc:
        print("BLOCKED:", exc, file=sys.stderr)
    except (ValueError, TypeError, OverflowError, OSError, sqlite3.Error):
        print("BLOCKED: invalid_plan_inputs_or_store", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
