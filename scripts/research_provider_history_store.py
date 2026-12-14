"""Offline import of a pinned cTrader Demo history receipt into a separate SQLite store.

Never imports the runtime app, credentials, broker transport or market_bars cache.
The receipt and store contain private account identity and raw market data.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tradeagent.ctrader_history_probe.v1"
APP_ID = 0x54414853
VERSION = 1
STEP = timedelta(minutes=5)
TIMEFRAME_MINUTES = {"M5": 5, "M15": 15}
MAX_BYTES = 1024 * 1024
MAX_INT = 2**63 - 1


class ImportDenied(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise ImportDenied(code)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def timeframe_step(timeframe):
    require(type(timeframe) is str and timeframe in TIMEFRAME_MINUTES,
            "unsupported_timeframe")
    return timedelta(minutes=TIMEFRAME_MINUTES[timeframe])


def utc(value, *, aligned=True, timeframe="M5"):
    timeframe_step(timeframe)
    require(type(value) is str, "invalid_timestamp")
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        raise ImportDenied("invalid_timestamp") from None
    require(stamp.utcoffset() == timedelta(0) and stamp.isoformat() == value,
            "invalid_timestamp")
    if aligned:
        require(stamp.minute % TIMEFRAME_MINUTES[timeframe] == stamp.second == stamp.microsecond == 0,
                "invalid_timestamp")
    return stamp


def positive_id(value):
    return type(value) is int and 0 < value <= MAX_INT


def safe_path(value):
    path = Path(value).expanduser()
    require(not path.is_symlink(), "symlink_path_denied")
    path = path.resolve()
    require(not path.is_relative_to(ROOT.resolve()) and path.parent.is_dir(),
            "outside_repository_existing_directory_required")
    return path


def load_receipt(path, expected_sha, *, timeframe="M5"):
    timeframe_step(timeframe)
    require(type(expected_sha) is str and re.fullmatch(r"[0-9a-f]{64}", expected_sha),
            "expected_receipt_sha_required")
    require(path.is_file() and path.suffix == ".json", "receipt_file_required")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES and digest(raw) == expected_sha, "receipt_hash_mismatch")
    return validate_receipt_bytes(raw, expected_sha, timeframe=timeframe)


def validate_receipt_bytes(raw, expected_sha, *, timeframe="M5"):
    # Explicit selection prevents M5-only downstream consumers from accepting M15.
    step = timeframe_step(timeframe)
    require(type(expected_sha) is str and re.fullmatch(r"[0-9a-f]{64}", expected_sha),
            "expected_receipt_sha_required")
    require(len(raw) <= MAX_BYTES and digest(raw) == expected_sha, "receipt_hash_mismatch")
    data = json.loads(raw, object_pairs_hook=unique_object)
    require(type(data) is dict, "invalid_receipt")
    require(data.get("schema") == SCHEMA and data.get("provider") == "ctrader_open_api"
            and data.get("account_type") == "demo" and data.get("timeframe") == timeframe,
            "unsupported_receipt_identity")
    require(positive_id(data.get("account_id")) and positive_id(data.get("provider_symbol_id"))
            and type(data.get("symbol")) is str
            and re.fullmatch(r"[A-Z0-9._-]{2,32}", data["symbol"]),
            "invalid_provider_identity")
    require("broker_title" in data and (data["broker_title"] is None
            or (type(data["broker_title"]) is str and len(data["broker_title"]) <= 256)),
            "invalid_broker_metadata")
    require(type(data.get("response_symbol_id_present")) is bool
            and type(data.get("provider_has_more_supported")) is bool
            and "provider_has_more" in data
            and (data["provider_has_more"] is None or
                 (data["provider_has_more_supported"] and data["provider_has_more"] is False))
            and data.get("coverage_verified") is False
            and data.get("session_calendar_verified") is False,
            "invalid_coverage_metadata")
    start = utc(data.get("requested_start_utc"), timeframe=timeframe)
    end = utc(data.get("requested_end_exclusive_utc"), timeframe=timeframe)
    fetched = utc(data.get("fetched_at_utc"), aligned=False, timeframe=timeframe)
    require(datetime(1970, 1, 1, tzinfo=timezone.utc) <= start < end <= fetched
            and step <= end-start <= timedelta(days=1), "invalid_window")
    count = (end-start) // step
    rows = data.get("rows")
    require(type(rows) is list and len(rows) <= count, "invalid_rows")
    previous = None
    for row in rows:
        require(type(row) is list and len(row) == 6, "invalid_row")
        stamp = utc(row[0], timeframe=timeframe)
        require(start <= stamp < end and (previous is None or stamp > previous),
                "invalid_row_order_or_bounds")
        previous = stamp
        opening, high, low, close, volume = row[1:]
        require(all(type(x) is float and math.isfinite(x) for x in (opening, high, low, close))
                and 0 < low <= min(opening, close) <= max(opening, close) <= high
                and type(volume) is int and 0 <= volume <= MAX_INT, "invalid_row_values")
    for field, value in (("nominal_calendar_slots", count), ("observed_bars", len(rows)),
                         ("unobserved_nominal_slots", count-len(rows))):
        require(type(data.get(field)) is int and data[field] == value, "receipt_count_mismatch")
    require("first_bar_utc" in data and "last_bar_utc" in data
            and data["first_bar_utc"] == (rows[0][0] if rows else None)
            and data["last_bar_utc"] == (rows[-1][0] if rows else None),
            "receipt_bounds_mismatch")
    require(digest(canonical(rows)) == data.get("data_sha256"), "row_hash_mismatch")
    return data, raw


DDL = (
    """CREATE TABLE scopes (
        id INTEGER PRIMARY KEY, provider TEXT NOT NULL, account_type TEXT NOT NULL,
        account_id INTEGER NOT NULL, provider_symbol_id INTEGER NOT NULL,
        timeframe TEXT NOT NULL, symbol TEXT NOT NULL,
        UNIQUE(provider, account_type, account_id, provider_symbol_id, timeframe))""",
    """CREATE TABLE receipts (
        sha256 TEXT PRIMARY KEY, scope_id INTEGER NOT NULL REFERENCES scopes(id),
        data_sha256 TEXT NOT NULL, start_utc TEXT NOT NULL, end_utc TEXT NOT NULL,
        fetched_at_utc TEXT NOT NULL, broker_title TEXT, raw BLOB NOT NULL)""",
    """CREATE TABLE bars (
        scope_id INTEGER NOT NULL REFERENCES scopes(id), bar_time TEXT NOT NULL,
        open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
        volume INTEGER NOT NULL, PRIMARY KEY(scope_id, bar_time))""",
    """CREATE TABLE receipt_bars (
        receipt_sha256 TEXT NOT NULL REFERENCES receipts(sha256),
        scope_id INTEGER NOT NULL, bar_time TEXT NOT NULL,
        PRIMARY KEY(receipt_sha256, bar_time),
        FOREIGN KEY(scope_id, bar_time) REFERENCES bars(scope_id, bar_time))""",
)


def import_receipt(path, data, raw):
    require(path.suffix == ".sqlite3", "dedicated_sqlite3_store_required")
    # Reserve a new file exclusively. Never initialize a pre-existing unrelated DB.
    created = False
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        require(path.is_file(), "invalid_store_path")
    else:
        os.close(fd)
        created = True

    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        if not created:
            require(db.execute("PRAGMA application_id").fetchone()[0] == APP_ID
                    and db.execute("PRAGMA user_version").fetchone()[0] == VERSION,
                    "unrecognized_history_store")
        with db:
            db.execute("BEGIN IMMEDIATE")
            if created:
                for ddl in DDL:
                    db.execute(ddl)
                db.execute(f"PRAGMA application_id={APP_ID}")
                db.execute(f"PRAGMA user_version={VERSION}")
            key = tuple(data[k] for k in ("provider", "account_type", "account_id",
                                          "provider_symbol_id", "timeframe"))
            scope = db.execute("""SELECT id, symbol FROM scopes WHERE provider=?
                AND account_type=? AND account_id=? AND provider_symbol_id=? AND timeframe=?""",
                key).fetchone()
            if scope is None:
                scope_id = db.execute("""INSERT INTO scopes
                    (provider, account_type, account_id, provider_symbol_id, timeframe, symbol)
                    VALUES (?, ?, ?, ?, ?, ?)""", (*key, data["symbol"])).lastrowid
            else:
                scope_id, symbol = scope
                require(symbol == data["symbol"], "scope_symbol_conflict")
            broker = data["broker_title"] or None
            if broker is not None:
                require(not db.execute("""SELECT 1 FROM receipts WHERE scope_id=?
                    AND broker_title IS NOT NULL AND broker_title<>? LIMIT 1""",
                    (scope_id, broker)).fetchone(), "scope_broker_metadata_conflict")
            sha = digest(raw)
            prior = db.execute("SELECT scope_id, raw FROM receipts WHERE sha256=?", (sha,)).fetchone()
            if prior is None:
                db.execute("INSERT INTO receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (sha, scope_id, data["data_sha256"], data["requested_start_utc"],
                            data["requested_end_exclusive_utc"], data["fetched_at_utc"], broker, raw))
            else:
                require(prior == (scope_id, raw), "stored_receipt_conflict")
            inserted = 0
            for row in data["rows"]:
                existing = db.execute("""SELECT open, high, low, close, volume FROM bars
                    WHERE scope_id=? AND bar_time=?""", (scope_id, row[0])).fetchone()
                if existing is None:
                    require(prior is None, "stored_receipt_observation_missing")
                    db.execute("INSERT INTO bars VALUES (?, ?, ?, ?, ?, ?, ?)", (scope_id, *row))
                    inserted += 1
                else:
                    require(existing == tuple(row[1:]), "observation_conflict")
                if prior is None:
                    db.execute("INSERT INTO receipt_bars VALUES (?, ?, ?)", (sha, scope_id, row[0]))
            links = db.execute("""SELECT scope_id, bar_time FROM receipt_bars
                WHERE receipt_sha256=? ORDER BY bar_time""", (sha,)).fetchall()
            require(links == [(scope_id, row[0]) for row in data["rows"]],
                    "stored_receipt_links_conflict")
            total = db.execute("SELECT count(*) FROM bars WHERE scope_id=?", (scope_id,)).fetchone()[0]
        return {"receipt_sha256": sha, "data_sha256": data["data_sha256"],
                "observed_bars": len(data["rows"]), "inserted_bars": inserted,
                "existing_bars": len(data["rows"])-inserted, "scope_total_bars": total,
                "receipt_already_present": prior is not None,
                "broker_identity_known": broker is not None,
                "coverage_verified": False, "session_calendar_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--timeframe", choices=tuple(TIMEFRAME_MINUTES), default="M5",
                        help="Explicit expected receipt timeframe; default M5")
    parser.add_argument("--expected-receipt-sha256", required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--import-receipt", action="store_true")
    args = parser.parse_args(argv)
    try:
        require(args.import_receipt, "explicit_import_opt_in_required")
        receipt, store = safe_path(args.receipt), safe_path(args.store)
        data, raw = load_receipt(receipt, args.expected_receipt_sha256,
                                 timeframe=args.timeframe)
        result = import_receipt(store, data, raw)
        print(json.dumps(result, sort_keys=True))
        return 0
    except ImportDenied as exc:
        print("BLOCKED:", exc, file=sys.stderr)
    except (ValueError, TypeError, OverflowError, OSError, sqlite3.Error):
        print("BLOCKED: invalid_receipt_or_store", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
