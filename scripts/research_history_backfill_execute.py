"""Operator-only execution of a pinned §50 historical backfill plan.

One confirmed Demo session, sequential bounded historical reads, immutable
receipts and per-window transactions in the isolated store. No trading,
runtime cache, strategy, holdout, retry or automatic startup. Keep receipts local.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import sqlite3
import sys
import time

from scripts import research_ctrader_history_range as probe
from scripts import research_history_backfill_plan as planner
from scripts import research_provider_history_store as history

MAX_BATCH_WINDOWS = 14
require = history.require


def pending(plan):
    return [w for w in plan["windows"] if w["status"] == "no_imported_receipt"]


def emit(result):
    print(json.dumps(result, sort_keys=True), flush=True)


@contextmanager
def batch_lock(store):
    # Prevent concurrent invocations of this batch executable. Other writers
    # must be closed by the operator; the import transaction rejects conflicts.
    lock = store.with_name(store.name + ".backfill.lock")
    try:
        stream = lock.open("x")
    except FileExistsError:
        raise history.ImportDenied("backfill_lock_exists_inspect_before_retry") from None
    try:
        stream.close()
        yield
    finally:
        lock.unlink()


def execute(anchor_path, anchor_sha, store, receipt_dir, expected_plan_sha,
            max_windows, *, authorized=False):
    require(authorized is True, "explicit_demo_backfill_opt_in_required")
    require(type(max_windows) is int and 1 <= max_windows <= MAX_BATCH_WINDOWS,
            "invalid_batch_window_limit")
    anchor_path = history.safe_path(anchor_path)
    store = history.safe_path(store)
    receipt_dir = history.safe_path(receipt_dir)
    require(receipt_dir.is_dir(), "existing_receipt_directory_required")
    require(store.is_file(), "history_store_required")
    anchor, _ = history.load_receipt(anchor_path, anchor_sha)
    account_id, symbol = anchor["account_id"], anchor["symbol"]

    def current_plan():
        return planner.make_plan(anchor_path, anchor_sha, store)

    with batch_lock(store):
        plan = current_plan()
        require(plan["plan_sha256"] == expected_plan_sha, "stale_or_unapproved_plan")
        remaining = pending(plan)
        require(bool(remaining), "no_pending_windows")
        selected = remaining[:max_windows]
        targets = []
        for window in selected:
            start, end = probe.validate_window(symbol, window["start_utc"],
                                               window["end_exclusive_utc"], account_id)
            name = ("backfill-" + anchor_sha[:16] + "-" +
                    start.strftime("%Y%m%dT%H%MZ") + "-" +
                    end.strftime("%Y%m%dT%H%MZ") + ".json")
            path = probe._output_path(str(receipt_dir / name))
            targets.append((start, end, path))
        require(current_plan() == plan, "plan_changed_before_connection")
        emit({"event": "batch_started", "plan_sha256": expected_plan_sha,
              "selected_windows": len(targets), "pending_before": len(remaining),
              "selected_nominal_slots": sum(w["nominal_slots"] for w in selected),
              "coverage_verified": False})
        ctd = probe._connect_demo(account_id, symbol)
        identity = probe._demo_identity(ctd, account_id, symbol)
        require(identity[1] == anchor["provider_symbol_id"], "provider_instrument_changed")
        if anchor["broker_title"]:
            require(identity[2] == anchor["broker_title"], "provider_broker_changed")
        inserted = observed = empty = completed = 0
        for start, end, path in targets:
            # Revalidate the whole plan before every read, including after
            # connection and preceding commits. Do not silently replan a batch.
            require(current_plan() == plan, "plan_changed_before_request")
            probe._output_path(str(path))
            data = probe._request_once(ctd, account_id, symbol, start, end,
                                       expected_identity=identity)
            require(planner.scope_key(data) == planner.scope_key(anchor),
                    "acquired_scope_mismatch")
            require(data["requested_start_utc"] == start.isoformat()
                    and data["requested_end_exclusive_utc"] == end.isoformat(),
                    "acquired_window_mismatch")
            require((data["broker_title"] or None) == (identity[2] or None),
                    "acquired_broker_mismatch")
            raw = json.dumps(data, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()
            sha = history.digest(raw)
            history.validate_receipt_bytes(raw, sha)
            # Preserve a valid response even if storage subsequently fails.
            # Existing receipt files are never overwritten or auto-replayed.
            probe._publish(path, data)
            emit({"event": "receipt_published", "start_utc": start.isoformat(),
                  "end_exclusive_utc": end.isoformat(), "receipt_sha256": sha,
                  "observed_bars": data["observed_bars"], "file": path.name})
            require(current_plan() == plan, "plan_changed_after_request")
            validated, stored_raw = history.load_receipt(path, sha)
            result = history.import_receipt(store, validated, stored_raw)
            require(not result["receipt_already_present"], "unexpected_existing_receipt")
            completed += 1
            inserted += result["inserted_bars"]
            observed += result["observed_bars"]
            empty += result["observed_bars"] == 0
            emit({"event": "window_imported", "completed_windows": completed,
                  "receipt_sha256": sha, "data_sha256": result["data_sha256"],
                  "observed_bars": result["observed_bars"],
                  "inserted_bars": result["inserted_bars"]})
            updated = current_plan()
            require(pending(updated) == remaining[completed:],
                    "unexpected_pending_windows_after_import")
            plan = updated
            if completed < len(targets):
                time.sleep(1)
        return {"event": "batch_completed", "initial_plan_sha256": expected_plan_sha,
                "final_plan_sha256": plan["plan_sha256"],
                "completed_windows": completed, "pending_windows": plan["pending_windows"],
                "observed_bars": observed, "inserted_bars": inserted,
                "empty_receipts": empty, "coverage_verified": False,
                "session_calendar_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-receipt", required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--receipt-dir", required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--max-windows", type=int, required=True)
    parser.add_argument("--fetch-demo-backfill", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = execute(args.anchor_receipt, args.expected_receipt_sha256,
                         args.store, args.receipt_dir, args.expected_plan_sha256,
                         args.max_windows, authorized=args.fetch_demo_backfill)
        emit(result)
        return 0
    except (history.ImportDenied, probe.HistoryProbeError) as exc:
        print("BLOCKED:", exc, file=sys.stderr)
    except (ValueError, TypeError, OverflowError, OSError, sqlite3.Error):
        print("BLOCKED: invalid_backfill_inputs_or_storage", file=sys.stderr)
    except Exception:
        print("BLOCKED: backfill_failed", file=sys.stderr)
    print("STOPPED: inspect prior receipt_published/window_imported events; no automatic retry.",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
