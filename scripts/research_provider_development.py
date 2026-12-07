"""Offline development-only EMA benchmark on the verified §50 provider dataset.

Fixed, small parameter grid; chronological internal validation; no legacy cache,
legacy holdout, arbitrary strategy execution, broker, engine or writes.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
import sqlite3
import sys

from scripts import research_history_backfill_plan as planner
from scripts import research_provider_history_store as history

SCHEMA = "tradeagent.provider_development_research.v1"
GRID = ((9, 21), (9, 50), (21, 50), (21, 100))
POSITION_FRACTION = 0.10
FEE_BPS, SLIPPAGE_BPS, SPREAD_BPS = 1, 1, 2
COST = (FEE_BPS + SLIPPAGE_BPS + SPREAD_BPS / 2) / 10000
MIN_TRAIN_TRADES = 10
MIN_ROWS = 1000
require = history.require


def load_dataset(anchor_path, anchor_sha, store, expected_plan_sha):
    anchor_path, store = history.safe_path(anchor_path), history.safe_path(store)
    anchor, _ = history.load_receipt(anchor_path, anchor_sha)
    require(anchor["symbol"] == "US30", "unsupported_gap_symbol")
    plan = planner.make_plan(anchor_path, anchor_sha, store)
    require(plan["plan_sha256"] == expected_plan_sha, "stale_or_unapproved_plan")
    require(plan["pending_windows"] == 0, "incomplete_acquisition_plan")
    expected_hashes = {sha for w in plan["windows"] for sha in w["receipt_sha256"]}
    with closing(sqlite3.connect(store.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        intervals = sorted(planner.verified_intervals(db, anchor, anchor_sha))
        require({sha for _, _, sha, _ in intervals} == expected_hashes,
                "receipt_inventory_changed")
        # §50 requests partition the exact development gap; do not combine
        # arbitrary overlapping datasets or silently deduplicate observations.
        cursor = planner.GAP_START
        expected_count = 0
        for start, end, _, n in intervals:
            require(start == cursor and start < end, "nonpartitioned_receipt_windows")
            cursor = end
            expected_count += n
        require(cursor == planner.GAP_END, "nonpartitioned_receipt_windows")
        scope_id, = db.execute("""SELECT id FROM scopes WHERE provider=? AND account_type=?
            AND account_id=? AND provider_symbol_id=? AND timeframe=? AND symbol=?""",
            planner.scope_key(anchor)).fetchone()
        rows = db.execute("""SELECT bar_time, open, high, low, close, volume FROM bars
            WHERE scope_id=? AND bar_time>=? AND bar_time<? ORDER BY bar_time LIMIT ?""",
            (scope_id, planner.GAP_START.isoformat(), planner.GAP_END.isoformat(),
             plan["nominal_slots"] + 1)).fetchall()
        require(MIN_ROWS <= len(rows) == expected_count <= plan["nominal_slots"],
                "unexpected_development_observation_count")
    require(planner.make_plan(anchor_path, anchor_sha, store) == plan,
            "plan_changed_during_read")
    return rows, plan


def segments(rows):
    runs = []
    previous = None
    for row in rows:
        stamp = history.utc(row[0])
        require(previous is None or stamp > previous, "invalid_observation_order")
        if previous is None or stamp - previous != history.STEP:
            runs.append([])
        runs[-1].append(row)
        previous = stamp
    return runs


def diagnose(rows):
    runs = segments(rows)
    gaps = []
    for a, b in zip(runs, runs[1:]):
        start, end = history.utc(a[-1][0]), history.utc(b[0][0])
        gaps.append(int((end-start)//history.STEP)-1)
    return {"bars": len(rows), "contiguous_runs": len(runs),
            "longest_run_bars": max(map(len, runs), default=0),
            "internal_unobserved_nominal_slots": sum(gaps),
            "largest_internal_gap_slots": max(gaps, default=0),
            "first_bar_utc": rows[0][0], "last_bar_utc": rows[-1][0],
            "session_calendar_verified": False, "coverage_verified": False}


def simulate(rows, fast, slow):
    """Close signal -> next contiguous open. Reset at gaps and split.

    Retrospective final-close liquidation is a modeling assumption, not a
    claim that an unexpected gap could be anticipated or traded in real time.
    No intrabar stops, actual spread or liquidity simulation.
    """
    require(type(fast) is int and type(slow) is int and 1 <= fast < slow <= 200,
            "invalid_ema_parameters")
    equity = peak = 1.0
    drawdown = 0.0
    trades = wins = boundary_exits = 0
    af, a_s = 2/(fast+1), 2/(slow+1)

    def observe(value):
        nonlocal peak, drawdown
        require(math.isfinite(value) and value > 0, "nonpositive_simulated_equity")
        peak = max(peak, value)
        drawdown = min(drawdown, value/peak - 1)

    for run in segments(rows):
        f = s = float(run[0][4])
        direction = target = 0
        units = entry = before = 0.0
        for i, row in enumerate(run):
            opening, close = float(row[1]), float(row[4])
            if direction:
                observe(equity + direction*units*(opening-entry))
            if target != direction:
                if direction:
                    equity += direction*units*(opening-entry) - units*opening*COST
                    observe(equity)
                    trades += 1
                    wins += equity > before
                direction = target
                if direction:
                    before = equity
                    units = equity*POSITION_FRACTION/opening
                    entry = opening
                    equity -= units*opening*COST
                    observe(equity)
            if direction:
                observe(equity + direction*units*(close-entry))
            if i:
                f += af*(close-f)
                s += a_s*(close-s)
            target = (1 if f > s else -1 if f < s else 0) if i+1 >= slow else 0
        if direction:
            equity += direction*units*(float(run[-1][4])-entry) - units*float(run[-1][4])*COST
            observe(equity)
            trades += 1
            wins += equity > before
            boundary_exits += 1
    return {"return_pct": (equity-1)*100, "max_drawdown_pct": drawdown*100,
            "closed_trades": trades, "wins": wins,
            "win_rate_pct": 100*wins/trades if trades else 0.0,
            "modeled_boundary_exits": boundary_exits}


def research(rows, plan):
    require(len(rows) >= MIN_ROWS, "insufficient_development_observations")
    require(history.utc(rows[0][0]) >= planner.GAP_START
            and history.utc(rows[-1][0]) < planner.GAP_END <= planner.DEVELOPMENT_LAST,
            "outside_development_gap")
    # Distinct from the untouched §46 legacy holdout. This is an internal
    # development-only chronological check; neither split is external evidence.
    split = len(rows)*7//10
    train, check = rows[:split], rows[split:]
    candidates = []
    for fast, slow in GRID:
        metrics = simulate(train, fast, slow)
        candidates.append({"fast": fast, "slow": slow, **metrics})
    eligible = [c for c in candidates if c["closed_trades"] >= MIN_TRAIN_TRADES]
    selected = max(eligible, key=lambda c: (c["return_pct"], c["max_drawdown_pct"],
                                            -c["fast"], -c["slow"])) if eligible else None
    validation = simulate(check, selected["fast"], selected["slow"]) if selected else None
    return {"schema": SCHEMA, "mode": "offline_development_benchmark",
            "symbol": "US30", "timeframe": "M5", "plan_sha256": plan["plan_sha256"],
            "data_sha256": history.digest(history.canonical(rows)),
            "data_quality": diagnose(rows), "training": diagnose(train),
            "internal_validation": diagnose(check),
            "unobserved_nominal_slots_in_requested_gap": plan["nominal_slots"]-len(rows),
            "split_utc": check[0][0], "legacy_holdout_used": False,
            "fee_bps": FEE_BPS, "slippage_bps": SLIPPAGE_BPS, "spread_bps": SPREAD_BPS,
            "position_size_pct": POSITION_FRACTION*100,
            "training_candidates": candidates, "selected_training_candidate": selected,
            "internal_validation_metrics": validation,
            "coverage_verified": False, "session_calendar_verified": False,
            "certified_for_optimization": False, "deployment_approved": False,
            "decision": "NO TRADE",
            "assumption": "Contiguous runs only; EMA reset and modeled final-close liquidation "
                          "at every run/split boundary (including unexpected gaps, hindsight "
                          "assumption); next-open execution; fixed round-trip costs, no intrabar "
                          "execution or liquidity model. Internal development benchmark only; "
                          "not Studio accounting, certified session coverage or external validation."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-receipt", required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--run-development-benchmark", action="store_true")
    args = parser.parse_args(argv)
    try:
        require(args.run_development_benchmark, "explicit_research_opt_in_required")
        rows, plan = load_dataset(args.anchor_receipt, args.expected_receipt_sha256,
                                  args.store, args.expected_plan_sha256)
        print(json.dumps(research(rows, plan), sort_keys=True, allow_nan=False))
        return 0
    except history.ImportDenied as exc:
        print("BLOCKED:", exc, file=sys.stderr)
    except (ValueError, TypeError, OverflowError, OSError, sqlite3.Error):
        print("BLOCKED: invalid_research_inputs_or_store", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
