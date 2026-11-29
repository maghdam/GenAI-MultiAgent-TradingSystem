"""Operator-owned offline historical research backtest; no MCP or broker calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

from backend.services.strategy_policy import StrategyPolicyError, validate_strategy_source
from backend.services.studio_backtests import run_strategy_frame_backtest


STRATEGY_DIR = Path(__file__).resolve().parents[1] / "backend" / "strategies_generated"
MAX_SOURCE_BYTES = 100_000
MAX_CSV_BYTES = 2_000_000
MAX_BARS = 5_000
MIN_BARS = 200
TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")
NAME_RE = re.compile(r"[a-z0-9_-]{1,64}", re.ASCII)
SYMBOL_RE = re.compile(r"[A-Z0-9._-]{2,32}", re.ASCII)
REQUIRED_COLUMNS = ["time", "open", "high", "low", "close"]


class ResearchInputError(ValueError):
    pass


def _read_file(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ResearchInputError("input_file_unavailable")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise ResearchInputError("input_size_out_of_bounds")
    return data


def _load_candles(raw: bytes) -> pd.DataFrame:
    """Strict, bounded CSV; no inferred timezone, sorting or dropped rows."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, None)
    if header not in (REQUIRED_COLUMNS, REQUIRED_COLUMNS + ["volume"]):
        raise ResearchInputError("invalid_csv_header")
    times = []
    rows = []
    for row in reader:
        if len(rows) >= MAX_BARS:
            raise ResearchInputError("too_many_bars")
        if len(row) != len(header):
            raise ResearchInputError("invalid_csv_row")
        timestamp = datetime.fromisoformat(row[0].replace("Z", "+00:00"))
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ResearchInputError("timestamp_timezone_required")
        timestamp = timestamp.astimezone(timezone.utc)
        if times and timestamp <= times[-1]:
            raise ResearchInputError("timestamps_not_strictly_increasing")
        values = [float(value) for value in row[1:]]
        if not all(math.isfinite(value) for value in values):
            raise ResearchInputError("nonfinite_candle_value")
        if any(value <= 0 for value in values[:4]):
            raise ResearchInputError("invalid_candle_price")
        if len(values) == 5 and values[4] < 0:
            raise ResearchInputError("invalid_volume")
        times.append(timestamp)
        rows.append(values)
    if len(rows) < MIN_BARS:
        raise ResearchInputError("too_few_bars")
    return pd.DataFrame(rows, columns=header[1:], index=pd.DatetimeIndex(times))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", required=True, help="Exact saved research strategy name")
    parser.add_argument("--symbol", required=True, help="Historical instrument label")
    parser.add_argument("--timeframe", required=True, choices=TIMEFRAMES)
    parser.add_argument("--candles-file", required=True, type=Path, help="Reviewed historical OHLC CSV")
    parser.add_argument("--validation-kind", required=True, choices=("development_backtest", "out_of_sample"))
    parser.add_argument("--fee-bps", required=True, type=float)
    parser.add_argument("--slippage-bps", required=True, type=float)
    parser.add_argument("--spread-bps", required=True, type=float)
    parser.add_argument("--position-size-pct", required=True, type=float)
    args = parser.parse_args(argv)

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("BLOCKED: interactive_operator_required")
        return 2

    try:
        if not NAME_RE.fullmatch(args.strategy) or not SYMBOL_RE.fullmatch(args.symbol):
            raise ResearchInputError("invalid_strategy_or_symbol")
        costs = (args.fee_bps, args.slippage_bps, args.spread_bps)
        if not all(math.isfinite(cost) and 0 <= cost <= 1000 for cost in costs):
            raise ResearchInputError("invalid_cost_assumption")
        if not math.isfinite(args.position_size_pct) or not 0 < args.position_size_pct <= 100:
            raise ResearchInputError("invalid_position_size")

        source_raw = _read_file(STRATEGY_DIR / (args.strategy + ".py"), MAX_SOURCE_BYTES)
        source = source_raw.decode("utf-8")
        validate_strategy_source(source)
        raw = _read_file(args.candles_file, MAX_CSV_BYTES)
        frame = _load_candles(raw)
        source_sha = hashlib.sha256(source_raw).hexdigest()
        data_sha = hashlib.sha256(raw).hexdigest()

        print("OFFLINE HISTORICAL RESEARCH ONLY — NO BROKER OR LIFECYCLE UPDATE")
        print(f"Strategy: {args.strategy}; source file SHA256: {source_sha}")
        print(f"Symbol: {args.symbol}; timeframe: {args.timeframe}; bars: {len(frame)}")
        print(f"Data file SHA256: {data_sha}")
        print(f"Window: {args.validation_kind}; fees/slippage/spread (bps): {costs}")
        print(f"Position size (%): {args.position_size_pct}")
        print("Confirm that you independently reviewed the strategy and the completed historical bars.")
        print("Data origin, instrument identity and bar completion are operator-supplied, not verified.")
        try:
            response = input(f"Type BACKTEST {args.strategy} to run: ")
        except (EOFError, KeyboardInterrupt):
            response = ""
        if response != f"BACKTEST {args.strategy}":
            raise ResearchInputError("operator_cancelled")

        metrics = run_strategy_frame_backtest(
            code=source, symbol=args.symbol, timeframe=args.timeframe, df=frame,
            strategy_name=args.strategy, validation_kind=args.validation_kind,
            fee_bps=args.fee_bps, slippage_bps=args.slippage_bps,
            spread_bps=args.spread_bps, position_size_pct=args.position_size_pct,
        )
        report = {
            "status": "completed",
            "mode": "offline_historical_research",
            "source_file_sha256": source_sha,
            "candles_file_sha256": data_sha,
            "data_provenance": "operator_supplied_csv_unverified_origin_and_bar_completion",
            "lifecycle_evidence_recorded": False,
            "metrics": metrics,
            "warning": "Research simulation only; no broker, orders, promotion or trading eligibility. No independent look-ahead audit.",
        }
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return 0
    except ResearchInputError as exc:
        print("BLOCKED:", str(exc))
    except (HTTPException, StrategyPolicyError, OSError, ValueError, OverflowError, csv.Error):
        print("BLOCKED: invalid_input_or_backtest_failed")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
