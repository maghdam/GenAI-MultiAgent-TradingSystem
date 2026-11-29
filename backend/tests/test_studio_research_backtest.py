"""Offline CLI acceptance using temporary strategy/data files and isolated DB."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from backend.services import studio_backtests
from backend.storage.db import get_db
from scripts import studio_research_backtest as cli


CODE = "import pandas as pd\n\ndef signals(df):\n    return pd.Series(0, index=df.index)\n"


def _csv(n=200, *, naive=False):
    start = datetime(2026, 1, 1, tzinfo=None if naive else timezone.utc)
    rows = ["time,open,high,low,close,volume"]
    rows.extend(
        f"{(start + timedelta(minutes=5*i)).isoformat()},100,101,99,100,10"
        for i in range(n)
    )
    return ("\n".join(rows) + "\n").encode()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    strategies = tmp_path / "strategies"
    strategies.mkdir()
    source = strategies / "research_case.py"
    source.write_bytes(CODE.encode())
    candles = tmp_path / "candles.csv"
    candles.write_bytes(_csv())
    monkeypatch.setattr(cli, "STRATEGY_DIR", strategies)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(
        stdin=SimpleNamespace(isatty=lambda: True),
        stdout=SimpleNamespace(isatty=lambda: True),
    ))
    monkeypatch.setattr("builtins.input", lambda _: "BACKTEST research_case")
    monkeypatch.setattr(studio_backtests.data_fetcher, "fetch_data", lambda *a, **k: pytest.fail("Unexpected broker fetch"))
    args = [
        "--strategy", "research_case", "--symbol", "US30", "--timeframe", "M5",
        "--candles-file", str(candles), "--validation-kind", "development_backtest",
        "--fee-bps", "1", "--slippage-bps", "1", "--spread-bps", "2",
        "--position-size-pct", "10",
    ]
    return args, source, candles


def test_offline_backtest_real_engine(inputs, capsys):
    args, source, candles = inputs
    with get_db() as db:
        before = db.execute("SELECT COUNT(*) FROM strategy_lifecycles").fetchone()[0]
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["status"] == "completed"
    assert report["source_file_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["candles_file_sha256"] == hashlib.sha256(candles.read_bytes()).hexdigest()
    assert report["lifecycle_evidence_recorded"] is False
    metrics = report["metrics"]
    assert metrics["Selected Bars"] == 140
    assert metrics["Number of Trades"] == 0
    assert metrics["Total Return [%]"] == 0
    assert metrics["Max Drawdown [%]"] == 0
    assert metrics["Fees [bps]"] == 1
    assert metrics["Position Size [%]"] == 10
    assert "Lifecycle" not in metrics
    with get_db() as db:
        assert db.execute("SELECT COUNT(*) FROM strategy_lifecycles").fetchone()[0] == before
    assert source.read_bytes() == CODE.encode()
    assert candles.read_bytes() == _csv()


@pytest.mark.parametrize("kind", ["cancel", "noninteractive", "traversal", "cost", "naive", "duplicate", "short"])
def test_invalid_or_unapproved_input_never_executes(inputs, monkeypatch, capsys, kind):
    args, _, candles = inputs
    monkeypatch.setattr(cli, "run_strategy_frame_backtest", lambda **kw: pytest.fail("Unexpected execution"))
    if kind == "cancel":
        monkeypatch.setattr("builtins.input", lambda _: "no")
    elif kind == "noninteractive":
        cli.sys.stdin = SimpleNamespace(isatty=lambda: False)
    elif kind == "traversal":
        args[1] = "../research_case"
    elif kind == "cost":
        args[args.index("--fee-bps") + 1] = "nan"
    elif kind == "naive":
        candles.write_bytes(_csv(naive=True))
    elif kind == "duplicate":
        rows = _csv().splitlines()
        rows[2] = rows[1]
        candles.write_bytes(b"\n".join(rows) + b"\n")
    elif kind == "short":
        candles.write_bytes(_csv(199))
    assert cli.main(args) == 2
    assert "BLOCKED:" in capsys.readouterr().out


def test_holdout_uses_existing_engine_window(inputs, capsys):
    args, _, _ = inputs
    args[args.index("--validation-kind") + 1] = "out_of_sample"
    assert cli.main(args) == 0
    metrics = json.loads(capsys.readouterr().out.splitlines()[-1])["metrics"]
    assert metrics["Selected Bars"] == 60
    assert metrics["Validation Kind"] == "out_of_sample"


def test_malformed_ohlc_fails_closed(inputs, capsys):
    args, _, candles = inputs
    candles.write_bytes(_csv().replace(b",100,101,99,100,10", b",100,98,99,100,10", 1))
    assert cli.main(args) == 2
    assert "BLOCKED:" in capsys.readouterr().out
