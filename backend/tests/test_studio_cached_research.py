"""Cache-only authenticated research: no actual broker, user files or vault."""
import asyncio
import hashlib
import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from backend import chatgpt_draft_proposal_mcp as gateway
from backend.services import studio_cached_research as research
from scripts import studio_proposal_native_auth as auth

SOURCE = b"import pandas as pd\n\ndef signals(df):\n    return pd.Series(1, index=df.index)\n"
HASH = hashlib.sha256(SOURCE).hexdigest()
REQUEST = dict(strategy="reviewed", source_sha256=HASH, symbol="US30", timeframe="M5",
               num_bars=1000, validation_kind="development_backtest", fee_bps=1,
               slippage_bps=1, spread_bps=2, position_size_pct=10)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    directory = tmp_path / "generated"
    directory.mkdir()
    path = directory / "reviewed.py"
    path.write_bytes(SOURCE)
    database = tmp_path / "test.db"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE strategy_lifecycles(strategy, version, version_hash, stage);
            CREATE TABLE studio_draft_approval_requests(strategy, source_sha256, state);
            CREATE TABLE market_bars(symbol, timeframe, bar_time, open REAL, high REAL,
                                     low REAL, close REAL, volume REAL, fetched_at);
        """)
        db.execute("INSERT INTO strategy_lifecycles VALUES ('reviewed',1,?,'draft')", (HASH,))
        db.execute("INSERT INTO studio_draft_approval_requests VALUES ('reviewed',?,'consumed')", (HASH,))
        start = datetime(2025, 1, 1, tzinfo=UTC)
        rows = []
        for i in range(1001):
            ts = start + timedelta(minutes=5*i)
            p = 40000 + i
            # Last row had not completed when fetched.
            fetched = ts + timedelta(minutes=5 if i < 1000 else 1)
            rows.append(("US30", "M5", ts.isoformat(), p, p+2, p-1, p+1, 100, fetched.isoformat()))
        db.executemany("INSERT INTO market_bars VALUES (?,?,?,?,?,?,?,?,?)", rows)
    monkeypatch.setattr(research, "STRATEGY_DIR", directory)
    monkeypatch.setattr(research, "SETTINGS", SimpleNamespace(db_path=database))
    return path, database


def test_actual_engine_receipt_and_unchanged_files(cache):
    path, database = cache
    before = database.read_bytes()
    result = research.run_cached_studio_research_backtest(**REQUEST)
    assert result["status"] == "completed"
    assert result["source_sha256"] == HASH
    assert len(result["data_sha256"]) == 64
    assert result["observed_bars"] == 1000
    assert result["excluded_potentially_incomplete_bars"] == 1
    assert result["metrics"]["Selected Bars"] == 700
    assert result["metrics"]["Fees [bps]"] == 1
    assert result["metrics"]["Spread [bps]"] == 2
    assert result["metrics"]["Number of Trades"] > 0
    assert result["lifecycle_evidence_recorded"] is False
    assert path.read_bytes() == SOURCE and database.read_bytes() == before


@pytest.mark.parametrize("change,reason", [
    ({"strategy": "../reviewed"}, "invalid_research_request"),
    ({"num_bars": 5001}, "invalid_research_request"),
    ({"validation_kind": "walk_forward"}, "invalid_research_request"),
    ({"fee_bps": float("nan")}, "invalid_cost_assumptions"),
    ({"position_size_pct": 0}, "invalid_position_size"),
    ({"source_sha256": "b"*64}, "saved_source_hash_mismatch"),
    ({"symbol": "EURUSD"}, "insufficient_cached_historical_bars"),
])
def test_rejects_before_execution(cache, monkeypatch, change, reason):
    def forbidden(**kwargs):
        pytest.fail("execution must not happen")
    monkeypatch.setattr(research, "run_strategy_frame_backtest", forbidden)
    with pytest.raises(research.ResearchBlocked, match=reason):
        research.run_cached_studio_research_backtest(**{**REQUEST, **change})


@pytest.mark.parametrize("sql,reason", [
    ("DELETE FROM studio_draft_approval_requests", "independently_reviewed_source_required"),
    ("UPDATE strategy_lifecycles SET stage='retired'", "matching_draft_lifecycle_required"),
    ("UPDATE market_bars SET fetched_at='invalid'", "cached_research_backtest_failed"),
])
def test_invalid_cache_or_review(cache, sql, reason):
    with sqlite3.connect(cache[1]) as db:
        db.execute(sql)
    with pytest.raises(research.ResearchBlocked, match=reason):
        research.run_cached_studio_research_backtest(**REQUEST)


def test_research_opt_in_inventory():
    def propose(strategy, source):
        return {}
    default = asyncio.run(gateway.create_server(propose).list_tools())
    assert {t.name for t in default} == {"propose_studio_draft_for_review"}
    enabled = asyncio.run(gateway.create_server(propose, enable_cached_backtests=True).list_tools())
    assert {t.name for t in enabled} == {"propose_studio_draft_for_review", auth.BACKTEST_TOOL}
    with pytest.raises(ValueError, match="graphical_research_mode_required"):
        gateway.create_server(enable_cached_backtests=True)


def test_exact_config_upgrade_and_revert():
    import tomllib
    command = '"C:\\TradeAgent\\python.exe" -I "C:\\TradeAgent\\helper.py" headers'
    original = b'[other]\nenabled = true\n'
    default = auth.prepare_config(original, command)
    research_mode = auth.prepare_config(default, command, enable_cached_backtests=True)
    parsed = tomllib.loads(research_mode.decode())
    assert parsed["other"] == {"enabled": True}
    assert parsed["mcp_servers"][auth.NAME]["enabled_tools"] == [
        "propose_studio_draft_for_review", auth.BACKTEST_TOOL]
    assert auth.prepare_config(research_mode, command, enable_cached_backtests=True) == research_mode
    assert auth.prepare_config(research_mode, command) == default
