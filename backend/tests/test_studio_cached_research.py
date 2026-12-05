"""Cache-only authenticated research: no actual broker, user files or vault."""
import asyncio
import hashlib
import json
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
    monkeypatch.setattr(research, "_FROZEN", None)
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
    schema = next(t.input_schema for t in enabled if t.name == auth.BACKTEST_TOOL)
    assert {"freeze_data", "frozen_data_sha256"} <= set(schema["properties"])
    assert not {"freeze_data", "frozen_data_sha256"} & set(schema.get("required", []))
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


def test_frozen_dataset_survives_cache_change_and_strategy_comparison(cache):
    path, database = cache
    first = research.run_cached_studio_research_backtest(**REQUEST, freeze_data=True)
    frozen_hash = first["frozen_data_sha256"]
    assert frozen_hash == first["data_sha256"]
    assert first["data_mode"] == "frozen"
    assert first["frozen_data_lifetime"] == "gateway_process_only"

    # A distinct independently reviewed strategy may use the same frozen data.
    other_source = SOURCE.replace(b"Series(1,", b"Series(-1,")
    other_hash = hashlib.sha256(other_source).hexdigest()
    other = path.with_name("other.py")
    other.write_bytes(other_source)
    with sqlite3.connect(database) as db:
        db.execute("INSERT INTO strategy_lifecycles VALUES ('other',1,?,'draft')", (other_hash,))
        db.execute("INSERT INTO studio_draft_approval_requests VALUES ('other',?,'consumed')", (other_hash,))
        db.execute("DELETE FROM market_bars")
    before = database.read_bytes()

    repeated = research.run_cached_studio_research_backtest(
        **REQUEST, frozen_data_sha256=frozen_hash)
    compared = research.run_cached_studio_research_backtest(
        **{**REQUEST, "strategy": "other", "source_sha256": other_hash},
        frozen_data_sha256=frozen_hash)
    assert repeated == first
    assert compared["data_sha256"] == first["data_sha256"]
    assert compared["source_sha256"] == other_hash
    assert compared["metrics"]["Data Start"] == first["metrics"]["Data Start"]
    assert compared["metrics"]["Data End"] == first["metrics"]["Data End"]
    assert compared["metrics"]["Selected Bars"] == first["metrics"]["Selected Bars"]
    assert database.read_bytes() == before
    assert path.read_bytes() == SOURCE
    assert other.read_bytes() == other_source
    with pytest.raises(research.ResearchBlocked, match="insufficient_cached_historical_bars"):
        research.run_cached_studio_research_backtest(**REQUEST)


def test_frozen_data_denials_and_no_silent_replacement(cache, monkeypatch):
    first = research.run_cached_studio_research_backtest(**REQUEST, freeze_data=True)
    fingerprint = first["data_sha256"]
    pinned = research._FROZEN

    def forbidden(**kwargs):
        pytest.fail("execution must not happen")

    monkeypatch.setattr(research, "run_strategy_frame_backtest", forbidden)
    with pytest.raises(research.ResearchBlocked, match="frozen_data_already_exists"):
        research.run_cached_studio_research_backtest(**REQUEST, freeze_data=True)
    with pytest.raises(research.ResearchBlocked, match="frozen_data_unavailable"):
        research.run_cached_studio_research_backtest(**REQUEST, frozen_data_sha256="b"*64)
    for changed in ({"symbol": "EURUSD"}, {"timeframe": "M15"}, {"num_bars": 1500}):
        with pytest.raises(research.ResearchBlocked, match="frozen_data_market_mismatch"):
            research.run_cached_studio_research_backtest(
                **{**REQUEST, **changed}, frozen_data_sha256=fingerprint)
    with pytest.raises(research.ResearchBlocked, match="invalid_frozen_data_request"):
        research.run_cached_studio_research_backtest(
            **REQUEST, freeze_data=True, frozen_data_sha256=fingerprint)
    assert research._FROZEN is pinned


def test_reuse_rechecks_source_and_approval(cache, monkeypatch):
    first = research.run_cached_studio_research_backtest(**REQUEST, freeze_data=True)
    fingerprint = first["data_sha256"]
    path, database = cache
    path.write_bytes(SOURCE + b"# modified\\n")
    with pytest.raises(research.ResearchBlocked, match="saved_source_hash_mismatch"):
        research.run_cached_studio_research_backtest(**REQUEST, frozen_data_sha256=fingerprint)
    path.write_bytes(SOURCE)
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM studio_draft_approval_requests")
    with pytest.raises(research.ResearchBlocked, match="independently_reviewed_source_required"):
        research.run_cached_studio_research_backtest(**REQUEST, frozen_data_sha256=fingerprint)


def test_failed_run_does_not_pin_dataset(cache, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("engine failure")

    monkeypatch.setattr(research, "run_strategy_frame_backtest", fail)
    with pytest.raises(research.ResearchBlocked, match="cached_research_backtest_failed"):
        research.run_cached_studio_research_backtest(**REQUEST, freeze_data=True)
    assert research._FROZEN is None
    with pytest.raises(research.ResearchBlocked, match="frozen_data_unavailable"):
        research.run_cached_studio_research_backtest(**REQUEST, frozen_data_sha256="a"*64)


def test_frozen_frame_is_independent_and_holdout_explicit(cache):
    first = research.run_cached_studio_research_backtest(**REQUEST, freeze_data=True)
    pinned = research._FROZEN
    scratch = pinned.frame()
    original = scratch.iloc[0, 0]
    scratch.iloc[0, 0] = 1
    assert pinned.frame().iloc[0, 0] == original
    assert first["metrics"]["Selected Bars"] == 700
    holdout = research.run_cached_studio_research_backtest(
        **{**REQUEST, "validation_kind": "out_of_sample"},
        frozen_data_sha256=pinned.sha256)
    assert holdout["metrics"]["Selected Bars"] == 300
    assert holdout["metrics"]["Data Start"] > first["metrics"]["Data End"]
    assert holdout["data_sha256"] == first["data_sha256"]


def test_archive_replay_after_restart_and_cache_deletion(cache, monkeypatch):
    source, database = cache
    before = database.read_bytes()
    first = research.run_cached_studio_research_backtest(**REQUEST, archive_data=True)
    assert first["data_mode"] == "archived"
    assert first["archive_schema"] == research.ARCHIVE_SCHEMA
    assert first["archive_lifetime"] == "local_persistent_file"
    assert first["frozen_data_sha256"] is None
    archive_id = first["archive_sha256"]
    root = database.parent / "research_snapshots"
    path = root / (archive_id + ".json")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == archive_id
    payload = json.loads(raw)
    assert payload["data_sha256"] == first["data_sha256"]
    assert len(payload["rows"]) == 1000
    assert first["metrics"]["Selected Bars"] == 700
    assert database.read_bytes() == before
    assert source.read_bytes() == SOURCE
    # Identical capture reuses the file without replacing it.
    mtime = path.stat().st_mtime_ns
    assert research.run_cached_studio_research_backtest(**REQUEST, archive_data=True) == first
    assert path.stat().st_mtime_ns == mtime
    assert list(root.iterdir()) == [path]

    # Simulate a fresh gateway with no RAM pin or cached candles.
    monkeypatch.setattr(research, "_FROZEN", None)
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM market_bars")
    before = database.read_bytes()
    repeated = research.run_cached_studio_research_backtest(**REQUEST, archive_sha256=archive_id)
    assert repeated == first
    assert research._FROZEN is None
    assert database.read_bytes() == before
    assert path.read_bytes() == raw
    assert source.read_bytes() == SOURCE


def test_archive_existing_ram_pin_without_replacement(cache):
    first = research.run_cached_studio_research_backtest(**REQUEST, freeze_data=True)
    pin = research._FROZEN
    with sqlite3.connect(cache[1]) as db:
        db.execute("DELETE FROM market_bars")
    saved = research.run_cached_studio_research_backtest(
        **REQUEST, frozen_data_sha256=first["data_sha256"], archive_data=True)
    assert saved["data_mode"] == "frozen"
    assert saved["archive_sha256"]
    assert saved["metrics"] == first["metrics"]
    assert research._FROZEN is pin
    restored = research.run_cached_studio_research_backtest(
        **REQUEST, archive_sha256=saved["archive_sha256"])
    assert restored["data_sha256"] == first["data_sha256"]
    assert restored["metrics"] == first["metrics"]
    assert restored["data_mode"] == "archived"
    assert restored["frozen_data_sha256"] is None
    assert research._FROZEN is pin


def test_archive_denies_invalid_missing_tampered_and_mismatched_without_fallback(cache, monkeypatch):
    first = research.run_cached_studio_research_backtest(**REQUEST, archive_data=True)
    aid = first["archive_sha256"]
    path = cache[1].parent / "research_snapshots" / (aid + ".json")
    raw = path.read_bytes()
    monkeypatch.setattr(research, "run_strategy_frame_backtest",
                        lambda **kwargs: pytest.fail("must fail before execution"))
    for changes in (
        {"archive_sha256": "../bad"}, {"archive_data": 1},
        {"archive_sha256": aid, "archive_data": True},
        {"archive_sha256": aid, "freeze_data": True},
        {"archive_sha256": aid, "frozen_data_sha256": first["data_sha256"]},
    ):
        with pytest.raises(research.ResearchBlocked, match="invalid_archive_request"):
            research.run_cached_studio_research_backtest(**REQUEST, **changes)
    for changed in ({"symbol": "EURUSD"}, {"timeframe": "M15"}, {"num_bars": 1500}):
        with pytest.raises(research.ResearchBlocked, match="archive_market_mismatch"):
            research.run_cached_studio_research_backtest(
                **{**REQUEST, **changed}, archive_sha256=aid)
    with pytest.raises(research.ResearchBlocked, match="archive_unavailable"):
        research.run_cached_studio_research_backtest(**REQUEST, archive_sha256="a"*64)
    path.write_bytes(raw + b" ")
    with pytest.raises(research.ResearchBlocked, match="archive_hash_mismatch"):
        research.run_cached_studio_research_backtest(**REQUEST, archive_sha256=aid)
    path.write_bytes(raw)
    # A caller-provided digest is not enough: validate schema and rows too.
    payload = json.loads(raw)
    payload["rows"][1][0] = payload["rows"][0][0]
    invalid = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(invalid).hexdigest()
    path.with_name(digest + ".json").write_bytes(invalid)
    with pytest.raises(research.ResearchBlocked, match="archive_schema_invalid"):
        research.run_cached_studio_research_backtest(**REQUEST, archive_sha256=digest)
    assert research._FROZEN is None


def test_archive_rechecks_saved_source_and_approval(cache):
    first = research.run_cached_studio_research_backtest(**REQUEST, archive_data=True)
    aid = first["archive_sha256"]
    path, database = cache
    path.write_bytes(SOURCE + b"# modified\n")
    with pytest.raises(research.ResearchBlocked, match="saved_source_hash_mismatch"):
        research.run_cached_studio_research_backtest(**REQUEST, archive_sha256=aid)
    path.write_bytes(SOURCE)
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM studio_draft_approval_requests")
    with pytest.raises(research.ResearchBlocked, match="independently_reviewed_source_required"):
        research.run_cached_studio_research_backtest(**REQUEST, archive_sha256=aid)


def test_archive_opt_in_and_failed_engine_leave_no_archive(cache, monkeypatch):
    research.run_cached_studio_research_backtest(**REQUEST)
    root = cache[1].parent / "research_snapshots"
    assert not root.exists()

    def fail(**kwargs):
        raise RuntimeError("engine failure")
    monkeypatch.setattr(research, "run_strategy_frame_backtest", fail)
    with pytest.raises(research.ResearchBlocked, match="cached_research_backtest_failed"):
        research.run_cached_studio_research_backtest(**REQUEST, archive_data=True, freeze_data=True)
    assert not root.exists()
    assert research._FROZEN is None


def test_archive_failed_atomic_publish_cleans_temp_and_does_not_pin(cache, monkeypatch):
    def fail(*args):
        raise OSError("hard links unavailable")
    monkeypatch.setattr(research.os, "link", fail)
    with pytest.raises(research.ResearchBlocked, match="cached_research_backtest_failed"):
        research.run_cached_studio_research_backtest(**REQUEST, archive_data=True, freeze_data=True)
    assert not list((cache[1].parent / "research_snapshots").iterdir())
    assert research._FROZEN is None


def test_archive_count_limit_and_existing_archive_not_overwritten(cache, monkeypatch):
    first = research.run_cached_studio_research_backtest(**REQUEST, archive_data=True)
    root = cache[1].parent / "research_snapshots"
    path = root / (first["archive_sha256"] + ".json")
    original = path.read_bytes()
    monkeypatch.setattr(research, "MAX_ARCHIVES", 1)
    assert research.run_cached_studio_research_backtest(**REQUEST, archive_data=True) == first
    with sqlite3.connect(cache[1]) as db:
        db.execute("UPDATE market_bars SET volume=volume+1")
    with pytest.raises(research.ResearchBlocked, match="archive_count_limit"):
        research.run_cached_studio_research_backtest(**REQUEST, archive_data=True)
    assert list(root.iterdir()) == [path]
    assert path.read_bytes() == original


def test_archive_arguments_optional_in_existing_tool_schema():
    tools = asyncio.run(gateway.create_server(
        enable_cached_backtests=True, enable_chat_drafts=True, enable_full_source=True).list_tools())
    assert {t.name for t in tools} == {auth.CHAT_DRAFT_TOOL, auth.BACKTEST_TOOL, auth.FULL_SOURCE_TOOL, auth.DATA_QUALITY_TOOL}
    schema = next(t.input_schema for t in tools if t.name == auth.BACKTEST_TOOL)
    assert {"archive_data", "archive_sha256"} <= set(schema["properties"])
    assert not {"archive_data", "archive_sha256"} & set(schema.get("required", []))
