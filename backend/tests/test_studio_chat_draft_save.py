"""Delegated chat research: isolated storage, no actual native client or broker."""
import asyncio
import hashlib
import os
import tomllib
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from backend import chatgpt_draft_proposal_mcp as gateway
from backend.services import studio_draft_create as drafts
from backend.services import studio_cached_research as research
from backend.storage import db as db_module
from backend.storage.db import get_db
from scripts import studio_proposal_native_auth as auth

SOURCE = "import pandas as pd\n\ndef signals(df):\n    return pd.Series(1, index=df.index)\n"
HASH = hashlib.sha256(SOURCE.encode()).hexdigest()
REQUEST = dict(strategy="chat_draft", source_sha256=HASH, symbol="US30", timeframe="M5",
               num_bars=1000, validation_kind="development_backtest", fee_bps=1,
               slippage_bps=1, spread_bps=2, position_size_pct=10)


@pytest.fixture
def directory(tmp_path, monkeypatch):
    directory = tmp_path / "generated"
    directory.mkdir()
    monkeypatch.setattr(drafts, "STRATEGY_DIR", directory)
    monkeypatch.setattr(research, "STRATEGY_DIR", directory)
    monkeypatch.setattr(research, "SETTINGS", db_module.SETTINGS)
    monkeypatch.setattr(research, "_FROZEN", None)
    return directory


def count(table):
    with get_db() as db:
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_create_only_distinct_provenance(directory):
    result = drafts.save_studio_chat_draft("chat_draft", SOURCE, HASH)
    assert result["saved"] is True
    assert result["stage"] == "draft"
    assert result["lifecycle_version"] == 1
    assert result["source_sha256"] == HASH
    assert result["save_mode"] == "delegated_chat_research"
    assert result["independent_human_review_attested"] is False
    assert (directory / "chat_draft.py").read_bytes() == SOURCE.encode()
    with get_db() as db:
        row = db.execute("SELECT * FROM studio_chat_draft_saves").fetchone()
        lifecycle = db.execute("SELECT * FROM strategy_lifecycles").fetchone()
        assert (row["strategy"], row["source_sha256"], row["version"]) == ("chat_draft", HASH, 1)
        assert lifecycle["version_hash"] == HASH
        assert lifecycle["stage"] == "draft"
    assert count("studio_draft_approval_requests") == 0
    assert count("strategy_lifecycle_evidence") == 0
    assert count("strategy_lifecycle_transitions") == 0
    with pytest.raises(ValueError, match="strategy_lifecycle_already_exists"):
        drafts.save_studio_chat_draft("chat_draft", SOURCE, HASH)
    assert count("strategy_lifecycles") == 1
    assert count("studio_chat_draft_saves") == 1


@pytest.mark.parametrize("name,source,fingerprint", [
    ("../bad", SOURCE, HASH),
    ("chat_draft", SOURCE, "0"*64),
    ("chat_draft", "import os\ndef signals(df):\n    return 0\n", HASH),
    ("chat_draft", SOURCE + "# hidden \u202e\n",
     hashlib.sha256((SOURCE + "# hidden \u202e\n").encode()).hexdigest()),
])
def test_invalid_save_has_no_side_effect(directory, name, source, fingerprint):
    with pytest.raises(ValueError):
        drafts.save_studio_chat_draft(name, source, fingerprint)
    assert not list(directory.iterdir())
    assert count("strategy_lifecycles") == count("studio_chat_draft_saves") == 0
    assert count("studio_draft_approval_requests") == 0


def test_existing_file_not_overwritten(directory):
    path = directory / "chat_draft.py"
    path.write_bytes(b"existing")
    with pytest.raises(ValueError, match="strategy_name_already_exists"):
        drafts.save_studio_chat_draft("chat_draft", SOURCE, HASH)
    assert path.read_bytes() == b"existing"
    assert count("studio_chat_draft_saves") == count("strategy_lifecycles") == 0


def test_provenance_insert_failure_rolls_back_save(directory):
    with get_db() as db:
        db.execute("""CREATE TRIGGER fail_chat_save BEFORE INSERT ON studio_chat_draft_saves
                    BEGIN SELECT RAISE(ABORT, 'failure'); END""")
        db.commit()
    with pytest.raises(ValueError):
        drafts.save_studio_chat_draft("chat_draft", SOURCE, HASH)
    assert not list(directory.iterdir())
    assert count("studio_chat_draft_saves") == count("strategy_lifecycles") == 0


def test_actual_research_requires_explicit_server_mode_and_matching_provenance(directory):
    drafts.save_studio_chat_draft("chat_draft", SOURCE, HASH)
    start = datetime(2025, 1, 1, tzinfo=UTC)
    rows = []
    for i in range(1000):
        ts = start + timedelta(minutes=5*i)
        p = 40000 + i
        rows.append(("US30", "M5", ts.isoformat(), p, p+2, p-1, p+1, 100,
                     (ts + timedelta(minutes=5)).isoformat()))
    with get_db() as db:
        db.executemany("INSERT INTO market_bars VALUES (?,?,?,?,?,?,?,?,?)", rows)
        db.commit()
    with pytest.raises(research.ResearchBlocked, match="independently_reviewed_source_required"):
        research.run_cached_studio_research_backtest(**REQUEST)
    tool = research.make_cached_research_tool(allow_chat_drafts=True)
    result = tool(**REQUEST, freeze_data=True)
    assert result["draft_review_mode"] == "delegated_chat_research"
    assert result["independent_human_review_attested"] is False
    assert result["data_mode"] == "frozen"
    assert result["metrics"]["Selected Bars"] == 700
    assert result["metrics"]["Number of Trades"] > 0
    assert result["lifecycle_evidence_recorded"] is False
    assert count("strategy_lifecycle_evidence") == 0
    with get_db() as db:
        db.execute("DELETE FROM studio_chat_draft_saves")
        db.commit()
    with pytest.raises(research.ResearchBlocked, match="approved_or_delegated_draft_required"):
        tool(**REQUEST, frozen_data_sha256=result["data_sha256"])


def test_chat_mode_inventory_and_transport_gate():
    server = gateway.create_server(enable_cached_backtests=True, enable_chat_drafts=True)
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert set(tools) == {auth.CHAT_DRAFT_TOOL, auth.BACKTEST_TOOL, auth.DATA_QUALITY_TOOL}
    assert set(tools[auth.CHAT_DRAFT_TOOL].input_schema["properties"]) == {
        "strategy", "source", "expected_source_sha256"}
    assert "allow_chat_drafts" not in tools[auth.BACKTEST_TOOL].input_schema["properties"]
    with pytest.raises(ValueError, match="exclusive_chat_research_mode_required"):
        gateway.create_server(enable_chat_drafts=True)
    with pytest.raises(ValueError, match="exclusive_chat_research_mode_required"):
        gateway.create_server(lambda strategy, source: {}, enable_cached_backtests=True,
                              enable_chat_drafts=True)
    app = gateway.create_app("a"*64, enable_cached_backtests=True, enable_chat_drafts=True)

    async def denied():
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 40001))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8766") as client:
            return await client.post("/mcp", json={"method": "tools/list"})

    assert asyncio.run(denied()).status_code == 401
    assert count("studio_chat_draft_saves") == 0


def test_exact_config_migration_preserves_prompt_and_reverts():
    command = '"C:\\TradeAgent\\python.exe" -I "C:\\TradeAgent\\helper.py" headers'
    original = b"[other]\nenabled = true\n"
    graphical = auth.prepare_config(original, command, enable_cached_backtests=True)
    direct = auth.prepare_config(graphical, command, enable_cached_backtests=True, enable_chat_drafts=True)
    parsed = tomllib.loads(direct.decode())
    assert parsed["other"] == {"enabled": True}
    server = parsed["mcp_servers"][auth.NAME]
    assert server["enabled_tools"] == [auth.CHAT_DRAFT_TOOL, auth.BACKTEST_TOOL, auth.DATA_QUALITY_TOOL]
    assert server["default_tools_approval_mode"] == "prompt"
    assert auth.prepare_config(direct, command, enable_cached_backtests=True, enable_chat_drafts=True) == direct
    assert auth.prepare_config(direct, command, enable_cached_backtests=True) == graphical
    with pytest.raises(auth.SetupError, match="chat_research_mode_requires_backtests"):
        auth.prepare_config(graphical, command, enable_chat_drafts=True)


def test_headless_launch_uses_same_vault_and_no_gui(monkeypatch):
    token = "a"*64
    monkeypatch.setattr(auth.store, "_is_windows", lambda: True)
    monkeypatch.setattr(auth.store, "_read_windows_generic_credential", lambda key: token)
    seen = []
    monkeypatch.setattr(gateway, "launch_chat_research", lambda value: seen.append(value))
    def forbidden():
        pytest.fail("GUI must not be launched")
    monkeypatch.setitem(auth.sys.modules, "scripts.studio_proposal_review_gui", SimpleNamespace(main=forbidden))
    assert auth.main(["launch", "--enable-backtests", "--chat-drafts"]) == 0
    assert seen == [token]
    assert "TRADEAGENT_PROPOSAL_MCP_TOKEN" not in os.environ
