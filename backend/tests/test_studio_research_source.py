"""Isolated authenticated source disclosure: no actual user source or credentials."""
import asyncio
import hashlib
import sqlite3
import tomllib
from types import SimpleNamespace

import httpx
import pytest

from backend import chatgpt_draft_proposal_mcp as gateway
from backend.services import studio_cached_research as research
from scripts import studio_proposal_native_auth as auth

SOURCE = ('import pandas as pd\n\n'
          '# Preserve this research comment.\n'
          'def signals(df):\n'
          '    """Use close observations only."""\n'
          '    return pd.Series(0, index=df["close"].index)\n')
HASH = hashlib.sha256(SOURCE.encode()).hexdigest()


@pytest.fixture
def saved(tmp_path, monkeypatch):
    directory = tmp_path / "generated"
    directory.mkdir()
    database = tmp_path / "isolated.db"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE strategy_lifecycles(strategy, version, version_hash, stage);
            CREATE TABLE studio_draft_approval_requests(strategy, source_sha256, state);
            CREATE TABLE studio_chat_draft_saves(strategy, source_sha256, version);
        """)
        db.execute("INSERT INTO strategy_lifecycles VALUES ('reviewed',1,?,'draft')", (HASH,))
        db.execute("INSERT INTO studio_draft_approval_requests VALUES ('reviewed',?,'consumed')", (HASH,))
        db.execute("INSERT INTO strategy_lifecycles VALUES ('delegated',1,?,'draft')", (HASH,))
        db.execute("INSERT INTO studio_chat_draft_saves VALUES ('delegated',?,1)", (HASH,))
    for name in ("reviewed", "delegated"):
        (directory / (name + ".py")).write_bytes(SOURCE.encode())
    monkeypatch.setattr(research, "STRATEGY_DIR", directory)
    monkeypatch.setattr(research, "SETTINGS", SimpleNamespace(db_path=database))
    sentinel = object()
    monkeypatch.setattr(research, "_FROZEN", sentinel)
    monkeypatch.setattr(research, "run_strategy_frame_backtest",
                        lambda **kwargs: pytest.fail("no execution permitted"))
    return directory, database, sentinel


@pytest.mark.parametrize("name,mode,independent", [
    ("reviewed", "independent_local_review", True),
    ("delegated", "delegated_chat_research", False),
])
def test_exact_unredacted_source_and_provenance_no_market_cache_or_writes(saved, name, mode, independent):
    directory, database, sentinel = saved
    before = database.read_bytes()
    result = research.get_studio_research_source(name, HASH)
    assert result["source"] == SOURCE
    assert hashlib.sha256(result["source"].encode()).hexdigest() == HASH
    assert result["source_sha256"] == HASH
    assert result["source_mode"] == "complete_exact_canonical_source"
    assert result["draft_review_mode"] == mode
    assert result["independent_human_review_attested"] is independent
    assert result["stage"] == "draft" and result["lifecycle_version"] == 1
    assert result["source_bytes"] == len(SOURCE.encode())
    assert result["source_lines"] == len(SOURCE.splitlines())
    assert database.read_bytes() == before
    assert (directory / (name + ".py")).read_bytes() == SOURCE.encode()
    assert research._FROZEN is sentinel
    assert len(list(directory.iterdir())) == 2


@pytest.mark.parametrize("name,fingerprint,reason", [
    ("../reviewed", HASH, "invalid_source_request"),
    ("reviewed.py", HASH, "invalid_source_request"),
    ("reviewed", "A"*64, "invalid_source_request"),
    ("reviewed", "0"*64, "saved_source_hash_mismatch"),
    ("missing", HASH, "saved_source_unavailable"),
])
def test_invalid_request_denied(saved, name, fingerprint, reason):
    with pytest.raises(research.ResearchBlocked, match=reason):
        research.get_studio_research_source(name, fingerprint)


@pytest.mark.parametrize("sql,reason", [
    ("UPDATE strategy_lifecycles SET stage='retired' WHERE strategy='delegated'",
     "matching_draft_lifecycle_required"),
    ("UPDATE studio_chat_draft_saves SET version=2", "approved_or_delegated_draft_required"),
    ("DELETE FROM studio_chat_draft_saves", "approved_or_delegated_draft_required"),
])
def test_stale_or_unapproved_draft_denied(saved, sql, reason):
    with sqlite3.connect(saved[1]) as db:
        db.execute(sql)
    with pytest.raises(research.ResearchBlocked, match=reason):
        research.get_studio_research_source("delegated", HASH)


@pytest.mark.parametrize("source,reason", [
    (SOURCE + "# hidden \u202e\n", "saved_source_not_displayable"),
    (SOURCE + "\n", "saved_source_not_displayable"),
    (SOURCE + "# comment\n"*401, "saved_source_not_displayable"),
    (SOURCE + "#" + "x"*17000 + "\n", "saved_source_size"),
    ("import os\ndef signals(df):\n    return 0\n", "saved_source_read_failed"),
])
def test_exact_hash_not_enough_for_invalid_source(saved, source, reason):
    directory, database, _ = saved
    (directory / "reviewed.py").write_bytes(source.encode())
    fingerprint = hashlib.sha256(source.encode()).hexdigest()
    with sqlite3.connect(database) as db:
        db.execute("UPDATE strategy_lifecycles SET version_hash=? WHERE strategy='reviewed'", (fingerprint,))
        db.execute("UPDATE studio_draft_approval_requests SET source_sha256=?", (fingerprint,))
    with pytest.raises(research.ResearchBlocked, match=reason) as err:
        research.get_studio_research_source("reviewed", fingerprint)
    assert str(err.value) == reason


def test_linked_file_denied_without_os_symlink_privilege(saved, monkeypatch):
    path_type = type(saved[0])
    original = path_type.is_symlink
    monkeypatch.setattr(path_type, "is_symlink",
                        lambda path: path.name == "reviewed.py" or original(path))
    with pytest.raises(research.ResearchBlocked, match="saved_source_unavailable"):
        research.get_studio_research_source("reviewed", HASH)


def test_explicit_inventory_and_unauthenticated_request_denied():
    opts = dict(enable_cached_backtests=True, enable_chat_drafts=True)
    baseline = asyncio.run(gateway.create_server(**opts).list_tools())
    assert {t.name for t in baseline} == {auth.CHAT_DRAFT_TOOL, auth.BACKTEST_TOOL, auth.DATA_QUALITY_TOOL}
    tools = {t.name: t for t in asyncio.run(gateway.create_server(**opts, enable_full_source=True).list_tools())}
    assert set(tools) == {auth.CHAT_DRAFT_TOOL, auth.BACKTEST_TOOL, auth.FULL_SOURCE_TOOL, auth.DATA_QUALITY_TOOL}
    schema = tools[auth.FULL_SOURCE_TOOL].input_schema
    assert set(schema["properties"]) == set(schema["required"]) == {"strategy", "source_sha256"}
    with pytest.raises(ValueError, match="full_source_requires_chat_research_mode"):
        gateway.create_server(enable_full_source=True)
    app = gateway.create_app("a"*64, **opts, enable_full_source=True)

    async def denied():
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 40001))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8766") as client:
            return await client.post("/mcp", json={"method": "tools/call", "params": {
                "name": auth.FULL_SOURCE_TOOL, "arguments": {"strategy": "reviewed", "source_sha256": HASH}}})

    response = asyncio.run(denied())
    assert response.status_code == 401
    assert SOURCE not in response.text


def test_config_migration_and_revert():
    command = '"C:\\TradeAgent\\python.exe" -I "C:\\TradeAgent\\helper.py" headers'
    opts = dict(enable_cached_backtests=True, enable_chat_drafts=True)
    original = b"[other]\nenabled = true\n"
    old_chat = auth.prepare_config(original, command, **opts)
    full = auth.prepare_config(old_chat, command, **opts, enable_full_source=True)
    parsed = tomllib.loads(full.decode())
    assert parsed["other"] == {"enabled": True}
    server = parsed["mcp_servers"][auth.NAME]
    assert server["enabled_tools"] == [auth.CHAT_DRAFT_TOOL, auth.BACKTEST_TOOL, auth.FULL_SOURCE_TOOL, auth.DATA_QUALITY_TOOL]
    assert server["default_tools_approval_mode"] == "prompt"
    assert auth.prepare_config(full, command, **opts, enable_full_source=True) == full
    assert auth.prepare_config(full, command, **opts) == old_chat
    with pytest.raises(auth.SetupError, match="full_source_requires_chat_research_mode"):
        auth.prepare_config(old_chat, command, enable_full_source=True)


def test_explicit_launch_flag(monkeypatch):
    token = "a"*64
    monkeypatch.setattr(auth.store, "_is_windows", lambda: True)
    monkeypatch.setattr(auth.store, "_read_windows_generic_credential", lambda key: token)
    seen = []
    monkeypatch.setattr(gateway, "launch_chat_research",
                        lambda value, **opts: seen.append((value, opts)))
    assert auth.main(["launch", "--enable-backtests", "--chat-drafts", "--full-source"]) == 0
    assert seen == [(token, {"enable_full_source": True})]
