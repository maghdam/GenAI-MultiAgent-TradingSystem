"""Isolated helper contract: fake vault, temp config, no actual credential reads."""
import json
import os
import tomllib
from types import SimpleNamespace

import pytest

from scripts import studio_proposal_native_auth as auth


TOKEN = "a" * 64
COMMAND = '"C:\\TradeAgent\\python.exe" -I "C:\\TradeAgent\\helper.py" headers'
LEGACY = b'''[mcp_servers.other]
url = "http://localhost:9000/mcp"

[mcp_servers.tradeagent-local-proposal]
url = "http://127.0.0.1:8766/mcp"
bearer_token_env_var = "TRADEAGENT_PROPOSAL_MCP_TOKEN"
enabled_tools = ["propose_studio_draft_for_review"]
default_tools_approval_mode = "prompt"

[other]
enabled = true
'''


@pytest.fixture
def vault(monkeypatch):
    data = {}
    monkeypatch.setattr(auth.store, "_is_windows", lambda: True)
    monkeypatch.setattr(auth.store, "_read_windows_generic_credential", data.get)
    monkeypatch.setattr(auth.store, "_write_windows_generic_credential", data.__setitem__)
    monkeypatch.setattr(auth.store, "_delete_windows_generic_credential", lambda k: data.pop(k, None))
    return data


@pytest.mark.parametrize("raw", [LEGACY, LEGACY.replace(b"\n", b"\r\n"), b"[other]\nenabled = true\n"])
def test_only_target_registration_changes(raw):
    updated = auth.prepare_config(raw, COMMAND)
    before = tomllib.loads(raw.decode())
    expected = before.copy()
    expected["mcp_servers"] = dict(before.get("mcp_servers", {}))
    expected["mcp_servers"][auth.NAME] = {
        "url": auth.URL,
        "http_headers_helper": COMMAND,
        "enabled_tools": ["propose_studio_draft_for_review"],
        "default_tools_approval_mode": "prompt",
    }
    assert tomllib.loads(updated.decode()) == expected
    assert auth.prepare_config(updated, COMMAND) == updated
    assert b"bearer_token_env_var" not in updated


def test_unexpected_registration_rejected_without_vault_change(tmp_path, vault, monkeypatch):
    config = tmp_path / "config.toml"
    raw = LEGACY.replace(b'8766', b'8767')
    config.write_bytes(raw)
    monkeypatch.setattr(auth, "helper_command", lambda: COMMAND)
    with pytest.raises(auth.SetupError, match="unexpected_existing"):
        auth.configure(config)
    assert config.read_bytes() == raw
    assert not vault
    assert list(tmp_path.glob("*.bak")) == []


def test_configure_backs_up_and_reuses_dedicated_credential(tmp_path, vault, monkeypatch, capsys):
    config = tmp_path / "config.toml"
    config.write_bytes(LEGACY)
    monkeypatch.setattr(auth, "helper_command", lambda: COMMAND)
    auth.configure(config)
    first = vault[auth.TARGET]
    assert auth.TOKEN_RE.fullmatch(first)
    assert first.encode() not in config.read_bytes()
    backups = list(tmp_path.glob("*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == LEGACY
    auth.configure(config)
    assert vault == {auth.TARGET: first}
    assert list(tmp_path.glob("*.bak")) == backups
    assert first not in capsys.readouterr().out


def test_helper_outputs_only_protocol_header_to_pipe(vault, monkeypatch, capsys):
    vault[auth.TARGET] = TOKEN
    monkeypatch.setattr(auth.sys.stdout, "isatty", lambda: False)
    assert auth.main(["headers"]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out) == {"Authorization": "Bearer " + TOKEN}
    assert not out.err


@pytest.mark.parametrize("value", [None, "invalid", "B" * 64])
def test_helper_fails_closed_without_valid_credential(vault, monkeypatch, capsys, value):
    if value is not None:
        vault[auth.TARGET] = value
    monkeypatch.setattr(auth.sys.stdout, "isatty", lambda: False)
    assert auth.main(["headers"]) == 2
    out = capsys.readouterr()
    assert not out.out
    assert "BLOCKED" in out.err


def test_interactive_header_dump_refused(vault, monkeypatch, capsys):
    vault[auth.TARGET] = TOKEN
    monkeypatch.setattr(auth.sys.stdout, "isatty", lambda: True)
    assert auth.main(["headers"]) == 2
    out = capsys.readouterr()
    assert not out.out and TOKEN not in out.err


def test_launch_uses_only_vault_and_cleans_environment(vault, monkeypatch):
    vault[auth.TARGET] = TOKEN
    monkeypatch.delenv("TRADEAGENT_PROPOSAL_MCP_TOKEN", raising=False)
    monkeypatch.delenv("TRADEAGENT_ENABLE_DRAFT_PROPOSALS", raising=False)
    seen = []

    def gui():
        seen.append(os.environ["TRADEAGENT_PROPOSAL_MCP_TOKEN"])
        assert os.environ["TRADEAGENT_ENABLE_DRAFT_PROPOSALS"] == "1"

    monkeypatch.setitem(auth.sys.modules, "scripts.studio_proposal_review_gui", SimpleNamespace(main=gui))
    assert auth.main(["launch"]) == 0
    assert seen == [TOKEN]
    assert "TRADEAGENT_PROPOSAL_MCP_TOKEN" not in os.environ
    assert "TRADEAGENT_ENABLE_DRAFT_PROPOSALS" not in os.environ


def test_revoke_only_dedicated_credential(vault, capsys):
    vault.update({auth.TARGET: TOKEN, "other": "untouched"})
    assert auth.main(["revoke"]) == 0
    assert vault == {"other": "untouched"}
    assert TOKEN not in capsys.readouterr().out
