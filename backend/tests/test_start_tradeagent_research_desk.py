"""Launcher orchestration contracts; no real vault, network or processes."""
from types import SimpleNamespace

import pytest

from scripts import start_tradeagent_research_desk as desk


@pytest.fixture
def fake(monkeypatch):
    events = []
    monkeypatch.setattr(desk.auth.store, "_is_windows", lambda: True)
    monkeypatch.setattr(desk, "require_free_chat_port", lambda: events.append("port"))
    monkeypatch.setattr(desk, "require_backend_ready", lambda: events.append("backend"))
    monkeypatch.setattr(desk, "start_readonly", lambda: events.append("readonly"))
    def native(args):
        events.append(args)
        return 0
    monkeypatch.setattr(desk.auth, "main", native)
    return events


def test_explicit_opt_in_before_any_actions(fake):
    with pytest.raises(SystemExit) as exc:
        desk.main(["--full-source", "--with-readonly"])
    assert exc.value.code == 2
    assert fake == []


def test_default_chat_research_no_full_source_or_readonly(fake):
    assert desk.main(["--enable-chat-research"]) == 0
    assert fake == ["port",
                    ["configure", "--enable-backtests", "--chat-drafts"],
                    ["launch", "--enable-backtests", "--chat-drafts"]]


def test_both_existing_gateways_same_mode(fake):
    assert desk.main(["--enable-chat-research", "--full-source", "--with-readonly"]) == 0
    assert fake == ["port", "backend",
                    ["configure", "--enable-backtests", "--chat-drafts", "--full-source"],
                    "readonly",
                    ["launch", "--enable-backtests", "--chat-drafts", "--full-source"]]


@pytest.mark.parametrize("check,flags", [
    ("require_free_chat_port", []),
    ("require_backend_ready", ["--with-readonly"]),
])
def test_preflight_failure_before_configuration(fake, monkeypatch, check, flags):
    def fail():
        raise desk.DeskBlocked("preflight_failed")
    monkeypatch.setattr(desk, check, fail)
    assert desk.main(["--enable-chat-research", *flags]) == 2
    assert not any(isinstance(event, list) for event in fake)


def test_config_failure_prevents_readonly_and_launch(fake, monkeypatch):
    def fail(args):
        fake.append(args)
        return 2
    monkeypatch.setattr(desk.auth, "main", fail)
    assert desk.main(["--enable-chat-research", "--with-readonly"]) == 2
    assert fake == ["port", "backend", ["configure", "--enable-backtests", "--chat-drafts"]]


def test_readonly_failure_prevents_chat_launch(fake, monkeypatch):
    def fail():
        raise desk.DeskBlocked("readonly_gateway_start_failed")
    monkeypatch.setattr(desk, "start_readonly", fail)
    assert desk.main(["--enable-chat-research", "--with-readonly"]) == 2
    assert fake == ["port", "backend", ["configure", "--enable-backtests", "--chat-drafts"]]


def test_nonwindows_denied(fake, monkeypatch):
    monkeypatch.setattr(desk.auth.store, "_is_windows", lambda: False)
    assert desk.main(["--enable-chat-research"]) == 2
    assert fake == []


@pytest.mark.parametrize("status", [200, 302, 401, 503])
def test_backend_readiness_fixed_get_no_followup(monkeypatch, status):
    events = []
    class Connection:
        def __init__(self, host, port, timeout):
            events.append((host, port, timeout))
        def request(self, method, path):
            events.append((method, path))
        def getresponse(self):
            return SimpleNamespace(status=status)
        def close(self):
            events.append("close")
    monkeypatch.setattr(desk.http.client, "HTTPConnection", Connection)
    if status == 200:
        desk.require_backend_ready()
    else:
        with pytest.raises(desk.DeskBlocked, match="existing_backend_not_ready"):
            desk.require_backend_ready()
    assert events == [("127.0.0.1", 4000, 2), ("GET", "/docs"), "close"]


def test_readonly_uses_only_existing_start_lifecycle(monkeypatch):
    def run(args, **kwargs):
        assert args == ["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
                        str(desk.auth.ROOT / "scripts" / "local-mcp-lifecycle.ps1"),
                        "-Action", "Start"]
        assert kwargs == {"cwd": desk.auth.ROOT, "check": False}
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(desk.subprocess, "run", run)
    desk.start_readonly()
