"""Operator-only Codex local MCP credential helper and review launcher.

The helper's stdout is the private protocol pipe consumed by Codex, never a
chat/tool result. No broker credentials, environment inheritance, or network
approval authority. Same-user arbitrary code is outside this trust boundary.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Codex invokes an absolute script with Python -I, independent of its cwd.
sys.path.insert(0, str(ROOT))
from backend.security import credential_store as store

TARGET = "TradeAgent/MCP/local-proposal/bearer"
NAME = "tradeagent-local-proposal"
BACKTEST_TOOL = "run_cached_studio_research_backtest"
CHAT_DRAFT_TOOL = "save_studio_chat_draft"
FULL_SOURCE_TOOL = "get_studio_research_source"
DATA_QUALITY_TOOL = "inspect_studio_research_data_quality"
URL = "http://127.0.0.1:8766/mcp"
TOKEN_RE = re.compile(r"[a-f0-9]{64}\Z", re.ASCII)
LEGACY = {
    "url": URL,
    "bearer_token_env_var": "TRADEAGENT_PROPOSAL_MCP_TOKEN",
    "enabled_tools": ["propose_studio_draft_for_review"],
    "default_tools_approval_mode": "prompt",
}


class SetupError(RuntimeError):
    pass


def read_token():
    token = store._read_windows_generic_credential(TARGET)
    if not isinstance(token, str) or not TOKEN_RE.fullmatch(token):
        raise SetupError("proposal_credential_unavailable")
    return token


def provision():
    previous = store._read_windows_generic_credential(TARGET)
    if previous is not None:
        return read_token()
    token = secrets.token_hex(32)
    store._write_windows_generic_credential(TARGET, token)
    if read_token() != token:
        raise SetupError("proposal_credential_verification_failed")
    return token


def helper_command():
    paths = [str(Path(sys.executable).resolve()), str(Path(__file__).resolve())]
    # cmd.exe parses this string: refuse expansion/metacharacters in paths.
    if any(any(ch in path for ch in '%!&|<>^"\r\n') for path in paths):
        raise SetupError("unsupported_helper_path")
    return f'"{paths[0]}" -I "{paths[1]}" headers'


def prepare_config(raw: bytes, command: str, *, enable_cached_backtests=False,
                   enable_chat_drafts=False, enable_full_source=False) -> bytes:
    if enable_full_source and not enable_chat_drafts:
        raise SetupError("full_source_requires_chat_research_mode")
    if enable_chat_drafts and not enable_cached_backtests:
        raise SetupError("chat_research_mode_requires_backtests")
    current = tomllib.loads(raw.decode("utf-8"))
    servers = current.get("mcp_servers", {})
    desired = {k: v for k, v in LEGACY.items() if k != "bearer_token_env_var"}
    desired["http_headers_helper"] = command
    proposal_only = dict(desired)
    research_mode = {**proposal_only, "enabled_tools": [*LEGACY["enabled_tools"], BACKTEST_TOOL]}
    previous_chat_mode = {**proposal_only, "enabled_tools": [CHAT_DRAFT_TOOL, BACKTEST_TOOL]}
    previous_full_source_mode = {**proposal_only, "enabled_tools": [CHAT_DRAFT_TOOL, BACKTEST_TOOL, FULL_SOURCE_TOOL]}
    chat_mode = {**previous_chat_mode, "enabled_tools": [CHAT_DRAFT_TOOL, BACKTEST_TOOL, DATA_QUALITY_TOOL]}
    full_source_mode = {**previous_full_source_mode, "enabled_tools": [CHAT_DRAFT_TOOL, BACKTEST_TOOL, FULL_SOURCE_TOOL, DATA_QUALITY_TOOL]}
    if enable_full_source:
        desired = full_source_mode
    elif enable_chat_drafts:
        desired = chat_mode
    elif enable_cached_backtests:
        desired = research_mode
    existing = servers.get(NAME)
    if existing == desired:
        return raw
    if existing is not None and existing not in (LEGACY, proposal_only, research_mode, previous_chat_mode,
                                              previous_full_source_mode, chat_mode, full_source_mode):
        raise SetupError("unexpected_existing_proposal_registration")

    assignment = "http_headers_helper = " + json.dumps(command, ensure_ascii=False)
    if existing is None:
        suffix = (
            "\n[mcp_servers." + NAME + "]\n"
            + 'url = "' + URL + '"\n'
            + assignment + "\n"
            + "enabled_tools = " + json.dumps(desired["enabled_tools"]) + "\n"
            + 'default_tools_approval_mode = "prompt"\n'
        )
        updated = raw + suffix.encode("utf-8")
    else:
        # Replace only the known legacy key in the exact prior table.
        source = raw.decode("utf-8")
        header = re.compile(r"(?m)^\s*\[mcp_servers\.tradeagent-local-proposal\][ \t]*\r?$")
        matches = list(header.finditer(source))
        if len(matches) != 1:
            raise SetupError("unexpected_registration_format")
        start = matches[0].end()
        next_header = re.search(r"(?m)^\s*\[", source[start:])
        end = start + next_header.start() if next_header else len(source)
        block = source[start:end]
        old = re.compile(r'(?m)^([ \t]*)bearer_token_env_var[ \t]*=[ \t]*"TRADEAGENT_PROPOSAL_MCP_TOKEN"[ \t]*(?=\r?$)')
        changed, count = old.subn(lambda m: m[1] + assignment, block)
        if existing == LEGACY:
            if count != 1:
                raise SetupError("unexpected_registration_format")
        elif count != 0:
            raise SetupError("unexpected_registration_format")
        if existing["enabled_tools"] != desired["enabled_tools"]:
            lines = re.compile(r"(?m)^([ \t]*)enabled_tools[ \t]*=.*(?=\r?$)")
            changed, count = lines.subn(lambda m: m[1] + "enabled_tools = " + json.dumps(desired["enabled_tools"]), changed)
            if count != 1:
                raise SetupError("unexpected_registration_format")
        updated = (source[:start] + changed + source[end:]).encode("utf-8")

    parsed = tomllib.loads(updated.decode("utf-8"))
    expected = tomllib.loads(raw.decode("utf-8"))
    expected.setdefault("mcp_servers", {})[NAME] = desired
    if parsed != expected:
        raise SetupError("unexpected_config_change")
    return updated


def configure(config: Path, *, enable_cached_backtests=False, enable_chat_drafts=False,
              enable_full_source=False):
    if not config.is_file() or config.is_symlink():
        raise SetupError("codex_config_unavailable")
    raw = config.read_bytes()
    updated = prepare_config(raw, helper_command(), enable_cached_backtests=enable_cached_backtests,
                             enable_chat_drafts=enable_chat_drafts,
                             enable_full_source=enable_full_source)
    provision()  # only after validating the proposed config; never print token
    if updated != raw:
        backup = config.with_name(config.name + ".tradeagent-helper." + secrets.token_hex(8) + ".bak")
        with backup.open("xb") as stream:
            stream.write(raw)
        temp = config.with_name(config.name + ".tradeagent-helper." + secrets.token_hex(8) + ".tmp")
        try:
            with temp.open("xb") as stream:
                stream.write(updated)
            if config.read_bytes() != raw:
                raise SetupError("codex_config_changed")
            os.replace(temp, config)
        finally:
            temp.unlink(missing_ok=True)
    print("Native helper registration configured; dedicated Windows credential available.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("configure", "headers", "launch", "revoke"))
    parser.add_argument("--enable-backtests", action="store_true",
                        help="Explicitly enable bounded cached historical research (configure/launch only)")
    parser.add_argument("--chat-drafts", action="store_true",
                        help="Delegate create-only draft saves to authenticated Codex chat; no review window")
    parser.add_argument("--full-source", action="store_true",
                        help="Opt in to exact unredacted research-draft source disclosure")
    args = parser.parse_args(argv)
    if args.enable_backtests and args.action not in ("configure", "launch"):
        parser.error("--enable-backtests requires configure or launch")
    if args.chat_drafts and (not args.enable_backtests or args.action not in ("configure", "launch")):
        parser.error("--chat-drafts requires configure/launch with --enable-backtests")
    if args.full_source and not args.chat_drafts:
        parser.error("--full-source requires --chat-drafts")
    try:
        if not store._is_windows():
            raise SetupError("windows_required")
        if args.action == "headers":
            # Never execute this manually or use it as a diagnostic command.
            # A same-user process can still capture the pipe, as with any local helper.
            if sys.stdout.isatty():
                raise SetupError("private_protocol_pipe_required")
            print(json.dumps({"Authorization": "Bearer " + read_token()}))
        elif args.action == "configure":
            home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
            configure(home / "config.toml", enable_cached_backtests=args.enable_backtests,
                      enable_chat_drafts=args.chat_drafts, enable_full_source=args.full_source)
        elif args.action == "launch":
            # Only the gateway's own process receives the credential; Codex does
            # not need an inherited env variable.
            os.environ["TRADEAGENT_PROPOSAL_MCP_TOKEN"] = read_token()
            os.environ["TRADEAGENT_ENABLE_DRAFT_PROPOSALS"] = "1"
            try:
                if args.chat_drafts:
                    from backend.chatgpt_draft_proposal_mcp import launch_chat_research

                    if args.full_source:
                        launch_chat_research(os.environ["TRADEAGENT_PROPOSAL_MCP_TOKEN"], enable_full_source=True)
                    else:
                        launch_chat_research(os.environ["TRADEAGENT_PROPOSAL_MCP_TOKEN"])
                else:
                    from scripts.studio_proposal_review_gui import main as gui

                    if args.enable_backtests:
                        gui(enable_cached_backtests=True)
                    else:
                        gui()
            finally:
                os.environ.pop("TRADEAGENT_PROPOSAL_MCP_TOKEN", None)
                os.environ.pop("TRADEAGENT_ENABLE_DRAFT_PROPOSALS", None)
        else:
            store._delete_windows_generic_credential(TARGET)
            print("Dedicated proposal credential removed. Stop any running gateway to invalidate it.")
        return 0
    except Exception:
        # No exception details, source, credential value, or config content.
        print("BLOCKED: local proposal credential/setup failed.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
