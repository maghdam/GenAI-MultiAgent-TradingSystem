"""Operator-started Windows native TradeAgent research desk.

Reuse the existing vault-backed Codex registration and authenticated chat
research gateway. Optionally start the existing read-only MCP gateway only
when the operator's local backend is already responding. No broker startup,
engine, orders, desktop process launch, new credential mechanism or tunnel.
"""
from __future__ import annotations

import argparse
import http.client
import socket
import subprocess
import sys

from scripts import studio_proposal_native_auth as auth


class DeskBlocked(RuntimeError):
    pass


def require_free_chat_port():
    # Refuse to reconfigure underneath an existing chat gateway or unrelated
    # listener. Actual bind remains the gateway's responsibility.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.bind(("127.0.0.1", 8766))
    except OSError:
        raise DeskBlocked("chat_gateway_port_busy_or_unavailable") from None


def require_backend_ready():
    # Direct fixed loopback HTTP, no proxies, redirects, response body or
    # market-data calls. HTTP readiness is not authentication/owner evidence.
    conn = http.client.HTTPConnection("127.0.0.1", 4000, timeout=2)
    try:
        conn.request("GET", "/docs")
        response = conn.getresponse()
        if response.status != 200:
            raise DeskBlocked("existing_backend_not_ready")
    except (OSError, http.client.HTTPException):
        raise DeskBlocked("existing_backend_not_ready") from None
    finally:
        conn.close()


def start_readonly():
    # Existing lifecycle helper owns port/owner checks and process startup.
    # No execution-policy override; operator's policy still applies.
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
         str(auth.ROOT / "scripts" / "local-mcp-lifecycle.ps1"), "-Action", "Start"],
        cwd=auth.ROOT, check=False,
    )
    if result.returncode != 0:
        raise DeskBlocked("readonly_gateway_start_failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable-chat-research", action="store_true",
                        help="Explicitly configure and launch delegated draft saves and cached research")
    parser.add_argument("--full-source", action="store_true",
                        help="Explicitly permit named exact-source retrieval in this session")
    parser.add_argument("--with-readonly", action="store_true",
                        help="Also start/reuse the existing read-only MCP on an already running backend")
    args = parser.parse_args(argv)
    if not args.enable_chat_research:
        parser.error("--enable-chat-research is required; no implicit startup or configuration")
    try:
        if not auth.store._is_windows():
            raise DeskBlocked("windows_required")
        require_free_chat_port()
        if args.with_readonly:
            require_backend_ready()
        flags = ["--enable-backtests", "--chat-drafts"]
        if args.full_source:
            flags.append("--full-source")
        if auth.main(["configure", *flags]) != 0:
            raise DeskBlocked("native_registration_failed")
        if args.with_readonly:
            start_readonly()
        print("Open a fresh local Codex task after the authenticated listener is ready.", flush=True)
        print("Use existing user-configured authenticated MCP; keep proposal plugin disabled.", flush=True)
        print("Native attachment requires an actual tool response. No trading or cloud connectivity.", flush=True)
        print("Ctrl+C stops the foreground chat gateway; read-only gateway, if started, remains separate.",
              flush=True)
        if auth.main(["launch", *flags]) != 0:
            raise DeskBlocked("chat_gateway_launch_failed")
        return 0
    except DeskBlocked as exc:
        print("BLOCKED:", exc, file=sys.stderr)
    except Exception:
        print("BLOCKED: research_desk_setup_failed", file=sys.stderr)
    print("Earlier registration/read-only startup, if completed, is retained; inspect before retry.",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
