"""Opt-in, token-gated, LOCAL-ONLY MCP server for proposals and optional research.

This is an independent port and process from TradeAgent's five-tool
unauthenticated read-only research gateway. By default it has exactly ONE MCP tool, which
creates only an unapproved §33 SQLite proposal record (name/hash/expiry).
An explicitly opted-in graphical session also permits one bounded cached
historical research tool. A separate explicitly delegated native chat mode
permits create-only drafts and cached research instead of proposals. It does
not attest independent approval or authorize promotion or trading.

The transport gate protects HTTP requests; in-process Python/stdio do NOT
confer this authentication boundary and must never be exported as a client.
The caller's Bearer token is an independent, operator-provisioned secret,
never a broker credential and never returned or logged.
"""

from __future__ import annotations

import hmac
import os
import re

from backend.services.studio_draft_approval import (
    DraftApprovalError,
    request_draft_approval,
)

_HOST = b"127.0.0.1:8766"
_PORT = 8766
_MAX_HTTP_BODY_BYTES = 24_576
_TOKEN_RE = re.compile(r"[a-f0-9]{64}\Z", re.ASCII)


def _validate_token(token: object) -> str:
    """Require a full 256-bit independently provisioned local client token."""
    if type(token) is not str or _TOKEN_RE.fullmatch(token) is None:
        raise ValueError("proposal_mcp_token_unavailable")
    return token


def propose_studio_draft_for_review(strategy: str, source: str) -> dict:
    """Create an UNAPPROVED pending correlation ID for a new research draft.

    No source, local path, secret, approval credential or executable code is
    stored by the ledger or returned to the MCP client. The operator must
    independently review a local source file in a separate terminal before
    any subsequent offline approval and save.
    """
    try:
        proposed = request_draft_approval(strategy, source)
    except DraftApprovalError as exc:
        # Fixed codes only; no source, path or upstream exception disclosure.
        raise ValueError(exc.code) from None
    return {
        "status": "pending",
        "request_id": proposed["request_id"],
        "strategy": proposed["strategy"],
        "source_sha256": proposed["source_sha256"],
        "expires_at_epoch": proposed["expires_at_epoch"],
        "warning": (
            "Unapproved proposal only. NO SAVED STRATEGY, BACKTEST, "
            "BROKER CONNECTION OR TRADE. Independent operator review required."
        ),
    }


def create_server(proposal_handler=None, *, enable_cached_backtests=False,
                  enable_chat_drafts=False, enable_full_source=False):
    """Default independent proposal flow; optional delegated chat research mode."""
    # Optional SDK, never imported for normal TradeAgent server startup.
    from mcp.server.mcpserver import MCPServer

    if enable_full_source and not enable_chat_drafts:
        raise ValueError("full_source_requires_chat_research_mode")
    if enable_chat_drafts:
        if proposal_handler is not None or not enable_cached_backtests:
            raise ValueError("exclusive_chat_research_mode_required")
        from backend.services.studio_draft_create import save_studio_chat_draft
        from backend.services.studio_cached_research import (
            inspect_studio_research_data_quality, make_cached_research_tool,
        )

        server = MCPServer("TradeAgent Local Chat Research (Draft Only)")
        server.tool()(save_studio_chat_draft)
        server.tool()(make_cached_research_tool(allow_chat_drafts=True))
        if enable_full_source:
            from backend.services.studio_cached_research import get_studio_research_source

            server.tool()(get_studio_research_source)
        server.tool()(inspect_studio_research_data_quality)
        return server

    server = MCPServer("TradeAgent Local Draft Proposal (Restricted)")
    if proposal_handler is None:
        server.tool()(propose_studio_draft_for_review)
    else:
        # Optional operator-started graphical mode; still proposal-only.
        def propose_studio_draft_for_review_gui(strategy: str, source: str) -> dict:
            """Submit a candidate to the independent local review window. No save or execution."""
            return proposal_handler(strategy, source)

        propose_studio_draft_for_review_gui.__name__ = "propose_studio_draft_for_review"
        server.tool()(propose_studio_draft_for_review_gui)
    if enable_cached_backtests:
        if proposal_handler is None:
            raise ValueError("graphical_research_mode_required")
        from backend.services.studio_cached_research import run_cached_studio_research_backtest
        server.tool()(run_cached_studio_research_backtest)
    return server


async def _send_error(send, status: int) -> None:
    """Do not reflect requests, tokens, Python source or internal details."""
    from starlette.status import HTTP_401_UNAUTHORIZED

    body = b'{"error":"request_denied"}'
    headers = [
        (b"content-type", b"application/json"),
        (b"cache-control", b"no-store"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if status == HTTP_401_UNAUTHORIZED:
        headers.append((b"www-authenticate", b"Bearer"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class _TokenGate:
    """Authenticate the full MCP HTTP transport BEFORE parsing any tool input."""

    def __init__(self, app, token: str) -> None:
        self._app = app
        self._expected = "Bearer " + _validate_token(token)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            # Keep the SDK's own session-manager lifespan intact.
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        if scope.get("path") not in ("/mcp", "/mcp/"):
            await _send_error(send, 404)
            return
        client = scope.get("client")
        # No remote network access, even if a future launcher is misconfigured.
        if not client or client[0] not in ("127.0.0.1", "::1"):
            await _send_error(send, 403)
            return
        headers = scope.get("headers") or []
        host = [value for key, value in headers if key.lower() == b"host"]
        auth = [value for key, value in headers if key.lower() == b"authorization"]
        # Browser origins, alternate/duplicate hosts and duplicate credentials
        # are denied. The private desktop MCP client uses no Origin header.
        if (
            len(host) != 1 or host[0] != _HOST
            or any(key.lower() == b"origin" for key, _ in headers)
        ):
            await _send_error(send, 403)
            return
        if (
            len(auth) != 1 or len(auth[0]) != len(self._expected)
            or not hmac.compare_digest(auth[0], self._expected.encode("ascii"))
        ):
            await _send_error(send, 401)
            return
        await self._app(scope, receive, send)


def create_app(token: str, *, proposal_handler=None, enable_cached_backtests=False,
               enable_chat_drafts=False, enable_full_source=False):
    """Build an explicitly authenticated, independent loopback MCP ASGI app."""
    _validate_token(token)
    server = create_server(proposal_handler, enable_cached_backtests=enable_cached_backtests,
                           enable_chat_drafts=enable_chat_drafts,
                           enable_full_source=enable_full_source)
    app = server.streamable_http_app(
        stateless_http=True,
        json_response=True,
        max_request_body_size=_MAX_HTTP_BODY_BYTES,
        host="127.0.0.1",
    )
    return _TokenGate(app, token)


def launch_chat_research(token: str, *, enable_full_source=False) -> None:
    """Operator-started console service; no external approval window or auto-start."""
    import uvicorn

    print("Authenticated delegated chat research gateway starting; "
          "new draft saves and cached research only. Ctrl+C to stop.", flush=True)
    if enable_full_source:
        print("Full source disclosure explicitly enabled; do not request secret-bearing source.", flush=True)
    uvicorn.run(
        create_app(token, enable_cached_backtests=True, enable_chat_drafts=True,
                   enable_full_source=enable_full_source),
        host="127.0.0.1", port=_PORT, log_level="info", access_log=False,
    )


def main() -> None:
    """Manual opt-in ONLY; NEVER auto-start with TradeAgent/read-only MCP."""
    if os.environ.get("TRADEAGENT_ENABLE_DRAFT_PROPOSALS") != "1":
        raise SystemExit("BLOCKED: proposal_mcp_not_opted_in")
    try:
        token = _validate_token(os.environ.get("TRADEAGENT_PROPOSAL_MCP_TOKEN"))
    except ValueError:
        raise SystemExit("BLOCKED: proposal_mcp_token_unavailable") from None

    import uvicorn

    uvicorn.run(
        create_app(token),
        host="127.0.0.1",
        port=_PORT,
        log_level="warning",
        access_log=False,
    )


if __name__ == "__main__":
    main()
