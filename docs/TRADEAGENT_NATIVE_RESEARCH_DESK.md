# TradeAgent native local research desk

One operator command configures the existing Windows-vault Codex registration
and launches the authenticated delegated chat research gateway. Optionally
start/reuse the existing read-only MCP gateway against a backend that is
already responding on loopback. No new plugin transport, API billing,
credential mechanism, broker startup, engine or trade authority.

## Start

Use the existing tradeagent-v2 environment. Keep the separate proposal-only
plugin disabled; the authenticated connection uses the proven user-configured
native MCP registration, not plugin-owned authentication. Do not start a second
authenticated gateway. Close an old foreground gateway with Ctrl+C first,
after finishing its current work. Stop/restart clears process-local frozen data;
persistent archives remain available.

From the repository root, for offline saved-source and historical research:

    conda activate tradeagent-v2
    python -m scripts.start_tradeagent_research_desk --enable-chat-research

For exact named source retrieval, explicitly add --full-source. For the full
local desk with the existing TradeAgent backend already safely running and
the Research (Local) plugin enabled, also add --with-readonly:

    python -m scripts.start_tradeagent_research_desk --enable-chat-research --full-source --with-readonly

The latter command does not start the backend or establish a broker session.
It checks only fixed GET /docs readiness (not backend identity), delegates
8765 lifecycle checks to the existing helper, and starts the authenticated
8766 gateway in the foreground. It refuses a busy 8766 port. There is no
automatic desktop launch or readiness claim before the actual listener and
native call; open a fresh local Codex task when the gateway is listening.
A missing backend, unexpected registration, unsupported PowerShell policy
or foreign port owner blocks the requested sequence. No policy bypass.
Configuration uses the existing exact migration/backup and credential helper;
no secrets printed. If a later step fails, earlier successful configuration
or read-only startup remains in place; inspect it before retrying.

## First actual native session

Use the Research (Local) plugin for read-only tools if available in the local
task, and the user-configured authenticated MCP for Studio chat research.
Do not install the proposal-only plugin or create duplicate registrations.
A cached tool inventory is not proof of authentication; require actual
responses.

Paste this prompt for a non-mutating smoke:

> Use only native TradeAgent MCP calls. List the available tool names by
> connector. If the read-only connector is available, call
> list_studio_saved_strategies once. On the authenticated connector call
> inspect_studio_research_data_quality with symbol US30, timeframe M5,
> num_bars 5000 and archive_sha256
> 401a6474e77945eb71c68ab061aeccd9764d24ecd97e02e1e15ea1012a365000.
> Report successful actual responses separately from inventory, source
> quality, and NO TRADE. Do not fetch market candles, start a broker, save
> drafts, retrieve full source, run backtests, evaluate holdout or trade.
> No shell/HTTP/SDK fallback; report BLOCKED for unavailable tools.

The authenticated mode exposes save_studio_chat_draft,
run_cached_studio_research_backtest, inspect_studio_research_data_quality
and optionally get_studio_research_source. The separate read-only plugin
exposes its unchanged five-tool allowlist. Only use full source on an explicit
named request; disclosure may send code to a model. Draft saving remains
create-only, delegated chat consent with prompt approval, not independent
graphical approval. Existing backtests remain cached/archive-only and not
the new provider-store benchmark. No provider benchmark MCP tool is added.

Daily usage: use the read-only Daily Research Desk skill for conditional
US30-first/XAUUSD-second analysis only when market reads are authorized.
Use the authenticated connection separately in that local task for explicitly
requested Studio research; do not reinterpret the read-only skill as write
authority. Keep NO LIVE DATA / NO TRADE when evidence is inadequate. Stop
the foreground authenticated gateway with Ctrl+C. The separate read-only
gateway remains running if started/reused; when safe and explicitly desired,
stop only it using the existing local-mcp-lifecycle.ps1 -Action Stop helper.
No automatic backend or trading shutdown.

## Scope

This is a unified **local workflow**, not a merged portable plugin or a
cloud Work connection. Cloud Work access to the local services remains a
separate unresolved deployment boundary. Do not expose either loopback
listener to a public address, proxy, tunnel or unreviewed remote connector.
No changes to the existing manifests, tool inventories, broker permissions,
auth gate, engine, strategy sandbox or application startup. Actual host
attachment and user experience require field verification, not just tests.

## Verified local workflow and practical daily use (2026-12-10)

The authenticated foreground startup and native archived-quality call have
passed on Windows Codex Desktop 26.1201.5006.0 / runtime 0.174.0-alpha.17.
The returned archive and dataset fingerprints match the prior §46–47 audits;
5000 observed bars, 3500 development and 1500 untouched holdout, 17 development
gaps, optimization not certified. This proves native authenticated research
access, not a profitable strategy or live execution readiness. The separate
proposal plugin was reported enabled alongside the user registration in the
successful session; exact configuration precedence was not proven. Preserve a
working session, do not reinstall or edit its registration merely to diagnose
historical errors. The intended setup for a new configuration remains the
user-configured connection without duplicate registrations.

For a normal offline research day, keep the authenticated launcher terminal
open while using a local Codex task. Use the existing native quality tool for
an explicit archive check if needed; do not repeat the acceptance test every
day. Discuss strategy hypotheses first. Only save a new draft or run a named
historical backtest on explicit operator request, with exact source identity,
archive identity, costs and development-only scope; report insufficient data
or negative performance honestly. Do not use the holdout to select parameters.
The isolated provider-store benchmark is not available via these native tools.

For daily market analysis, the separate 8765 read-only connection requires an
already running backend. If the backend is safely running and the operator
wants to use it, start/reuse only that gateway with the existing
`scripts/local-mcp-lifecycle.ps1 -Action Start` helper from PowerShell. Do not
restart a working 8766 gateway simply to add 8765. If the backend is offline,
do not start it implicitly; normal application startup may initialize broker
services and requires its own operator decision. Fresh prices and market reads
require explicit authorization and verified source/freshness; otherwise report
NO LIVE DATA / NO TRADE. No live orders, account switching or engine activation.

At the end of a research session, Ctrl+C stops the foreground authenticated
gateway. The read-only gateway is separate. After restart, confirm the local
listener and native attachment only if tools are unavailable. A stopped
foreground service cannot serve a new task. Avoid raw credential or log dumps.
Cloud Work, portable plugin consolidation and optional combined startup have
not been field-verified by this acceptance.
