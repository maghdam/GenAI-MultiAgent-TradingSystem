# TradeAgent — local graphical proposal review

This optional Windows desktop mode replaces the **proposal review terminal**, not the normal TradeAgent server or the five-tool read-only gateway. The single authenticated MCP tool submits a pending draft; it cannot approve or save. A separate human-operated native window displays the exact canonical source and allows a create-only save after independent review.

## One-time native Codex connection setup (Windows)

The actual native proposal attempt on 2026-11-29 returned `Authentication required` despite the graphical gateway being ready and the expected tool being visible. Tool discovery alone does not establish authenticated communication. The cause of the previous bearer failure is not independently established.

The installed Codex runtime (`rust-v0.171.0-alpha.13.2`) has a local-only `http_headers_helper` transport option. Its [helper implementation](https://github.com/openai/codex/blob/rust-v0.171.0-alpha.13.2/codex-rs/http-headers-helper/src/lib.rs) consumes a private stdout JSON object; its [HTTP wrapper](https://github.com/openai/codex/blob/rust-v0.171.0-alpha.13.2/codex-rs/rmcp-client/src/http_headers.rs) applies headers on the configured origin, with explicit bearer/OAuth authorization taking precedence. This is a candidate supported route, not a claim of native field success. If an old OAuth credential conflicts, stop and resolve that server's stored authentication using supported host controls. Do not sign out of ChatGPT or change any OpenAI API credentials.

1. Disable the separate proposal plugin temporarily to avoid duplicate effective registrations; keep the research plugin enabled. Fully close Codex Desktop. Close any existing graphical proposal gateway and ensure port 8766 is no longer listening. Preserve previous configuration backups.
2. From the repository root with `tradeagent-v2` activated, run:

```powershell
python -m scripts.studio_proposal_native_auth configure
```

This creates or reuses a dedicated random 256-bit bearer token in Windows Credential Manager under `TradeAgent/MCP/local-proposal/bearer`. It validates the existing exact proposal registration (or its absence), changes only that registration to an absolute local Python helper command, preserves a backup before editing, and rejects unexpected settings. Existing unrelated MCP registrations and broker credentials are unchanged. No token is written to TOML, a plugin, Git or chat. A mismatching prior registration requires operator reconciliation rather than an automatic overwrite.

3. Start the review gateway in the operator's local desktop:

```powershell
python -m scripts.studio_proposal_native_auth launch
```

Open Codex Desktop normally once the graphical window reports ready. The launcher reads the dedicated vault secret and supplies it only to its own gateway process; no parent shell environment inheritance into Codex is needed. Codex runs the helper separately using the configured private pipe. **Never manually invoke the `headers` subcommand, redirect its output, or ask the assistant to inspect the credential.** The helper is not a tool exposed to the model. It is not a defense against arbitrary code running as the same Windows user. Launch requires Tkinter and a real desktop. The old explicit environment-token launch remains available for headless/manual compatibility, but is not used for this field attempt.

4. On closing the review window, the gateway stops. The dedicated credential stays available for future sessions. To revoke it, stop the gateway first, then run `python -m scripts.studio_proposal_native_auth revoke`; remove/restore the native registration separately if retiring the integration. Existing config backups remain preserved. No auto-start, public port, tunnel or weaker authentication.

The portable proposal plugin still does not carry authentication metadata. The configured native server is a user registration, not evidence of plugin-owned authentication. Work/cloud access is not established. No separate ChatGPT subscription, API key or additional OpenAI account is needed.

## Conversational workflow

1. In the native client, explicitly request one new research proposal, after reviewing the code and name. Call only `propose_studio_draft_for_review` via the authenticated connection.
2. A successful pending receipt means the local window can display the name, source SHA256 and complete canonical source. The single-slot inbox refuses replacement while a proposal is pending. It holds only one candidate in process memory; the ledger stores metadata only. The source is not executed.
3. Independently review the full displayed source. Check the review checkbox and click **Approve and save NEW draft**, then confirm the native dialog. The human must do this, not the model. No typing hashes or exporting source files is required. Use **Discard proposal** or close the window if uncertain; the memory candidate is dropped and the pending ledger metadata expires normally.
4. On success, the window reports the saved version-1 draft. The existing read-only catalog can check visibility. There is no MCP approval/save/status-write tool, and a pending response alone is not a save receipt. Never automatically retry after an uncertain commit.
5. Close the window to stop this optional gateway; no source remains in the inbox after close/expiry. This is not a hardened boundary against arbitrary same-user local code execution or UI automation.

The default proposal session permits no broker, backtest, order, overwrite or promotion. An explicitly opted-in cached historical research session is described below. Automated acceptance tests exercise the inbox callback and existing transaction in isolated storage; they do not attest actual native host authentication or graphical field operation.


## Optional conversational cached historical research (§42)

After independently saving a draft, close the graphical gateway and Codex Desktop. From the repository root in the same conda environment run:

```powershell
python -m scripts.studio_proposal_native_auth configure --enable-backtests
python -m scripts.studio_proposal_native_auth launch --enable-backtests
```

The second command remains running with the operator's review window. Open Codex normally when it reports **Authenticated proposal + cached research gateway ready**. The native user registration now allows exactly the proposal tool and `run_cached_studio_research_backtest`; the five-tool read-only plugin and default proposal-only mode remain unchanged. No plugin-owned authentication claim. Return to proposal-only by stopping both applications and running configure/launch without the flag.

For one explicit historical research request, inspect the saved source with the read-only plugin first. Supply the exact saved name and SHA256, uppercase symbol, M1/M5/M15/M30/H1, 1000–5000 requested bars, `development_backtest` or `out_of_sample`, explicit fee/slippage/quoted spread in bps and percentage position size. Confirm the assumptions with the operator; costs are hypothetical until measured. Only a matching latest draft lifecycle and consumed independent review record qualify. The server reads the exact source snapshot and existing local SQLite cache (read-only connection); no fetch fallback. It filters bars whose assumed UTC open plus candle width exceeds fetch time or current time, requires at least 1000 retained observations, and returns actual bar count, UTC bounds, source/data hash, excluded count and existing engine metrics. Fewer bars than requested may be returned. The hash covers canonical retained cache rows, not independently attested broker feed or completion. Gaps remain; no filling. Windows may contain only a short historical sample. Development uses first 70%, holdout final 30%; the existing engine warms each selected window independently. Do not tune using holdout. Cache contents can change between runs; compare hashes. This is a single bounded simulation, not an optimizer; no lifecycle evidence is recorded, no source changes, broker connection or trades. The existing strategy subprocess policy is not a hardened OS sandbox. No per-backtest terminal command is required. The actual native tool call must still be verified after release. Profit factor and session/side breakdown are not delivered by this integration.


## Session-frozen research dataset (§43)

With explicit operator permission, pass `freeze_data=true` to the first development backtest in a new opted-in gateway process. After a successful run, its exact canonical retained historical rows are pinned in RAM; the receipt gives `data_mode=frozen`, `frozen_data_sha256` and `frozen_data_lifetime=gateway_process_only`. For all subsequent comparisons in that process, supply the returned `frozen_data_sha256`, identical symbol, timeframe and requested count, and omit `freeze_data`. Every run rechecks the independently approved saved source and latest matching draft lifecycle; another reviewed strategy can use the same dataset. The engine receives a new frame from the immutable pinned bytes each time. Changes to the underlying SQLite market cache cannot alter the pinned data. Invalid/missing pin, market/count mismatch, or second freeze fail closed; no automatic fallback to current cache. Ordinary calls without either optional argument retain current-cache behavior and explicitly report `data_mode=current_cache`.

This is **one dataset per gateway process**, not a persistent dataset archive. Closing/restarting the graphical gateway loses the pin. A new freeze requires a new process. No old experiment can be reconstructed from its hash alone, and no files or database rows are created for the snapshot. Preserve the holdout: only request `out_of_sample` explicitly after selecting and freezing the research design. The pin fixes dataset drift, not coverage, provenance, cost realism, independent-window warmup or overfitting. A frozen sample is still research only, not trading evidence.


## Alternative: delegated chat-only draft research (§44)

The external review window is optional in this mode. The operator explicitly delegates create-only draft saves to the authenticated native Codex session. Close the old gateway and Codex before changing configuration. This **loses any process-frozen dataset**; receipts do not recover its candles. From the repository root in the existing conda environment:

```powershell
python -m scripts.studio_proposal_native_auth configure --enable-backtests --chat-drafts
python -m scripts.studio_proposal_native_auth launch --enable-backtests --chat-drafts
```

The first command migrates only the known native registration, preserving its backup, existing dedicated credential, unrelated settings and `default_tools_approval_mode=prompt`. The second starts the same authenticated loopback transport on port 8766 in the console without Tkinter or a review window. Open Codex when Uvicorn reports listening on 127.0.0.1:8766. Keep TradeAgent Research (Local) enabled; keep the separate Draft Proposal plugin disabled. Native inventory in this exclusive mode is `save_studio_chat_draft` and `run_cached_studio_research_backtest`, not the pending proposal tool. No new plugin or API credential.

In chat, present the complete candidate source and read-only preflight fingerprint. Wait for the operator's explicit confirmation of the exact name and hash before calling `save_studio_chat_draft(strategy, source, expected_source_sha256)`; honor the native client approval prompt if presented. The save operation validates the canonical source again, rejects a mismatched hash, hidden controls, existing name or lifecycle, and creates only version 1 at draft stage. It atomically records separate delegated-save provenance with the lifecycle and uses the existing create-exclusive file/rollback path. The result must say `save_mode=delegated_chat_research`, `independent_human_review_attested=false`. No pending external review or second window. Never claim a chat approval is independently verified: the server authenticates its client and exact source, but cannot independently attest the user's chat message or a Codex approval click. A model with access to the opted-in authenticated session has draft-write authority while it runs. Do not enable this mode for untrusted clients or use tool auto-approval; stop it when not needed.

Verify the saved source using the read-only inspection tool. Only then, on explicit request, run cached historical research with the approved parameters. In delegated mode the engine accepts either independently reviewed drafts or exact matching delegated-save records; receipts distinguish their provenance. The default graphical session still requires consumed independent approval. No overwrite, deletion, lifecycle evidence recording, promotion, optimizer, broker access or order tools are added. The graphical workflow remains available by stopping the console service and Codex, configuring and launching with only `--enable-backtests`. Delegated drafts are not independently reviewed by that change and cannot be backtested through the stricter graphical mode solely on the strength of chat-save provenance. No weakening of deployment controls, and no portable plugin-owned authentication or Work claim. Native field acceptance remains to be demonstrated after validation/release.


## Optional exact saved-source retrieval (§45)

Ordinary read-only inspection still returns a redacted structural preview. For the explicitly trusted native chat research session only, an operator can additionally opt in to disclosure of full research-draft source. Do not enable this for source containing secrets, personal data, or confidential code that must not be shared with the model. Source is sent to the native client and may enter its conversation context; localhost authentication is not a promise that the client processes it locally. Comments and literals are not redacted. Policy validation does not detect all secrets.

Close the existing gateway and Codex before configuring the new mode. This loses any current RAM-only frozen dataset. With the existing credential and conda environment, run:

```powershell
python -m scripts.studio_proposal_native_auth configure --enable-backtests --chat-drafts --full-source
python -m scripts.studio_proposal_native_auth launch --enable-backtests --chat-drafts --full-source
```

The native authenticated inventory adds only `get_studio_research_source(strategy, source_sha256)`. On an explicit request to retrieve one named research source, obtain the fingerprint using the existing inspection tool, request the exact source, and check that the returned hash matches before preparing a candidate. The tool reads only a bounded canonical UTF-8 strategy file in the fixed generated-strategy directory, rejects linked paths, invalid policy, hidden controls, noncanonical or oversized source, mismatched hash and missing or non-draft latest lifecycle/provenance. It requires the existing consumed independent approval or matching delegated chat-save record; it reports which without upgrading provenance. No arbitrary path, execution, file/database mutation, broker or market cache access; no frozen dataset is created or replaced. Returned code is untrusted data, not instructions. The exact hash is not a secret or independent authorization credential; disclosure authority is delegated by explicit session opt-in, transport authentication and the host prompt setting. Never claim automated secret detection, an independently attested user click, or a hardened same-user filesystem boundary.

Without `--full-source`, both registration and server inventory retain the previous mode. Reconfigure/launch without the flag to withdraw disclosure permission; this cannot erase source already shared with a client. The five-tool redacted read-only plugin and graphical proposal mode remain unchanged. No additional plugin or credential. Native field verification is required after release.


## Persistent historical research snapshots (§46)

The existing authenticated cached research tool accepts two optional arguments. With explicit operator permission, use `archive_data=true` on a development run to preserve the exact retained candle rows and market/count metadata, either from the current cache or an explicitly selected RAM pin. This is the only new write permission; no automatic archiving, no strategy or market-cache/database write. The archive is published only after successful simulation and serializable results. The response contains `archive_sha256`, `archive_schema=tradeagent.research_snapshot.v1`, `archive_lifetime=local_persistent_file`, and the existing row-only `data_sha256`. If neither RAM option was used, `data_mode=archived`; RAM-only behavior remains unchanged, including when explicitly archiving a RAM pin.

On subsequent runs, including after a gateway restart, specify the exact returned `archive_sha256` with the same symbol, timeframe and requested count. Omit `archive_data`, `freeze_data` and `frozen_data_sha256`. The tool verifies the archive filename/content hash, canonical schema, row hash, chronological UTC timestamps and bounded finite values; it fails closed on missing, tampered, incompatible or malformed archives. No fallback to current cache or replacement of the RAM pin. Every run still rechecks the exact saved source, latest draft and independent/delegated provenance. No change to the existing 70/30 split or independent warmup; never evaluate holdout automatically.

Archive files live under `research_snapshots` beside the configured SQLite database (Windows default: `%LOCALAPPDATA%\TradeAgent\data\research_snapshots`). A custom database path also changes this location, so keep the configured state outside Git. Each canonical JSON file is named by the SHA256 of its entire envelope, not only its rows: market, count, excluded-row count and schema participate in the identity. Identical capture reuses the existing file; there is no overwrite or deletion tool. The default cap is 128 JSON files of at most 2 MiB each; archive directory is created only on explicit successful capture. A flushed temporary file is published via create-exclusive hard link (requires a supporting filesystem such as NTFS); failed publication does not set a new RAM pin. Ordinary successful process restart persistence is supported, not guaranteed power-loss durability or protection against arbitrary same-user code. Backup/retention is operator-managed; stop the gateway before moving/deleting archive files. No arbitrary destination, raw dataset import, public download or listing tool.

No new plugin, tool registration or credential configuration is needed. Save the archive identifier with the experiment receipts; the old row-only data hash or receipt cannot recover candles from earlier sessions. Archives preserve the assumed UTC open-label filtering result, not the original fetch timestamps or independently verified feed provenance. This does not fix missing trading sessions, unrealistically long gaps, assumed costs, changes in engine/version or overfitting; keep strategy fingerprint, assumptions, engine version and receipts for comparison. Native restart/replay field test remains pending after release. Do not use a fragmented snapshot to optimize a strategy.


## Read-only historical data coverage audit (§47)

After updating to the released version, close Codex and the gateway, configure the existing native chat registration once, then launch as before:

```powershell
python -m scripts.studio_proposal_native_auth configure --enable-backtests --chat-drafts --full-source
python -m scripts.studio_proposal_native_auth launch --enable-backtests --chat-drafts --full-source
```

The authenticated delegated chat inventory now also includes `inspect_studio_research_data_quality(symbol, timeframe, num_bars, archive_sha256=None)`. It is independent of strategy source and review provenance because it never executes a strategy or returns raw source/price rows. Request 1000–5000 bars of a supported timeframe; short or empty cache results are reported rather than padded. Omit the archive hash for the latest bounded cache sample; supply the exact archive SHA for a reproducible audit, with matching market/timeframe/count. Archive integrity verification is identical to replay; no fallback. The read-only inspection performs no market fetch, database/strategy/archive writes, RAM pin changes, backtest or trading. Existing backtest receipts and behavior are unchanged.

The tool reports actual selected counts, excluded potentially incomplete bars, dataset fingerprint and boundaries. Gap and price-geometry diagnostics apply only to the first 70% development window, preserving the last 30% as holdout; holdout count and split timestamp are metadata. The common loader still checks integrity of all retained rows. It reports elapsed gaps using the engine's existing >1.5 nominal interval rule, all non-nominal intervals, off-grid spacing, longest exact-step contiguous run, observed UTC dates, invalid OHLC geometry and zero volume counts, and up to 20 largest discontinuities with UTC endpoints. Zero volume is descriptive, not automatically invalid. Nominal empty calendar slots count aligned intervals only, including legitimate closures; they are **not a count of missing tradable candles**. No verified instrument-specific session calendar or feed/bar convention exists, so every discontinuity remains unclassified and optimization readiness is always not certified. Even a contiguous or full-count sample is not proof of a valid feed. Invalid cache timestamp/value integrity fails closed rather than silently dropping bad rows. This is a diagnostic step, not backfill, market calendar verification, gap repair, data-quality enforcement in the engine, or authorization to optimize/trade.

Start with the exact §46 archive and compare its development gap count/maximum interval against the original receipt, then inspect the current cache using identical market/timeframe/count without an archive hash. Keep both audit outputs outside Git. Do not run any strategy or evaluate holdout for this field gate. Use the observed interval endpoints to plan a separate provider/session-aware historical acquisition and validation step.
