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

No broker, backtest, order, strategy overwrite, or promotion is permitted. Backtesting is a separate upcoming conversational integration. Automated acceptance tests exercise the inbox callback and existing transaction in isolated storage; they do not attest actual native host authentication or graphical field operation.
