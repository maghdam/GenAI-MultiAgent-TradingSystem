# TradeAgent — local graphical proposal review

This optional Windows desktop mode replaces the **proposal review terminal**, not the normal TradeAgent server or the five-tool read-only gateway. The single authenticated MCP tool submits a pending draft; it cannot approve or save. A separate human-operated native window displays the exact canonical source and allows a create-only save after independent review.

## One-time connection prerequisite

The native client must be able to authenticate to the fixed loopback endpoint `http://127.0.0.1:8766/mcp` using the independently provisioned 256-bit bearer token. The portable proposal plugin contains no token, header, or secret substitution. The exact installed host's plugin-owned authentication remains unverified (§37); the user-scoped native MCP registration with `bearer_token_env_var` is a supported candidate, not yet an end-to-end field success. Do not start a second same-name attachment, expose a port, or weaken authentication. Resolve any leftover temporary configuration before another native attempt. Work/cloud access is not established.

Install/update the separate proposal plugin to 0.1.1 using the existing local marketplace procedure. If the portable host cannot supply the secret, a separately configured local client is required; do not use this package as a workaround for missing credentials.

## Operator launch

From the repository root, in the independently operator-controlled environment (the same conda environment as TradeAgent), stop any existing proposal-only gateway before starting this optional mode. The read-only gateway may remain running. The process requires the existing explicit opt-in `TRADEAGENT_ENABLE_DRAFT_PROPOSALS=1` and independently supplied `TRADEAGENT_PROPOSAL_MCP_TOKEN` environment variable. Never print, paste in chat, commit, or place the token in the plugin. The desktop client must receive the corresponding secret through its supported private environment/credential mechanism.

```powershell
conda activate tradeagent-v2
python -m scripts.studio_proposal_review_gui
```

This is an operator startup step, not a per-proposal command; a graphical launcher/shortcut and native connection setup may be arranged after confirming the host works. It requires Tkinter and a real local desktop. Do not launch it in a model's terminal or let the model drive its controls. The existing console mode remains unchanged.

## Conversational workflow

1. In the native client, explicitly request one new research proposal, after reviewing the code and name. Call only `propose_studio_draft_for_review` via the authenticated connection.
2. A successful pending receipt means the local window can display the name, source SHA256 and complete canonical source. The single-slot inbox refuses replacement while a proposal is pending. It holds only one candidate in process memory; the ledger stores metadata only. The source is not executed.
3. Independently review the full displayed source. Check the review checkbox and click **Approve and save NEW draft**, then confirm the native dialog. The human must do this, not the model. No typing hashes or exporting source files is required. Use **Discard proposal** or close the window if uncertain; the memory candidate is dropped and the pending ledger metadata expires normally.
4. On success, the window reports the saved version-1 draft. The existing read-only catalog can check visibility. There is no MCP approval/save/status-write tool, and a pending response alone is not a save receipt. Never automatically retry after an uncertain commit.
5. Close the window to stop this optional gateway; no source remains in the inbox after close/expiry. This is not a hardened boundary against arbitrary same-user local code execution or UI automation.

No broker, backtest, order, strategy overwrite, or promotion is permitted. Backtesting is a separate upcoming conversational integration. Automated acceptance tests exercise the inbox callback and existing transaction in isolated storage; they do not attest actual native host authentication or graphical field operation.
