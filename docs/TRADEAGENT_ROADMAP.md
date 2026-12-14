# TradeAgent — Local Validation & Improvement Roadmap

> Canonical project roadmap. Keep this file in Git and update it with verified implementation/test evidence as work progresses.
>
> **Status legend:** ⬜ Not started · 🟨 In progress · 🧪 Ready to test · ✅ Verified · ⛔ Blocked · ↩ Revisit later

## 0. Operating rule

Work **one item at a time**:

1. Reproduce / establish baseline.
2. Make the smallest coherent change.
3. Run focused tests.
4. Run full regression tests where appropriate.
5. Validate against the real cTrader account or UI when relevant; do not manufacture broker exposure solely for testing.
6. Record evidence below.
7. Mark the item ✅ only after verification.
8. Move to the next item.

Phase 10 supersedes the former permanent demo-only product boundary. The target architecture is account-type neutral: cTrader reports whether each authorized account is Demo or Live, the operator selects the active account, and the same guarded execution/reconciliation pipeline serves either type.

---

## 1. Current verified baseline

| Area | Status | Evidence / note |
|---|---|---|
| Engine background loop | ✅ | `running=True`, `loop_active=True`, 3 watched, no runtime error after restart |
| Demo order routing | ✅ | XAUUSD, US30, NAS100 demo orders opened in cTrader |
| Lot-size conversion | ✅ | Fresh demo trades use 0.10 lot as configured |
| Broker SL/TP synchronization | ✅ | Broker target precision/repair and unprotected-position fail-safe are implemented and regression-tested; live routing remains blocked |
| Broker close detection | ✅ | Local positions close when broker position disappears |
| Broker realized P&L | ✅ | Journal reconciled to cTrader closing deals; NAS100 -2.71, US30 -0.73, XAUUSD -9.24 example matched cTrader total -12.68 CHF |
| Broker close price/time | ✅ | Closing deal execution price/time persisted from cTrader |
| Dashboard local time | ✅ | UTC backend timestamps now display in local browser time |
| Cooldown / confidence gating | ✅ | 75%/71% XAUUSD signals correctly rejected during 30-minute cooldown; later 67% signal executed after cooldown expired |
| SQLite persistence | ✅ | Runtime DB moved outside synchronized Google Drive worktree |
| Git / source of truth | ✅ | Canonical repository is on local C: storage and synchronized with GitHub `main`; roadmap is now tracked in `docs/TRADEAGENT_ROADMAP.md` |
| Full backend test suite | ✅ | Full backend suite passes on the canonical repository after readiness/test-environment fixes |
| Frontend production build | ✅ | Vite production build passes (699 modules in the latest verified runs) |

---

## 2. Phase 0 — Restore a clean test baseline

### 0.1 Investigate Python / pytest path contamination
**Status:** ✅

Observed full-suite failure paths reference:

`G:\My Drive\Software\GenAI-MultiAgent-TradingSystem - V2\backend\tests\...`

while the active repository is:

`G:\My Drive\Software\GenAI-MultiAgent-TradingSystem`

This may indicate an old editable install, `PYTHONPATH`, package import, or environment path still points at the previous `- V2` copy.

**Checks**
- [x] Migrate the canonical repository out of the old Google Drive worktree.
- [x] Reinstall the editable backend package from the canonical C: repository.
- [x] Confirm full-suite execution resolves against the canonical repository.
- [x] Confirm the full backend suite passes.

**Done when**
- Full-suite traceback paths point only to the canonical repository.
- No imports resolve from the old `- V2` folder.

### 0.2 Update demo workflow tests for strict broker readiness
**Status:** ✅

Current production execution intentionally defers demo trading unless the cTrader account/symbol is confirmed ready. The failing workflow tests do not currently mock this new readiness gate.

**Tasks**
- [x] Mock `get_demo_symbol_execution_readiness()` as ready in the happy-path/failure-routing tests.
- [x] Ensure the "order failure" test reaches `place_demo_market_order()` rather than stopping at readiness.
- [x] Ensure the engine test uses a fresh/current bar or mocks readiness as needed.
- [x] Add regression coverage for not-ready demo execution → deferred/retryable behavior.

**Done when**
- `python -m pytest backend/tests -q` passes completely.
- Focused demo workflow tests explicitly cover both ready and not-ready states.

### 0.3 Confirm frontend production build
**Status:** ✅

- [x] `npm --prefix frontend run build`
- [x] Production build completed successfully in repeated local and CI runs.

---

## 3. Phase 1 — Execution safety & broker truth

### 1.1 Hard failsafe for unprotected demo positions
**Priority:** P0  
**Status:** ✅

Observed event:

`ctrader_demo_order_unprotected`

Current behavior retries broker protection. Add a bounded retry/failsafe policy so a demo position cannot remain indefinitely without verified SL/TP.

**Target behavior**
1. Order opens.
2. Attempt SL/TP attach/verification.
3. Retry for a short bounded interval.
4. If still unprotected, close the **demo** broker position and verify closure.
5. Persist a high-severity incident/audit trail.

**Tests**
- [x] Immediate protection success.
- [x] Delayed/repair path covered.
- [x] Repeated protection failure → broker fail-safe close.
- [x] Broker close failure → critical/audited state with local tracking retained; no false local closure.

### 1.2 Broker position ID as primary reconciliation identity
**Priority:** P0/P1  
**Status:** ✅

Broker position IDs are now persisted. Replace remaining symbol+direction matching with broker-position-ID matching wherever possible.

**Done when**
- Exact `broker_position_id` is primary.
- Symbol+direction is only a recovery fallback.
- Multiple same-direction positions cannot be confused.

### 1.3 Broker account currency / balance / equity synchronization
**Priority:** P0  
**Status:** ✅

Recent execution intent details showed `account_currency=USD` and `starting_equity_amount=100000`, while the cTrader demo statement is CHF-denominated.

**Target separation**
- **cTrader demo mode:** broker-reported account currency and balance/equity drive monetary risk calculations.
- **Pure paper mode:** configurable virtual starting equity remains available.

**Validate**
- [x] Deposit/account currency (real demo account verified as CHF).
- [x] Balance/equity (real broker snapshot verified).
- [x] Daily loss budget derived from broker equity.
- [x] Risk-per-trade amount uses the broker monetary basis.
- [x] Auto sizing uses the broker monetary basis.
- [x] Cross-currency valuation covered by automated tests.

### 1.4 Broker ledger completeness
**Priority:** P1  
**Status:** ✅

- [x] Legacy missing-deal case is fail-safe: never fabricate broker P&L.
- [x] Partial-close ledger/reconciliation support implemented and regression-tested.
- [x] Multiple closing deals are weighted/summed correctly in automated tests.
- [x] Commission/swap/conversion fees are reflected in broker net P&L.
- [x] Broker deal IDs are ingested idempotently so a deal cannot be counted twice.
- [x] Real cTrader demo partial-close field verification.
  - Verified 2026-10-06 on normal TradeAgent-managed XAUUSD local `109` / broker `57783302` on verified Demo account `44089601`.
  - Broker quantity was `0.10`; the operator partially closed exactly `0.05` through cTrader, leaving `0.05` open on the same canonical broker position ID.
  - TradeAgent synchronized the residual tracker to quantity `0.05`, realized P&L `36.29 CHF`, and `realized_pnl_source=ctrader_deal_partial`.
  - The partial-close audit recorded `status=partial_close_synced`, `previous_quantity=0.1`, `remaining_quantity=0.05`, `inserted_deals=1`, `total_closed_lots=0.05`, `required_closed_lots=0.05`, and `tracked_initial_quantity=0.1`.
  - Reconciliation remained healthy with `id_match`, and the residual broker position remained fully protected with 100% protection coverage.
  - Local docs-only staging validation passed on `9b127bf`; PR #99 CI #397 passed the normal backend/frontend CI contract before this verification update.

---

## 4. Phase 2 — Trade workspace & operator UX

### 2.1 Show actual rejection reason in Trade Journal
**Priority:** P1  
**Status:** ✅

Replace generic:

`Signal rejected by V2 risk engine.`

with useful summaries such as:
- `Rejected - XAUUSD in 30-minute cooldown.`
- `Rejected - confidence 54% < minimum 60%.`
- `Rejected - max daily trade count reached.`
- `Rejected - daily loss cap reached.`
- `Rejected - stale M5 market bar.`

Keep full structured details available in Intents/Incidents.

**Verification evidence (2026-09-27)**
- Focused `backend/tests/test_engine_intents.py -q`: 23 passed.
- Full `backend/tests -q`: passed.
- GitHub CI: passed.
- Runtime manual rejection: XAUUSD 0.001 lot was rejected below broker minimum 0.01 lot with no position opened.
- Trade Journal persisted: `Rejected - Requested quantity is below the symbol minimum of 0.01 lots.`

### 2.2 Clarify signal confidence semantics
**Priority:** P1  
**Status:** ✅

Internal `confidence` values remain deterministic strategy-strength heuristics, not proven win probabilities.

**Implemented**
- [x] Operator-facing analysis, signal, and intent labels use `Signal strength`.
- [x] Tooltips explain that the score is not a calibrated win probability and show the current execution threshold where available.
- [x] System safety configuration names and explains the minimum signal-strength gate.
- [x] Trade Journal threshold rejections use `signal strength` wording while API/database field names remain backward compatible.
- [ ] Display calibrated probability separately only after enough out-of-sample evidence exists.

### 2.3 Position panel broker truth
**Priority:** P1  
**Status:** ✅

Show:
- [x] broker position ID,
- [x] broker entry from a read-only matched cTrader snapshot,
- [x] current broker SL/TP,
- [x] quantity,
- [x] protection status,
- [x] account-currency unrealized P&L from the tracked position,
- [x] broker-sourced realized P&L for partial closes when available,
- [x] last successful broker snapshot timestamp,
- [x] explicit broker identity/sync status without falling back to local values when a persisted cTrader position ID is not found.

**Verification**
- [x] Focused broker-truth/API tests, full backend suite, frontend production build, and CI.
- [x] Real cTrader field observation on the next normal TradeAgent-managed open demo position.
  - Verified 2026-10-06 on naturally opened XAUUSD local `107` / broker `57779123` on verified Demo account `44089601`.
  - The enriched position exposed quantity `0.1`, tracked entry `4131.68`, broker entry `4131.83`, broker SL `4135.97`, broker TP `4123.1`, account currency `CHF`, protection `protected`, broker sync `id_match`, and broker snapshot timestamp `2026-10-06T06:43:58.676505`.
  - The immediately preceding protection-health observation reported broker truth/execution ready, 1/1 assessable position fully protected, and 100% protection coverage for the same broker position.
  - Local docs-only staging validation passed on `174d26e`; PR #98 CI #394 passed the normal backend/frontend CI contract before this verification update.

### 2.4 Journal filtering / drill-down
**Priority:** P2  
**Status:** ✅

Filters:
- [x] execution only,
- [x] rejected signals,
- [x] protection incidents,
- [x] symbol,
- [x] strategy,
- [x] local date,
- [x] broker vs paper.

Drill-down:
- [x] linked intent type/status,
- [x] intent/risk/quantity/sizing reasons,
- [x] broker execution/protection/close details when available,
- [x] raw audit details,
- [x] demo-backed `paper_position_*` rows remain classified as broker-backed when broker metadata is present.

**Verification**
- [x] Local frontend production build.
- [x] Local full backend regression suite.
- [x] GitHub CI frontend production build + full backend suite.

### 2.5 cTrader-style lot-size entry
**Priority:** P1
**Status:** ✅

Keep Trade setup lot entry visually consistent with cTrader while leaving broker/account/symbol contract enforcement in the backend.

**Implemented**
- [x] Replace the misleading four-decimal UI minimum `0.0001` with the normal two-decimal lot-entry floor/step `0.01`.
- [x] Render configured lot values in cTrader-style two-decimal form such as `0.01`, `0.10`, and `1.00`.
- [x] Normalize legacy sub-`0.01` Trade setup values to `0.01` in the editable UI model.
- [x] Do not hard-code broker-specific symbol minima into the display; existing backend broker contract validation remains authoritative at execution.
- [x] Remove the misleading universal frontend `max=100` constraint because broker maxima are contract-specific.

**Verification**
- [x] Focused frontend lot-size test: 3/3 passed locally.
- [x] Local frontend production build passed (702 modules transformed).
- [x] Local browser smoke check confirmed Trade setup now uses the expected two-decimal cTrader-style presentation and no longer shows `0.0001`.
- [x] Local final implementation-head checks passed: exact head `02997a0`, clean working tree, and `git diff --check origin/main...HEAD`.
- [x] GitHub PR #101 CI #404 passed backend + frontend on implementation head `02997a0`.

### 2.6 Chart position / SL / TP overlays
**Priority:** P1
**Status:** ✅

Show active TradeAgent positions directly on the Trade dashboard chart, using the same position truth already shown in the Positions panel.

**Target behavior**
- [x] Overlay every open position for the currently charted symbol, independent of chart timeframe.
- [x] Show the actual position entry line with Buy/Sell direction, quantity, and position identity.
- [x] Show SL and TP price lines for that position when those levels exist.
- [x] For broker-backed positions, use only read-only broker truth: `broker_entry_price`, `broker_stop_loss`, and `broker_take_profit`.
- [x] Never fall back to tracked/local entry or protection values when broker truth for a broker-backed position is unavailable.
- [x] For pure-paper positions, use the local tracked entry/SL/TP values.
- [x] Keep analysis/signal price lines distinct from actual position lines.
- [x] Refresh overlays from the existing status polling path so changed SL/TP or closed positions disappear/update without a separate write path.
- [x] Preserve multiple same-symbol positions rather than collapsing by symbol/direction.

**Verification**
- [x] Focused chart-position truth test passes locally: 4/4.
- [x] Frontend production build passes locally: 703 modules transformed.
- [x] Git diff/worktree checks pass on implementation head `b5a673d`.
- [x] GitHub CI #413 passes on exact implementation head `b5a673d`.
- [ ] Real browser field observation of broker-backed Entry/SL/TP lines remains pending until the next natural open TradeAgent-managed position exists. This is post-merge evidence only; no broker exposure will be manufactured solely for UI testing.

**Verification evidence**
- The focused model test proves broker-backed overlays use broker entry/SL/TP rather than local tracked values, suppress all three lines when broker truth is unavailable, use tracked values only for pure-paper positions, and filter to open positions for the selected symbol.
- The production TypeScript/Vite build passed locally with 703 modules transformed.
- The runtime status probe at validation time returned zero open TradeAgent positions, so no legitimate live chart overlay existed to inspect in the browser.
- PR #104 CI #413 passed the backend/frontend CI contract on `b5a673d`.

**Scope boundary**
This is a read-only Trade-dashboard visualization change. It does not submit/amend/close orders, mutate protection, alter reconciliation or broker identity, change risk/sizing/account selection, arm Live Trading, or modify the global 60% signal-strength threshold.

### 2.7 Chart signal visualization and guarded trade-from-signal
**Priority:** P1
**Status:** ✅

Show automatic analysis signals on the Trade chart and allow an operator to inspect and deliberately submit the exact saved signal snapshot.

**Target behavior**
- [x] Show recent actionable Long/Short analyses as chart markers on the matching symbol/timeframe candle.
- [x] Keep No Trade analyses out of chart markers to reduce clutter.
- [x] Clicking a row in the existing Signals panel focuses that exact saved signal on its symbol/timeframe and preserves its strategy.
- [x] Selected-signal Entry/SL/TP lines use the saved signal snapshot only; do not combine fields with a previous/manual analysis.
- [x] Fix backend-naive UTC timestamp parsing so saved signal markers land on the correct chart candle.
- [x] Show a compact selected-signal card with direction, strength, strategy, timestamp, Entry/SL/TP, and rationale.
- [x] Require a two-step Review -> Confirm interaction before submitting a selected signal from the chart.
- [x] Build selected-signal orders directly from the exact saved symbol/timeframe/strategy/entry/SL/TP/confidence/reasons snapshot plus the operator-selected lot size.
- [x] Keep the normal toolbar Place Trade action disabled while a saved signal is selected, preventing a bypass of the chart review step.
- [x] Preserve all existing backend risk, sizing, account authorization, Demo/Live, Live-arm, protection, and execution gates.
- [x] Clear stale signal/manual-analysis trade context when the operator changes symbol, timeframe, or strategy.
- [x] Limit automatic chart markers to the newest 12 matching actionable signals.

**Verification**
- [x] Focused chart-signal snapshot/marker/order tests pass locally: 6/6.
- [x] Existing chart-position overlay tests still pass locally: 4/4.
- [x] Frontend production build passes locally: 704 modules transformed.
- [x] Browser smoke confirms automatic signal markers, exact clicked-signal Entry/SL/TP display, the selected-signal card, Review -> Confirm staging, Cancel, and clear behavior without submitting an order.
- [x] Git diff/worktree checks pass on implementation head `ab0bd70`.
- [x] GitHub CI #420 passes on exact implementation head `ab0bd70`.

**Verification evidence**
- Local implementation validation on `ab0bd70` passed 6 focused signal tests, 4 existing chart-position regression tests, the TypeScript/Vite production build with 704 modules, clean `git diff --check origin/main...HEAD`, and a clean working tree.
- The first implementation attempt exposed two real defects locally and in CI #417: a Node ESM test-resolution failure for the datetime helper and a `lightweight-charts` marker-plugin generic mismatch. Both were corrected before acceptance; CI #420 passed the repaired exact head.
- Browser validation used an existing XAUUSD M5 short signal with 85% strength. The chart showed the historical `SELL 85%` marker, the selected signal card, and exact saved levels (Entry 4155.85, SL 4160.85, TP 4145.86) with matching selected-signal chart lines.
- The Review step displayed an explicit second-stage confirmation for SHORT 0.01 lots and stated that normal risk, account, protection, and Live-arm gates still apply. The operator used Cancel rather than Confirm order; no broker order was submitted for UI validation.
- After clearing the selected signal, the card and selected Entry/SL/TP lines disappeared while the historical `SELL 85%` marker remained.

**Scope boundary**
This item changes frontend signal visualization/selection and routes an explicit confirmed signal through the existing manual-order API. It does not add a new execution endpoint, bypass existing risk/account/Live-arm gates, enable automatic orders, alter broker protection/reconciliation, or modify the global 60% signal-strength threshold.

---

### 2.8 Canonical completed-trade ledger and filtered realized totals
**Priority:** P1
**Status:** ✅

Separate actual completed trades from the audit/event stream so the operator can answer which trades actually happened, how many, and what was realized without signal/rejection/protection noise.

**Target behavior**
- [x] Make **Completed trades** the default Trade Journal view while retaining the existing audit-event diagnostic views.
- [x] Source completed rows from persisted closed TradeAgent positions rather than the latest-100 audit-event window.
- [x] Preserve broker-deal realized P&L when linked broker deals exist; keep pure-paper estimates explicit.
- [x] Include quantity and manual/automatic opening origin when the opening intent is traceable.
- [x] Support all-recorded-history retrieval for the completed-trade view.
- [x] Filter completed trades by symbol, strategy, local close date, and broker/paper source.
- [x] Show filtered completed-trade count and realized P&L totals without combining account currencies.

**Verification**
- [x] Focused backend journal-export tests pass locally: 10/10.
- [x] Focused frontend journal tests pass locally: 6/6.
- [x] Full backend regression suite passes locally through `scripts/validate.py`.
- [x] Frontend production build passes locally: 705 modules transformed.
- [x] Browser/API field check compared 2026-10-07 cTrader History with the same-date Completed trades view.
- [x] GitHub CI #433 passes on exact implementation head `4009e4c`.

**Verification evidence**
- The new Completed trades view correctly separated actual persisted closed positions from audit/signal noise and displayed filtered trade count plus realized P&L.
- The field check exposed three canonical broker-backed completed trades for 2026-10-07: US30 `-1.59 CHF`, XAUUSD `-0.29 CHF`, and XAUUSD `+4.36 CHF`, totaling `+2.48 CHF`.
- The XAUUSD `+4.36 CHF` row was correctly attributed to **Manual confirm**; the US30 and XAUUSD `-0.29 CHF` rows were attributed to **Automated** execution.
- cTrader History showed four closes for the same date, with an additional XAUUSD `0.10` lot close at `-20.39 CHF`. That broker close is absent from the canonical closed-position ledger, so the cTrader total is `-17.91 CHF` while the canonical TradeAgent total is `+2.48 CHF`.
- This discrepancy is intentionally not hidden or synthesized by the Journal read-model. It is the next separate canonical persistence/reconciliation defect (Phase 2.9).

**Scope boundary**
This item changes the journal/read-model only. It does not synthesize missing broker trades or alter execution/risk/protection behavior. A broker trade still absent from Completed trades is a separate canonical persistence/reconciliation defect.

---

### 2.9 Canonical broker-history completeness and missing-close reconciliation
**Priority:** P1
**Status:** ✅

Investigate and repair the exact identity/persistence path that allowed a real cTrader close to be absent from the canonical TradeAgent completed-position ledger.

**Confirmed field diagnosis**
- [x] cTrader position `57868693`, opening order `73809759`, and closing deal `63499285` identify the missing XAUUSD `0.10` lot / `-20.39 CHF` close exactly.
- [x] The opening broker order carries legacy TradeAgent client id `tradeagent-intent-844`, proving TradeAgent origin rather than external/manual cTrader activity.
- [x] Active SQLite intent `844` is a different 2026-09-25 XAUUSD trade linked to broker position `57330292`; the target broker position/deal is absent from the active DB and all surviving repository-local runtime DBs.
- [x] Therefore the legacy `tradeagent-intent-{local_integer_id}` marker can collide across runtime/database generations. The missing trade's original auto-vs-manual metadata cannot be proved from surviving local state and must remain explicit `unknown` rather than inferred from symbol, quantity, price, or time.

**Target behavior**
- [x] Read bounded account order/deal history and admit recovery only when the exact broker opening order carries a TradeAgent client-order marker.
- [x] Persist a missing closed trade only by immutable broker position/deal identity; repeated reconciliation is idempotent.
- [x] If an exact durable local intent is still linkable by persisted client id or broker position id, restore its strategy/timeframe/manual-auto metadata; otherwise preserve transparent recovered/unknown metadata.
- [x] Never adopt unrelated external/manual cTrader trades merely because symbol, direction, quantity, price, or timestamps look similar.
- [x] Harden new broker submissions with a persisted `tradeagent-intent-{intent_id}-{80-bit suffix}` client id so independent runtime DBs cannot reuse the same broker client-order identity.
- [x] Recovered broker deals remain authoritative for realized P&L and flow through the existing Completed trades Journal.
- [x] Add focused regression coverage for legacy numeric-id collision, exact metadata linkage, external-history rejection, idempotence, Journal visibility, and future client-id uniqueness.

**Acceptance**
- [x] Read-only evidence probes identify the missing broker/local lineage and the surviving-runtime DB collision before code changes.
- [x] Focused Phase 2.9 tests pass locally: 4/4.
- [x] Existing ACK/restart/reconciliation regression passes locally: 36/36.
- [x] Full backend regression suite and frontend production build pass locally through `scripts/validate.py`; frontend build transformed 705 modules.
- [x] Real 2026-10-07 reconcile re-check recovers broker position `57868693` exactly once and the Completed trades view shows 4 broker trades totaling `-17.91 CHF`.
- [x] GitHub CI #437 passes on exact implementation head `82f14d0`.

**Field verification evidence**
- Before recovery, broker position `57868693` had 0 canonical Journal rows.
- The first exact-history reconciliation found 130 TradeAgent-marked broker-history candidates: 107 were already canonical and 23 missing historical broker positions were recovered by immutable broker identity. The target position `57868693` became local position `140`.
- The second reconciliation recovered 0 additional positions and reported all 130 as already tracked, confirming idempotence.
- The recovered target row is exact: broker position `57868693`, deal `63499285`, XAUUSD short `0.10`, entry `4133.41`, exit `4135.86`, authoritative broker-deal P&L `-20.39 CHF`, with source/strategy metadata left explicit as unknown/recovered because the original durable runtime intent no longer survives.
- The same-date Journal now shows the four expected broker closes totaling `-17.91 CHF`, matching cTrader History.
- The interactive validation script's immediate `/broker/accounts` safety probe did not return a usable active-account row and its PowerShell `throw` did not terminate later pasted commands; however, the persisted config selected Demo account `44089601`, the reconciliation itself reached verified broker-history readiness, and the recovered immutable broker IDs/deal exactly match the previously direct-probed Demo-account history. Future operator scripts should set `$ErrorActionPreference = 'Stop'` or wrap safety checks in a terminating script block before any write-capable step.

---

### 2.10 Journal account-realized summary and history range UX
**Priority:** P3
**Status:** ✅

Make the Journal behave like a trading history view: broker account results are emphasized, gain/loss polarity is visible, blank dates mean the full recorded history, and optional inclusive From/To dates narrow the view.

**Target behavior**
- [x] Default the completed-trade source filter to **Broker account** rather than Broker + paper.
- [x] Broker views show one **Account realized** total in the persisted broker account currency when the filtered broker rows resolve to one account currency, colored red for loss and green for gain.
- [x] Paper-simulation rows never contribute to **Account realized**; selecting Paper shows a separately labeled **Paper realized** result.
- [x] If Broker + paper records are explicitly selected, keep the combined row count but compute the account headline from broker rows only and state that paper simulation is excluded.
- [x] Fail visibly instead of adding historical broker rows with different persisted account currencies; true selected-account history requires broker-account identity scoping.
- [x] Replace the single exact close-date filter with inclusive **From** / **To** filters; either side may be blank, and both blank means all recorded history.
- [x] Make **All history** the explicit default state and provide an **All history** control that clears From/To without resetting Symbol/Strategy/Source filters.
- [x] Apply the same local-date range semantics to diagnostic audit views for consistency.
- [x] Reuse existing Journal polarity classes/tokens; do not change broker P&L arithmetic, execution, storage, or risk behavior.

**Verification**
- [x] Focused Journal frontend tests pass locally: 7/7.
- [x] Frontend production build passes locally: 706 modules transformed.
- [x] Browser visual checks confirm realized-summary polarity styling: loss totals render red and gain totals render green.
- [x] Blank From/To shows the full recorded history; the explicit All history control is visible and returns the date range to the all-history state; same-day and bounded-range semantics are covered by the focused inclusive-range tests.
- [x] Broker + paper accounting semantics exclude paper simulation from the broker-account headline.
- [x] Browser all-history check intentionally fails closed with `Account realized unavailable across multiple broker account currencies` rather than inventing a cross-account/cross-currency total.
- [x] GitHub CI #457 passes on exact refreshed head `88baae6`.

**Field evidence**
- The 2026-10-08 single-day Broker account view showed one red `Account realized -2.16 CHF` headline over 13 completed broker trades.
- The blank From/To Broker account view showed the full recorded broker history (153 visible completed trades in the observed browser session), proving the date default itself works. Final browser smoke on refreshed head `88baae6` also confirmed Broker account as the default source, Account realized polarity styling, From-only / To-only / same-day / bounded inclusive ranges, the All history reset behavior, and preservation of Symbol / Strategy / Source while changing the date range.
- The missing all-history amount is therefore not a date-filter defect: historical broker rows span multiple persisted account currencies but do not yet carry broker account identity, so the UI cannot prove which legacy rows belong to the selected cTrader account. This is Phase 2.11.

**Scope boundary**
Trade Journal presentation/filter semantics only. This item does not migrate historical broker rows to account IDs.

---

### 2.11 Broker-account identity scoping for cTrader-style all-history totals
**Priority:** P1
**Status:** ⏳ Next

Make the Journal's Broker account history truly account-scoped so blank From/To can show one authoritative all-history realized total for the selected cTrader account, even when the database contains history from other demo/live accounts.

**Target behavior**
- [ ] Persist immutable broker account identity (account ID and demo/live type where available) on new broker-backed positions/deals and expose it through the Journal export.
- [ ] Backfill legacy broker-backed rows only from exact cTrader account evidence (broker position/deal identity within an authorized account history); never infer account ownership from currency, symbol, price, quantity, or timestamp similarity.
- [ ] Scope the default **Broker account** Journal view to the currently selected cTrader account.
- [ ] Blank From/To means the selected account's complete recorded history and shows one realized total in that account's deposit currency.
- [ ] From/To ranges remain inclusive while preserving selected-account scoping.
- [ ] Rows whose broker account cannot be proven remain explicit/unscoped and are not silently included in a selected-account total.
- [ ] Switching between authorized demo/live accounts changes the Journal account-history scope without rewriting historical ownership.

**Acceptance**
- [ ] Read-only evidence probe maps the current CHF Demo account's legacy broker position/deal IDs to the exact cTrader account before migration.
- [ ] Migration/backfill is idempotent and exact-identity safe.
- [ ] Focused backend Journal/account-identity tests pass locally.
- [ ] Focused frontend Journal tests and production build pass locally.
- [ ] Real browser all-history check for the selected CHF account shows one authoritative Account realized total instead of the mixed-currency warning.
- [ ] GitHub CI passes on the exact implementation head.

---

## 5. Phase 3 — System page acceptance audit

Test every operator control against backend behavior.

### 3.1 Engine lifecycle
- [x] Start.
- [x] Stop.
- [x] Restart.
- [x] One-shot scan.
- [x] Recover.
- [x] Reconcile.
- [x] Restart backend while broker position is open.
  - Verified 2026-10-06 with two normal TradeAgent-managed Demo positions: US30 local `108` / broker `57782376` and XAUUSD local `109` / broker `57783302`.
  - Pre-restart, both positions were canonical `id_match`, broker-protected, and the protection report measured 2/2 fully protected with 100% coverage.
  - The backend process was stopped and relaunched through `run-backend-local.cmd`. Startup briefly reported unavailable lot-size metadata before loading complete broker contract metadata, then re-authorized Demo account `44089601`.
  - Post-restart API confirmation showed engine enabled/scanning, account authorized/verified/execution-ready, 6460 symbols loaded, and the same two broker position IDs still canonical, `protected`, and `id_match` with broker SL/TP preserved.

**Verification**
- [x] Focused lifecycle/API tests.
- [x] Local full backend regression suite.
- [x] Local frontend production build.
- [x] GitHub CI.
- [x] Real cTrader demo field check: backend restart occurred while two normal TradeAgent-managed broker positions were open; both identities and broker protection truth survived recovery. Local docs-only validation passed on staging head `b2048b4`, and PR #97 CI #391 passed the full backend/frontend CI contract before this verification update.

### 3.2 Safety controls
- [x] Kill switch.
- [x] Minimum confidence.
- [x] Cooldown.
- [x] Maximum daily trades.
- [x] Maximum open positions.
- [x] Maximum positions per symbol.
- [x] Daily loss limit.
- [x] Require protective stops.
- [x] Session filter.
- [x] Trading-enabled per watchlist item.

**Verification**
- [x] Focused safety-control acceptance tests.
- [x] Local full backend regression suite.
- [x] Local frontend production build.
- [x] GitHub CI.
- [x] System page exposes all listed global safety controls, including maximum positions per symbol.
- [x] Per-symbol automatic execution remains gated by watchlist `trading_enabled`.

### 3.3 Persistence
- [x] Settings survive backend restart.
- [x] Watchlist survives restart.
- [x] Runtime DB remains in nonsynchronized local path.
- [x] No `.db`, `-wal`, or `-shm` state appears in Git.

**Verification**
- [x] Focused persistence acceptance tests, including close/reopen storage restart.
- [x] Settings and complete watchlist reload unchanged after storage restart.
- [x] Windows default resolves to `%LOCALAPPDATA%\TradeAgent\data\tradeagent.db`.
- [x] Legacy `backend/data/tradeagent.db` has a one-time backup migration path when the new local DB does not yet exist.
- [x] `.gitignore` covers `.db`, `-wal`, `-shm`, and journal state.
- [x] `git ls-files` confirms no SQLite runtime state is tracked.
- [x] Local full backend regression suite.
- [x] GitHub CI.

### 3.4 Status truthfulness
- [x] Connected.
- [x] Demo confirmed.
- [x] Execution ready.
- [x] Symbol metadata ready.
- [x] Engine scanning.
- [x] Model ready.
- [x] Incidents reflect actual current faults, not stale state.

**Verification**
- [x] Focused status-truthfulness acceptance tests.
- [x] Connected, demo-confirmed, execution-ready, symbol-metadata, engine-scanning, and model-ready flags are derived from current broker/runtime/model state.
- [x] Engine scanning is sourced from `runtime.loop_active`, not merely `config.enabled`.
- [x] Current incidents are derived from present faults; historical incidents remain separate audit history.
- [x] Runtime recovery clears stale persisted `last_error` state.
- [x] Local full backend regression suite.
- [x] Local frontend production build.
- [x] GitHub CI.


### 3.5 Compact System operations console
**Priority:** P2
**Status:** ✅

Consolidate the mature System functionality into a calm operator console instead of a long diagnostic document.

**Target behavior**
- [x] Replace the oversized System hero and duplicated status cards with one compact status overview.
- [x] Remove writable cTrader account selection from System; account changes remain on Trade while System shows read-only selected/active truth and mismatch warnings.
- [x] Consolidate readiness into one runtime card with the failing reason visible and full checks available on demand.
- [x] Keep engine Start/Stop on the Trade workspace only; System shows read-only engine state, keeps one-shot scan as a diagnostic action, and moves Reconcile, Recover, and Restart into secondary actions.
- [x] Replace the always-open safety form with a compact saved-settings summary plus an explicit Edit settings modal.
- [x] Preserve runtime-only Live Trading arm/disarm behavior and all existing eligibility guards.
- [x] Consolidate Decision audit, Trade audit, Engine events, Current incidents, and Incident history into one fixed-height tabbed activity panel.
- [x] Keep routine informational incident-history records out of the default operator incident-history tab.
- [x] Preserve all backend broker, risk, execution, persistence, reconciliation, and readiness semantics.

**Acceptance**
- [x] Focused System console tests pass locally: 3/3.
- [x] Frontend production build passes locally: 706 modules transformed.
- [x] Browser smoke confirms the compact desktop layout, read-only account truth, readiness expansion, secondary recovery actions, activity tabs, and the Safety settings modal; Cancel closes without saving.
- [x] Engine Start/Stop is exposed only on Trade; System remains a read-only engine-status and diagnostic/recovery surface.
- [x] Full canonical validation passes locally on implementation head `81cd46a`: complete backend suite plus 706-module frontend production build.
- [x] Git diff/worktree checks are clean on `81cd46a`.
- [x] GitHub CI #442 passes on exact implementation head `81cd46a`.

**Verification evidence**
- The redesigned System page fits the normal operator state into a compact overview, two primary operational panels, and one fixed-height activity area instead of a long stack of full-width diagnostic sections.
- The duplicate cTrader account selector was removed from System; the active Demo account remains visible as read-only truth and account changes stay on Trade.
- The duplicate engine Start/Stop control was removed from System after browser review confirmed Trade already owns the same engine endpoints.
- Safety configuration is summarized by default and edited only through an explicit modal; the existing Live-arm eligibility behavior remains unchanged.
- Current incidents, engine events, trade audit, decisions, and warning/error history share one tabbed diagnostic area; routine informational history is excluded from the operator incident-history tab.
- The browser correctly surfaced a real stale-market warning while the engine was scanning, demonstrating that the compact layout preserves truthful degraded-state visibility rather than hiding it.

**Scope boundary**
This is a frontend information-architecture and presentation change. It does not change broker account selection APIs, cTrader transport, risk calculations, execution policy, engine lifecycle semantics, Live-arm eligibility, persistence, reconciliation, or the global 60% signal-strength threshold.


---

## 6. Phase 4 — Build & Test / Strategy Studio acceptance audit

### 4.1 LLM research workflow
- [x] Chat request.
- [x] Strategy drafting.
- [x] Provider/model selection.
- [x] Failure/fallback path.
- [x] Save strategy.
- [x] Reload saved strategy.

**Verification**
- [x] Focused Strategy Studio LLM workflow acceptance tests.
- [x] Chat requests return research guidance without forcing code generation.
- [x] Strategy drafting returns validated editable source and records the provider/model used.
- [x] Selected provider/model are forwarded into generation.
- [x] LLM generation failure falls back to the built-in safe strategy template path.
- [x] Saved strategies are validated, persisted, and registered as lifecycle `draft`.
- [x] Saved strategy source can be reloaded read-only into the editable draft without importing it into the trusted runtime.
- [x] Local full backend regression suite.
- [x] Local frontend production build.
- [x] GitHub CI.

### 4.2 Generated strategy sandbox
- [x] Normal strategy executes.
- [x] Forbidden imports rejected.
- [x] File/network/system access rejected.
- [x] Timeout enforced.
- [x] Invalid output rejected.
- [x] Resource limits reviewed.

**Verification**
- [x] Focused generated-strategy sandbox acceptance suite: 18 tests passed locally on Windows.
- [x] Normal pandas/numpy strategy executes in an isolated child Python process and returns aligned finite signals.
- [x] Forbidden imports and file/network/system capabilities are rejected before execution.
- [x] Wall-clock execution limit is enforced and capped by `STRATEGY_SANDBOX_MAX_TIMEOUT_SECONDS` (default 30s).
- [x] Non-Series and non-finite outputs are rejected.
- [x] Resource limits: 100 KB source cap, `STRATEGY_SANDBOX_MAX_BARS` (default 20,000), and child-process RSS ceiling via `STRATEGY_SANDBOX_MEMORY_MB` (default 512 MB).
- [x] Memory ceiling verified in GitHub Linux CI and local Windows tests.
- [x] Local full backend regression suite.
- [x] GitHub CI.

### 4.3 Draft backtest correctness
- [x] Fix win-rate calculation.
- [x] Align draft and saved-strategy accounting logic.
- [x] Verify flips, entries, exits and final open trade handling.

**Verification**
- [x] Focused draft-backtest correctness acceptance suite: 3 tests passed locally on Windows.
- [x] Draft win rate is derived from trade-level outcomes instead of being hard-coded to `0.0`.
- [x] Draft and saved-strategy backtests use the same accounting implementation for return, trade count, win rate, average trade, drawdown, Sharpe/SQN, trade frequency, and hold duration.
- [x] Long-to-short flips close the prior trade and open the new direction.
- [x] Explicit flat signals close the active trade.
- [x] A trade already open before the final bar is marked through the final bar; a final-bar-only entry with no holding period is not counted.
- [x] Local full backend regression suite.
- [x] GitHub CI.

### 4.4 Backtest realism
- [x] Fees.
- [x] Slippage.
- [x] Spread assumptions.
- [x] Execution timing / no lookahead.
- [x] Missing bars.
- [x] Time zones/session assumptions.
- [x] Trade-level return math.
- [x] Sharpe calculations.
- [x] Drawdown.
- [x] Hold duration.
- [x] Position sizing.

**Verification**
- [x] Focused Phase 4.4 acceptance suite plus Phase 4.3 accounting regression: 15 tests passed locally on Windows.
- [x] Signals generated from a completed bar execute only at the next bar open; same-bar close information cannot earn the same bar's return.
- [x] Fees and slippage are modeled per transaction; quoted spread is modeled as half-spread per transaction.
- [x] Strategy Studio exposes fee, slippage, spread, and position-size assumptions for both draft and saved-strategy backtests.
- [x] Portfolio allocation is explicit and constrained to greater than 0% and at most 100%; P&L scales with configured position size.
- [x] Long and short P&L use linear CFD-style price-return math rather than reciprocal short returns.
- [x] Open trades are marked to the final close without inventing an unexecuted exit cost.
- [x] Backtest input timestamps are normalized to UTC; duplicate timestamps/invalid OHLC are rejected.
- [x] Missing broker bars are reported as observed gaps and are never synthetically forward-filled; session assumption is broker-observed bars only.
- [x] Total return, trade return, drawdown, Sharpe/SQN, and hold duration are derived from the same mark-to-market equity/accounting path.
- [x] Sharpe uses observed UTC daily equity returns annualized with `sqrt(252)`; trade Sharpe/SQN remain separately reported.
- [x] Hold duration is reported in both bars and elapsed minutes.
- [x] Local full backend regression suite.
- [x] Local frontend production build.
- [x] GitHub CI #65 and #66.

### 4.5 Validation methodology
- [x] Development split.
- [x] 30% out-of-sample holdout.
- [x] Regime/different-market test.
- [x] Walk-forward option.
- [x] Parameter optimization without leakage.
- [x] Minimum sample sizes.

**Verification**
- [x] Development evidence uses the first chronological 70% of the requested dataset; holdout evidence uses the final untouched 30%, with split metadata recorded in the result.
- [x] Development and holdout windows enforce minimum bar counts; lifecycle evidence continues to enforce minimum trade counts.
- [x] Regime evidence must differ from passing development evidence by market/timeframe or use a non-overlapping period; regime sample sufficiency uses the lifecycle trade-count gate.
- [x] Strategy Studio exposes expanding-window walk-forward validation; each fold trains on prior history and evaluates only on a strictly later test window.
- [x] Parameter grids are bounded and selected on development data only; the chosen parameters are evaluated once on the untouched holdout.
- [x] Leakage acceptance case deliberately makes development favor one direction while holdout favors the opposite; parameter selection remains driven solely by development data.
- [x] Focused Phase 4.5/local lifecycle/API acceptance suite: 25 tests passed locally on Windows.
- [x] Local full backend regression suite.
- [x] Local frontend production build.
- [x] GitHub CI #71.

### 4.6 Strategy lifecycle
Validate:

`draft → backtested → validated → paper → eligible`

- [x] Hypothesis required.
- [x] Development evidence.
- [x] OOS evidence.
- [x] Regime evidence.
- [x] Paper evidence.
- [x] Operator/reason required for promotion.
- [x] Source hash/version changes invalidate old evidence appropriately.
- [x] Generated strategy can never jump directly into autonomous execution.

**Verification**
- [x] Focused Phase 4.6 lifecycle/API/execution/recovery acceptance suite: 49 tests passed locally on Windows.
- [x] Promotion remains sequential across `draft → backtested → validated → paper → eligible`.
- [x] A measurable hypothesis plus passing development, holdout, regime, and paper evidence are required at the appropriate promotion gates.
- [x] Promotion requires a named operator and non-empty audit reason at both API and service boundaries.
- [x] Source edits create a fresh lifecycle version at `draft`; prior evidence and transitions remain attached to the old source hash.
- [x] Governed paper positions persist the exact lifecycle source hash, including cTrader demo tracker recovery.
- [x] Paper evidence is calculated only from closed positions carrying the current lifecycle source hash; older-version paper trades cannot satisfy a new version's gate.
- [x] Generated strategy files remain research/backtest artifacts and are not imported into the trusted runtime strategy registry.
- [x] The central execution risk gate rejects lifecycle-governed strategies before `paper` and allows only the current source version at `paper`/`eligible`.
- [x] Local full backend regression suite.
- [x] Local frontend production build.
- [x] GitHub CI #76 on implementation head `a82f2312`.

### 4.7 Compact Strategy Studio workflow
**Priority:** P2
**Status:** ✅ Verified

Turn the mature Build & Test functionality into a compact day-to-day strategy research workspace while preserving backtest accounting, lifecycle governance, sandboxing, deployment restrictions, broker routing, risk controls, and the global 60% signal-strength threshold.

**Target behavior**
- [x] Replace the oversized Build & Test hero with a compact research-workspace header.
- [x] Remove the manual Vertical / Side-by-side layout selector; use one responsive layout automatically.
- [x] Keep provider/model controls available under compact **AI settings** rather than permanently occupying the chat header.
- [x] Present lifecycle progression prominently as `draft → backtested → validated → paper → eligible`.
- [x] Keep hypothesis, evidence, blockers, paper evidence, and promotion controls attached to the governed lifecycle.
- [x] Put Strategy Assistant and editable Strategy Workspace side by side on desktop, stacking responsively on smaller screens.
- [x] Separate saved-strategy management from backtest setup.
- [x] Group symbol, timeframe, bars, validation method, and execution-cost/sizing assumptions into one explicit Backtest section.
- [x] Keep assumptions collapsed until requested, expand them inline without overlapping results, and move Raw JSON behind secondary result options.
- [x] Keep advanced event-outcome calibration / shadow replay hidden until the operator explicitly opens **Advanced evidence**.
- [x] Preserve existing Strategy Studio API, saved-source, backtest, lifecycle, sandbox, and deployment semantics.

**Acceptance**
- [x] Focused Strategy Studio presentation tests pass locally: 3/3.
- [x] Frontend production build passes locally: 707 modules.
- [x] Browser smoke confirms the compact workspace, AI settings, lifecycle visibility, inline assumptions, draft/refinement flow, backtest controls, and result presentation during real XAUUSD M5 development runs; saved-source behavior remains covered by the focused Studio backend acceptance suite.
- [x] Existing Strategy Studio workflows remain functional against the running backend, including draft creation, deterministic fallback, draft refinement, realistic-cost development backtesting, and next-bar-open execution.
- [x] Full canonical validation passes locally on Windows.
- [x] GitHub CI #485 passes on implementation head `3375256f43269f102ca1973e7cecd3a709732d66`.

**Verification evidence**
- Local focused backend validation on `3375256f`: 27/27 Studio/Ollama resilience tests passed.
- Local focused frontend Strategy Studio presentation tests: 3/3 passed.
- Local production build completed with 707 modules; `python scripts\\validate.py` passed the full backend suite plus frontend production build.
- The working tree and `git diff --check origin/main...HEAD` were clean after validation.
- Real browser use exercised a new XAUUSD M5 draft, AI model selection, Ollama failure handling, deterministic fallback, structural draft refinement, inline cost/sizing assumptions, Development 70% backtesting, and results display.
- Field testing exposed and corrected four narrow Studio-generation robustness defects on this PR: negated optimize/backtest text no longer misroutes chat requests; code generation has an independent 90-second timeout; Ollama models that reject the `think` option retry without it; and recognized current-draft refinements can use a syntax-safe deterministic fallback.
- The development research result was deliberately not promoted: with fee 1 bps, slippage 1 bps, spread 2 bps, and 100% normalized research sizing, the refined EMA50/RSI14 draft remained negative on the rolling development sample. Holdout data was not used for tuning or selection.

**Scope boundary**
The intended scope remains compact Strategy Studio information architecture and presentation. Real browser validation exposed narrow generation-routing/timeout/fallback defects, so this PR also hardens only those Studio research-generation paths. It does not change backtest accounting or validation methodology, lifecycle promotion rules, generated-strategy sandboxing, paper-evidence rules, execution eligibility, broker routing, risk controls, or the global 60% signal-strength threshold.

### 4.8 Explicit flat-target runtime semantics
**Priority:** P1
**Status:** ✅ Verified

Add the missing runtime meaning required before a Strategy Studio target-position strategy can ever be integrated safely. Strategy Studio uses `+1 / -1 / 0` target positions, where `0` means **flat**, while the existing runtime `no_trade` signal deliberately means **hold/do nothing**. These meanings must remain distinct.

**Target behavior**
- [x] Add an explicit runtime `flat` signal without changing existing `no_trade` hold semantics.
- [x] When a tracked position exists, `flat` is a risk-reducing close intent rather than an opposite-direction flip.
- [x] A `flat` target with no open position is a no-op and never creates a new order.
- [x] Flat exits are not blocked by entry-only gates such as minimum signal strength, required entry stops, session entry filters, or the kill switch.
- [x] Pure-paper flat exits close the tracked position with explicit `strategy_flat` provenance.
- [x] cTrader flat exits use the existing verified broker-close safety path and never submit an opposite market order.
- [x] Frontend/API analysis types accept `flat` without turning it into a manual Buy/Sell action.

**Acceptance**
- [x] Focused flat-signal risk tests pass locally.
- [x] Focused paper/cTrader execution tests pass locally.
- [x] Existing engine-intent and safety-control regression remains green: 40/40 focused tests.
- [x] Frontend production build passes locally: 707 modules.
- [x] Full canonical validation passes locally.
- [x] GitHub CI #492 passes on exact implementation head `f852481963ad8dee50a5553dedc5aaf52396a87e`.

**Verification evidence**
- Local exact-head validation on `f852481` passed `backend/tests/test_safety_controls.py` + `backend/tests/test_engine_intents.py`: 40/40.
- `python scripts\\validate.py` passed the complete backend suite plus the 707-module frontend production build.
- `git diff --check origin/main...HEAD` and `git status --short` were clean after validation.
- Pure-paper `flat` closes carry explicit `strategy_flat` provenance.
- cTrader `flat` exits use the verified broker-close path, retain JSON-safe close evidence, and are regression-tested to never submit an opposite market order.
- Field-driven test corrections preserved the established cTrader execution-mode contract: `demo_enabled` / `live_enabled`.

**Scope boundary**
This item is only the target-position semantic prerequisite for the requested Strategy Studio runtime bridge. It does **not** register saved generated files, expose them in the per-symbol strategy selector, change lifecycle promotion gates, or authorize any generated source for paper/Demo/Live execution.

### 4.9 Sandboxed Strategy Studio runtime adapter
**Status:** ⏳ Planned

Use the exact saved/current lifecycle source hash through the isolated generated-strategy execution boundary, translate target transitions into runtime long/short/flat/hold actions, and require explicit deterministic runtime signal-strength and protection semantics. Do not expose a generated strategy to the engine selector until this adapter is acceptance-tested.

### 4.10 Governed runtime selector and Demo/Live deployment
**Status:** ⏳ Planned

Expose only current-source, runtime-compatible Strategy Studio strategies through the existing per-symbol Strategy selector. Paper-stage strategies may gather governed paper evidence only; cTrader execution requires `eligible`. Live execution must additionally pass the existing selected-account verification, runtime-only Live Trading arm, kill-switch, sizing, protection, exposure, reconciliation, recovery, and audit gates.

---

## 7. Phase 5 — Strategy quality & confidence calibration

### 5.1 Runtime deterministic strategies
**Status:** ✅

Current runtime strategies include:
- `sma_cross`
- `rsi_reversal`
- `breakout`

**Implemented audit coverage**
- [x] Read-only runtime strategy backtest path.
- [x] 70/30 development and out-of-sample split.
- [x] Chronological regime analysis.
- [x] Fee, slippage, spread, and cost-drag reporting.
- [x] Trade-frequency reporting.
- [x] Maximum-drawdown reporting.
- [x] Expectancy reporting.
- [x] Development-only parameter-sensitivity diagnostics.
- [x] Strategy × symbol × timeframe matrix runner.
- [x] Runtime `no_trade` hold semantics and next-bar-open execution preserved.
- [x] No broker order-routing or live-account behavior changed.

**Verification**
- [x] Focused `backend/tests/test_runtime_strategy_validation.py -q`: 10 passed locally on Windows.
- [x] Full `backend/tests -q`: passed locally.
- [x] Frontend production build: passed locally (699 modules).
- [x] GitHub CI #79 on implementation head `f4e6038a`: backend + frontend passed.
- [x] Connected-feed audit attempt correctly failed closed when no cTrader historical feed was available.
- [x] Run the real connected cTrader demo historical-feed matrix for enabled targets and record actual backtest/OOS/regime/cost/frequency/drawdown/expectancy/sensitivity evidence.
- [x] PR #86 adds a read-only field-verification helper that queries the already-running backend session, requires a positively confirmed demo account, discovers enabled watchlist targets, and never routes or mutates broker orders.
- [x] Local verification on `7fb61ca`: 14 focused Phase 5.1 tests passed, the full backend suite passed, the working tree remained clean, and the real connected demo matrix completed 9/9 rows. PR CI #252 passed the full backend suite plus frontend restart/Journal acceptance and production build.

**Field-attempt evidence (2026-09-29)**
- Enabled runtime targets were `NAS100 / M5`, `US30 / M5`, and `XAUUSD / M5`.
- All three returned `No market data available` because the cTrader feed was not connected.
- Validation cost assumptions were fee 1 bps + slippage 1 bps per transaction and quoted spread 2 bps; these remain validation assumptions, not broker-verified transaction costs.

**Connected cTrader demo evidence (2026-10-04)**
- Running backend reported cTrader `account_type=demo`, `demo_account_confirmed=true`, socket connected, and account authorized. The general `market_data_ready` status flag was false at the observation instant, but the read-only historical OHLC requests themselves succeeded for every audited target.
- Enabled targets were `NAS100 / M5`, `US30 / M5`, and `XAUUSD / M5`; each returned 1,379 broker bars and all three trusted runtime strategies completed, producing 9/9 evidence rows.
- Cost assumptions remained fee 1 bps + slippage 1 bps per transaction and quoted spread 2 bps, with 100% validation position size. These are validation assumptions, not broker-verified transaction costs.
- Full-period net returns were negative in all 9 cells: NAS100 SMA -7.5341%, RSI -1.8496%, breakout -2.1417%; US30 SMA -6.5659%, RSI -2.9291%, breakout -1.1970%; XAUUSD SMA -5.6441%, RSI -2.6288%, breakout -0.4054%.
- OOS returns were also negative except XAUUSD RSI (+0.1760%) and XAUUSD breakout (+0.5236%). This field evidence verifies the audit path and records current strategy quality; it does **not** justify promotion, parameter retuning, or any confidence-threshold change.

### 5.2 Confidence calibration
**Status:** ✅

Compare signal-strength buckets with realized outcomes:

- <60%
- 60–65%
- 65–70%
- 70–75%
- 75–80%
- 80%+

**Implemented**
- [x] Link each closed trade to the exact opening order intent via persisted trade-audit identity; no symbol/direction/timestamp guessing.
- [x] Report win rate by bucket.
- [x] Report expectancy by bucket while keeping account currencies separate.
- [x] Report average R using opening stop-defined monetary risk.
- [x] Keep trades without a valid initial-risk denominator in win-rate/expectancy counts but exclude them from R metrics.
- [x] Report chronological cumulative-R drawdown contribution by bucket.
- [x] Report trade counts plus broker-vs-paper and realized-P&L-source composition.
- [x] Exclude manual trades by default, with explicit diagnostic opt-in.
- [x] Support strategy, symbol, and timeframe filters.
- [x] Expose a read-only `/api/studio/confidence-calibration` endpoint.
- [x] Keep signal strength explicitly labeled as a deterministic heuristic, not a calibrated probability.
- [x] Never change execution thresholds automatically from this report.

**Verification**
- [x] Focused `backend/tests/test_confidence_calibration.py -q`: 7 passed locally on Windows.
- [x] Full `backend/tests -q`: passed locally.
- [x] GitHub CI #82 on implementation head `c3ee736`: backend tests + frontend production build passed.
- [x] Boundary, manual-exclusion, mixed-currency, missing-risk, filter, exact-linkage, and API-forwarding cases covered.

**Interpretation**
- The workflow is verified; current bucket statistics remain descriptive evidence only.
- No bucket is treated as a win probability and no per-strategy/symbol threshold is changed until Phase 5.3 has sufficient sample evidence.

### 5.3 Per-strategy / per-symbol thresholds
**Status:** 🟨 pending evidence

Only after enough evidence, evaluate whether one global 60% threshold is inferior to calibrated thresholds per strategy/symbol/timeframe.

**Implemented screening**
- [x] Read-only sample-sufficiency assessment by exact strategy × symbol × timeframe.
- [x] Exclude manual trades from the automatic-threshold evidence pool.
- [x] Require at least 100 closed automatic trades at/above the current 60% baseline.
- [x] Require worst-case 95% binomial win-rate margin of error <= 10 percentage points.
- [x] Require at least 80% initial-risk/R coverage.
- [x] Require at least 10 wins and 10 losses.
- [x] Require at least 3 populated signal-strength buckets with at least 10 trades each.
- [x] Return no selected/recommended threshold and never mutate execution settings.
- [x] Expose read-only `/api/studio/confidence-threshold-sufficiency`.

**Verification**
- [x] Focused `backend/tests/test_confidence_thresholds.py -q`: 7 passed locally on Windows.
- [x] Full `backend/tests -q`: passed locally.
- [x] GitHub CI #85 on implementation head `b3691d1`: backend tests + frontend production build passed.
- [x] Real persisted-runtime sample assessment completed.

**Real sample assessment (2026-09-29)**
- `breakout × NAS100 × M5`: 17 baseline trades; 6 wins / 11 losses; 100% R coverage; insufficient sample/bucket coverage.
- `breakout × US30 × M5`: 15 baseline trades; 6 wins / 9 losses; 100% R coverage; insufficient sample/bucket coverage.
- `sma_cross × XAUUSD × M5`: 25 baseline trades; 7 wins / 18 losses; 100% R coverage; insufficient sample/bucket coverage.
- 0 of 3 cells passed the screening gate.
- No threshold comparison or execution-setting change is authorized from the current sample.

**Re-check protocol (2026-10-04)**
- Use the existing read-only `GET /api/studio/confidence-threshold-sufficiency` endpoint against the current persisted runtime database.
- Review every exact strategy × symbol × timeframe cell; manual trades remain excluded by the service.
- A cell may proceed to threshold-comparison research only if `sufficient_for_threshold_study=true` and every screening check passes.
- If no cell passes, record the updated sample evidence and stop; do not tune parameters, run threshold selection, or change the global 60% execution threshold.
- This re-check is evidence-only and does not route broker orders or mutate execution settings.

**Real sample re-check (2026-10-04)**
- Local focused `backend/tests/test_confidence_thresholds.py -q`: 7 passed; full `backend/tests -q`: passed; branch remained clean on `601f776`. PR CI #255 passed backend + frontend.
- Read-only runtime check confirmed `min_confidence=0.60` before and after the request, `automatic_threshold_change=false`, and no selected threshold.
- Summary: 3 cells assessed, 0 sufficient, 3 insufficient, 0 manual trades excluded.
- `breakout × NAS100 × M5`: 27 baseline trades; 8 wins / 19 losses; 100% R coverage; strength buckets 10/4/6/1/6; failed minimum trades, worst-case 95% win-rate margin of error, outcome diversity, and bucket coverage.
- `breakout × US30 × M5`: 26 baseline trades; 11 wins / 15 losses; 100% R coverage; strength buckets 16/4/4/1/1; failed minimum trades, worst-case 95% win-rate margin of error, and bucket coverage.
- `sma_cross × XAUUSD × M5`: 41 baseline trades; 14 wins / 27 losses; 100% R coverage; 40 broker-backed + 1 paper trade; strength buckets 5/3/3/2/28; failed minimum trades, worst-case 95% win-rate margin of error, and bucket coverage.
- The sample has grown since 2026-09-29, but no cell is eligible for threshold-comparison research. No threshold optimization or execution-setting change is authorized.

**Real sample re-check (2026-10-06)**
- Read-only runtime request again reported `status=insufficient_evidence`, `baseline_threshold=0.60`, `automatic_threshold_change=false`, and `selected_threshold=null`.
- Summary: 3 cells assessed, 0 sufficient, 3 insufficient, 0 manual trades excluded.
- `breakout × NAS100 × M5`: 31 baseline trades; 10 wins / 21 losses; 100% R coverage; 31 broker trades; signal-strength buckets 12/5/6/2/6. Outcome diversity now passes, but minimum trades, worst-case 95% win-rate margin of error (17.6013 pp), and bucket coverage still fail.
- `breakout × US30 × M5`: 31 baseline trades; 12 wins / 19 losses; 100% R coverage; 31 broker trades; signal-strength buckets 17/4/5/2/3. Outcome diversity passes, but minimum trades, worst-case 95% win-rate margin of error (17.6013 pp), and bucket coverage still fail.
- `sma_cross × XAUUSD × M5`: 48 baseline trades; 16 wins / 32 losses; 100% R coverage; 47 broker trades + 1 paper trade; signal-strength buckets 5/5/4/2/32. Outcome diversity passes, but minimum trades, worst-case 95% win-rate margin of error (14.1451 pp), and bucket coverage still fail.
- Compared with the 2026-10-04 re-check, baseline samples increased from 27→31 NAS100, 26→31 US30, and 41→48 XAUUSD. No cell is authorized to proceed to threshold-comparison research, and the global 60% execution threshold remains unchanged.

**Pending acceptance**
- [x] Re-run the sufficiency screen after more closed automatic trades accumulated; 0 of 3 cells qualified on 2026-10-04.
- [ ] Only if a cell passes the screen, perform a leakage-safe development/holdout comparison of threshold alternatives.
- [ ] Keep the global 60% threshold unchanged until such evidence exists.

---

## 8. Phase 6 — Market intelligence / events / confluence research

These features remain research/shadow-only until validated.

### 6.1 Calendar / events
**Status:** ✅

- [x] Event ingestion.
  - Content-hash idempotency prevents duplicate persisted events.
  - Configured RSS refreshes persist source-run evidence and bound feed size/timeouts.
- [x] Upcoming event display.
  - Market Context displays the next scheduled calendar event as read-only evidence.
  - Past/non-finite `CALENDAR_NEXT_TS` values are rejected so expired events cannot be shown as upcoming.
- [x] Symbol/event mapping.
  - Deterministic aliases map recognized companies/instruments to symbols.
  - Nasdaq-component events propagate NAS100 context.
- [x] Missing/stale data handling.
  - Read-only `/api/market/events/status` distinguishes `not_configured`, never-refreshed/missing, stale, failed/degraded, and healthy sources.
  - Source freshness is derived from persisted refresh runs; no source health is invented when feeds are absent.

**Verification**
- [x] Focused `backend/tests/test_event_intelligence.py backend/tests/test_calendar_v2.py -q`: 11 passed locally on Windows.
- [x] Full `backend/tests -q`: passed locally.
- [x] Frontend production build: passed locally (699 modules transformed).
- [x] GitHub CI #88 on implementation head `b80aca6`: backend tests + frontend production build passed.
- [x] Real runtime truth check: event sources currently `not_configured`; next calendar event currently `null`. Both are valid fail-closed states.
- [x] Event/calendar context remains research/read-only and cannot create, approve, or route trades.

### 6.2 Event calibration
**Status:** ✅

- [x] Outcome windows.
  - Fixed 5m, 30m, 4h, and 1d research horizons use the first closed M5 bar at/after the event timestamp as the reference.
  - Each horizon exposes its exact duration and flat-return threshold in the calibration methodology.
- [x] Sample counts.
  - Reports evaluated, pending, and unavailable outcome totals plus per-event-type/per-horizon sample counts.
- [x] Calibration gates.
  - Minimum-sample, hit-rate, and Brier-score gates remain research-only and classify groups as insufficient, observe, eligible, or degraded.
- [x] Persistence.
  - Outcomes persist per event × symbol × horizon and evaluated outcomes remain unchanged on rerun.
- [x] Reproducibility.
  - Stable methodology version `event-calibration-v1` exposes the bar timeframe, reference rule, outcome windows, thresholds, and gate policy.
  - Fully evaluated symbols skip market-data refetch on rerun, preventing transient feed outages from falsely invalidating completed calibration evidence.

**Verification**
- [x] Focused `backend/tests/test_event_calibration.py -q`: 7 passed locally on Windows.
- [x] Full `backend/tests -q`: passed locally.
- [x] Frontend production build: passed locally (699 modules transformed).
- [x] GitHub CI #91 on implementation head `84611a5`: backend tests + frontend production build passed.
- [x] Real runtime calibration report inspected: methodology version `event-calibration-v1`, research-only true, 0 evaluated / 0 pending / 0 unavailable outcomes, and no groups.
- [x] Calibration remains research/read-only and does not alter confluence promotion or execution behavior.

### 6.3 Confluence shadow mode
**Status:** ✅

- [x] Original vs shadow confidence.
  - Persist both the original strategy confidence and the shadow-adjusted confidence plus pass/fail threshold outcomes.
  - Execution continues to receive the untouched original `StrategyAnalysis`.
- [x] No-trade can never be promoted.
  - `no_trade` keeps zero confidence adjustment, remains `no_trade`, and cannot pass the shadow execution threshold.
- [x] Event evidence caps.
  - Aligned evidence can add at most +12 confidence points; conflicting evidence can remove at most 20 points.
- [x] Replay.
  - Decision-cohort replay uses next-bar entry, stored horizon exit, transaction costs, and one overlapping position per symbol/timeframe/strategy.
  - Replay remains research-only and can only return a candidate for human review.
- [x] Forward paper observation.
  - Normal `auto_loop` scans persist shadow observations before the unchanged original execution path.
  - Real restarted-runtime observation confirmed new policy-stamped forward records.
- [x] Promotion remains manual/reviewed.
  - New shadow records stamp `promotion_policy=manual_review_only`, `automatic_promotion=false`, and `execution_source=original_strategy_analysis`.
  - Shadow subsystem failure is logged but cannot block or modify the original execution decision path.

**Verification**
- [x] Focused confluence shadow/integration/replay tests: 13 passed locally on Windows.
- [x] Full `backend/tests -q`: passed locally.
- [x] GitHub CI #94 on implementation head `97daad4`: backend tests + frontend production build passed.
- [x] Existing persisted sample audit: no no-trade violations, no execution-changed records, and no promotion-policy violations.
- [x] Real forward observation after backend restart: 4 policy-stamped `auto_loop` records observed.
- [x] Latest real `XAUUSD × M5 × sma_cross` record preserved original confidence 0.85, shadow confidence 0.85, `execution_unchanged=true`, `automatic_promotion=false`, and `execution_source=original_strategy_analysis`.
- [x] Replay remained `insufficient_data` with 0 priced decisions because market bars were unavailable for 255 historical records; no promotion was authorized.

---

## 9. Phase 7 — Resilience / failure testing

Simulate deliberately:

- [x] cTrader disconnect while flat.
  - Demo execution preflight now requires an active cTrader transport and authorization before cached demo-account/symbol metadata can count as execution-ready.
  - Known pre-submission disconnects defer safely with `retryable=true`; the same bar is not consumed and may be retried after recovery.
  - Broker submission itself refuses disconnected/unauthorized state as defense in depth.
  - Ambiguous failures after a broker submission remain non-retryable to avoid duplicate demo orders.
  - Status exposes `broker_disconnected` while the transport is down and clears it after recovery.
  - Verification:
    - 5 scenario-specific resilience tests passed locally.
    - 69 focused broker/demo/engine/status tests passed locally.
    - Full backend suite passed locally.
    - GitHub CI #99 on implementation head `66e9261` passed backend tests + frontend production build.
    - Real cTrader demo transport probe started flat with 0 positions / 0 pending orders, observed a real disconnect, fail-closed preflight reason `cTrader transport is not connected.`, actionable `broker_disconnected`, no new local order intent, and deterministic recovery to connected/authorized/demo with execution ready.
    - Field-probe baseline was connected/authorized/demo but its first status snapshot had `execution_ready=false`; automated acceptance tests provide the pre-submission retry/duplicate-order proof, while the real probe supplies transport/status/recovery evidence.
- [ ] cTrader disconnect with open protected position.
  - [x] Same-bar maintenance checks cTrader transport, authorization, and demo confirmation before broker position reads or protection mutation.
  - [x] While disconnected, the local TradeAgent tracker stays open even if the local mark crosses stored SL/TP; no synthetic local protective exit is allowed.
  - [x] While disconnected, broker position reads, protection amendments, broker closes, and competing demo orders are suppressed.
  - [x] A position-specific `ctrader_demo_protection_verification_deferred` incident records the canonical broker position ID and explicitly marks broker protection as unverified while unavailable.
  - [x] Recovery resumes verification against the persisted canonical broker position ID rather than adopting another same-side position.
  - [x] New-bar protection-sync failure remains retryable so the bar is not consumed while broker protection cannot be verified.
  - Verification:
    - [x] 3 scenario-specific protected-position resilience tests passed locally.
    - [x] 47 focused Phase 7 / engine / reconciler / status tests passed locally.
    - [x] Full backend suite passed locally.
    - [x] GitHub CI #103 on implementation head `ea4f899` passed backend tests + frontend production build.
    - [ ] Real protected-position disconnect/recovery field observation is pending. Candidate probe found 0 broker positions and 0 local open trackers, so no qualifying TradeAgent-managed protected demo position was available; no trade was manufactured for testing.
  - [x] Blocking repair: untracked broker exposure must fail closed for new cTrader entries.
    - [x] Real baseline captured 2026-10-07 after stale-runtime recovery: verified Demo account `44089601` reported 2 broker positions while canonical local state tracked only XAUUSD local `115` / broker `57871070`; protection health reported 1 ignored broker position and repeated `ctrader_untracked_broker_position` incidents identified broker `57868693`.
    - [x] New-entry execution now compares all broker position IDs with canonical local broker-position IDs before broker submission.
    - [x] Any untracked broker position, broker position without a valid ID, unavailable broker inventory, or unavailable local tracker inventory blocks the new entry before broker submission.
    - [x] The block records broker/local inventory evidence, suppresses automatic adoption, and persists an actionable incident plus normal rejected decision/intent evidence.
    - [x] Existing managed positions remain outside the new-entry gate so protection, reconciliation, target maintenance, and verified close behavior remain available.
    - [x] Fresh-entry broker inventory is captured once and reused as the durable acknowledgement-timeout baseline so the safety gate cannot consume or reorder broker snapshots needed by existing ambiguity/recovery logic.
    - [x] Already-durable unresolved submission/ACK handoffs are resolved before unrelated untracked-exposure screening, preserving duplicate-order suppression and canonical recovery semantics.
    - Verification:
      - [x] 5 focused untracked-exposure resilience tests passed locally.
      - [x] ACK/persistence regression passed locally: 16/16.
      - [x] Focused Phase 7 / execution / reconciliation regression passed locally: 42/42.
      - [x] Full backend regression suite passed locally.
      - [x] Frontend production build passed locally: 704 modules transformed.
      - [x] Git diff/worktree checks passed on implementation head `b6033b9`.
      - [x] GitHub CI #426 passed on exact implementation head `b6033b9`.
    - Verification notes:
      - Initial implementation head `9df4994` failed CI #423 and local regression because it performed an additional broker-position read ahead of the established ACK/persistence machinery; this consumed deterministic broker snapshots too early and changed several resilience-test outcomes.
      - The repaired implementation reuses the single pre-submit broker snapshot, preserves unresolved submission/ACK precedence, fixes the new test mocks, and passed all local/CI gates on `b6033b9`.
      - During final local validation the engine remained disabled and broker status reported 0 open positions, so no disconnect/recovery field observation was attempted and no new exposure was manufactured for testing.
- [x] Backend restart with broker position open.
  - [x] Startup recovery keeps the existing cTrader-first boot order and runs tracker recovery before local open-position reconciliation.
  - [x] A broker position is recoverable only through a TradeAgent open intent whose broker position ID, symbol, and direction match the live broker row.
  - [x] Normal recovery requires an executed open intent; the only failed-intent exception is an explicitly retained still-open fail-safe case with `tracking_retained=true` and no successful fail-safe close.
  - [x] Recovery is idempotent: repeating startup reconciliation does not duplicate the local tracker or create a competing broker position/order.
  - [x] Broker entry price and broker volume remain the source of truth when reconstructing a missing local tracker.
  - [x] Startup before broker execution readiness preserves an existing demo tracker and performs no broker read/amend/close or synthetic local protective exit.
  - Verification:
    - [x] 6 scenario-specific backend-restart resilience tests passed locally.
    - [x] 53 focused restart / reconciler / engine / Phase 7 status tests passed locally.
    - [x] Full backend suite passed locally.
    - [x] GitHub CI #106 on implementation head `4b6286a` passed backend tests + frontend production build.
    - [x] Real backend-restart-with-open-position field observation passed 2026-10-06: US30 broker `57782376` and XAUUSD broker `57783302` were canonical + fully protected before restart and recovered afterward as the same `id_match` + `protected` positions on verified Demo account `44089601`. Local staging validation passed on `b2048b4`; PR #97 CI #391 passed backend + frontend before final verification.
- [x] Frontend restart.
  - [x] Frontend mount/reload is read-only with respect to backend engine/config/order state; mutating actions remain behind explicit operator controls.
  - [x] Dashboard status and strategy reads settle independently so one transient failure does not discard the other successful response.
  - [x] Last-known-good frontend state is retained during transient read degradation, with an explicit degraded banner and automatic retry.
  - [x] Recovery is deterministic: a later successful refresh clears the degraded state and reconstructs current backend truth.
  - [x] React StrictMode may duplicate read effects in development, but restart bootstrap exposes no mutation callback and cannot create duplicate orders/config writes.
  - Verification:
    - [x] 3 frontend-restart acceptance tests passed locally.
    - [x] Frontend production build passed locally.
    - [x] GitHub CI #109 on implementation head `669139b` passed backend tests, frontend restart acceptance tests, and frontend production build.
    - [x] Real frontend-only restart observation passed: backend config, engine enabled/running/loop state, mode, demo confirmation, and position identity were unchanged; the UI reloaded normally without operator mutation clicks.
    - [x] One new intent (`2128`) appeared during the observation window, but it was a backend-generated rejected `skip` intent from the autonomous scan path, not a frontend-triggered open/close/update or duplicate broker action.
- [x] Ollama/model unavailable.
  - [x] Deterministic strategy analysis/execution remains independent from Ollama availability; `/api/analyze` does not query model health or create LLM-dependent execution state.
  - [x] Failed Ollama health responses are cached only briefly (5 seconds) so recovery is rechecked promptly instead of remaining stale behind the healthy-response TTL.
  - [x] Strategy Studio fails fast when Ollama is unreachable or reachable with no installed models; it does not cycle through hidden generation attempts while the provider itself is down.
  - [x] Installed-model fallback remains bounded and explicit when Ollama is reachable.
  - [x] `model_not_ready` status is actionable and explicitly states that deterministic trading remains independent while LLM/research actions are degraded.
  - [x] Strategy-drafting fallback is research-only and creates no order intents.
  - Verification:
    - [x] 7 scenario-specific Ollama/model-unavailable resilience tests passed locally.
    - [x] 64 focused model / Studio / status / engine tests passed locally.
    - [x] Full backend suite passed locally.
    - [x] GitHub CI #113 on implementation head `637fc00` passed backend tests + frontend production build.
    - [x] Real forced Ollama-down/recovery observation passed on 2026-10-04: both Windows Ollama server and app/supervisor processes were stopped, port 11434 was confirmed closed, `/api/llm_status` reported unreachable/not ready, `/api/status` reported `model_ready=false` plus actionable `model_not_ready`, engine scanning remained unchanged, deterministic NAS100/M5 breakout analysis returned through `manual_analyze`, no new order intent or broker/local exposure appeared, and restarting the original Ollama app restored `reachable=true`, `ready=true`, `model_ready=true`, and cleared the incident while config/mode remained unchanged.
    - [x] Local verification on `e14068c`: 16 focused Ollama/model/status tests passed; the timing-sensitive market-data-monitor regression passed 3/3 on retry; the full backend suite passed; working tree remained clean. PR CI #258 passed backend tests + frontend restart/Journal acceptance + production build.
- [x] Symbol metadata delayed.
  - [x] Current-session cTrader symbol-contract readiness is tracked explicitly; stale prior-session maps cannot satisfy readiness after reconnect.
  - [x] Symbol metadata is invalidated on connect/disconnect, including cached symbol IDs, lot sizes, volume limits, and verification hints.
  - [x] Fallback/light symbol data remains available for discovery but is never treated as broker-verified contract metadata for demo execution.
  - [x] Global broker readiness stays false until the current broker full-contract response contains complete lot-size/min/step/max metadata for the current symbol set.
  - [x] Symbol limits and instrument specs fall back safely while current-session metadata is incomplete instead of labeling stale/synthetic values as broker-verified.
  - [x] Demo execution defers retryably before intent creation or broker submission while metadata is delayed; direct broker submission independently rechecks the same readiness boundary.
  - [x] Status exposes actionable `symbol_metadata_unavailable` / execution-not-ready state while delayed, and readiness recovers deterministically after complete broker contract metadata arrives.
  - Verification:
    - [x] 6 scenario-specific delayed-symbol-metadata resilience tests passed locally.
    - [x] Focused broker / demo-account / disconnect / engine / status regression set passed locally.
    - [x] Full backend suite passed locally.
    - [x] GitHub CI #116 on implementation head `6e8e87c` passed backend tests + frontend production build.
- [x] Market bars stale.
  - [x] Market-bar freshness is classified by one shared timeframe-aware rule used by both runtime preflight and execution risk checks.
  - [x] Auto-loop freshness is checked immediately after bars are fetched and before same-bar marking, broker protection synchronization, strategy analysis, order-intent creation, or broker submission.
  - [x] A stale bar is treated as a retryable market-data dependency skip rather than a consumed trading decision; bar state is not advanced and no order intent is created.
  - [x] Stale same-bar data cannot mark/close local positions or mutate broker protection.
  - [x] Repeated stale observations for one symbol/timeframe episode produce one actionable `market_data_stale` incident instead of an incident/rejection storm.
  - [x] Current broker/market status exposes the latest bar timestamp and an active stale-market-data reason while stale; the incident clears after a fresh bar is observed.
  - [x] Recovery is deterministic: the first fresh bar is processed normally, then the persisted bar-state guard prevents duplicate replay of that same bar.
  - Verification:
    - [x] 6 scenario-specific stale-market-bar resilience tests passed locally.
    - [x] Focused market-data / engine / risk / status / demo regression set passed locally.
    - [x] Full backend suite passed locally.
    - [x] GitHub CI #119 on implementation head `fdb24cc` passed backend tests + frontend production build.
- [x] Market data malformed.
  - [x] OHLC integrity validation is centralized and shared by the cTrader adapter, market-data service/cache layer, auto-loop trading boundary, and execution risk engine.
  - [x] Incomplete, non-numeric/non-finite, non-positive, invalid high/low, open/close outside range, and extreme-range bars fail closed.
  - [x] cTrader no longer silently drops malformed OHLC rows and falls back to an older valid bar; established invalid-timestamp row filtering is preserved when valid timestamped rows remain.
  - [x] Memory-cache and persisted-cache frames are validated before being marked healthy or returned to the engine.
  - [x] Auto-loop validation occurs before same-bar marking, broker protection synchronization, strategy analysis, order-intent creation, or broker submission.
  - [x] Malformed data is treated as retryable: bar state is not advanced and no automatic order intent or broker action is created.
  - [x] Repeated malformed observations for one symbol/timeframe episode are incident-deduplicated and surfaced as actionable `market_data_malformed`; the active incident clears after valid data returns.
  - [x] Recovery is deterministic: the first valid bar after a malformed episode processes normally, then the normal bar-state guard prevents duplicate replay.
  - Verification:
    - [x] 12 scenario-specific malformed-market-data pytest cases passed locally.
    - [x] Focused market / engine / risk / status / adapter regression set passed locally.
    - [x] Full backend suite passed locally.
    - [x] GitHub CI #123 on implementation head `b21a9f9` passed backend tests + frontend production build.
- [x] Order acknowledgement timeout.
  - [x] A cTrader demo acknowledgement timeout is classified explicitly as a post-submission ambiguity, distinct from a known pre-submit/rejected order failure.
  - [x] Broker position IDs are snapshotted immediately before demo submission; timeout reconciliation may auto-resolve only from that baseline.
  - [x] Exactly one new broker position matching symbol, direction, and quantity may resolve the timeout automatically; broker position ID, entry price, and volume become the canonical local tracker truth.
  - [x] Missing baseline or multiple new broker candidates remain unresolved; symbol-only adoption is forbidden.
  - [x] Unresolved ambiguity persists on the failed open intent with `retryable=false`, `automatic_retry=false`, and `submission_may_have_succeeded=true`.
  - [x] Later automatic open attempts for the same symbol/timeframe are blocked before a new intent or broker submission is created while the ambiguity remains unresolved.
  - [x] Current status surfaces actionable `order_acknowledgement_ambiguous`; resolved broker-confirmed timeout cases do not leave that active incident.
  - [x] Live-account routing remains blocked before submission.
  - Verification:
    - [x] 6 scenario-specific order-acknowledgement-timeout resilience tests passed locally.
    - [x] Focused execution / broker / reconciliation / disconnect / restart / status regression set passed locally.
    - [x] Full backend suite passed locally.
    - [x] GitHub CI #126 on implementation head `77c6261` passed backend tests + frontend production build.
- [x] Protection amend rejected.
  - [x] cTrader demo protection amend/verification failures are classified separately from ordinary broker precondition errors.
  - [x] Rejected/unverified protection never causes new local SL/TP targets to be written before broker verification succeeds.
  - [x] The protection fail-safe close policy is shared across new-bar signal execution, same-bar maintenance, and startup/manual reconciliation.
  - [x] Fail-safe close requires the persisted canonical broker position ID to match the broker row; no symbol-only adoption or competing open order is allowed.
  - [x] A successful fail-safe close closes the broker position first and only then closes the local tracker.
  - [x] If fail-safe close is also rejected/unavailable, the canonical local tracker is retained, the result is non-retryable for the current bar, and the incident is actionable.
  - [x] After a failed fail-safe close, repeated scans of the same bar suppress duplicate protection amendments/closes and only watch broker truth.
  - [x] Broker-truth recovery clears same-bar suppression once the intended SL/TP is later verified, without sending another amend.
  - [x] Generic disconnect/precondition failures keep the existing deferred/retry behavior and do not trigger fail-safe close.
  - Verification:
    - [x] 7 scenario-specific rejected-protection-amend resilience tests passed locally.
    - [x] Focused protection / execution / reconciliation regression set passed locally after one narrow compatibility fix.
    - [x] Full backend suite passed locally on corrected head `23c6de4`.
    - [x] GitHub CI #130 on corrected implementation head `23c6de4` passed backend tests + frontend production build.
    - [x] Initial CI #129 on `4c757a2` failed only because new optional engine bookkeeping assumed an older test double exposed `position_id`/`status`; corrected with optional `getattr` access and no protection-safety behavior change.
- [x] Broker close rejected.
  - [x] Explicit broker close rejection is classified separately from ambiguous post-submit outcomes.
  - [x] A rejected or unresolved demo close never marks the local tracker closed without verified broker truth.
  - [x] Local close requires the canonical persisted broker position ID to match the verified broker-close payload; no symbol-only close is accepted.
  - [x] Rejected/ambiguous close state is persisted against the canonical local+broker identity and surfaced as an actionable active incident.
  - [x] Automatic duplicate/competing close submissions are blocked while the prior close outcome remains unresolved.
  - [x] Later verified broker absence reconciles the existing tracker closed without resubmitting or synthesizing a local-only exit.
  - [x] New-position protection fail-safe close rejection retains canonical tracking and submits only one close.
  - Verification:
    - [x] 7 broker-close-rejected scenario tests passed locally.
    - [x] Previously failing compatibility tests for protection-amend/startup reconciliation passed locally.
    - [x] Focused close / execution / protection / reconciliation / status regression set passed locally (62 tests).
    - [x] Full backend suite passed locally on corrected head `fde9b62`.
    - [x] GitHub CI #134 on corrected implementation head `fde9b62` passed backend tests + frontend production build.
    - [x] Initial CI #133 exposed a legacy reconciler monkeypatch compatibility issue; the public close call surface was preserved without weakening close-safety behavior.
- [x] Partial close.
  - [x] Residual broker exposure keeps the same canonical broker position ID and remains locally open.
  - [x] Local quantity/P&L only advances when cumulative authoritative broker closing-deal volume supports the observed broker reduction.
  - [x] Broker deal IDs remain immutable/idempotent and repeated reconciliation does not double-count realized P&L.
  - [x] A second/later partial close recovers deterministically if its deal was persisted before a process interruption but local quantity was not yet updated.
  - [x] Missing later deal history stays pending instead of reusing prior deal volume or fabricating a local reduction.
  - [x] Broker-position identity mismatch fails closed before deal-history lookup or local mutation.
  - [x] Partial-close reconciliation does not synthesize a full local close or submit a competing broker close.
  - [x] Protection remains bound to the residual canonical broker position during pending, recovered, and repeated reconciliation.
  - Verification:
    - [x] 5 partial-close resilience scenario tests passed locally on `37b60dd`.
    - [x] Focused partial-close / ledger / reconciliation / close-safety / restart / execution regression set passed locally.
    - [x] Full backend suite passed locally on `37b60dd`.
    - [x] GitHub CI #137 on `37b60dd` passed backend tests + frontend restart/build.
    - [x] Real cTrader demo partial-close field observation.
      - Verified 2026-10-06 from the preserved normal TradeAgent-managed XAUUSD local `109` / broker `57783302` observation on verified Demo account `44089601`: broker quantity `0.10` was partially closed by exactly `0.05`, leaving the same canonical broker position open at `0.05` lots.
      - TradeAgent synchronized realized P&L `36.29 CHF` from authoritative broker deal history with `realized_pnl_source=ctrader_deal_partial`; the audit recorded `status=partial_close_synced`, `inserted_deals=1`, `total_closed_lots=0.05`, `required_closed_lots=0.05`, and `tracked_initial_quantity=0.1`.
      - Reconciliation remained `id_match`, and the residual broker position remained fully protected with 100% protection coverage.
      - This is the same preserved broker observation already verified for Phase 1.4 in PR #99; no second partial close or manufactured broker exposure was required.
      - Local docs-only staging validation passed on `341ab60`; PR #100 CI #400 passed the normal backend/frontend CI contract before this verification update.
- [x] SQLite busy/locked.
  - [x] Lock/busy failures roll back cleanly and are reported distinctly.
  - [x] Pre-submit persistence failure prevents any demo broker submission.
  - [x] A durable pre-submit reservation prevents duplicate submission if persistence later becomes unavailable.
  - [x] Broker-confirmed identity is retained across a local tracker persistence interruption and recovered deterministically.
  - [x] A post-submit persistence interruption is reconciled against broker truth before another order can be considered.
  - [x] Real SQLite exclusive-lock coverage verifies rollback and idempotent broker-deal recovery.
  - Verification:
    - [x] 5 SQLite resilience tests passed locally on `ac50103`.
    - [x] Focused persistence/execution/reconciliation regression passed locally on `ac50103`.
    - [x] Full backend suite passed locally on `ac50103` with a clean working tree.
    - [x] GitHub CI #141 on `ac50103` passed backend tests + frontend restart/build.
- [x] DB restart/recovery.
  - [x] Durable engine config/runtime state survives an actual SQLite connection close/reopen against the same database file.
  - [x] Open TradeAgent tracker and executed order intent survive restart with the same canonical broker position ID.
  - [x] Immutable broker deal IDs remain idempotent after database reopen.
  - [x] Repeated startup reconciliation preserves exactly one local tracker/intent and resumes protection against the canonical broker position.
  - [x] A broker-confirmed tracking handoff survives restart and recovers exactly one canonical local tracker.
  - [x] An unresolved durable submission reservation survives restart and continues blocking duplicate demo submission.
  - [x] Tracker-recovery dependency failure suppresses broker mutation/automatic adoption and records an actionable durable incident.
  - Verification:
    - [x] 5 DB restart/recovery resilience tests passed locally on `f02c926`.
    - [x] Focused restart/persistence/reconciliation/execution regression passed locally on `f02c926`.
    - [x] Full backend suite passed locally on `f02c926` with a clean working tree.
    - [x] GitHub CI #148 on cleaned head `f02c926` passed backend tests + frontend restart/build.
- [x] Google Drive unavailable (repo code still usable).
  - [x] Runtime dependencies remain free of Google Drive SDK coupling.
  - [x] Local API/config/incident endpoints remain usable while Drive network endpoints are unavailable.
  - [x] SQLite-backed configuration persists normally during the simulated Drive outage.
  - [x] The live-account guard still rejects `allow_live=true`; Drive unavailability cannot weaken demo-only routing.
  - [x] Engine kill-switch execution remains local and persists runtime state without Drive access.
  - [x] Runtime DB resolution remains under local application state and ignores Drive environment paths.
  - Verification:
    - [x] 5 Google Drive unavailable resilience tests passed locally on `154f02b`.
    - [x] Focused API/persistence/engine-safety regression passed locally on `154f02b`.
    - [x] Full backend suite passed locally on `154f02b` with a clean working tree.
    - [x] GitHub CI #151 on `154f02b` passed backend tests + frontend build.
- [x] Clock/time-zone edge cases / DST.
  - [x] UTC session filters normalize aware timestamps before comparing configured UTC hours, including Zurich spring-forward and repeated autumn-hour cases.
  - [x] Symbol cooldown timestamps are normalized to UTC before comparison.
  - [x] Market-bar freshness normalizes offset-aware timestamps to UTC and rejects materially future-dated bars instead of treating negative age as fresh.
  - [x] Persisted market-cache age compares UTC instants across offsets/DST.
  - [x] Daily trade-count and realized-P&L SQL date filters use SQLite UTC-aware `date(...)` semantics for offset-bearing timestamps.
  - [x] Broker-reconciled close timestamps preserve the source instant while daily safety accounting uses the UTC trading date.
  - [x] Event calibration selects the correct closed bar through the repeated autumn DST hour.
  - [x] The same market-bar instant represented in UTC vs Europe/Zurich remains idempotent and does not create a duplicate action.
  - Verification:
    - [x] 7 clock/time-zone/DST resilience tests passed locally on `99067bd`.
    - [x] Focused time/risk/market/event/reconciliation regression passed locally on `99067bd`.
    - [x] Full backend suite passed locally on `99067bd` with a clean working tree.
    - [x] GitHub CI #154 on `99067bd` passed backend tests + frontend build.

For every scenario verify:
- no unintended live routing,
- no duplicate demo orders,
- broker remains source of truth,
- incident is actionable,
- recovery is deterministic.

---

## 10. Phase 8 — Observability & reporting

- [x] Daily summary: trades, realized P&L, drawdown, win/loss, rejected signals by reason.
  - [x] Read-only `GET /api/reports/daily-summary?date=YYYY-MM-DD` reports a deterministic UTC-day summary without broker calls or execution mutations.
  - [x] `trades` stays aligned with the existing daily safety counter (positions opened on the UTC day), with closed-trade count exposed separately.
  - [x] Realized P&L prefers immutable cTrader broker deals and falls back to local paper-close P&L only when no broker deal exists for that local position, preventing double counting.
  - [x] Drawdown is explicitly realized-P&L sequence drawdown; no unsupported mark-to-market/equity drawdown is invented because no intraday equity curve is persisted.
  - [x] Win/loss/breakeven is computed per closed position using broker-deal totals where available.
  - [x] Rejected execution decisions are grouped deterministically by persisted rejection reason.
  - [x] UTC date handling remains correct for offset-bearing timestamps and realized entries are ordered by their actual UTC instant.
  - Verification:
    - [x] 7 daily-summary acceptance tests passed locally on `00f1eb0`.
    - [x] Focused reporting/ledger/decision/API regression passed locally on `00f1eb0`.
    - [x] Full backend suite passed locally on `00f1eb0` with a clean working tree.
    - [x] GitHub CI #157 on `00f1eb0` passed backend tests + frontend build.
- [x] Broker-vs-local reconciliation health.
  - [x] Read-only `GET /api/reports/reconciliation-health` classifies canonical TradeAgent-managed demo position health without running reconciliation or mutating broker/local state.
  - [x] Persisted positive broker position ID remains authoritative for existing local trackers; same-symbol fallback never replaces a missing canonical broker ID.
  - [x] Broker-only positions are treated as TradeAgent-managed only when the existing canonical recovery-intent identity confirms broker position ID + symbol + direction.
  - [x] Unrelated manual/non-TradeAgent broker positions are ignored rather than silently adopted.
  - [x] Broker unavailability is reported as unavailable instead of guessing missing/closed broker state.
  - [x] Healthy, degraded legacy identity, unresolved/ambiguous identity, missing-local, and missing-broker conditions are distinguished with actionable operator guidance.
  - [x] Health reporting is read-only and preserves cTrader demo-only/live-routing safeguards.
  - Verification:
    - [x] 8 reconciliation-health acceptance tests passed locally on `37a4f99`.
    - [x] Focused reconciliation/position-truth/status regression passed locally on `37a4f99`.
    - [x] Full backend suite passed locally on `37a4f99` with a clean working tree.
    - [x] GitHub CI #160 on `37a4f99` passed backend tests + frontend build.
- [x] Protection-health metric.
  - [x] Read-only `GET /api/reports/protection-health` reports broker-truth protection health for canonical TradeAgent-managed demo positions without broker/local mutations.
  - [x] Broker protection classification reuses the same truth semantics as position enrichment: both SL + TP = fully protected, exactly one = partially protected, neither = unprotected.
  - [x] Local requested SL/TP values are never treated as proof of broker protection.
  - [x] Full-protection coverage is computed only across broker-identity-assessable positions; unavailable and identity-unresolved positions remain explicit and outside the coverage denominator.
  - [x] Persisted positive broker position ID remains authoritative; canonical broker-only positions require the existing TradeAgent recovery-intent identity rule.
  - [x] Unrelated manual/non-TradeAgent broker positions are ignored rather than silently adopted.
  - [x] Broker outages/read failures report unavailable, and legacy/duplicate/mismatched identity reports identity-unresolved with actionable guidance.
  - [x] Health reporting is read-only and performs no amend, close, order, adoption, reconciliation, or live-routing action.
  - Verification:
    - [x] 9 protection-health acceptance tests passed locally on `d1e7acc`.
    - [x] Focused protection/position-truth/reconciliation/status regression passed locally on `d1e7acc`.
    - [x] Full backend suite passed locally on `d1e7acc` with a clean working tree.
    - [x] GitHub CI #163 on `d1e7acc` passed backend tests + frontend build.
- [x] Engine cycle latency.
  - [x] Read-only `GET /api/reports/engine-cycle-latency` exposes the most recently completed engine cycle duration in explicit milliseconds with start/completion timestamps.
  - [x] `run_once()` is measured with a monotonic `perf_counter()` boundary without changing scan order, trading decisions, broker execution, reconciliation, or scan-interval/sleep behavior.
  - [x] Disabled-engine, kill-switch, empty-watchlist, normal-scan, and exceptioning cycle attempts share the same latency measurement boundary.
  - [x] Runtime JSON persists only minimal restart-safe evidence: optional `last_cycle_duration_ms` and `last_cycle_completed_at`, preserving backward compatibility without a DB schema migration.
  - [x] No-cycle-yet state is explicit (`available=false`) rather than inventing a zero latency.
  - [x] Telemetry persistence is non-fatal: a latency write failure cannot alter the cycle result or replace the original exception.
  - [x] API consumers are read-only and cTrader demo-only/live-routing safeguards remain unchanged.
  - Verification:
    - [x] 9 engine-cycle latency acceptance tests passed locally on `b39a515`.
    - [x] Focused engine/runtime/status/persistence regression passed locally on `b39a515`.
    - [x] Full backend suite passed locally on `b39a515` with a clean working tree.
    - [x] GitHub CI #166 on `b39a515` passed backend tests + frontend build.
- [x] Broker/API latency.
  - [x] Read-only `GET /api/reports/broker-api-latency` reports the latest process-local broker-service and API request latency observations with explicit millisecond units and timing scope.
  - [x] Broker timing reuses existing broker-facing service calls only; no parallel/probe broker request is generated solely for metrics.
  - [x] Broker scope is explicitly `broker_service_call`, not raw network RTT; local status/symbol/readiness getters are excluded.
  - [x] Successful broker calls are classified with local connection/authorization/demo-confirmation flags only, avoiding extra reconcile/account-snapshot traffic.
  - [x] Broker exceptions or unavailable broker state report `unavailable` with no successful duration sample.
  - [x] API middleware measures existing `/api/*` request handling; completed non-5xx responses, including intentional 4xx responses, are measured while exceptions/5xx report unavailable.
  - [x] The latency-report endpoint is excluded from API timing so reading the metric cannot overwrite its own sample.
  - [x] Samples are intentionally process-local, adding no SQLite writes/lock contention to broker or API paths; restart truthfully resets to `no_observation`.
  - [x] Observability is guarded so telemetry cannot replace broker exceptions, API responses, retry semantics, execution ordering, or demo-only/live-routing safeguards.
  - Verification:
    - [x] 10 broker/API latency acceptance tests passed locally on `4ba520b`.
    - [x] Focused broker/API/status/execution regression passed locally on `4ba520b`.
    - [x] Full backend suite passed locally on `4ba520b` with a clean working tree.
    - [x] GitHub CI #169 on `4ba520b` passed backend tests + frontend build.
- [x] Error-rate / incident grouping.
  - [x] Read-only `GET /api/reports/error-incidents` aggregates existing persisted failure evidence over an explicit bounded UTC window (default 24h, allowed 1–168h).
  - [x] Persisted incidents are grouped by stable incident `code`; repeated occurrences are counted separately from distinct groups.
  - [x] Failed terminal order-intent outcomes are grouped by persisted terminal transition `reason`.
  - [x] Failed event-source runs are grouped by persisted `source`.
  - [x] Failure-evidence denominator is explicit and limited to persisted sources with real success/failure outcomes: latest terminal order-intent outcome per intent plus completed event-source runs.
  - [x] Persisted incidents are intentionally excluded from the percentage denominator because the incident log has no corresponding success rows.
  - [x] Multiple terminal history rows for one intent are deduplicated to the latest terminal transition within the reporting window.
  - [x] Group ordering is deterministic by occurrence count, last-seen UTC timestamp, then stable group id; group output is bounded (1–100).
  - [x] Reporting is read-only and does not change incident creation, retries, event ingestion, broker actions, reconciliation, execution control flow, or demo-only/live-routing safeguards.
  - Verification:
    - [x] 8 error-rate / incident-grouping acceptance tests passed locally on `32d397c`.
    - [x] Focused incident/intent/event/status/API regression passed locally on `32d397c`.
    - [x] Full backend suite passed locally on `32d397c` with a clean working tree.
    - [x] GitHub CI #172 on `32d397c` passed backend tests + frontend build.
- [x] Strategy performance by symbol/timeframe.
  - [x] Read-only `GET /api/reports/strategy-performance` reports bounded performance slices by symbol, timeframe, strategy, and account currency.
  - [x] One persisted closed local position is one trade sample; open positions are excluded.
  - [x] Broker-ledger truth takes precedence: when linked cTrader deals exist, all linked deal `net_profit` values are summed once for the trade and replace the local paper estimate.
  - [x] Partial-close/final-close deal sequences remain one trade sample and do not inflate trade counts.
  - [x] Pure-paper closed positions use their persisted local realized P&L only when no broker deals exist.
  - [x] Account currencies remain separate slices so CHF/USD history is never summed into one misleading P&L figure.
  - [x] Each slice exposes sample count, realized P&L, average realized P&L, wins/losses/breakeven, win rate, broker-backed vs pure-paper counts, broker-deal count, and first/last close timestamps.
  - [x] UTC report window is explicit and bounded (default 30 days, allowed 1–365 days), with optional symbol/timeframe/strategy filters and bounded deterministic group output.
  - [x] Reporting is read-only and does not change execution, broker calls, reconciliation, strategy lifecycle, risk controls, or demo-only/live-routing safeguards.
  - Verification:
    - [x] 8 strategy-performance acceptance tests passed locally on `146cbfb`.
    - [x] Focused strategy/reporting/broker-ledger regression passed locally on `146cbfb`.
    - [x] Full backend suite passed locally on `146cbfb` with a clean working tree.
    - [x] GitHub CI #175 on `146cbfb` passed backend tests + frontend build.
- [x] Export journal / statement comparison.
  - [x] Read-only JSON and CSV journal export surfaces expose deterministic closed-trade rows without broker calls or execution mutations.
  - [x] One persisted closed TradeAgent position maps to one export trade row with stable local identity, broker position/deal identity, linked audit IDs, UTC timestamps, currency, strategy/timeframe, prices, close reason, and explicit realized-P&L basis.
  - [x] Immutable broker deals take precedence over local paper estimates; partial-close/final-close deal rows aggregate once per local trade without double counting.
  - [x] Broker identity conflicts are explicit rather than repaired or fuzzily matched.
  - [x] External broker-statement comparison is transient/read-only and resolves trades only by exact broker position ID or persisted deal ID; symbol/time proximity is never used as identity.
  - [x] Deal-level statement rows aggregate into one trade before comparison, while duplicate/missing/conflicting statement identity fails closed as `identity_unresolved`.
  - [x] Matched rows compare symbol, optional direction, account currency, realized P&L, close time, and supplied deal-ID sets with explicit tolerances/reasons; unmatched rows remain explicit as `local_only` or `statement_only`.
  - [x] UTC window normalization is deterministic and reporting preserves cTrader demo-only/live-routing safeguards.
  - Verification:
    - [x] 9 journal export / statement comparison acceptance tests passed locally on `6e41d84`.
    - [x] Focused journal/broker-ledger/reporting regression passed locally on `6e41d84`.
    - [x] Full backend suite passed locally on `6e41d84` with a clean working tree.
    - [x] GitHub CI #178 on `6e41d84` passed backend tests + frontend build.

---

## 11. Phase 9 — Repository / documentation cleanup

- [x] Update README test count and verification date.
  - README verification metadata updated to October 3, 2026 and 428 canonical backend tests.
  - Test count derived from the actual pytest suite in successful CI output rather than estimated.
  - Local full backend regression passed on `c7621aa` with a clean working tree.
  - GitHub CI #181 passed backend tests and frontend production build on `c7621aa`.
- [x] Update screenshots after UI stabilizes.
  - Added current Trade, Build & Test, and System screenshots captured from the stabilized October 2026 UI.
  - README Product Gallery now uses `Trade_Main.png`, `Build_Test.png`, and `System.png`; April 2026 screenshots remain available only under the explicitly labeled prototype-history foldout.
  - Local README/image reference checks passed and the frontend production build completed successfully on `32489e6` with a clean working tree.
  - GitHub CI #184 passed the full backend suite plus frontend restart acceptance and production build on `32489e6`.
  - Demo-only cTrader execution and the live-account routing block remain explicitly documented.
- [x] Clearly mark/remove stale legacy architecture files where safe.
  - `IMPLEMENTATION_PLAN.md` and `STRATEGY_INTEGRATION_PLAN.md` are retained for provenance but explicitly marked historical and non-authoritative.
  - Their retired `/api/agent/execute_task`, standalone `/strategy-studio`, and old local-path assumptions are called out directly.
  - `ARCHITECTURE.md` remains the current technical source of truth, and `docs/TRADEAGENT.md` now indexes the two planning files as historical only.
  - Local warning/reference/current-route checks plus `git diff --check` passed on `0ab49c4` with a clean working tree.
  - GitHub CI #187 passed the full backend suite plus frontend restart acceptance and production build on `0ab49c4`.
- [x] Ensure operational docs use the current runtime DB path.
  - `docs/operations/local-run.md` now documents the exact resolver precedence from `backend/config.py`: explicit `TRADEAGENT_DB_PATH`, Windows `%LOCALAPPDATA%\TradeAgent\data\tradeagent.db`, `XDG_STATE_HOME`, then `~/.local/state/tradeagent/tradeagent.db`.
  - The old `backend/data/tradeagent.db` path is explicitly documented as legacy migration input rather than the active local-runtime database.
  - One-time migration semantics match `backend/storage/db.py`: copy only when the active DB is absent and the legacy DB exists; never overwrite an existing active DB.
  - Local verification resolved the actual Windows runtime path to `C:\Users\mohag\AppData\Local\TradeAgent\data\tradeagent.db`, matched code/docs, and `git diff --check` passed on `27f5982` with a clean working tree.
  - GitHub CI #190 passed the full backend suite plus frontend restart acceptance and production build on `27f5982`.
- [x] Add a single canonical validation command.
  - Added cross-platform `scripts/validate.py` as the single repository validation entry point.
  - The wrapper preserves accepted validation semantics: `python -m pytest backend/tests -q`, then `npm --prefix frontend run build`, and exits non-zero on the first failed step.
  - README and `docs/operations/local-run.md` now point to `python scripts\\validate.py` as the canonical command.
  - Local canonical validation passed on `a5bf536`: 428 backend tests passed, frontend production build passed, `VALIDATION PASSED` printed, `git diff --check` passed, and the working tree remained clean.
  - GitHub CI #193 passed the full backend suite plus frontend restart acceptance and production build on `a5bf536`.
- [x] CI for backend tests + frontend build.
  - Audited `.github/workflows/ci.yml` against the accepted repository validation contract; no workflow change was required.
  - Pull requests targeting `main` and pushes to `main` both run CI, with manual `workflow_dispatch` retained.
  - Backend CI uses Python 3.12, installs `.[broker,dev]`, and runs `python -m pytest backend/tests -q`.
  - Frontend CI uses Node 22, runs `npm ci --prefix frontend`, preserves the frontend restart acceptance test, and runs `npm --prefix frontend run build`.
  - Local audit checks confirmed trigger/job commands, one-file documentation scope, clean whitespace, and a clean working tree on `e7b6113`.
  - PR CI #196 passed the full backend suite plus frontend restart acceptance and production build on `e7b6113`; post-merge push-to-main CI #195 had already passed on `1e43f01`, confirming both required trigger paths.
- [x] Optional lint/type-check gate.
  - Evaluated the repository's existing Ruff and ESLint configurations as candidate CI gates without adding dependencies or changing lint rules.
  - Baseline evidence showed `ruff check backend` has 304 existing violations (114 reported fixable) and `npm --prefix frontend run lint` has 32 problems (28 errors, 4 warnings), so enabling either as a required gate would require broad unrelated cleanup.
  - Trial CI #199 confirmed both lint steps fail before the accepted backend test suite and frontend restart/build can run; the candidate workflow changes were therefore reverted.
  - TypeScript type checking remains enforced by the existing production build because `npm --prefix frontend run build` starts with `tsc -b`.
  - Final branch scope is documentation-only; local scope/whitespace checks passed with a clean tree on `e05ebdb`, and CI #200 passed the full backend suite plus frontend restart acceptance and production build.
  - Ruff and ESLint remain available as optional cleanup tools until their baselines are intentionally reduced in a separate scoped change.
- [x] Dependency/deprecation cleanup (`protobuf`, Starlette/httpx warning).
  - Added dev/test-only `httpx2>=2.13,<3` and `starlette>=1.7,<2` so FastAPI/Starlette `TestClient` uses the supported client backend and current AnyIO portal API without changing runtime `httpx`.
  - Kept `ctrader-open-api==0.9.2` and its declared `protobuf==3.20.1` constraint intact; instead, pytest suppresses only the exact third-party Python 3.12 `utcfromtimestamp()` deprecation warning from `google.protobuf.internal.well_known_types`.
  - Removed tracked generated `tradeagent_v2.egg-info/*` metadata and added `*.egg-info/` to `.gitignore` so editable installs no longer dirty the repository.
  - Local validation resolved Starlette 1.7.0, httpx2 2.13.1, AnyIO 4.15.1, protobuf 3.20.1, and ctrader-open-api 0.9.2; `TestClient` import passed under `-W error`, canonical backend/frontend validation passed without the targeted warning summary, regenerated egg-info left Git clean, and `git diff --check` passed on `a08891f`.
  - CI #203 passed backend + frontend on the dependency-cleanup implementation head, and CI #207 passed the final branch shape including packaging-metadata hygiene.

---

## 12. Acceptance definition

TradeAgent is considered **demo-runtime validated** when all of the following are true:

- [x] Full backend test suite passes.
  - Verified through the accepted canonical validation path and current GitHub CI: local canonical validation passed the full backend suite during Phase 9 dependency cleanup, post-merge CI #209 passed the backend test job on `9343eea`, and PR CI #210 passed the backend test job on `b03601d`.
- [x] Frontend production build passes.
  - Verified through the accepted canonical validation path and current GitHub CI: local canonical validation passed the frontend TypeScript/Vite production build during Phase 9 dependency cleanup, post-merge CI #212 passed the frontend restart acceptance test plus production build on `6faf1d5`, and PR CI #213 passed the same frontend job on `c353daa`.
- [x] Repeated demo trades use correct quantities.
  - Verified from preserved real cTrader demo-field evidence plus current implementation continuity: the original canonical roadmap baseline (`e41ccc`) records real demo orders for XAUUSD, US30, and NAS100, records that fresh demo trades used the configured 0.10 lot size, and reconciles realized P&L for those three symbols against cTrader.
  - Current demo execution still converts requested lots through broker contract metadata before submission; post-merge CI #215 passed the current backend suite on `6ccc18a`, local roadmap/scope/whitespace validation passed on `300c154`, and PR CI #216 passed backend + frontend on that staged-evidence head.
- [ ] Every broker-managed position is either verified protected or fails closed.
  - Acceptance audit pending real post-hardening field evidence: Phase 1.1 implements and regression-tests immediate/delayed protection success, repeated protection failure → verified broker fail-safe close, and broker-close failure → critical incident with local tracking retained; protection-health reporting also distinguishes protected/partial/unprotected/unavailable states.
  - The original canonical roadmap baseline (`e41ccc`) records that broker SL/TP synchronization worked but also records at least one real `ctrader_demo_order_unprotected` event. No preserved post-hardening real cTrader observation currently proves that an unprotected broker position was subsequently verified protected or actually fail-safe closed, so this checkbox remains pending until the next normal TradeAgent-managed demo position provides safe field evidence. No new trade should be opened solely for this acceptance check.
- [x] Broker position ID is the canonical identity.
  - Verified as a current implementation invariant: Phase 1.2 / PR #11 made persisted `broker_position_id` authoritative across execution, reconciliation, and recovery; symbol+direction fallback is restricted to legacy rows without a broker ID and only when unambiguous, while mismatched or ambiguous identities fail safely instead of switching positions.
  - Original PR #11 CI #4 passed backend + frontend, later DB restart/recovery acceptance (PR #53) preserved canonical identity across durable recovery without symbol-only adoption, post-merge CI #221 passed the current suite on `a1cd3e2`, local roadmap/scope/whitespace validation passed on `41ff991`, and PR CI #222 passed backend + frontend on that staged-evidence head. The separate Phase 2.3 real broker-truth UI observation remains pending but does not change the canonical matching rule.
- [x] Closed-trade price/time/net P&L reconcile to cTrader.
  - Verified from preserved real cTrader demo-close evidence plus current broker-ledger continuity: the original canonical roadmap baseline (`e41ccc`) records real closes whose journal P&L matched closing-deal truth (NAS100 -2.71, US30 -0.73, XAUUSD -9.24; total -12.68 CHF) and records broker closing-deal execution price/time persisted from cTrader.
  - Current final-close reconciliation uses cTrader `exit_price`, `closed_at`, and `net_profit` with `realized_pnl_source=ctrader_deal`; the immutable broker-deal ledger preserves gross profit, swap, commission, conversion fee, and net profit, while missing broker-deal truth does not fabricate broker P&L. PR #63 adds exact-identity read-only statement comparison with broker-deal precedence. Post-merge CI #224 passed the current suite on `7f79cbe`, local roadmap/scope/whitespace validation passed on `17af65a`, and PR CI #225 passed backend + frontend on that staged-evidence head. The separate real cTrader partial-close field observation remains pending under Phase 1.4.
- [x] Broker account currency/equity drive demo monetary risk controls.
  - Verified from Phase 1.3 real-field evidence plus current implementation continuity: the cTrader demo account was verified as CHF with a real broker balance/equity snapshot, while `resolve_monetary_basis()` keeps configurable `paper_config` equity exclusive to pure-paper mode and requires verified broker currency plus positive equity in demo mode, failing closed otherwise.
  - Daily-loss budget, risk-per-trade amount, and demo auto-sizing all use the broker monetary basis; the current workflow verifies CHF 20,000 at 0.5% risk produces CHF 100 risk and the expected account-currency-valued quantity, including cross-currency conversion. PR #18 CI #19 passed the original hardening, post-merge CI #227 passed on `2160709`, local roadmap/scope/whitespace validation passed on `813bcea`, and PR CI #228 passed backend + frontend on that staged-evidence head.
- [x] Restart/recovery with open positions is verified.
  - PR #53 and the current resilience suite verify durable SQLite reopen, canonical tracker/intent recovery, broker-confirmed handoff recovery exactly once, protection resumption on the persisted broker position ID, idempotent broker ledger state, and persistent duplicate-order blocking across restart; final PR #53 CI #149 and post-merge CI #230 passed backend + frontend.
  - Real cTrader Demo field verification completed 2026-10-06: the backend was restarted while US30 broker `57782376` and XAUUSD broker `57783302` were both open, canonical, and fully protected. After startup recovery, Demo account `44089601` was authorized/verified/execution-ready, the engine was scanning, and both same broker IDs remained `id_match` + `protected` with broker SL/TP truth preserved. PR #97 staging head `b2048b4` passed local docs-only validation and CI #391 before this acceptance checkbox was closed.
- [x] Safety controls are acceptance-tested.
  - Verified from Phase 3.2 / PR #25 plus current failure-mode regression coverage: kill switch, minimum confidence, cooldown, maximum daily trades, maximum open positions, maximum positions per symbol, daily loss limit, required protective stops, session filter, and per-symbol automatic-trading permission are directly acceptance-tested; PR #25 CI #44/#45 passed focused safety tests plus full backend/frontend validation.
  - Current demo-account safety tests reject live-account authorization/routing and require verified demo readiness, while Phase 7 resilience acceptance covers ambiguous order acknowledgements, rejected protection amendments, rejected/ambiguous broker closes, stale/malformed data, disconnects, SQLite persistence faults, and duplicate-submission suppression. Post-merge CI #233 passed on `fad6185`, local roadmap/scope/whitespace validation passed on `4f22aa7`, and PR CI #234 passed backend + frontend on that staged-evidence head. Separately pending real-field observations remain tracked under their own acceptance/phase items and are not silently closed by this acceptance result.
- [x] Trade Journal explains decisions clearly.
  - Verified across Phase 2.1/2.4 and Phase 8: human-readable rejection summaries, linked intent type/status, deduplicated risk/quantity/sizing reasons, broker execution/protection/close details, raw audit drill-down, deterministic reporting/export, and exact-identity statement comparison give a reviewer the decision and execution context without reconstructing raw logs.
  - PR #81 closes the remaining explainability gap by promoting broker-deal vs partial-broker-deal vs paper-estimate provenance into an explicit `Realized result` drill-down block. Local validation on `7457d87` passed the new Journal acceptance test (3/3), existing frontend restart acceptance (3/3), production build, scope/whitespace checks, and a clean working tree; PR CI #237 passed the full backend suite plus both frontend acceptance tests and production build. Post-merge baseline CI #236 had already passed on `4c85653`.
- [x] Build & Test is methodologically validated.
  - Verified from Phase 4.3–4.6 methodology and current regression evidence: PR #30 established one shared draft/saved accounting path with trade-derived win rate and correct flip/flat/final-trade handling; PR #31 added next-bar-open/no-lookahead execution, explicit costs/position sizing, UTC/gap handling, linear CFD returns, and one mark-to-market equity path; PR #32 enforces chronological 70/30 development/OOS separation, independent regime evidence, expanding-window walk-forward validation, development-only parameter selection with one untouched-holdout evaluation, and minimum bar/trade gates; PR #33 enforces sequential lifecycle promotion, source-hash/version isolation, operator/reason audit, and generated-strategy execution gating.
  - Original Phase 4 CI remained green through PR #30 CI #60/#61, PR #31 CI #65/#66/#67, PR #32 CI #71/#72, and PR #33 CI #76/#77. Current local validation on `044805f` passed the focused Phase 4 methodology suite, canonical backend suite + frontend production build, roadmap-only scope, whitespace, and clean-tree checks; PR CI #240 passed backend plus frontend restart/Journal acceptance and production build. Post-merge baseline CI #239 had already passed on `9409eb6`. Phase 5.1 real connected-feed evidence and Phase 5.3 threshold comparison remain pending separately; the global 60% threshold remains unchanged.
- [x] Generated strategy code remains isolated from autonomous execution until explicit lifecycle approval.
  - Verified from Phase 4.2 / PR #29 and Phase 4.6 / PR #33 plus current implementation continuity: generated Strategy Studio source remains a research/backtest artifact inside the isolated sandbox; forbidden imports/file/network/system access are rejected; timeout/bar/memory/output limits apply; `load_generated_strategies()` only validates saved research files and returns `0`; the legacy private `_register_generated_module()` has no repository callers; generated names do not enter either runtime registry.
  - Lifecycle governance remains sequential `draft → backtested → validated → paper → eligible`, source edits create a fresh `draft` version/hash without inheriting old evidence, paper evidence is exact-source-version bound, and the central `risk_engine` calls `paper_execution_gate()` before execution so governed strategies are rejected before `paper` and only the current source version can execute at `paper` / `eligible`. Original PR #29 CI #57/#58 and PR #33 CI #76/#77 passed; post-merge CI #242 passed on `dcf3a9f`; local focused sandbox/lifecycle tests + canonical validation + scope/whitespace/clean-tree checks passed on `354744b`; PR CI #243 passed backend + frontend on that staged-evidence head.
- [x] Failure scenarios do not create duplicate/unprotected/untracked exposure.
  - Verified from Phase 1 safety invariants plus Phase 7 resilience and current regression coverage: ambiguous post-submit opens are non-retryable and block competing submissions until canonical broker truth resolves; protection rejection either verifies/repairs protection, closes broker-first, or retains canonical local tracking with an actionable incident; rejected/ambiguous closes never fabricate local closure and block duplicate close submissions; SQLite interruptions preserve durable submission reservations/tracking handoffs and suppress resubmission; restart recovery preserves canonical identity, one tracker/intent, broker-deal idempotence, protection resumption, and duplicate-order blocking; protected-position disconnect/restart paths preserve tracking and suppress unsafe mutation/adoption while broker truth is unavailable.
  - Original resilience evidence remains green through PR #41/#42, PR #48, PR #49, PR #50, PR #52, and PR #53. Local current validation on `2912ae2` passed the focused failure-containment suite, canonical backend suite + frontend production build, roadmap-only scope, whitespace, and clean-tree checks; PR CI #246 passed the full backend suite plus frontend restart/Journal acceptance and production build. Post-merge baseline CI #245 had already passed on `0adb4a8`. Separately pending real-field observations remain tracked under their own acceptance/phase items and are not silently closed here.
- [x] Documentation matches current implementation.
  - Verified after the final current-implementation documentation audit: README and architecture text describe local paper execution plus explicitly enabled cTrader demo routing while preserving the live-account block; generated Strategy Studio source remains outside the trusted runtime registry; the active `/build-test/results` route, CI frontend gates, runtime SQLite resolver/legacy migration semantics, current screenshots/assets, and historical-plan warnings are documented consistently.
  - Original documentation-consistency validation on `2ea33d7` passed the six-file documentation-only scope checks, current-route/CI/demo-live/generated-strategy wording checks, canonical backend suite + frontend production build, whitespace/clean-tree checks, and the corrected read-only SQLite documentation lookup confirming `TRADEAGENT_DB_PATH`, `%LOCALAPPDATA%\TradeAgent\data\tradeagent.db`, and the legacy migration-input wording; PR CI #249 passed backend + frontend acceptance/build.
  - Re-confirmed at the deployment-ready baseline on 2026-10-04 through merged `main` `00d2666` / PR #88: subsequent Phase 5.1 connected-feed evidence, Phase 5.3 sufficiency re-check, and Phase 7 Ollama outage/recovery verification are reflected in the roadmap; remaining broker-position/sample-dependent checks are explicitly classified as post-deployment validation rather than blockers; at that baseline cTrader was still demo-only and live-account routing remained blocked, while the global 60% threshold remained unchanged. Push-to-main CI #260 passed backend tests plus frontend restart/Journal acceptance and production build.
  - Re-confirmed after Phase 10.5 / PR #94: current README, architecture, environment example, operations guidance, generated-strategy security wording, and architecture diagram now match the superseding account-neutral cTrader architecture. Demo remains recommended for development/testing, while a selected authenticated Live account can submit real-money orders only through the same guarded execution/risk/protection/reconciliation path. Local documentation consistency, full backend regression, frontend build, and PR CI #323 all passed on `257e90b`.

---

## 13. Work log

Add one row after every completed task.

| Date | Item | Change / test | Result | Commit / PR | Follow-up |
|---|---|---|---|---|---|
| 2026-09-23 | Broker realized P&L + local time | cTrader closing-deal reconciliation and browser-local timestamp rendering | ✅ Verified against cTrader statement | PR #7 / `ec5fc19` | Observe fresh closes |
| 2026-09-23 | Engine restart | Restarted after merge and verified loop | ✅ `running=True`, `loop_active=True` | `main` | None |
| 2026-09-24 | Full backend suite baseline | `pytest backend/tests -q` | ⛔ 3 demo workflow failures; old `- V2` path appears in failures | — | Phase 0.1 |
| 2026-09-24 | Frontend build baseline | `npm --prefix frontend run build` | 🧪 In progress when recorded | — | Record final output |
| 2026-09-27 | Broker partial-close ledger | Immutable cTrader deal ledger + partial-close reconciliation | 🧪 Implementation/tests/CI verified; real field partial-close pending | PR #14 / `5296a30` | Field verify next normal demo position |
| 2026-09-27 | cTrader asset metadata cache | Cache account currency asset map and compact huge asset-list logging | ✅ Local regression + runtime log + CI | PR #15 / `3ad4517` | None |
| 2026-09-27 | Intent rejection UX | Exact rejection/failure rationale shown in Intents panel | ✅ Frontend build + CI | PR #16 / `d1d6eef` | Trade Journal summary remains Phase 2.1 |
| 2026-09-27 | Position identity UX | Local and cTrader IDs + account-currency P&L exposed in Positions panel | ✅ Frontend build + CI | PR #17 / `1cb5e8f` | Finish broker entry/protection/sync fields in 2.3 |
| 2026-09-27 | Monetary execution readiness | Demo execution readiness requires verified account currency and positive equity | ✅ Full tests + real CHF demo runtime + CI | PR #18 / `8938c2b` | None |
| 2026-09-27 | Trade Journal rejection reasons | Replace generic rejection summary with actionable operator-facing reason | ✅ Focused/full tests + runtime rejected-order field check + CI | PR #19 | Phase 2.2 |
| 2026-09-27 | Lot display precision | Align operator-facing lot values with cTrader-style precision (0.01 rather than 0.0100; preserve finer broker steps) | ✅ Focused tests + full backend suite + API regression + CI | PR #20 | None |
| 2026-09-27 | Signal strength semantics | Relabel heuristic confidence as signal strength, explain the threshold, and update rejection wording without changing schema/execution behavior | ✅ Frontend production build + full backend suite + CI | PR #21 | Phase 2.3 |
| 2026-09-27 | Position broker truth | Read-only cTrader snapshot exposes broker entry, SL/TP, protection, sync time, and identity status without mutating the local ledger | ✅ Focused tests + full backend suite + frontend build + CI; real open-demo field observation pending | PR #22 | Phase 2.4 |
| 2026-09-27 | Trade Journal filtering / drill-down | Add execution/rejection/protection, symbol, strategy, date, and broker-vs-paper filters plus expandable intent/risk/broker details | ✅ Local frontend build + full backend suite + CI | PR #23 | Phase 3.1 |
| 2026-09-27 | System engine lifecycle controls | Add explicit runtime-loop Restart and acceptance-test Start, Stop, Restart, one-shot Scan, Recover, and Reconcile | ✅ Focused/full backend tests + frontend build + CI; real open-demo backend restart pending | PR #24 | Phase 3.2 |
| 2026-09-27 | System safety controls | Expose per-symbol position cap on System page and acceptance-test all Phase 3.2 safety gates | ✅ 11 focused tests + full backend suite + frontend build + CI | PR #25 | Phase 3.3 |
| 2026-09-27 | Persistence acceptance | Move runtime SQLite DB to OS-local state, preserve legacy data via one-time migration, and verify config/watchlist persistence plus Git hygiene | ✅ 6 focused tests + full backend suite + resolved-path/tracked-state checks + CI | PR #26 | Phase 3.4 |
| 2026-09-27 | Status truthfulness | Separate current status/current incidents from readiness and history; derive engine scanning from runtime loop activity and clear stale recovery errors | ✅ 6 focused tests + full backend suite + frontend build + CI | PR #27 | Phase 4.1 |
| 2026-09-27 | Strategy Studio LLM workflow | Acceptance-test chat/drafting/provider selection/fallback/save and add safe saved-source reload into the editor | ✅ 6 focused tests + full backend suite + frontend build + CI | PR #28 | Phase 4.2 |
| 2026-09-27 | Generated strategy sandbox | Harden isolated strategy execution with explicit timeout/bar/memory limits and invalid-output checks; acceptance-test restricted capabilities | ✅ 18 focused Windows tests + full backend suite + Linux CI + Windows memory-limit verification | PR #29 | Phase 4.3 |
| 2026-09-28 | Draft backtest correctness | Share draft/saved accounting, calculate trade-level win rate, and verify flips/exits/final-open handling | ✅ 3 focused tests + full backend suite + CI | PR #30 | Phase 4.4 |
| 2026-09-28 | Backtest realism | Remove same-bar lookahead; unify mark-to-market accounting; model fees/slippage/spread, UTC gaps, linear short P&L, Sharpe/drawdown/hold duration, and explicit position sizing | ✅ 15 focused tests + full backend suite + frontend build + CI #65/#66 | PR #31 | Phase 4.5 |
| 2026-09-28 | Validation methodology | Formalize 70/30 chronological development/holdout validation, independent regime evidence, walk-forward folds, leakage-safe parameter optimization, and sample gates | ✅ 25 focused Windows tests + full backend suite + frontend build + CI #71 | PR #32 | Phase 4.6 |
| 2026-09-29 | Strategy lifecycle | Bind governed paper evidence to exact source versions, require promotion audit metadata, preserve sequential promotion, and block generated strategies from bypassing lifecycle governance | ✅ 49 focused Windows tests + full backend suite + frontend build + CI #76 | PR #33 | Phase 5.1 |
| 2026-09-29 | Runtime deterministic strategy validation | Add read-only Phase 5.1 audit service/matrix for trusted runtime strategies with OOS, regime, costs, frequency, drawdown, expectancy, and development-only parameter sensitivity | 🟨 10 focused tests + full backend + frontend build + CI #79 passed; connected cTrader historical-feed matrix attempted but unavailable because feed was disconnected | PR #34 / `f4e6038` | Keep real connected-feed evidence pending; proceed to Phase 5.2 development |
| 2026-09-29 | Signal-strength calibration | Add exact intent→closed-trade calibration report with bucketed win rate, account-currency expectancy, average R, R-drawdown contribution, sample composition, and safe filtering | ✅ 7 focused tests + full backend suite + CI #82 backend/frontend | PR #35 / `c3ee736` | Phase 5.3 only after sufficient sample evidence |
| 2026-09-29 | Threshold sample sufficiency | Add fail-closed per-cell screening before any threshold study; verify against real persisted runtime data | 🟨 7 focused tests + full backend suite + CI #85; real sample: 0/3 cells sufficient (17, 15, and 25 baseline trades) | PR #36 / `b3691d1` | Keep 60% unchanged; revisit after more evidence and proceed to Phase 6.1 |
| 2026-09-30 | Calendar / event acceptance | Accept existing ingestion, upcoming-event display, and deterministic symbol mapping; add truthful calendar expiry and persisted event-source freshness states | ✅ 11 focused tests + full backend suite + frontend build + CI #88; runtime sources not configured and next event null fail closed correctly | PR #37 / `b80aca6` | Proceed to Phase 6.2 event calibration acceptance |
| 2026-09-30 | Event calibration acceptance | Accept fixed outcome windows, persisted samples, research gates, and reproducible reruns; expose stable calibration methodology | ✅ 7 focused tests + full backend suite + frontend build + CI #91; runtime currently has 0 calibration outcomes/groups | PR #38 / `84611a5` | Proceed to Phase 6.3 confluence shadow-mode acceptance |
| 2026-09-30 | Confluence shadow-mode acceptance | Lock the execution boundary, no-trade non-promotion, bounded event influence, replay, forward observation, and manual-review-only promotion | ✅ 13 focused tests + full backend suite + CI #94; restarted runtime produced 4 policy-stamped auto-loop observations with execution unchanged | PR #39 / `97daad4` | Proceed to Phase 7 first resilience scenario: cTrader disconnect while flat |
| 2026-09-30 | Resilience: cTrader disconnect while flat | Fail closed before broker submission on disconnect/authorization loss; preserve same-bar retry only before submission and prevent duplicate replay after recovery | ✅ 5 scenario tests + 69 focused tests + full backend suite + CI #99; real flat demo transport disconnect/recovery probe passed all safety invariants | PR #40 / `66e9261` | Proceed to Phase 7 next scenario: cTrader disconnect with an open protected position |
| 2026-09-30 | Resilience: cTrader disconnect with protected position | Preserve broker source-of-truth semantics during disconnect, suppress local/broker mutation, expose deferred protection verification, and recover by canonical broker position ID | 🟨 3 scenario tests + 47 focused tests + full backend suite + CI #103 passed; real field observation pending because candidate probe found 0 broker positions / 0 local open trackers | PR #41 / `ea4f899` | Leave field check pending; proceed to Phase 7 backend-restart-with-open-position development |
| 2026-09-30 | Resilience: backend restart with open demo broker position | Harden canonical startup recovery identity, preserve broker source of truth, prove idempotent tracker reconstruction, and fail closed before broker readiness | 🟨 6 scenario tests + 53 focused tests + full backend suite + CI #106 passed; real restart field observation pending because no qualifying broker/local open position exists | PR #42 / `4b6286a` | Leave field check pending; proceed to Phase 7 frontend-restart scenario |
| 2026-09-30 | Resilience: frontend restart | Keep restart bootstrap read-only, retain partial/last-known-good UI state through transient read failures, and automatically reconstruct backend truth after reload | ✅ 3 restart tests + frontend build + CI #109; real frontend-only restart preserved config/engine/mode/demo/position invariants and UI reloaded normally; observed intent 2128 was normal backend rejected skip activity | PR #43 / `669139b` | Proceed to Phase 7 Ollama/model-unavailable scenario |
| 2026-10-01 | Resilience: Ollama/model unavailable | Keep deterministic trading independent from model availability, fail Studio model calls fast and explicitly during outage, bound fallback attempts, and recheck recovery promptly | 🟨 7 scenario tests + 64 focused tests + full backend suite + CI #113 passed; real forced-outage observation pending because Windows immediately respawned Ollama before `ollama_ready=false` could be observed | PR #44 / `637fc00` | Leave field check pending; proceed to Phase 7 symbol-metadata-delayed scenario |
| 2026-10-01 | Resilience: symbol metadata delayed | Invalidate stale cTrader contract state across sessions, keep fallback/light symbols non-executable, fail closed before intent/order submission, and restore readiness only from complete current-session broker contracts | ✅ 6 scenario tests + focused broker/demo/engine/status regression + full backend suite + CI #116 passed | PR #45 / `6e8e87c` | Proceed to Phase 7 market-bars-stale scenario |
| 2026-10-01 | Resilience: stale market bars | Fail closed before same-bar maintenance/strategy/intent/broker mutation, preserve retryable bar state, expose active stale-feed status, and process the first fresh recovery bar exactly once | ✅ 6 scenario tests + focused market/engine/risk/status regression + full backend suite + CI #119 passed | PR #46 / `fdb24cc` | Proceed to Phase 7 malformed-market-data scenario |
| 2026-10-01 | Resilience: malformed market data | Centralize OHLC integrity checks, reject malformed broker/cache data before trading logic, preserve retryable bar state, deduplicate actionable malformed-feed incidents, and recover on the first valid bar exactly once | ✅ 12 scenario cases + focused market/engine/risk/status/adapter regression + full backend suite + CI #123 passed | PR #47 / `b21a9f9` | Proceed to Phase 7 order-acknowledgement-timeout scenario |
| 2026-10-02 | Resilience: order acknowledgement timeout | Distinguish ambiguous post-submit timeouts from known failures, reconcile against a pre-submit broker-position baseline, forbid symbol-only adoption/resubmission, and track broker-confirmed recovery without a second order | ✅ 6 scenario tests + focused execution/broker/reconciliation/status regression + full backend suite + CI #126 passed | PR #48 / `77c6261` | Proceed to Phase 7 protection-amend-rejected scenario |
| 2026-10-02 | Resilience: protection amend rejected | Keep local SL/TP truthful, apply one canonical fail-safe close on rejected/unverified broker protection, retain tracking if close also fails, suppress duplicate same-bar amend loops, and recover from later broker-truth verification | ✅ 7 scenario tests + focused protection/execution/reconciliation regression + full backend suite + corrected CI #130 passed; initial CI #129 exposed one legacy test-double compatibility issue only | PR #49 / `23c6de4` | Proceed to Phase 7 broker-close-rejected scenario |
| 2026-10-02 | Resilience: broker close rejected | Separate explicit rejection from ambiguous post-submit outcomes, require verified canonical broker truth before local closure, block duplicate close submissions, retain tracking on failure, and reconcile later broker absence deterministically | ✅ 7 scenario tests + 4 compatibility tests + 62 focused regression tests + full backend suite + CI #134 passed on `fde9b62`; CI #133 compatibility regression corrected | PR #50 / `fde9b62` | Proceed to Phase 7 partial-close scenario |
| 2026-10-02 | Resilience: partial close | Make broker-volume reconciliation cumulative and identity-safe; preserve residual exposure, recover persisted-deal/local-quantity crash gaps, keep deal ingestion idempotent, and fail closed while later broker history is incomplete | 🟨 5 scenario tests + focused regression + full backend suite + CI #137 passed on `37b60dd`; real cTrader demo partial-close field observation pending | PR #51 / `37b60dd` | Leave field check pending; proceed to Phase 7 SQLite busy/locked scenario |
| 2026-10-02 | Resilience: SQLite busy/locked | Make SQLite lock handling transactional and keep demo-order recovery deterministic across pre-submit and post-submit persistence interruptions | ✅ 5 scenario tests + focused regression + full backend suite + CI #141 passed on `ac50103` | PR #52 / `ac50103` | Proceed to Phase 7 DB restart/recovery scenario |
| 2026-10-02 | Resilience: DB restart/recovery | Verify durable SQLite reopen behavior, canonical tracker/intent recovery, idempotent broker ledger, protection resumption, and persistent duplicate-order blocking across restart | ✅ 5 scenario tests + focused regression + full backend suite + CI #148 passed on cleaned head `f02c926` | PR #53 / `f02c926` | Proceed to Phase 7 Google Drive unavailable scenario |
| 2026-10-02 | Resilience: Google Drive unavailable | Verify the repo/runtime remains independent of Drive, local API/SQLite continue to work, and demo/live safety controls are unchanged when Drive is unavailable | ✅ 5 scenario tests + focused regression + full backend suite + CI #151 passed on `154f02b` | PR #54 / `154f02b` | Proceed to Phase 7 clock/time-zone/DST edge cases |
| 2026-10-02 | Resilience: clock/time-zone/DST | Normalize risk/market/daily-accounting time boundaries to UTC; reject future-clock market data; verify Zurich DST, event timing, reconciliation timestamps, and same-instant replay idempotence | ✅ 7 scenario tests + focused regression + full backend suite + CI #154 passed on `99067bd` | PR #55 / `99067bd` | Phase 7 automated resilience scenarios complete; proceed to Phase 8 daily observability summary while pending real cTrader field observations remain open |
| 2026-10-03 | Observability: deterministic daily summary | Add read-only UTC-day reporting for trades, broker-preferred realized P&L, realized drawdown, win/loss/breakeven, win rate, and rejected signals by persisted reason | ✅ 7 acceptance tests + focused reporting/ledger/API regression + full backend suite + CI #157 passed on `00f1eb0` | PR #56 / `00f1eb0` | Proceed to Phase 8 broker-vs-local reconciliation health |
| 2026-10-03 | Observability: broker-vs-local reconciliation health | Add read-only canonical identity health for TradeAgent-managed demo positions, distinguishing healthy/degraded/unavailable/unresolved/missing-local/missing-broker while ignoring unrelated manual broker positions | ✅ 8 acceptance tests + focused reconciliation/position-truth/status regression + full backend suite + CI #160 passed on `37a4f99` | PR #57 / `37a4f99` | Proceed to Phase 8 protection-health metric |
| 2026-10-03 | Observability: protection-health metric | Add read-only broker-truth SL/TP health and full-protection coverage for canonical TradeAgent-managed demo positions; keep unavailable/unresolved identity explicit and exclude it from assessable coverage | ✅ 9 acceptance tests + focused protection/broker-truth regression + full backend suite + CI #163 passed on `d1e7acc` | PR #58 / `d1e7acc` | Proceed to Phase 8 engine cycle latency |
| 2026-10-03 | Observability: engine cycle latency | Measure `run_once()` with a monotonic clock, persist minimal restart-safe duration/completion evidence, and expose a read-only last-cycle latency report with explicit no-cycle-yet state | ✅ 9 acceptance tests + focused engine/runtime/status/persistence regression + full backend suite + CI #166 passed on `b39a515` | PR #59 / `b39a515` | Proceed to Phase 8 broker/API latency |
| 2026-10-03 | Observability: broker/API latency | Measure existing broker-service and FastAPI request boundaries without extra broker probes, classify failed/unavailable calls separately, and expose process-local read-only latency evidence | ✅ 10 acceptance tests + focused broker/API/status/execution regression + full backend suite + CI #169 passed on `4ba520b` | PR #60 / `4ba520b` | Proceed to Phase 8 error-rate / incident grouping |
| 2026-10-03 | Observability: error-rate / incident grouping | Group persisted incidents, failed terminal intent outcomes, and event-source failures by stable identity; expose an explicit persisted-outcome denominator and bounded UTC reporting window without inventing synthetic events | ✅ 8 acceptance tests + focused incident/intent/event/status/API regression + full backend suite + CI #172 passed on `32d397c` | PR #61 / `32d397c` | Proceed to Phase 8 strategy performance by symbol/timeframe |
| 2026-10-03 | Observability: strategy performance | Aggregate persisted closed trades by symbol/timeframe/strategy/currency with broker-deal precedence, one-position/one-trade semantics, explicit UTC windows, and partial-close-safe accounting | ✅ 8 acceptance tests + focused strategy/reporting/broker-ledger regression + full backend suite + CI #175 passed on `146cbfb` | PR #62 / `146cbfb` | Proceed to Phase 8 export journal / statement comparison |
| 2026-10-03 | Observability: journal export / statement comparison | Add deterministic read-only JSON/CSV journal export and exact-identity external statement comparison with broker-deal precedence, partial-close aggregation, explicit mismatch/unmatched reasons, and no persistence/broker mutation | ✅ 9 acceptance tests + focused journal/ledger/reporting regression + full backend suite + CI #178 passed on `6e41d84` | PR #63 / `6e41d84` | Proceed to Phase 9 README verification metadata |
| 2026-10-03 | Repository/docs: README verification metadata | Refresh stale README verification date and backend-test count from the canonical suite without mixing other cleanup work | ✅ README shows October 3, 2026 + 428 tests; local full backend regression passed with clean tree; CI #181 passed backend + frontend on `c7621aa` | PR #64 / `c7621aa` | Proceed to Phase 9 screenshot update/review |
| 2026-10-03 | Repository/docs: current UI screenshots | Refresh the README Product Gallery with current Trade, Build & Test, and System captures while retaining older screenshots only as labeled prototype history | ✅ Local asset/reference checks + frontend production build passed with clean tree; CI #184 passed backend + frontend on `32489e6` | PR #65 / `32489e6` | Proceed to Phase 9 legacy architecture file review |
| 2026-10-03 | Repository/docs: legacy architecture plans | Preserve historical planning provenance while preventing stale routes/API assumptions from being mistaken for current architecture | ✅ Historical warnings + current-route/API reference checks + whitespace check passed locally; CI #187 passed backend + frontend on `0ab49c4` | PR #66 / `0ab49c4` | Proceed to Phase 9 runtime DB path documentation |
| 2026-10-03 | Repository/docs: runtime SQLite path | Document the actual runtime DB resolver precedence and distinguish the repository-local legacy migration source from active OS-local state | ✅ Local code/doc/path resolution + whitespace checks passed; actual Windows path resolved to `%LOCALAPPDATA%\TradeAgent\data\tradeagent.db`; CI #190 passed backend + frontend on `27f5982` | PR #67 / `27f5982` | Proceed to Phase 9 canonical validation command |
| 2026-10-03 | Repository/docs: canonical validation command | Add one cross-platform validation entry point for the accepted backend suite and frontend production build, then point current docs to it | ✅ Local canonical validator passed 428 backend tests + frontend production build with clean tree; CI #193 passed backend + frontend on `a5bf536` | PR #68 / `a5bf536` | Proceed to Phase 9 CI audit/acceptance |
| 2026-10-03 | Repository/docs: CI audit / acceptance | Audit the existing GitHub Actions workflow against the accepted backend-suite/frontend-build contract and document the verified behavior without unnecessary YAML changes | ✅ Local trigger/job/scope/whitespace checks passed; PR CI #196 passed backend + frontend on `e7b6113`; push-to-main CI #195 passed on `1e43f01` | PR #69 / `e7b6113` | Proceed to Phase 9 optional lint/type-check gate |
| 2026-10-03 | Repository/docs: optional lint/type-check gate | Evaluate existing Ruff/ESLint checks without widening scope; keep TypeScript checking through the production build and document why lint remains optional | ✅ Trial found Ruff 304 violations + ESLint 32 problems; candidate CI failed as expected in #199 and was reverted; cleaned docs-only head `e05ebdb` passed local scope/whitespace checks and CI #200 backend + frontend | PR #70 / `e05ebdb` | Proceed to Phase 9 dependency/deprecation cleanup |
| 2026-10-03 | Repository/docs: dependency/deprecation cleanup | Move TestClient validation to supported Starlette/httpx2 dev dependencies, preserve cTrader's protobuf pin with a precise third-party warning filter, and stop tracking generated egg-info metadata | ✅ Local warning-free TestClient + canonical backend/frontend validation + clean editable-install Git state; CI #203 and final-shape CI #207 passed | PR #71 / `a08891f` | Proceed to acceptance-definition closure: full backend suite |
| 2026-10-03 | Acceptance definition: full backend suite | Close the first acceptance checkbox using the accepted canonical validation path plus merged-main and PR CI evidence | ✅ Local canonical backend suite passed; CI #209 passed backend on merged `main` `9343eea`; PR CI #210 passed backend on `b03601d` | PR #72 / `b03601d` | Proceed to acceptance-definition frontend production build |
| 2026-10-03 | Acceptance definition: frontend production build | Close the second acceptance checkbox using the accepted canonical validation path plus merged-main and PR CI evidence | ✅ Local canonical frontend production build passed; CI #212 passed restart acceptance + build on merged `main` `6faf1d5`; PR CI #213 passed the same frontend job on `c353daa` | PR #73 / `c353daa` | Proceed to acceptance-definition repeated demo trade quantities |
| 2026-10-03 | Acceptance definition: repeated demo trade quantities | Close the third acceptance checkbox from preserved real cTrader demo observations plus current lot-to-protocol-volume implementation continuity | ✅ Original verified baseline records XAUUSD/US30/NAS100 real demo orders at configured 0.10 lot; current backend regression remained green in CI #215/#216; local scope/whitespace checks passed on `300c154` | PR #74 / `300c154` | Proceed to acceptance-definition protection/fail-closed evidence |
| 2026-10-03 | Acceptance definition: protection / fail-closed audit | Evaluate whether current automated hardening plus preserved cTrader field evidence is sufficient to close the protection acceptance checkbox without creating a new trade | 🟨 Automated protection/fail-safe coverage is green and CI #218/#219 passed, but preserved post-hardening real-field evidence is insufficient; checkbox intentionally remains pending | PR #75 / `558322e` | Proceed to acceptance-definition broker position identity; revisit protection on the next normal TradeAgent-managed demo position |
| 2026-10-03 | Acceptance definition: broker position identity | Close the fifth acceptance checkbox from the Phase 1.2 canonical-ID hardening, current matching tests, and restart/recovery identity guarantees | ✅ Persisted broker ID is authoritative; legacy symbol+direction fallback is unique-only; ambiguity/mismatch fails safely; original PR #11 CI #4, current CI #221/#222, and local scope/whitespace checks on `41ff991` passed | PR #76 / `41ff991` | Proceed to acceptance-definition closed-trade cTrader reconciliation |
| 2026-10-03 | Acceptance definition: closed-trade cTrader reconciliation | Close the sixth acceptance checkbox from preserved real cTrader close evidence plus current broker-ledger and exact-identity statement-comparison behavior | ✅ Real NAS100/US30/XAUUSD closes reconciled to cTrader total -12.68 CHF with broker close price/time; current broker-deal truth remained green in CI #224/#225; local scope/whitespace checks passed on `17af65a` | PR #77 / `17af65a` | Proceed to acceptance-definition broker monetary-basis controls; keep real partial-close field observation pending |
| 2026-10-03 | Acceptance definition: broker monetary basis | Close the seventh acceptance checkbox from the verified real CHF cTrader account snapshot plus current fail-closed monetary-basis, daily-loss, risk-sizing, and cross-currency behavior | ✅ Demo mode uses verified broker currency/equity while paper mode keeps virtual equity separate; PR #18 CI #19, current CI #227/#228, and local scope/whitespace checks on `813bcea` passed | PR #78 / `813bcea` | Proceed to acceptance-definition restart/recovery with open positions |
| 2026-10-03 | Acceptance definition: restart/recovery with open positions audit | Evaluate whether durable restart/recovery coverage is sufficient to close the open-position restart acceptance checkbox without manufacturing a broker position | 🟨 PR #53 durable restart/recovery and CI #230/#231 are green, but the required real cTrader restart with an actually open TradeAgent-managed demo position has not occurred; checkbox intentionally remains pending | PR #79 / `26aa162` | Proceed to acceptance-definition safety controls; revisit restart/recovery on the next normal open demo position |
| 2026-10-03 | Acceptance definition: safety controls | Close the ninth acceptance checkbox from Phase 3.2 direct safety-control acceptance tests plus current demo/live routing and Phase 7 failure-mode safeguards | ✅ PR #25 directly acceptance-tested operator safety gates; live routing remains blocked; ambiguous/rejected broker paths fail safely; post-merge CI #233, PR CI #234, and local scope/whitespace checks on `4f22aa7` passed | PR #80 / `4f22aa7` | Proceed to acceptance-definition Trade Journal decision explainability |
| 2026-10-03 | Acceptance definition: Trade Journal decision explainability | Close the tenth acceptance checkbox after auditing reviewer-facing decision/risk/broker/result context and promoting realized-P&L provenance into the normal Journal drill-down | ✅ Local Journal explainability 3/3 + restart acceptance 3/3 + frontend production build passed on `7457d87`; PR CI #237 passed full backend + both frontend acceptance tests + build; no execution/broker/storage behavior changed | PR #81 / `7457d87` | Proceed to acceptance-definition Build & Test methodological validation |
| 2026-10-04 | Acceptance definition: Build & Test methodology | Close the eleventh acceptance checkbox from Phase 4.3–4.6 accounting, realism, leakage-safe validation, and lifecycle-governance evidence | ✅ Focused current Phase 4 methodology suite + canonical validation passed locally on `044805f`; PR CI #240 passed backend + frontend acceptance/build; Phase 5 real-feed/threshold evidence remains separate and 60% stays unchanged | PR #82 / `044805f` | Proceed to acceptance-definition generated-strategy isolation |
| 2026-10-04 | Acceptance definition: generated-strategy isolation | Close the twelfth acceptance checkbox from sandbox isolation, trusted-registry exclusion, exact-source lifecycle versioning, and central execution gating | ✅ Local focused sandbox/lifecycle suite + canonical validation passed on `354744b`; corrected safety-boundary text check, scope/whitespace, and clean tree passed; PR CI #243 passed backend + frontend | PR #83 / `354744b` | Proceed to acceptance-definition failure-scenario exposure containment |
| 2026-10-04 | Acceptance definition: failure-scenario exposure containment | Close the thirteenth acceptance checkbox from ambiguous-open, protection, close, persistence, disconnect, and restart containment invariants | ✅ Focused current containment suite + canonical validation passed locally on `2912ae2`; PR CI #246 passed backend + frontend acceptance/build; separate real-field observations remain pending without weakening automated containment | PR #84 / `2912ae2` | Proceed to acceptance-definition documentation/current-implementation consistency |
| 2026-10-04 | Acceptance definition: documentation consistency | Close the fourteenth acceptance checkbox after auditing current product/runtime/CI/SQLite/generated-strategy documentation against the implementation | ✅ Six-file documentation scope and current wording checks + canonical validation + whitespace/clean-tree checks passed locally on `2ea33d7`; corrected SQLite lookup confirmed active path and legacy-migration wording; PR CI #249 passed backend + frontend restart/Journal acceptance + production build | PR #85 / `2ea33d7` | Acceptance-definition sweep complete; preserve remaining real-field/research checks as pending until qualifying evidence is safely available |
| 2026-10-04 | Phase 5.1 connected historical-feed evidence | Add a read-only verifier through the running backend and execute the trusted-strategy × enabled-target matrix against the positively confirmed cTrader demo session | ✅ 14 focused tests + full backend suite passed locally on `7fb61ca`; real NAS100/US30/XAUUSD M5 matrix completed 9/9 with 1,379 bars per target; PR CI #252 passed backend + frontend; all 9 full-period net returns were negative, so no strategy/threshold change is authorized | PR #86 / `7fb61ca` | Proceed to Phase 5.3 read-only sample-sufficiency re-check; keep global 60% unchanged |
| 2026-10-04 | Phase 5.3 threshold sample-sufficiency re-check | Re-run the existing read-only per-cell screening against current persisted automatic-trade evidence without selecting or mutating a threshold | 🟨 7 focused tests + full backend suite passed locally on `601f776`; runtime threshold stayed 0.60; 0/3 cells qualified (27 NAS100 breakout, 26 US30 breakout, 41 XAUUSD SMA baseline trades); PR CI #255 passed | PR #87 / `601f776` | Keep Phase 5.3 pending until more closed automatic trades accumulate; proceed to the next safely actionable field check |
| 2026-10-04 | Phase 7 Ollama/model unavailable field verification | Force a real Windows Ollama outage by stopping both the server and app supervisor; verify truthful degraded state, deterministic-trading independence, zero exposure side effects, and full recovery | ✅ Real outage/recovery passed; 16 focused tests passed; timing-sensitive monitor test passed 3/3 on retry; full backend suite passed locally on `e14068c`; PR CI #258 passed backend + frontend | PR #88 / `e14068c` | Deployment-ready baseline reached; remaining broker-position/sample-dependent checks move to post-deployment evidence and must not block normal demo use |
| 2026-10-04 | Final deployment documentation consistency | Re-confirm the documentation-consistency acceptance evidence against the merged deployment-ready baseline after PRs #86–#88 | ✅ Local docs-only validation passed on `15b5706`: exactly one changed file (`docs/TRADEAGENT_ROADMAP.md`), `git diff --check` clean, all final acceptance wording present, and working tree clean; PR CI #261 passed backend tests + frontend restart/Journal acceptance + production build | PR #89 / `15b5706` | Baseline documentation closure verified; merge and return local `main` to a clean synchronized state |
| 2026-10-04 | Phase 10.1 cTrader account discovery foundation | Retain and expose every authorized cTrader account with broker-reported Demo/Live type and selected-account identity, without yet changing account switching or order routing | ✅ Local focused suite 20/20 + full backend regression + frontend build passed on `419ab23`; final local head `46fdf75` clean under `git status --short` and `git diff --check`; PR CI #264/#265 passed | PR #90 / `46fdf75` | Proceed to Phase 10.2 dashboard account selector and persisted active account |
| 2026-10-04 | Phase 10.2 cTrader dashboard account selector | Persist the operator-selected authorized cTrader account and expose a cTrader-style broker/Demo-Live/login selector while keeping active transport truth separate | ✅ Local focused suite 28/28 + full backend regression + frontend build passed on `c3b79ff`; local tree/diff clean; PR CI #274 passed | PR #91 / `c3b79ff` | Proceed to Phase 10.3 account-aware transport switching |
| 2026-10-04 | Phase 10.3 cTrader account-aware transport switching | Make the persisted account selection drive safe same-host re-authentication or Demo↔Live client replacement without restarting the Twisted reactor | ✅ Local focused suite 59/59 + full backend regression + frontend build passed on `451c5d3`; local tree/diff clean; PR CI #287 passed | PR #92 / `451c5d3` | Proceed to Phase 10.4 account-neutral execution path |
| 2026-10-04 | Phase 10.4 cTrader account-neutral execution | Generalize the guarded cTrader execution path from Demo-specific semantics to the explicitly selected authenticated Demo or Live account without weakening risk/protection/reconciliation safeguards | ✅ Initial local regression exposed stale demo-only fixtures and a real monetary-snapshot Demo guard; repaired final head `a6941c0` passed focused regression, full backend suite, frontend build, clean tree/diff checks, and PR CI #320 | PR #93 / `a6941c0` | Proceed to Phase 10.5 documentation and operator/risk disclaimer cleanup |
| 2026-10-04 | Phase 10.5 documentation and operator disclaimer | Align README, architecture, environment bootstrap guidance, operations, generated-strategy security, and architecture diagram with the account-neutral Demo/Live execution model and explicit Live-risk warning | ✅ Local documentation consistency checks + full backend regression + frontend production build passed on `257e90b`; working tree/diff clean; PR CI #323 passed | PR #94 / `257e90b` | Phase 10 implementation complete; require final docs-only CI, merge, sync local main, then gather remaining broker-position/sample evidence naturally |
| 2026-10-06 | Phase 10.6 Trade-dashboard cTrader selector + Live arming + transport isolation | Expose authorized Demo/Live account selection on Trade, preserve selected-vs-active truth, add runtime-only Live arming, serialize cross-host auth/directory refresh, redact auth logs, and isolate OpenApiPy TCP queues per connection | ✅ Focused cTrader suite + full backend regression passed locally on `91cdf9e`; real Demo `44089601` → Live `48922568` → Demo smoke passed with Live disarmed and 7-account Demo-directory refresh clean; PR CI #388 passed backend + frontend | PR #96 / `91cdf9e` | Merge after final docs-only CI, sync local main, then resume only the remaining evidence-dependent roadmap checks without manufacturing trades or changing the 60% threshold |
| 2026-10-06 | Real backend restart with open broker positions | Restart the backend through the normal launcher while two canonical, fully protected Demo positions are open, then verify the same broker IDs and protection truth after recovery | ✅ US30 `57782376` + XAUUSD `57783302` recovered as `id_match` + `protected`; Demo `44089601` authorized/verified/execution-ready; local docs-only staging validation passed on `b2048b4`; PR CI #391 passed backend + frontend | PR #97 | Final docs-only validation/CI, merge, sync local main, then close the already-captured Phase 2.3 real broker-truth observation as the next smallest evidence item |
| 2026-10-06 | Phase 2.3 real broker-truth field observation | Verify the Position-panel broker-truth fields against a naturally opened TradeAgent-managed cTrader Demo position without mutating the trade | ✅ XAUUSD local `107` / broker `57779123`: quantity `0.1`, broker entry `4131.83`, SL `4135.97`, TP `4123.1`, CHF basis, `protected`, `id_match`, timestamped broker snapshot; 1/1 protection-health coverage; local staging validation passed on `174d26e`; PR CI #394 passed backend + frontend | PR #98 | Final docs-only validation/CI, merge, sync local main, then resume only the remaining naturally evidence-dependent partial-close / protected-disconnect checks |
| 2026-10-06 | Phase 1.4 real cTrader Demo partial-close field verification | Partially close one normal TradeAgent-managed broker position and verify residual quantity, authoritative broker-deal P&L, canonical identity, and continued broker protection | ✅ XAUUSD local `109` / broker `57783302`: `0.10 → 0.05` lots, `36.29 CHF` realized P&L from `ctrader_deal_partial`, one new broker deal, canonical `id_match`, residual 100% protected; local docs-only staging validation passed on `9b127bf`; PR CI #397 passed backend + frontend | PR #99 | Final docs-only validation/CI, merge, sync local main, then reuse this preserved evidence for the separate Phase 7 partial-close field-observation item |
| 2026-10-06 | Phase 7 real cTrader Demo partial-close field observation | Close the remaining Phase 7 field-evidence checkbox by reusing the already-preserved normal partial-close observation without manufacturing a second trade | ✅ XAUUSD local `109` / broker `57783302`: `0.10 → 0.05` lots, `36.29 CHF` from `ctrader_deal_partial`, `partial_close_synced`, exact authoritative `0.05` closed/required lots, canonical `id_match`, residual 100% protected; local staging validation passed on `341ab60`; PR CI #400 passed backend + frontend | PR #100 | Final docs-only validation/CI, merge, sync local main, then perform the still-pending Phase 7 protected-position disconnect/recovery field observation only when a safe qualifying TradeAgent-managed Demo position exists |
| 2026-10-06 | Phase 2.5 cTrader-style lot-size entry | Replace misleading four-decimal Trade setup lot entry with two-decimal cTrader-style input formatting while preserving backend broker-contract validation | ✅ Focused frontend lot-size test 3/3 + production build (702 modules) + clean diff/worktree + browser smoke showing correct two-decimal UI; PR CI #404 passed on implementation head `02997a0` | PR #101 / `02997a0` | Final docs-only validation/CI, merge, sync local main, then resume the pending Phase 7 protected-position disconnect field observation only when a natural qualifying Demo position exists |
| 2026-10-06 | Phase 5.3 threshold sample-sufficiency re-check | Re-run the existing read-only sufficiency screen after additional naturally closed automatic trades while Phase 7 field evidence remained blocked by zero open managed positions | 🟨 0/3 cells sufficient; NAS100 31, US30 31, XAUUSD 48 baseline trades; all cells have 100% R coverage and sufficient win/loss diversity, but minimum sample, 95% margin-of-error, and bucket-coverage gates still fail; threshold stayed 0.60 and no threshold was selected | Evidence-only PR | Keep 60% unchanged; resume Phase 7 disconnect/recovery only when a natural protected Demo position exists |
| 2026-10-06 | Phase 10.7 Windows Credential Manager hardening | Move cTrader client ID/secret/access token out of plaintext project `.env` into Windows Credential Manager with verified migration, rollback, status, and emergency restore tooling | ✅ 8 credential tests + 56 focused cTrader safety tests + full backend suite; real two-stage migration/restart passed; plaintext secret assignments absent; Demo `44089601` verified/execution-ready and 7-account directory intact using Credential Manager only; CI #409 passed on `9e1b716` | PR #103 / `9e1b716` | Final docs-head validation/CI, merge, sync main, then return to pending Phase 7 protected-position disconnect/recovery only when a natural qualifying Demo position exists |
| 2026-10-06 | Phase 2.6 chart position / SL / TP overlays | Render actual open-position entry/protection levels on the Trade chart from existing position truth, with strict broker-vs-paper source semantics | ✅ Focused overlay truth tests 4/4, frontend production build 703 modules, clean diff/worktree, CI #413 passed on `b5a673d`; runtime had zero open positions so real browser field observation is deferred until the next natural position | PR #104 / `b5a673d` | Merge after final docs-head validation/CI; preserve browser field observation as post-merge evidence, then implement Phase 2.7 signal visualization/trade-from-signal workflow |
| 2026-10-06 | Phase 2.7 chart signal visualization and guarded trade-from-signal | Show recent actionable analysis markers, focus exact saved-signal Entry/SL/TP snapshots, and require Review -> Confirm before routing a selected signal through the existing manual-order API | ✅ 6/6 focused signal tests, 4/4 chart-position regression, 704-module production build, clean diff/worktree, browser smoke with existing XAUUSD M5 SELL 85% signal, and CI #420 on `ab0bd70`; no broker order submitted during UI validation | PR #105 / `ab0bd70` | Final docs-head validation/CI, merge, sync main, then resume broker-dependent Phase 7/Phase 2.6 field evidence only when a natural protected Demo position exists |
| 2026-10-07 | Phase 7 untracked broker exposure fail-closed entry gate | Block fresh cTrader entries whenever broker exposure is not fully represented by canonical local broker-position IDs, while preserving existing managed-position maintenance/recovery paths | ✅ Real stale-runtime baseline captured 2 broker positions vs 1 canonical tracker; repaired gate passed 5/5 focused tests, 16/16 ACK/persistence regression, 42/42 Phase 7/execution/reconciliation regression, full backend suite, 704-module frontend build, clean diff/worktree, and exact-head CI #426 on `b6033b9` | PR #106 / `b6033b9` | Final docs-head validation/CI, merge, sync main; keep engine off until broker/local exposure is clean; resume real protected-position disconnect/recovery only on the next natural qualifying position |
| 2026-10-07 | README chart-native signal gallery | Add `Trade_Main_2.png` to Product Gallery → Trade and document chart-native actionable signal markers, exact saved Entry/SL/TP review, and guarded operator Confirm/Cancel submission distinct from separately enabled automated execution | ✅ Local docs validation confirmed exact image reference, tracked 267090-byte PNG, README wording, clean whitespace/worktree; CI #429 passed on `520aea6` | PR #107 / `520aea6` | Final docs-head validation/CI, merge, sync main; roadmap execution sequence remains unchanged |
| 2026-10-07 | Phase 2.8 canonical completed-trade Journal | Replace audit-event-default Journal with a canonical closed-position ledger, all-history/date/source filters, execution origin, and per-currency filtered realized totals | ✅ 10/10 backend Journal tests + 6/6 frontend Journal tests + full backend regression + 705-module frontend build + clean tree/diff + CI #433; browser/API check exposed 3 canonical rows / +2.48 CHF versus 4 cTrader closes / -17.91 CHF | PR #108 / `4009e4c` | Phase 2.9: diagnose the missing XAUUSD 0.10 lot / -20.39 CHF broker close by exact identity before any repair |
| 2026-10-07 | Phase 2.9 exact broker-history orphan recovery | Recover TradeAgent-originated closed cTrader positions missing from the active canonical ledger by exact opening marker + immutable broker position/deal identity; keep unknown legacy metadata explicit and make future client-order IDs globally unique across runtime DB generations | ✅ 4/4 focused recovery tests + 36/36 ACK/restart/reconciliation regression + full backend suite + 705-module frontend build + clean diff/worktree + CI #437; real reconcile recovered target broker position `57868693` / deal `63499285` exactly once, second run recovered 0, and Journal matched cTrader at 4 trades / -17.91 CHF; 23 exact-identity historical broker orphans were restored in the first bounded sweep | PR #109 / `82f14d0` | Final docs-head CI, merge, sync main; next natural protected TradeAgent-managed position can satisfy pending Phase 2.6 overlay and Phase 7 disconnect/recovery field observations |
| 2026-10-08 | Phase 2.10 Journal account-realized summary + history-range UX | Default Completed trades to Broker account; color realized headline by P&L polarity; exclude paper simulation from account headline; replace exact close-date filter with inclusive From/To and explicit All history default/control | ✅ 7/7 Journal tests + 706-module frontend build + clean diff/worktree + CI #457 on `88baae6`; final browser smoke passed Broker account default, polarity styling, From/To open-ended + same-day + bounded semantics, All history reset, and filter preservation; mixed-currency legacy history still fails closed by design | PR #111 / `88baae6` | After merge/sync, operator requested compact Build & Test / Strategy Studio UX cleanup before returning to Phase 2.11 account-identity backfill |
| 2026-10-07 | Phase 3.5 compact System operations console | Replace the long System document layout with a compact health/safety/diagnostics console, remove duplicate account and engine controls, summarize safety by default, and consolidate operational history into tabs | ✅ 3/3 focused System tests + 706-module frontend build + full canonical validation + clean diff/worktree + browser smoke of compact layout/readiness/actions/activity/Safety modal; exact-head CI #442 passed on `81cd46a` | PR #110 / `81cd46a` | Final docs-head CI, merge, sync main; resume production-style Demo operation and gather remaining broker-position/sample evidence naturally |
| 2026-10-09 | Phase 4.7 compact Strategy Studio workflow | Compress Build & Test into a day-to-day research workspace; move AI/assumption/advanced controls behind compact disclosure; harden field-discovered Studio routing, Ollama thinking/timeout, and deterministic draft/refinement fallback behavior | ✅ 27/27 focused backend + 3/3 focused frontend tests, 707-module build, full canonical validation, clean diff/worktree, real XAUUSD M5 draft/refinement/backtest browser flow, and implementation-head CI #485 on `3375256f` | PR #112 / `3375256f` | Final docs-head CI, merge, sync main, then resume Phase 2.11 account-identity scoping |
| 2026-10-11 | Phase 4.8 explicit flat-target runtime semantics | Distinguish Strategy Studio target-flat from runtime no-trade hold; make flat a close-only action for tracked paper/cTrader positions while preserving verified broker-close safety and entry-only gate bypass | ✅ 40/40 focused safety+engine tests, full canonical validation, 707-module frontend build, clean diff/worktree, and exact-head CI #492 on `f852481` | PR #113 / `f852481` | Final docs-head CI, merge, sync main; then Phase 4.9 sandboxed exact-source runtime adapter |
| 2026-10-16 | Phase 10.8 Alpaca Paper read-only broker foundation | Add secure Alpaca Paper credentials plus read-only account/position/order broker truth without changing cTrader routing or allowing Alpaca execution | ✅ 17/17 focused Alpaca+credential tests, full canonical validation, 707-module frontend build, clean diff/worktree, CI #495 on `e562a91`, and real read-only Paper smoke returning ACTIVE account + 4 positions + 19 orders with no broker mutation | PR #114 / `e562a91` | Final docs-head CI, merge, sync main; then Phase 10.9 Alpaca Paper execution/reconciliation |
| 2026-10-17 | Phase 10.9 Alpaca Paper execution and reconciliation | Add durable/idempotent Paper mutation with exact client-order identity, restart-safe reconciliation, explicit full-position close semantics, and immutable broker evidence while keeping Alpaca out of autonomous routing | ✅ 35/35 focused Alpaca+credential tests, 45/45 cTrader/execution safety regression, full canonical validation, 707-module frontend build, clean diff/worktree, CI #505 on `5c12630`, and real SOL/USD Paper field cycle: minimum-size rejection captured safely, $10 entry recovered after restart by exact client-order ID with no automatic resubmission, then full close reconciled to flat with zero open positions | PR #115 / `5c12630` | Final docs-head CI, merge, sync main; then Phase 10.10 explicit broker venue selection |
| 2026-10-17 | Phase 10.10 explicit broker venue selection | Persist operator-selected cTrader/Alpaca routing identity per watchlist row, require explicit Alpaca asset class, expose compact Trade setup controls, and block wrong-broker fallback while autonomous Alpaca routing remains gated | ✅ 47/47 focused venue/model/persistence/risk/API/engine tests, 35/35 Alpaca 10.9 regression, 57/57 cTrader execution/recovery regression, full canonical validation, 707-module frontend build, clean diff/worktree, and CI #508 on `8aca54a` | PR #116 / `8aca54a` | Final docs-head CI, merge, sync main; then Phase 4.9 sandboxed Strategy Studio runtime adapter |
| 2026-10-17 | Phase 10.11 Alpaca runtime market-data shadow | Add provider-specific Alpaca stock/ETF + crypto bars to trusted runtime strategy analysis while preserving explicit venue identity, separate cache boundaries, and zero autonomous broker mutation | ✅ 45/45 focused Phase 10.11 tests, 35/35 Alpaca 10.9 regression, 66/66 venue/cTrader safety regression, real read-only SPY + BTC/USD local adapter smoke (20 M5 bars each), full canonical validation, 707-module frontend build, clean diff/worktree, and CI #511 on `d279e41` | PR #117 / `d279e41` | Final docs-head CI, merge, sync main; then Phase 10.12 Alpaca Paper trusted-runtime execution routing |
| 2026-10-18 | Phase 10.12 Alpaca Paper trusted-runtime execution routing | Add explicit per-row Alpaca qty/notional Paper routing through trusted strategies, shared risk gates, durable reconciliation, and same-direction hold/opposing-signal flatten without cTrader or Alpaca Live fallback | ✅ Implementation-head local focused 67/67 plus cTrader/venue 66/66, full canonical validation and 707-module frontend build, CI #514 on `acd29f0`; real Paper USD 10 SOL/USD M15 trusted entry intent 4741 and M5 trusted flatten intent 4742 both executed; final broker 0 positions/0 open orders; isolated broker-backed cloned-DB restart replay recovered both intents without any new submit/close (not a naturally pending order) | PR #118 / `acd29f0` | Final roadmap-only head local/CI checks, merge PR, sync main; reassess Alpaca Paper hardening before returning to Phase 4.9/4.10 |
| 2026-10-18 | Phase 10.13 Alpaca Paper protection readiness / operator disclosure | Assess Paper market-order protection gap by asset class, warn in Trade setup only when an Alpaca row is configured, clarify documentation and require supervised Paper experiments | ✅ 2/2 focused UI source regression + complete backend/frontend canonical validation (707 modules) + clean worktree/diff on `b285087`; PR #119 CI #518 green; operator browser snapshots confirmed no warning for cTrader-only rows and legible Alpaca protection warning with Paper auto-trade unchecked | PR #119 / `b285087` | Verify final docs-only head/CI, merge and sync local main, then scope broker-side Paper protection implementation separately before unattended execution |
| 2026-10-18 | Phase 10.14 Alpaca Paper protected-entry fail-closed foundation | Block new unprotected autonomous Alpaca Paper entries after shared risk checks; preserve trusted exits and operator Paper APIs; introduce a non-submitting, strictly validated US-equity bracket request builder, plus explicit UI/README warning | ✅ Local focused 27/27 and broker/cTrader safety 49/49; frontend disclosure 2/2; canonical backend and 707-module frontend build passed; clean git/diff; GitHub Actions #521 passed on `e78bc84` | PR #120 / `e78bc84` | Final docs-only head local/CI review; merge and sync main; then implement separate broker-backed equity bracket parent/legs, recovery and safe flatten lifecycle; crypto auto entries remain blocked |
| 2026-10-18 | Phase 10.15 Alpaca Paper read-only bracket parent/leg broker truth | Preserve exact Alpaca broker parent/leg identifiers, order classes, exit price and optional grouping/replacement metadata; add explicit nested lookups and strict fail-closed proof requiring independently verified open equity position | ✅ 52/52 focused bracket/protected-entry tests + 57/57 Alpaca/cTrader safety regressions; full canonical backend and frontend (707 modules), clean git/diff; PR #121 implementation-head CI #524 green on `94b9fcc`; mocked provider payloads only | PR #121 / `94b9fcc` | Final docs-head local/CI validation, merge and main sync; next separately governed durable bracket submission, leg lifecycle, restart and safe flatten; crypto auto entry stays blocked |
| 2026-10-18 | Phase 10.16 Alpaca Paper durable read-only bracket observations | Add append-only intent-scoped historical snapshots for independently checked Alpaca Paper US-equity bracket parent, stop and target legs; fail closed on unavailable broker truth, never treat old proof as current, and preserve auto-entry lockout | ✅ Local focused 66/66, Alpaca/cTrader safety 57/57, full canonical backend+707-module frontend build twice, clean git/diff; PR #122 exact implementation-head CI #527 green on `9f0c52e`; mocked broker reads, no order mutation | PR #122 / `9f0c52e` | Validate final docs-only PR head local/CI, merge, synchronize main, then separately implement durable protected bracket submission/reconciliation plus safe exit/cancel/restart lifecycle |
| 2026-10-18 | Phase 10.17 Alpaca Paper bracket reservation and one-shot claim | Store validated native US-equity bracket request and globally unique client identity atomically before any mutation; reject same-symbol reservations, mark one-shot claim durably, exclude bracket intents from simple-order reconciliation | ✅ 84/84 focused and 57/57 Alpaca/cTrader safety tests; full backend plus frontend 707-module build; clean git/diff; exact implementation-head CI #530 successful on `a1e6f34`; mock-only, no broker mutations | PR #123 / `a1e6f34` | Final docs-head validation, merge and clean main sync, then separately govern supervised native bracket POST, ambiguous recovery, live leg verification and safe cancel/flatten |
| 2026-10-21 | Phase 10.18 supervised single-use Alpaca Paper equity bracket POST | Add private operator-confirmed Paper-only native bracket POST guarded by durable single-use dispatch, ambiguous-submission no-retry recovery, request-preserving SQLite numeric validation and read-only historic broker proof; no automatic entry integration | ✅ Corrected implementation `08c9c73`: local focused 109/109 + Alpaca/cTrader 57/57, canonical full backend tests and 707-module frontend build, clean git/diff; exact-head GitHub CI #534 passed. Earlier mismatch on `9ceb0ab` caused ten failures / CI #533 failed and was corrected. Mock broker tests, zero live/Paper orders | PR #124 / `08c9c73` | Final docs-only head validation and CI; merge, clean sync main; next separately reconcile actual active parent/SL/TP broker protection and safe close/cancel/restart/partial fills before any automatic Paper entry |
| 2026-10-21 | Phase 10.19 Alpaca Paper read-only bracket lifecycle reconciliation and leg ID continuity | Add on-demand exact nested parent/stop/target + separate position truth, classify unknown/partial/missing exits as unresolved and prevent silently accepting changed broker protective-leg identities after restart | ✅ Local focused 135/135 twice and Alpaca/cTrader safety 57/57; full canonical backend and frontend 707-module build, clean git/diff; exact implementation-head CI #537 successful on `a947cd2`; mocked reads, zero broker mutation | PR #125 / `a947cd2` | Validate docs-only final PR head local/CI, merge and clean main sync, then separately govern exit/cancel/OCO, partial-fill and safe flatten/orphan handling prior to automatic Paper entries |
| 2026-10-22 | Phase 10.20 supervised Alpaca Paper bracket cancel/exit Codex handoff (WIP) | Preserve local Codex implementation with one-shot durable cancellation/close claims, pure partial-fill/OCO accounting, inventory/capacity guards and operator runbook; fix CI test isolation | 🧪 Local 188/188 focused, 57/57 broker safety, full backend + 707-module frontend build and clean diff; corrected implementation CI #541 green at `a68f044`; initial #540 failed two missing broker inventory mocks. Mock-only with **no broker mutations** | Draft PR #126 / `a68f044` | Safety review and **explicit merge approval** outstanding; Paper field observations separately unauthorized; cancellation-to-close can expose a position; do not mark phase verified or enable automation |
| 2026-10-23 | Phase 10.20 supervised-only bracket lifecycle merge approval (no broker authorization) | Operator approved proceeding with internal supervised-only code after exact-head local/CI validation; cancellation-to-close exposure, non-reduce-only close, field evidence and unattended readiness explicitly deferred | ✅ Mock local focused 188/188; full backend + frontend 707 modules; clean worktree/diff at `be880c9`; CI #541 and #543 successful. No live/Paper order transmissions during validation | Draft PR #126 / `be880c9` | Docs-only head local + exact CI, merge and synchronize main; later monitoring/escalation, broker field validation and recovery remain separately gated |
| 2026-10-23 | Phase 10.21 opt-in Paper protection observation and local incident monitoring (mock-verified) | Operator-started read-only monitor and exact Paper bracket inspection; durable incident dedupe, restart-gap warning, scope cap and monitor severity serialization fix (`critical` → valid incident level `error`, preserving `monitor_severity`) | ✅ Local focused monitor/bracket suite, broker safety **57/57**, full backend and frontend 707-module build, clean worktree/diff; CI **#550** green on implementation `a4dff23`. No Paper broker reads/orders | Draft PR #128, branch `phase-10/alpaca-paper-protection-monitor` | Final docs-only head local/CI checks and merge outstanding; field evidence, unattended watchdog/push escalation, account-wide orphan discovery and recovery remain separate; no Alpaca auto-trading |
| 2026-10-24 | Phase 10.22 offline Paper monitor watchdog (mock-verified, merge pending) | Explicit SQLite-only watchdog with stale/missing/invalid/unsafe heartbeat states, persisted deduplicated operator incidents, review-on-recovery and nonzero CLI exit; no Alpaca client/network/broker mutation | ✅ Windows focused mock tests, **57/57** broker safety, full backend and frontend **707-module** build, clean tree/diff; implementation-head CI **#553** backend/frontend green at `ee8ea09` | Draft PR #129 / `ee8ea09` | Final docs-only head local/CI check and merge; OS-independent alert delivery, unattended liveness, account-wide orphan audit and field evidence remain blocked |
| 2026-10-24 | Alpaca integration fixed five-gate scope review — mock/code scope unchanged | Verified local `main` synced at `c41109b`; documentation maps research and supervised Paper to an available product path, sets autonomous US-equity Paper B1–B5 acceptance packages, leaves autonomous crypto and Live separately blocked | ✅ Windows local full backend + 707-module Vite build, clean docs-only diff/tree on `56fa702`; GitHub Actions **#556** green on same head. Final evidence-docs-head sync/CI pending; **no broker field queries, orders or activation** | Draft PR #130 / `56fa702` | Merge verified docs after final-head checks; explicitly choose A or B before more implementation, do not invent further phases |
| 2026-10-25 | Option A read-only Alpaca SPY/QQQ D1 trusted-strategy baseline | Add manually invoked read-only six-case trusted-strategy research script and mocked tests, 70/30 development/OOS, bounded costs | ✅ Windows focused 16/16; full backend regression, frontend 707-module build; CI #559/#560/#561 all passed. PR #131 squash-merged `88a38d6` and operator-local main clean. Original mock-only validation had no real provider field data | PR #131 merged / `88a38d6` | Real historical study observed 2026-10-25; separate field-evidence report PR before methodological fixes |
| 2026-10-25 | Option A Alpaca IEX historical SPY/QQQ first field evidence (docs review) | Review 84-KB operator JSON, 500 D1 bars each SPY/QQQ, six trusted strategies and development/OOS/regime/cost sensitivities; record SHA-256 and non-executable fill-model limits. Document deferred old-repo-first private ChatGPT plugin architecture in issue #133 | ✅ **Research evidence verified, not profitability:** Windows focused **16/16**, full backend and 707-module frontend passed on docs head `bae2362`; whitespace issue repaired at `767dc04`; Windows clean diff/worktree and CI #565 on `ddffd97`; **final study/report head `fdc7ade` Windows exact-head docs-only diff/tree and CI #566 (both jobs) passed**. No Paper/Live orders; no strategy promoted | Draft PR #132 / `fdc7ade` | Final status-docs head Windows/CI, merge PR #132 and sync local main; then separate daily `pct_change` fix; plugin issue #133 stays deferred |
| 2026-10-25 | Option A deterministic observed-session Sharpe/avg daily returns | Correct `studio_backtests._daily_metrics` (shared with runtime auditor) to discard unobserved UTC market-calendar dates before explicit `pct_change(fill_method=None)`, with focused no-warning, weekend/intraday and sparse-series regression tests | ✅ Implementation code-head verified `a7e2bc6`: operator Windows focused **25/25** and full backend regression + 707-module frontend build passed; diff/worktree clean, GitHub exact-head CI **#569** backend/frontend green. Previous Alpaca study JSON unchanged; execution fills remain unvalidated. Final release head `be1e13c` passed Windows exact-head/docs-only diff, clean tree and GitHub CI **#571**; PR #134 merged as `6e2965c`, operator main clean and synchronized | Merged PR #134 / `6e2965c` | Next independent runtime OHLC stop/target and adverse-gap fill audit; no trades |
| 2026-10-25 | Option A trusted runtime protective OHLC and gap-fill audit | Check standing SL/TP at each observed bar open (including no_trade), then high/low after next-open signals; stop-first ambiguous candles, gap stops at worse open, favorable gap target at limit | ✅ Windows focused **28/28**, full regression and Vite **707 modules** on `c6d7e1a`, CI #573; final Windows docs-only SHA `ae949bb` clean and CI #574 green. Historical research model only | Merged PR #135 / `ce3524e5b69f3e9a1de9df7ce75db4d5fe4617d6` | Operator local `main` matches `origin/main` clean. Next distinct OHLC data-integrity task |
| 2026-10-26 | Option A malformed historical OHLC price-bar rejection | Reuse `assess_market_bar_snapshot(check_extreme_range=False)` in shared Studio/runtime research input validation on all historical bars | ✅ Windows focused **49/49**, full backend/frontend regression and GitHub CI #576 on `bcf8aeb5`; final docs-only SHA `8d42483` Windows/CI **#577** verified; no execution or profitability claim | Merged PR #136 / `9384ab1567ea105008f0848d067a8a2afc698015` | Operator local `main` equals `origin/main` at merge SHA, worktree clean; next isolated intraday timestamp validity item |
| 2026-10-26 | Option A intraday research timestamp overlap guard | Reject overlapping M1/M5/M15/M30/H1 observed research candles without inventing missing data or rejecting H4/D1 session variations | ✅ Windows focused 58/58 warning-targeted tests and full 707-module frontend/backend regression at `2d6d24a`, exact CI #584; final Windows docs-only SHA `c7ab4c2` and CI #586 verified | Merged PR #137 / `a573cea3c81f143a99a66555e5beeef17dad60dc` | Operator local `main` matches `origin/main` with clean working tree; next distinct D1 Alpaca time-label research item |
| 2026-10-26 | Option A Alpaca US-equity D1 session-start label integrity | Validate midnight America/New_York weekdays and DST-aware UTC 04:00/05:00 labels before read-only StrategyV2 audits | ✅ Operator Windows 61/61 focused, full backend/frontend 707-module build at `46dfb9d`; exact CI #588 green; final docs-only `7607dac` Windows checked and exact CI #590 backend/frontend green | Merged PR #138 / `cca795d75ddb4ac1c9cf2feb01330d8770e4ce1e` | Operator clean local `main == origin/main` at merge SHA; next isolated exchange-calendar item |
| 2026-10-27 | Option A Alpaca D1 observed-session exchange-calendar cross-check | Read-only paper GET `/v2/calendar` with bounded observed NY dates; fail closed on off-calendar D1 bars; report early-close observations and unobserved sessions without synthetic filling | ✅ Operator Windows **73/73** focused and full backend/frontend 707-module build at `b49be6e`, GitHub CI #594 passed. Final docs-only `0c8218e` passed Windows SHA/diff/worktree and CI #595 | Merged PR #139 / `a2efd26e47608b1aa503e7a524e94f3ec750e2fc` | Operator local main matches `origin/main`, worktree clean; next independent missing-session gate |
| 2026-10-28 | Option A Alpaca D1 missing scheduled session integrity | Fail closed when scheduled in-range SPY/QQQ D1 exchange sessions have no observed candle; bounded date diagnostics, no synthetic bars or research report on failure | ✅ Windows **76/76** focused tests, full backend/707-module frontend build and CI #597 at `20c876d`. Final docs-only `a305573` passed Windows exact SHA/diff/worktree and CI #598 | Merged PR #140 / `d0b53a905aa358517b516a74a99882324e0e2650` | Operator local `main == origin/main` at merge SHA with clean worktree; next separate sample-depth provenance item |
| 2026-11-01 | Option A Alpaca D1 historical sample-depth provenance | Disclose requested vs provider-returned vs retained completed SPY/QQQ D1 candle counts, conservative current-day exclusions and sample shortfalls without extra API calls or unearned independent feed-coverage claims | ✅ Windows **77/77** focused, full backend/707-module frontend regression and CI #600 at `ff7bf1e`. Final docs-only `84b72b7` passed Windows exact SHA/diff/worktree, CI #601 backend/frontend passed | Merged PR #141 / `defb14e4f16f3f53d098672814229b13cd78334d` | Operator local `main == origin/main` at merge SHA, worktree clean; begin separate read-only field revalidation |
| 2026-11-01 | Option A SPY/QQQ read-only D1 field revalidation after data-integrity fixes | Stage repeatable GET-only manual historical research run, capture exact SHA, dataset/calendar provenance and report hash; review observed metrics or a fail-closed result before any evidence claim | ✅ Windows 77/77 focused and full backend/frontend 707-module build at `3316568`; exact-head CI #603 passed. Real read-only SPY/QQQ field run **exit 0**, JSON SHA-256 `5D722D66…9C67E7` independently matched, 500/500 provider-returned and retained candles for each symbol, 0 missing scheduled exchange sessions; 6 model output rows reviewed, NO STRATEGY APPROVED | Merged PR #142 / `b7056ddb8db4c8d015a73453e10105eb38103fd0` | Final docs SHA `67d638e` passed Windows SHA/diff/worktree and CI #605; operator `main == origin/main`, worktree clean; next separate opt-in breakout stop-trace audit |
| 2026-11-01 | Option A breakout OOS simulated protective-stop trace | Opt-in modeled OOS breakout stop/update provenance, unchanged aggregate scoring and no broker orders | ✅ Windows **80/80** focused, full backend/707-module frontend build, CI #609; final docs `47daa5e` Windows/CI #610 verified | Merged PR #143 / `03d48a0d0d11a34fc1ae14572588cbfb27deb974` | Operator local main clean; separate research field rerun deferred in favor of application acceptance |
| 2026-11-02–05 | Product acceptance: unmatched cTrader broker-backed tracker | Active incident for persisted unmatched cTrader ID; unverified broker-backed P&L; prevent pure-paper reconciliation of broker-backed trackers when auto-trade disabled | ✅ Windows 79 extended focused tests; canonical full backend/707-module frontend build; authorized Demo 44089601 / 6472 symbols / `id_not_found`; browser Trade unverified P&L and System active warning; implementation CI #613 and final docs-only SHA `4c617ff` Windows focused/full and exact-head CI #614 both jobs green | ✅ Squash merged PR #144 / `d304f544b678222601df0b475d08410d5c6ebb25` | Operator local `main == origin/main`, clean 2026-11-05. Broker closed-deal history for tracker #177 is separately pending; no broker or ledger writes. |
| 2026-11-05 | Strategy Studio EMA 20/50 fallback defect | Exact-parameter EMA crossover; held targets; fail-closed unsupported requests; truthful fallback reasons | ✅ Implementation acceptance: Windows 42/42 focused tests, full backend and 707-module frontend validation, clean SHA `2aa0c6f`; exact-head CI #621 Python/Node green. Operator supplied corrected EMA 20/50 source after restarting the old backend; no SMA 50/200 fallback. | PR #145 draft; docs-only final SHA gate and merge pending | Research only; no broker orders; save/backtest workflow after release. |

---

| 2026-11-06 | Strategy Studio latest result heading mislabels completed data and rewrites original run metadata | Completed-report requested/fetched/tested labels, stable successful-run metadata, and Git-ignored local research exports | ✅ Verified: Windows exact PR implementation `fc15fa6` and final release-check head `92604a3` each passed focused Studio UI 5/5 and full backend + 707-module frontend; clean tree/diff; exact-head GitHub CI #626 and #627 both green. Research file preserved. | PR #146 approved for squash merge after final documentation-only CI | No broker/orders/ledger changes; EMA failed research gates preserved; visual browser smoke to follow release. |

| 2026-11-15 | Strategy Studio long-form US500 M15 NY ORB creation misclassified as backtest; fail-closed unsupported fallback | Preserve explicit create intent despite later incidental backtest wording; block generic rolling-range fallback for NY ORB after LLM failure; two regression tests | ✅ Implementation Windows `0335279`: focused 26/26, full backend/707-module frontend, clean worktree/diff; GitHub CI #43735066588 success. Earlier `re` scoping regression and failed CI recorded above; corrected. | Draft PR #147; final docs-head local/CI and merge pending | Research-only; ORB code not yet generated or semantically reviewed, no backtest approval or broker actions. |

| 2026-11-15 | Research-only US500 NY ORB M15 reference strategy | DST-aware observed 09:30/09:45 opening range, 10:00–11:45 start-bar close breakout, one NY entry/day, 15:15 exit signal, deterministic sandbox/prefix tests | ✅ Implementation Windows `ce4a02b`: 25/25 focused tests, full backend/707-module frontend build, clean diff/tree; exact-head GitHub CI #43750000214 successful | Merged PR #148 / `6bd53898bbb37f10b2a99f4953abe1541d22ef4a`; final-head CI #637 green | Research-only source, not generated by Ollama or deployable in trusted runtime. Next: item 20, real US500 M15 bar coverage and NY session/exit field observation. |
| 2026-11-17 | US500 M15 NY ORB field observation and source-load smoke | GET-only local API: US500 in 6,472-symbol directory; 1,168/1,500 returned candles, 17 NY dates, 12 sessions with 09:30/09:45 + eight entry bars + 15:15/15:30; 5 boundary/Sunday partial dates; 13 unclassified >15m gaps. Browser loaded research-only saved Python source; lifecycle remained unregistered. | ✅ Evidence implementation SHA `76b8898`: Windows focused 25/25, full backend and 707-module frontend, exact SHA/docs-only diff/clean worktree; GitHub CI #641 backend/frontend green. Final docs-status-head validation/CI pending. | Draft PR #150; no broker writes or backtests | Do not infer profitability, fill correctness or early-close/forced-exit readiness; retain private-plugin track on hold. |
| 2026-11-17 | TradeAgent plugin architecture correction (explicit operator clarification) | Make existing TradeAgent research services—not legacy standalone SMC/Render—the private plugin's initial backend; old-repo PR #5 passed tests/CI but was closed unmerged for product mismatch. Issue #133 updated; PR #127 remains draft. | ✅ Implementation and final-head Windows validation (focused 12/12, full backend/707-module frontend, clean diff/worktree); exact final-head CI #645 both jobs green. | Merged PR #151 / `5017172d3b131dbb682ae623a065c5537c463442`; no MCP or broker changes | Local main clean synced; old PR #127 reviewed/closed unmerged, with one-tool replacement draft PR #152 now active. |
| 2026-11-18 | Local read-only TradeAgent MCP v2 gateway (replacement for superseded draft PR #127) | One opt-in GET-only cTrader candle tool on loopback with strict time/symbol/OHLC validation, SDK v2 registration test, honest UTC/depth/provenance warning, CI MCP extra. Initial fixture `httpx.Response(json=...)` NaN failure fixed in test only; no production change. | ✅ Windows SHA `916fb2039192e3290f2938b7bb335ba72d16fec6`: MCP 2.3.0, focused 31/31, full backend regression, 707-module frontend build, six-file diff/clean worktree; exact-head GitHub CI #649 (run `44276423709`) backend/frontend successful. Final Windows head `0cf4732`, focused 31/31 + full regression/707-module frontend, GitHub CI #650 backend/frontend green; merged and operator local main clean. | Merged PR #152 as `1b3a82964299ae0dce72d801e2754e642359cb34`; no account or order mutation | Keep local only; no ChatGPT plugin connection, public tunnel, broker execution or Work Cloud access. |
| 2026-11-18 | MCP local-client integration field smoke (real running TradeAgent API) | GET-only US500 M15 20-bar backend probe and SDK v2 client initialize/list_tools/call_tool via localhost; one research tool, 20/20 bars with UTC limits. | ✅ Windows implementation head `2c3a9c4`, then final `809995c`: focused **31/31**, complete backend regression, 707-module frontend build, roadmap-only scope, clean diff/worktree; exact final GitHub CI **#653** (`44348974553`) Python/Node green. Broker cache-vs-feed and Demo provenance not attested. | Merged PR #153 `a548f7c23021cc71fa8e49dda27086cf0a8b88cd`; operator local main clean | Operator requested MCP local start/stop next (§24), then separate Strategy Studio read-contract review; no execution, public tunnel or remote plugin. |
| 2026-11-18–19 | Windows local MCP start/stop launcher integration | One-command manual startup after backend readiness, explicit MCP opt-out, verified PID ownership and loopback, independent stop before backend/frontend; corrected success exit status for optional orphan cleanup. | ✅ Windows final head `e423a74`: exact local/remote SHA, eight-file diff, focused **35/35**, full backend regression and **707-module** frontend build, clean worktree/diff, GitHub CI **#659** (`44402606438`) both green. Native MCP start/restart/stop/opt-out and safe repeated full stop exit **0** verified on preceding implementation head. | PR #154 merged as `b23e3d723a1ca62b2c5af29f5b9e54face70cc15`; operator local main clean | Next §25 Studio read-contract audit; no trading execution or remote/plugin access. |
| 2026-11-19 | Strategy Studio read-only MCP contract audit | Source-audited Studio GET routes, saved file list/source exposure, persisted lifecycle evidence and stateful GET backtest. Defined bounded safe catalogue-first tool order with no code execution. | ✅ Final audit SHA `459bbe0bfbf362953b3d392c6794885508800ba6`: exact operator Windows docs-only SHA, focused **68/68**, full backend regression/707-module frontend, clean diff/tree; exact-head CI **#662** (`44520768019`) both green. | PR #155 merged as `03cd51f4372d0595e3b784f1a426bef338b2271e`; clean operator local main | Implement only names-only catalog in new scoped PR §26; remain local-only, no lifecycle/backtest mutations. |
| 2026-11-19–20 | MCP Strategy Studio saved-strategy catalog (research-only) | One bounded zero-argument fixed-loopback names-only MCP tool; SDK two-tool allowlist and rigorous HTTP/response limits; existing candle tool preserved. | ✅ Real Windows MCP SDK field test showed **12 observed / 12 returned** sorted, untruncated names matching Studio API; exact final SHA `c4446c2`: focused MCP/Studio **69/69**, full backend regression, 707-module frontend, diff/clean worktree; CI **#665** (`44592634944`) both green. | PR #156 merged `5c58e54cedada215d95df5473b08574703d50cb2`; local main clean synced | Next §27 latest-version existing recorded lifecycle evidence read only; no cloud or trading connection. |
| 2026-11-20–21 | MCP latest-version recorded Strategy Studio evidence | Fixed-loopback latest-version persisted lifecycle evidence, only approved numerical fields, no backtest execution or lifecycle writes, three-tool MCP allowlist. | ✅ Operator exact final status head `59a7d2e0711e65513f3a2cf92593183e0dcfd37b`: focused MCP/Studio/lifecycle **131/131**, full backend + 707-module frontend, roadmap-only final commit and diff/worktree clean; CI **#669** (`44792661441`) both jobs green. Actual MCP SDK client retrieved **2/2** existing evidence rows for `ema20_50_xauusd_m5_research`, 12 saved names. | PR #157 squash-merged `0daad454eb11d19d898efc2fd9af6c5eba0a93bc`; operator local main clean, merge CI #670 green. | Next §28 private local desktop plugin package and disciplined daily research skill; cloud Work/tunnel separate. |
| 2026-11-21 | Private local TradeAgent desktop plugin and daily desk skill | Draft portable private desktop plugin + local-only MCP wiring and US30-first/XAUUSD-second daily research skill with explicit NO TRADE, no new runtime MCP tools or remote exposure. | 🧪 Branch implementation; operator Windows static+focused+full tests, matching CI, and **actual plugin-host local discovery** pending; not verified or installed. | Branch `feat/private-tradeagent-desktop-plugin` | Review plugin manifest and marketplace, test code, local host plugin discovery/skill behavior; then roadmap evidence, final CI, merge, clean main. |

## 14. Phase 10 — cTrader multi-account architecture

### 10.1 Authorized account discovery foundation
**Priority:** P0
**Status:** ✅

**Target behavior**
- [x] Retain every cTrader account returned for the configured access token instead of discarding all but the fixed account ID.
- [x] Normalize broker-reported account type as `demo` or `live`.
- [x] Identify which account is currently selected.
- [x] Expose the authorized account directory through `GET /api/broker/accounts`.
- [x] Add the typed frontend API contract needed by the upcoming account selector.
- [x] Add focused regression coverage for mixed Demo/Live account discovery.
- [x] Local focused tests: 20 passed.
- [x] Full backend regression suite passed.
- [x] Frontend production build passed (701 modules).
- [x] GitHub CI #264 and final functional-head CI #265 passed.

**Verification**
- Local functional validation on `419ab23`: focused account-directory + account-safety suite 20/20, full backend suite, and frontend production build all passed with a clean working tree.
- `git diff --check` exposed one roadmap-only trailing-space issue; docs-only commit `46fdf75` corrected it, after which local `git status --short` and `git diff --check origin/main...HEAD` were both clean.
- PR #90 CI #264 passed the implementation head and CI #265 passed the corrected final functional head.

**Scope boundary**
This item does not yet change the active account, reconnect transports, or route orders differently. It establishes broker-truth account discovery so account selection can be implemented without environment-variable assumptions.

### 10.2 Dashboard account selector and persisted active account
**Status:** ✅

**Target behavior**
- [x] Persist the explicitly selected cTrader account ID in the existing SQLite-backed engine configuration.
- [x] Keep broker truth explicit by distinguishing the saved `selected` account from the currently authenticated `active` transport account.
- [x] Validate account selection against the authorized account directory before saving it.
- [x] Expose an explicit `POST /api/broker/accounts/select` operation without reconnecting or mutating broker execution state.
- [x] Add a cTrader-style account selector to the System dashboard with broker title, automatic Demo/Live label, and the trader login/account number shown in cTrader.
- [x] Show the active authenticated account separately and disclose when a saved selection is pending a transport switch.
- [x] Persist the selected account through the existing config serializer without a database schema migration.
- [x] Local focused backend tests: 28 passed.
- [x] Local full backend regression suite passed.
- [x] Local frontend production build passed (701 modules).
- [x] GitHub CI #274 passed on the final functional head.

**Verification**
- Local final-head validation on `c3b79ff`: focused account-selection/persistence/account-safety suite 28/28, full backend suite, and frontend production build all passed.
- `git status --short` and `git diff --check origin/main...HEAD` were clean before and after the test/build run.
- The selector presents broker title + Demo/Live + trader login/account number while keeping internal cTrader account IDs for API routing and persistence.
- PR #91 CI #274 passed the final functional head.

**Scope boundary**
This item stores operator intent and presents it truthfully in the dashboard. It does not reconnect the cTrader client, change the active host/account, or alter order routing; those remain Phase 10.3 and 10.4.

### 10.3 Account-aware transport switching
**Status:** ✅

**Target behavior**
- [x] Persist the selected account's broker-reported Demo/Live type alongside its internal cTrader account ID.
- [x] Apply a persisted account ID/type before the cTrader transport thread starts so restarts can boot directly on the correct host.
- [x] Preserve a one-time migration path for Phase 10.2 selections that stored an account ID before account type was persisted.
- [x] Re-authenticate Demo→Demo or Live→Live account changes on the existing cTrader client without restarting Twisted's reactor.
- [x] Replace only the cTrader `ClientService` for Demo↔Live host changes; keep the existing Twisted reactor running.
- [x] Ignore stale connection/auth callbacks from the previous cTrader client after a host switch.
- [x] Separate desired account state from authenticated active-account state; execution/readiness fail closed while a switch is incomplete.
- [x] Clear symbol, asset, monetary, conversion, and adapter caches before changing account context.
- [x] Expose switch-in-progress, target-account, active-host, and last-switch-error state through broker status/UI.
- [x] Permit a Live account to authenticate for broker truth/market data while keeping the existing demo-only order-submission guard unchanged until Phase 10.4.
- [x] Reject account switching while the engine is active without the kill switch or while TradeAgent tracks an open broker-backed position.
- [x] Poll account-directory truth during the transition so the System page automatically converges from selected→active.
- [x] Local focused account-switching/safety tests: 59 passed.
- [x] Local full backend regression suite passed.
- [x] Local frontend production build passed (701 modules).
- [x] GitHub CI #287 passed on the final functional head.

**Verification**
- Local final-head validation on `451c5d3`: focused account-switching/directory/account-safety/broker-adapter/persistence/symbol-metadata suite 59/59, full backend suite, and frontend production build all passed.
- `git status --short` and `git diff --check origin/main...HEAD` were clean before and after validation.
- Same-host re-authentication, Demo↔Live client replacement, persisted startup targeting, stale-callback suppression, switch-state truthfulness, and safety-gate rejection are covered by focused regression tests.
- PR #92 CI #287 passed the final functional head.

**Scope boundary**
Phase 10.3 changes account/transport activation only. Demo-specific execution APIs, `demo_autotrade`, `allow_live` rejection, and the final live-order guard remain unchanged until Phase 10.4.

### 10.4 Account-neutral execution path
**Status:** ✅

**Target behavior**
- [x] Replace the active execution configuration flag with account-neutral `ctrader_autotrade`.
- [x] Migrate persisted legacy `demo_autotrade` state into `ctrader_autotrade` and discard the obsolete `allow_live` bypass flag.
- [x] Replace runtime broker operations with generic `symbol_execution_readiness`, `place_market_order`, `sync_position_targets`, and `close_position` semantics.
- [x] Treat the explicitly selected authenticated Demo or Live account as confirmed broker truth through `account_verified`.
- [x] Require the same verified account currency/equity, symbol contract metadata, quantity/risk, protective-stop, position-limit, reconciliation, recovery, and audit controls for Demo and Live.
- [x] Permit the config API and execution engine to use a selected Live account without a second `allow_live` permission switch.
- [x] Preserve backward-compatible read/wrapper aliases where needed for persisted state and older focused tests without using demo-only names in the active runtime path.
- [x] Update System/Trade settings to label Live execution explicitly and warn that Live auto-trade can place real-money orders.
- [x] Add focused regression coverage for legacy config migration, verified Live readiness, generic Live market-order routing, Live status mode, and config acceptance.
- [x] Local focused account-neutral execution/safety tests passed.
- [x] Local full backend regression suite passed.
- [x] Local frontend production build passed (701 modules).
- [x] GitHub CI #320 passed on the repaired final functional head.

**Verification**
- Initial local regression on the first 10.4 head exposed stale demo-only test hooks plus one real runtime gap: low-level cTrader monetary snapshots still required demo confirmation.
- Repaired final functional head `a6941c0` uses generic active-account confirmation for Demo or Live monetary truth, updates runtime/audit identifiers for new account-neutral activity while retaining legacy-history readability, and aligns resilience/regression fixtures with `ctrader_autotrade`.
- Final local validation on `a6941c0`: focused Phase 10.4 regression suite passed, full backend suite passed, frontend production build passed, and both `git status --short` and `git diff --check origin/main...HEAD` were clean.
- PR #93 CI #320 passed on the same final functional head.

**Scope boundary**
This item changes the execution contract from Demo-specific to account-neutral while preserving all existing safety gates. Historical persisted audit/event identifiers are not rewritten in place. Final operator-facing documentation, environment examples, screenshots, and risk/disclaimer cleanup remain Phase 10.5.

### 10.5 Documentation and operator disclaimer
**Status:** ✅

**Target behavior**
- [x] Update README product/runtime wording from Demo-only to the single account-neutral cTrader architecture.
- [x] Document automatic authorized-account discovery from the cTrader access token and persisted System-dashboard account selection.
- [x] Clarify that `CTRADER_HOST_TYPE` / `CTRADER_ACCOUNT_ID` are bootstrap/fallback settings, not a manual account directory.
- [x] Update architecture and architecture-diagram wording for selected Demo/Live execution through the same guarded path.
- [x] Update operations guidance with account-switching behavior, selected-versus-active truth, and fail-closed readiness.
- [x] Update generated-strategy security wording so the trust boundary is independent of broker account type.
- [x] Remove current operator-facing claims that Live execution is permanently blocked.
- [x] Recommend Demo for development/testing and clearly warn that an authenticated selected Live account can place real-money orders when cTrader/per-symbol auto-trade and safety gates permit execution.
- [x] Review current screenshot captions/UI wording; no separate Demo/Live product architecture is described.
- [x] Local documentation consistency checks pass.
- [x] Full backend regression suite passes.
- [x] Frontend production build passes.
- [x] GitHub CI passes on the final implementation head.

**Verification**
- Local validation on implementation head `257e90b` used the actual `phase-10/ctrader-account-neutral-docs` branch with a clean working tree and clean `git diff --check origin/main...HEAD`.
- Documentation consistency checks found no stale current Live-blocked wording and confirmed the required access-token discovery, bootstrap/fallback, Demo recommendation, generated-strategy boundary, and real-money Live warning text.
- The full backend regression suite passed locally on `257e90b`.
- The frontend production build passed locally on `257e90b` with Vite transforming 701 modules.
- PR #94 CI #323 passed backend and frontend validation on the same implementation head.

**Scope boundary**
This phase changes documentation and operator guidance only. It does not alter runtime execution policy, risk parameters, account selection state, broker credentials, or the global 0.60 signal-strength threshold.

### 10.6 Trade-dashboard cTrader account selector
**Status:** ✅

**Trigger**
A real operator review on 2026-10-05 confirmed that the verified cTrader account selector was only exposed on System, not on the main Trade dashboard. After the selector was added to Trade, the cTrader platform showed more accounts than the current Open API token returned. Field testing and Spotware's official multi-environment sample clarified the correct boundary: the token-granted account directory is obtained through the Demo client, each returned account carries its broker-reported `isLive` flag, and that flag determines whether Demo or Live must be used later for account authorization/trading. OAuth was then re-authorized with the intended accounts and the Demo-sourced directory returned all seven accounts, including FP Trading Live trader login `2123962`. A subsequent real switch attempt was correctly blocked because TradeAgent still tracked open broker-backed XAUUSD position `57748750`. After that position closed, a real Demo→Live smoke attempt reached the Live selection state but the cTrader authentication request hit the SDK's 5-second response timeout; TradeAgent failed closed with no active account and Live Trading remained disarmed, while the Live→Demo recovery succeeded. A second field attempt with an explicit 15-second auth timeout failed the same way, so further blind timeout increases are not accepted as a fix. Stage-labelled field diagnostics then proved that Live application authentication succeeds and the timeout occurs specifically on Live account authentication for account `48922568`. Spotware's official OpenApiPy sample handles `ProtoOAAccountAuthRes` from the incoming message stream, so TradeAgent accepts that broker event as authoritative while retaining the request Deferred as a timeout/error fallback. A subsequent field run still timed out at Live account auth and also showed the concurrent Demo-directory probe timing out at application auth; the only broker error surfaced in that window was `ALREADY_LOGGED_IN` ("Open API application is already authorized"), while no `CONNECTIONS_LIMIT_EXCEEDED` or account-not-authorized error appeared. To reduce cross-host auth concurrency and make any remaining error attributable, TradeAgent now serializes the sequence: complete Live account authorization first, then start the Demo-only directory refresh, with safe per-request correlation IDs in diagnostics. Field validation on that serialized path successfully authenticated and verified Live account `48922568` / trader login `2123962` while the engine stayed off and Live Trading stayed disarmed, then returned cleanly to Demo account `44089601` / trader login `4206993`. The remaining issue was a Demo-directory probe warning whose broker error carried a different client message ID from the outstanding probe request; TradeAgent had incorrectly attributed that connection-level error to the probe stage. The probe now ignores uncorrelated broker errors and only fails on an error correlated to its outstanding request. Final diagnostics then showed the probe's application-auth response appearing on the active Live callback; forwarding that response allowed the probe to advance, but the correlated token account-list request was then rejected with `UNSUPPORTED_MESSAGE Trading account is not authorized`. Inspection of the upstream OpenApiPy transport revealed the root cause: `TcpProtocol._send_queue`, `_send_task`, and `_lastSendMessageTime` are class-level attributes, so concurrent Demo and Live protocol instances can share outbound transport state. TradeAgent now uses a small protocol subclass that shadows those fields per instance, keeping the Live trading socket and short-lived Demo directory socket truly isolated instead of routing responses across clients. That field evidence also exposed that broker event logging must redact access/refresh tokens and client secrets.

**Target behavior**
- [x] Reuse the existing authorized cTrader account directory on the Trade dashboard.
- [x] Show broker title, broker-reported Demo/Live type, and trader login/account number in the Trade toolbar.
- [x] Show saved selection and currently authenticated active-account truth distinctly on the Trade toolbar.
- [x] Mark the currently authenticated account as Active.
- [x] Use the existing `POST /api/broker/accounts/select` path and existing transport-switching/safety guards rather than creating a second account-selection mechanism.
- [x] Disable the selector while an account switch is in progress and surface account-directory/selection failures on the Trade page.
- [x] Show an explicit LIVE MONEY warning when the selected account is Live.
- [x] Treat the Demo endpoint as the authoritative source for the token-granted account directory, matching Spotware's multi-environment sample.
- [x] Preserve each broker-reported `isLive` value and use it to route later account authorization/trading to the correct Demo or Live host.
- [x] Reuse the active Demo trading connection for directory discovery when Demo is selected.
- [x] When Live is selected, authenticate/trade on the Live connection while refreshing the directory through a short-lived Demo-only discovery connection.
- [x] Do not query the Live endpoint for `ProtoOAGetAccountListByAccessTokenReq`.
- [x] Preserve the authorization boundary: accounts visible in the cTrader platform but not granted to the current access token are not invented or exposed by TradeAgent.
- [x] Add focused regression coverage for mixed Demo/Live rows returned from the Demo directory source and for Live transport + Demo directory separation.
- [x] Require an explicitly selected cTrader account before cTrader auto-trade can be enabled.
- [x] Keep bootstrap-active transport truth distinct from persisted operator selection; if no account is explicitly selected, the UI must show no selected account rather than silently treating the active fallback account as selected.
- [x] Keep Live accounts visible/selectable for broker truth, but default new real-money entry submission to disarmed.
- [x] Use an explicit 15-second response timeout for cTrader application/account authentication instead of the SDK's 5-second default; authentication failure still clears active-account truth and fails closed. Field validation proved that timeout length alone is not the Live-switch fix.
- [x] Add stage-labeled application/account-auth failure diagnostics; field validation identified the failing stage as Live account authentication for account `48922568`, not application authentication.
- [x] Accept matching `ProtoOAAccountAuthRes` from the active client's incoming broker message stream as successful account authorization, matching Spotware's OpenApiPy sample behavior; keep the handler idempotent in case the SDK Deferred also resolves.
- [x] Serialize cross-host Live authentication before starting the Demo-only directory refresh; field evidence showed the concurrent Live account-auth + Demo probe path timing out on both sides and surfacing `ALREADY_LOGGED_IN`, so the directory probe is deferred until Live account authorization succeeds.
- [x] Attach safe client message correlation IDs to application/account-auth and Demo-directory requests so any remaining broker error can be attributed to the exact request stage without exposing credentials.
- [x] Ignore Demo-directory broker errors whose client message ID does not match the outstanding probe request; field evidence showed an uncorrelated `INVALID_REQUEST Trading account is not authorized` event being misattributed to probe application auth after the Live account itself had already authenticated successfully.
- [x] Isolate OpenApiPy TCP send queues/tasks per protocol instance so simultaneous Live trading and Demo directory clients cannot share outbound transport state; field evidence plus upstream source inspection showed the library's class-level send queue could put Demo-probe requests onto the Live socket.
- [x] Redact cTrader access tokens, refresh tokens, authorization codes, and client secrets before broker payloads are written to logs.
- [x] Add a runtime-only, account-bound Live Trading arm; it is not persisted across backend restart.
- [x] Automatically disarm Live Trading on account changes and engine restart.
- [x] Require the selected account to be the authenticated active Live account before arming.
- [x] Require the engine to be stopped before arming Live Trading.
- [x] Require Live Trading to be armed before an engine start can proceed with cTrader auto-trade on a Live account.
- [x] Gate new Live entry submission on the arm while preserving protection, reconciliation, and verified-close handling for already-open broker-backed positions.
- [x] Surface armed/disarmed Live state in System, Trade setup, status/readiness, incidents, and the Trade toolbar.
- [x] Local frontend production build passed on the Phase 10.6 frontend implementation (701 modules).
- [x] Local browser verification confirmed the selector is visible directly on the Trade dashboard.
- [x] GitHub CI #338 passed on the pre-simplification implementation head; final-head CI remains required.
- [x] Re-authorize the cTrader Open API token with the intended FP Trading Demo/Live accounts and confirm the Demo-sourced directory returns all seven intended accounts.
- [x] Local Demo/Live selection smoke check confirms selected-versus-active truth and existing switching guards remain intact.
- [x] Full backend regression passes on the final simplified implementation head.
- [x] GitHub CI passes on the final simplified implementation head.

**Verification**
- Final local validation on implementation head `91cdf9e` passed the focused cTrader account-switching/directory/demo-safety/Live-arm/status suite, the full backend regression suite, clean working-tree checks, and `git diff --check origin/main...HEAD`.
- Final real broker smoke started from Demo account `44089601` / trader login `4206993` with the engine stopped, account verified, Live Trading disarmed, and zero broker-backed open positions.
- Demo→Live switched to account `48922568` / trader login `2123962`; selected and active truth matched, application/account authorization succeeded, account verification stayed true, no switch error was present, Live Trading remained disarmed, and the authorized directory contained all seven accounts.
- With per-connection OpenApiPy transport state isolated, the post-Live Demo directory probe authenticated on its own socket and returned all seven token-granted accounts without `ALREADY_LOGGED_IN`, `UNSUPPORTED_MESSAGE`, or timeout failure.
- Live→Demo returned cleanly to account `44089601` / trader login `4206993` with selected/active/verified Demo truth restored, no switch error, and Live Trading still disarmed.
- PR #96 CI #388 passed the backend suite and frontend restart/Journal acceptance plus production build on `91cdf9e`.

**Scope boundary**
This item changes account-directory refresh behavior, Trade/System UX, and the fail-closed eligibility gate for new Live entries. It does not change persisted account selection, Demo↔Live transport replacement, broker credentials, existing position protection/reconciliation/close safety, sizing/risk limits, or the global 0.60 signal-strength threshold. The account directory reflects only accounts granted to the current cTrader Open API access token. Live arming is deliberately runtime-only and account-bound; it must not silently persist through backend restart or account changes.

### 10.7 Windows Credential Manager for cTrader secrets
**Status:** ✅

**Trigger**
The operator explicitly requested stronger local protection after Live-account support was enabled. The current ignored `backend/.env` prevents normal Git commits but still leaves the cTrader client secret/access token in a plaintext project file.

**Target behavior**
- [x] On Windows, read `CTRADER_CLIENT_ID`, `CTRADER_CLIENT_SECRET`, and `CTRADER_ACCESS_TOKEN` from Windows Credential Manager before environment-variable fallback.
- [x] Keep environment-variable credentials available for non-Windows/CI compatibility.
- [x] Keep `CTRADER_HOST_TYPE` and `CTRADER_ACCOUNT_ID` as non-secret bootstrap/fallback configuration; normal selected account ID/type remains persisted in local SQLite.
- [x] Add a local credential-management CLI that never prints secret values.
- [x] Support secure interactive credential entry for a fresh Windows setup.
- [x] Support migration from an existing ignored `.env`, verify every Credential Manager write by reading it back, and only then optionally scrub the three plaintext secret assignments.
- [x] Roll back prior Credential Manager values if migration fails before completion.
- [x] Provide an explicit emergency `restore-env` path without changing normal runtime precedence.
- [x] Update the environment template and local-run/README guidance so Windows users do not treat plaintext `.env` secrets as the preferred configuration.
- [x] Preserve the existing `*.env` Git ignore rule; no credential value is introduced into tracked source, SQLite, logs, or API responses.

**Verification**
- [x] Focused credential-store/migration tests pass locally on Windows: 8/8.
- [x] Focused cTrader account/auth safety regression passes locally: 56/56.
- [x] Full backend regression suite passes locally.
- [x] Real Windows migration copied the three current cTrader credentials into Credential Manager, verified every write/read round trip, and reported manager precedence without displaying values.
- [x] After verified migration, `backend/.env` contains no `CTRADER_CLIENT_ID`, `CTRADER_CLIENT_SECRET`, or `CTRADER_ACCESS_TOKEN` assignment while retaining bootstrap/runtime settings.
- [x] Backend restart with the engine disabled authenticated Demo account `44089601` using Credential Manager only: socket connected, account type `demo`, account verified, execution ready, and the authorized account directory still returned all 7 accounts including the granted Live account.
- [x] `git check-ignore backend/.env`, scope/whitespace checks, and clean working-tree checks pass.
- [x] GitHub CI #409 passed on implementation head `9e1b716`.

**Verification evidence**
- Stage 1 local validation on `9e1b716`: exact branch/head confirmed, nine-file implementation scope, clean `git diff --check`, ignored/untracked real `backend/.env`, 8 credential tests, 56 focused cTrader safety tests, full backend suite, and clean worktree.
- Stage 2 copied the existing three cTrader secrets into Windows Credential Manager without scrubbing the fallback file; status reported `windows_credential_manager=present`, `env_file=present`, and `effective_source=windows_credential_manager` for all three.
- Stage 3 restarted the normal local stack while the engine remained disabled and the plaintext fallback was still present; Demo `44089601` authenticated/verified/execution-ready and all seven authorized accounts were discoverable.
- Stage 4 stopped the local stack, re-verified the Credential Manager values, scrubbed only the three cTrader secret assignments from `backend/.env`, confirmed each assignment absent, restarted the normal stack, and again verified Demo `44089601` connected/verified/execution-ready with all seven accounts discovered. Final credential status reported `env_file=absent` and `effective_source=windows_credential_manager` for all three.
- The local `backend/.env` remains present for non-secret bootstrap/runtime settings and remains ignored by Git. No credential value was printed, committed, stored in SQLite, or exposed through the API.

**Scope boundary**
This item changes only local secret storage/loading and operator tooling/documentation. It does not rotate/re-authorize the cTrader token, alter authorized accounts, change account selection, arm Live Trading, route orders, change risk/sizing/protection/reconciliation behavior, or modify the global 60% signal-strength threshold.

### 10.8 Alpaca Paper read-only broker foundation
**Priority:** P1
**Status:** ✅ Verified

Add Alpaca as a second broker boundary without changing the existing cTrader execution path. This first item is intentionally read-only and paper-only: establish secure credentials plus authoritative account/position/order reads before any Alpaca order submission is allowed.

**Target behavior**
- [x] Read Alpaca Paper API key ID and secret key from Windows Credential Manager before environment fallback.
- [x] Provide a local credential CLI that can set, report presence/source metadata, and delete the Alpaca key pair without printing secret values.
- [x] Use Alpaca's official paper Trading API host by default: `https://paper-api.alpaca.markets`.
- [x] Authenticate with `APCA-API-KEY-ID` and `APCA-API-SECRET-KEY` headers.
- [x] Add read-only account, open-position, and order retrieval through a dedicated Alpaca Paper service.
- [x] Expose read-only `/api/alpaca/paper/account`, `/positions`, and `/orders` endpoints.
- [x] Normalize only the fields TradeAgent needs and never forward arbitrary broker payload fields.
- [x] Fail closed with explicit 503 errors when Alpaca credentials or broker reads are unavailable.
- [x] Keep Alpaca completely separate from cTrader engine routing, risk gates, account selection, and Live Trading arm in this item.
- [x] Add focused coverage for credential precedence, paper host/header usage, normalized account/position/order payloads, endpoint delegation, and fail-closed behavior.

**Acceptance**
- [x] Focused Alpaca Paper integration + existing Windows credential tests pass locally: 17/17.
- [x] Existing Windows credential tests remain green.
- [x] Full canonical validation passes locally, including the 707-module frontend production build.
- [x] Real read-only smoke against the operator's Alpaca Paper account confirms account + positions + orders endpoints without placing/canceling any order.
- [x] GitHub CI #495 passes on exact implementation head `e562a91a5087f63eda5964e7f328a6826f6c80f6`.

**Verification evidence**
- Local exact-head validation on `e562a91` passed 17/17 focused Alpaca/Windows-credential tests.
- `python scripts\\validate.py` passed the complete backend suite plus the 707-module frontend production build.
- `git diff --check origin/main...HEAD` and `git status --short` were clean.
- Windows Credential Manager stored and verified the Alpaca Paper API key pair; status reported both values present from `windows_credential_manager` with no environment fallback.
- A backend restart from the Alpaca branch with cTrader/Ollama/event startup disabled returned HTTP 200 for read-only account, positions, and orders endpoints.
- The real Paper smoke returned an ACTIVE account, four open positions, and nineteen recent orders while placing, canceling, replacing, or closing nothing.

**Scope boundary**
No Alpaca order placement, cancellation, replacement, position close, streaming trade updates, market-data routing, strategy selection, or Live Alpaca execution is introduced here. The connected ChatGPT Alpaca Paper plugin and the local TradeAgent Alpaca API credentials are separate trust boundaries; ChatGPT connector credentials are never copied into the repository or local runtime automatically.

### 10.9 Alpaca Paper execution and reconciliation
**Priority:** P1
**Status:** ✅

Add idempotent paper order submission with TradeAgent client order IDs, order/fill reconciliation, position truth, explicit close semantics, restart recovery, and audit evidence. Keep this paper-only until field validation proves the same fail-closed standard used by cTrader.

**Target behavior**
- [x] Restrict the mutation path to the configured Alpaca Paper host/account; no Alpaca Live endpoint is introduced.
- [x] Reserve and durably persist a unique `tradeagent-alpaca-...` client order ID before every explicit market-order submission.
- [x] Support explicit US-equity and crypto Paper market orders with exactly one of quantity or notional sizing; keep venue/asset class explicit rather than inferred from the symbol.
- [x] Persist broker acknowledgements/fills into the existing order-intent transition log and immutable trade-audit stream.
- [x] Block duplicate submission for a symbol while an Alpaca Paper intent remains unresolved.
- [x] Reconcile ambiguous submissions by exact client order ID and never automatically resubmit an uncertain order.
- [x] Reconcile non-terminal orders after restart from durable intent/client-order identity.
- [x] Implement an explicit full-position-to-flat close path using broker position truth; already-flat is a no-op.
- [x] Keep ambiguous closes unresolved and block repeat-close mutation until broker order/position truth resolves them.
- [x] Reconcile broker-generated close orders by client order ID or broker order ID when available, otherwise by the requested position's exact flat/open truth.
- [x] Expose explicit Paper-only market-order, full-close, and reconciliation endpoints without wiring Alpaca into the autonomous engine or Strategy Studio selector.

**Acceptance**
- [x] Focused Alpaca Paper execution/reconciliation tests pass locally.
- [x] Existing Phase 10.8 Alpaca read-only/credential tests remain green.
- [x] Existing cTrader execution/safety regression remains green.
- [x] Full canonical validation passes locally, including frontend production build.
- [x] Real Paper field test places one deliberately tiny order through TradeAgent, reconciles it by exact intent/client-order identity, then returns the test position to flat without duplicate submission.
- [x] Restart/reconcile field observation confirms a non-terminal durable intent can be recovered without automatic resubmission.
- [x] GitHub CI passes on the exact implementation head.

**Verification**
- Exact implementation-head local validation on `5c1263093304870878154a86e0cb0b4f4dbd215f`: focused Alpaca execution + Phase 10.8 credential/read-only coverage 35/35, cTrader/execution-safety regression 45/45, full canonical `python scripts\validate.py`, 707-module frontend production build, clean `git diff --check origin/main...HEAD`, and clean worktree.
- GitHub CI #505 passed on that same exact implementation head.
- Live Paper rejection evidence first exercised the fail-closed path: a $2 SOL/USD request became durable intent 4738, Alpaca returned code `40310000` with the sanitized message `cost basis must be >= minimal amount of order 10`, reconciliation resolved the rejection, and `automatic_retry=false`.
- The valid $10 SOL/USD entry became durable intent 4739 with client order ID `tradeagent-alpaca-4739-37e9dac4c0f7498f`; the initial broker response was non-terminal `pending_new`. After backend restart, manual reconciliation recovered the exact broker order `f897b65f-8e89-49e8-b90c-a165e3fb8ad7`, transitioned the intent to executed/filled, set `reconciliation_resolved=true`, and reported `automatic_resubmission=false`.
- Field testing exposed and fixed Alpaca crypto position-key semantics: order symbols use `SOL/USD`, while position lookup/close requires `SOLUSD`; the adapter now normalizes the position key with focused regression coverage.
- Full-close intent 4740 reserved explicit `full_position_to_flat` semantics, broker order `b0d4039e-f35a-47b9-8369-4a157abc4076` filled the entire `0.093149674` SOL position at average price `103.829`, reconciliation transitioned the intent to executed with `reconciliation_resolved=true` and `automatic_retry=false`, and final broker truth reported zero Alpaca Paper positions.

**Scope boundary**
This item is still Alpaca **Paper only** and exposes explicit operator/API mutation endpoints for field validation. It does not add Alpaca to the per-symbol runtime broker selector, does not route autonomous Strategy Studio signals to Alpaca, does not add Alpaca Live trading, and does not weaken the existing cTrader/live-arm/risk/protection/reconciliation gates.

### 10.10 Broker venue selection
**Priority:** P1
**Status:** ✅

Add an explicit broker/venue dimension so each enabled symbol-strategy row carries operator-selected cTrader or Alpaca routing identity without inferring venue from the symbol. Preserve the existing common lifecycle/risk/audit policy and fail closed anywhere a selected venue is not yet acceptance-tested for autonomous execution.

**Target behavior**
- [x] Add an explicit per-row `venue` value with supported values `ctrader` and `alpaca`; legacy rows default to cTrader.
- [x] Require an explicit Alpaca asset class (`us_equity` or `crypto`) for Alpaca rows and reject contradictory cTrader rows carrying Alpaca-only metadata.
- [x] Persist venue and asset-class selection through the existing EngineConfig/SQLite serialization path without a schema migration.
- [x] Expose venue and Alpaca asset class in the frontend API contract and Trade setup editor.
- [x] Keep cTrader lot sizing and automatic-order permission specific to cTrader rows.
- [x] Permit an explicit Alpaca symbol to be entered without relying on the cTrader symbol directory.
- [x] Prevent Alpaca rows from falling through cTrader market-data, protection, broker-order, or local-paper autotrade paths.
- [x] Make Dashboard manual orders fail closed when the configured row is assigned to Alpaca rather than silently using the cTrader/local-paper execution path.
- [x] Keep the existing cTrader runtime strategy-matrix verifier scoped only to cTrader venue rows.
- [x] Carry selected venue evidence into the shared risk decision path; do not infer venue from symbol text.

**Acceptance**
- [x] Focused venue/model/persistence/risk/API/engine tests pass locally.
- [x] Existing Phase 10.9 Alpaca Paper execution/reconciliation tests remain green.
- [x] Existing cTrader execution/safety regression remains green.
- [x] Frontend production build passes with the explicit venue editor.
- [x] Full canonical validation passes locally with a clean diff/worktree.
- [x] GitHub CI passes on the exact implementation head.

**Verification**
- Exact implementation-head local validation on `8aca54a18d287663e151d22ae29322683b38fc2b`: Phase 10.10 focused suite 47/47, Phase 10.9 Alpaca regression 35/35, cTrader execution/recovery regression 57/57, full canonical `python scripts\validate.py`, 707-module frontend production build, clean `git diff --check origin/main...HEAD`, and clean worktree.
- GitHub CI #508 passed on that same exact implementation head.
- Legacy watchlist rows retain explicit cTrader behavior by default; Alpaca rows require explicit `us_equity` or `crypto` metadata and survive EngineConfig/SQLite persistence.
- Trade setup exposes per-row cTrader or Alpaca Paper selection, explicit Alpaca asset class, and direct Alpaca symbol entry while keeping cTrader lot sizing/automatic-order controls venue-specific.
- Alpaca-selected rows fail closed from cTrader market data, cTrader broker mutation, local-paper autotrade fallback, Dashboard manual-order routing, and cTrader-only runtime verification until the governed runtime adapter is acceptance-tested.

**Scope boundary**
This item establishes the explicit persisted broker-routing identity and prevents wrong-broker fallback. It does **not** itself enable Alpaca market data or autonomous Alpaca execution from watchlist rows. cTrader execution behavior remains unchanged for rows whose venue is cTrader.

### 10.11 Alpaca runtime market-data shadow
**Priority:** P1
**Status:** ✅

Allow trusted runtime strategies to consume Alpaca stock/ETF and crypto bars for rows explicitly assigned to Alpaca, while keeping the entire broker-mutation side disabled. This closes the first real runtime gap after venue selection without mixing Alpaca data into cTrader caches or pretending that Strategy Studio generated code is required for basic Alpaca integration.

**Target behavior**
- [x] Add a dedicated Alpaca Market Data adapter using the existing secure Alpaca credential source and `https://data.alpaca.markets` by default.
- [x] Support the current TradeAgent runtime timeframes `M1/M5/M15/M30/H1/H4/D1/W1` with explicit Alpaca timeframe mapping.
- [x] Support explicit `us_equity` and `crypto` market-data routes without inferring asset class from the symbol.
- [x] Default stock/ETF data to IEX while allowing an explicit `ALPACA_STOCK_DATA_FEED` override.
- [x] Follow Alpaca pagination, normalize OHLCV bars into the shared DataFrame contract, and fail closed on malformed/non-JSON/error responses.
- [x] Keep Alpaca in-memory bar cache keys provider/asset-class scoped and do not read/write the cTrader-only persistent market-bar cache.
- [x] Route engine bar retrieval through the explicit watchlist venue and asset class.
- [x] Generate and persist trusted-strategy analysis for Alpaca rows with venue evidence in analysis context.
- [x] Suppress order intents, local-paper fallback, cTrader position maintenance, and all broker mutation for Alpaca rows in this phase.
- [x] Preserve the ChatGPT Alpaca connector as a separate account interface; TradeAgent continues to own its own API credentials/state.

**Acceptance**
- [x] Focused Alpaca market-data/shared-routing/engine shadow tests pass locally.
- [x] Existing Phase 10.9 Alpaca Paper execution/reconciliation regression remains green.
- [x] Existing Phase 10.10 venue-selection and cTrader execution/safety regressions remain green.
- [x] Real read-only field smoke retrieves current SPY stock bars and BTC/USD crypto bars through the local TradeAgent Alpaca market-data adapter with no broker mutation.
- [x] Full canonical validation passes locally, including frontend production build and clean diff/worktree.
- [x] GitHub CI passes on the exact implementation head.

**Verification**
- Exact implementation-head local validation on `d279e41f75e42ba78a2e5c3718de774afa50e897`: 45/45 focused Phase 10.11 tests, 35/35 Phase 10.9 Alpaca regression, 66/66 venue/cTrader safety regression, full canonical `python scripts\validate.py`, 707-module frontend production build, clean `git diff --check origin/main...HEAD`, and clean worktree.
- Real local read-only field smoke returned 20 SPY M5 bars through the explicit `us_equity`/IEX route and 20 BTC/USD M5 bars through the explicit `crypto` route, proving that TradeAgent itself can consume live Alpaca market data without broker mutation.
- SPY field sample covered 2026-10-16 18:25–20:45 UTC with last close 763.31; BTC/USD field sample covered 2026-10-17 15:00–16:35 UTC with last close 81162.934.
- GitHub CI #511 passed on the same exact implementation head.
- Alpaca rows now produce persisted trusted-strategy analyses with explicit venue/asset-class evidence while order-intent creation and automatic broker mutation remain suppressed.

**Scope boundary**
This item is read-only with respect to Alpaca broker state. It may generate normal analysis records from Alpaca market data, but it must not create Alpaca order intents or call the Phase 10.9 mutation adapter automatically. Autonomous Alpaca Paper execution is reserved for Phase 10.12.

### 10.12 Alpaca Paper trusted-runtime execution routing
**Priority:** P1
**Status:** ✅

Connect existing trusted runtime strategies to the already-verified Phase 10.9 Alpaca Paper mutation/reconciliation adapter. Add explicit Alpaca quantity/notional sizing semantics rather than reusing cTrader lots, preserve the common lifecycle/risk/audit gates, map long/short/flat safely for supported asset classes, reconcile non-terminal orders, and remain Paper-only. This item is for existing trusted strategies; Strategy Studio generated-source runtime work remains separately governed by Phase 4.9/4.10.

**Target behavior**
- [x] Add explicit per-row Alpaca sizing mode (`qty` or `notional`) and positive size value; legacy shadow-only Alpaca rows can remain unsized until Paper auto-trade is explicitly enabled.
- [x] Expose Alpaca Paper sizing plus an explicit per-row `Paper auto-trade` switch in Trade setup without reusing cTrader lot semantics or the cTrader global auto-trade toggle.
- [x] Route enabled trusted-strategy Alpaca rows from Phase 10.11 market data into the existing Phase 10.9 durable Paper execution/reconciliation adapter.
- [x] Use Alpaca Paper account currency/equity as the verified monetary basis while preserving shared lifecycle, kill-switch, session, confidence, market freshness, protective-level, daily-loss, trade-count, max-position, per-symbol, and cooldown gates.
- [x] Build the shared risk portfolio snapshot from local/cTrader positions plus Alpaca broker position truth and Alpaca durable execution/audit evidence.
- [x] Preserve durable client-order identity, ambiguous-submit handling, duplicate blocking, exact-order reconciliation, and no automatic resubmission from Phase 10.9.
- [x] Reconcile non-terminal Alpaca Paper intents during normal engine cycles and again on engine startup/restart.
- [x] Treat same-direction broker positions as hold/no add-on; an opposing trusted signal flattens the existing position only and never reverses in the same cycle.
- [x] Map flat to explicit full-position close, long to buy, equity short to sell only with quantity sizing, and reject crypto short entry or notional short equity before broker submission.
- [x] Carry trusted runtime risk/sizing/signal evidence into Alpaca order intents and immutable trade audit; estimate full-close realized P/L from broker entry truth plus filled close price for the shared Paper daily-loss ledger.
- [x] Keep all runtime broker mutation restricted to Alpaca Paper; no Alpaca Live endpoint or credential path is introduced.
- [x] Preserve cTrader execution behavior and keep generated Strategy Studio source outside this runtime route until Phase 4.9/4.10.

**Acceptance**
- [x] Focused Alpaca trusted-runtime routing, sizing, common-risk, engine handoff, restart reconciliation, and P/L-audit tests pass locally.
- [x] Existing Phase 10.9 Alpaca execution/reconciliation and Phase 10.11 market-data suites remain green.
- [x] Existing Phase 10.10 venue-selection plus cTrader execution/safety regressions remain green.
- [x] Frontend production build passes with explicit Alpaca Paper size/enablement controls.
- [x] Full canonical validation passes locally with clean diff/worktree.
- [x] Controlled real Alpaca Paper field test uses one deliberately tiny trusted-strategy entry, exact intent/order reconciliation, then an explicit trusted-strategy flatten with final broker position truth flat and no duplicate/resubmission.
- [x] Restart/reconcile field observation confirms a non-terminal runtime-created Alpaca intent can be recovered without repeating the broker mutation.
- [x] GitHub CI passes on the exact implementation head.

**Verification**
- Implementation-head local validation on `acd29f0`: 67/67 focused Alpaca trusted-runtime/execution tests, 66/66 cTrader/venue safety regression, Phase 10.9/10.11 regression coverage, repeated full canonical `python scripts\validate.py` (backend tests and 707-module Vite production build), clean working tree and diff check. GitHub CI #514 passed on the same implementation SHA.
- 2026-10-18 real Alpaca **Paper-only** field cycle using the existing trusted `sma_cross` strategy: SOL/USD M15 0.85-strength long entered with explicit USD 10 notional through one `/api/engine/scan` (`processed=1 actions=1`), durable intent **4741** `open/executed`, `runtime_execution.source=trusted_strategy_auto_loop`; one Alpaca broker position observed and reconciled.
- The genuine opposing SOL/USD M5 0.85-strength short signal drove a second trusted-runtime scan (`processed=1 actions=1`) that flattened the long **without entering a crypto short**: durable intent **4742** `close/executed`, same trusted-runtime provenance. Final Alpaca broker truth: **0 positions, 0 open orders**; original disabled-engine/kill-switch-safe cTrader configuration restored. No duplicate or automatic resubmission observed.
- 2026-10-18 broker-backed **isolated restart-recovery replay**: SQLite online-backup snapshot stored outside the repository; the authentic already-filled runtime-created Alpaca intents **4741/4742** were set to `accepted` / `reconciliation_resolved=false` **only in the clone**. Engine `start()` and `restart()` reconciled both from real Alpaca Paper client-order-ID broker lookups to `executed` / `reconciliation_resolved=true`; patched broker `submit_market_order` and `close_position` were called **0** times. The original runtime database and broker orders were not modified. **Qualification:** this verifies deterministic recovery of recreated non-terminal records against real broker truth; it is **not** a naturally observed pending broker order.
- Paper-only scope retained. Strategy SL/TP is validated/persisted but **not broker-native attached Alpaca protection**; Alpaca Live and generated Strategy Studio runtime execution remain out of scope.

**Scope boundary**
This item makes Alpaca a real second **Paper** execution venue for existing trusted runtime strategies only. Stop-loss/take-profit levels remain required/validated by the common strategy risk gate when configured, and are preserved in durable runtime evidence, but this item does not claim broker-native attached Alpaca protection orders. Alpaca Live remains unavailable; broker-native Alpaca protection/live-readiness is a separate future hardening step before any consideration of real-money Alpaca execution.

### 10.13 Alpaca Paper protection-readiness assessment and operator disclosure
**Priority:** P0
**Status:** ✅

Reassess Phase 10.12's proven trusted-runtime Paper entry/flatten route before claiming unattended strategy safety. The current Alpaca adapter submits simple market entries without broker-native protective exits; storing strategy stop-loss/take-profit prices in durable evidence is not the same as a broker-side stop. This is a **readiness/disclosure checkpoint**, not an implementation of broker protection.

**Architecture and provider evidence**
- [x] The current `backend/services/alpaca_paper.py` `submit_market_order` sends `type=market` plus `qty` or `notional`, but no `order_class`, `take_profit`, or `stop_loss`; `alpaca_execution.py` preserves levels in the local order intent without attaching them at the broker.
- [x] The Alpaca trusted runtime closes existing positions when a subsequent trusted signal opposes the broker position, but this is **not** continuous price-trigger protection. An engine outage, stale bars, missing signal, or failed close can leave a Paper position exposed.
- [x] Alpaca's documented Trading API order classes allow `bracket`/`oto`/`oco` for US equity; crypto supports **simple** order class only, although crypto `stop_limit` orders exist. A crypto stop-limit is not a guaranteed stop-market exit and cannot be represented as an attached OCO bracket.
- [x] Show a prominent, Alpaca-venue-specific warning in Trade setup and a supervised-experiment disclaimer alongside the `Paper auto-trade` control, without changing cTrader controls or existing Paper order semantics.
- [x] Document the difference between strategy-level SL/TP evidence and actual broker-enforced exit orders for both asset classes.

**Acceptance**
- [x] Focused frontend disclosure regression passes, including conditional Alpaca-only rendering and the automatic-trading tooltip.
- [x] Frontend TypeScript/Vite production build passes and the full canonical backend/frontend validation stays green.
- [x] Local working tree and `git diff --check origin/main...HEAD` are clean; exact PR-head GitHub CI passes.
- [x] Operator confirms Trade setup correctly warns on Alpaca rows and the normal cTrader Trade setup remains unchanged.

**Follow-on protection decision**
- **Protection hardening is required before calling Alpaca Paper unattended-ready.** Scope the next focused implementation around US-equity broker-native protective orders (validating quantity/fractional semantics, bracket leg truth, cancellation/close interplay, restart recovery, and absence of orphaned exits).
- Handle crypto separately: broker order class is simple-only, so do not assert attached bracket/OCO protection. Evaluate a supervised stop-limit strategy and its fill/cancellation risks or keep unattended crypto Paper entries disarmed; reject any design that silently substitutes an unprotected market entry.
- Do not introduce Alpaca Live or generated Strategy Studio runtime entry changes in this checkpoint. Continue toward Phase 4.9/4.10 only after the follow-on Paper safety boundary is explicitly settled.

**Provider references**
- Alpaca Trading API order-class matrix: https://docs.alpaca.markets/us/reference/postorder
- Alpaca bracket/OTO/OCO behavior: https://docs.alpaca.markets/us/docs/orders-at-alpaca

**Verification**
- 2026-10-18 operator Windows PowerShell on implementation head `b2850876ac5617d5babd5bb36032fed16abbe7b6`: `node --experimental-strip-types --test frontend/tests/alpaca-protection-disclosure.test.ts` **2/2 passed**; `python scripts\\validate.py` passed canonical backend regression and TypeScript/Vite frontend production build (**707 modules**); `git status --short` and `git diff --check origin/main...HEAD` clean.
- GitHub PR #119 implementation-head CI **#518 successful** on `b285087`.
- Real browser visual acceptance: Trade setup with only cTrader watchlist rows displayed **no Alpaca protection warning**; changing one row's venue temporarily to Alpaca Paper immediately displayed the legible red **Alpaca Paper protection gap** warning above the watchlist. The warning accurately states that strategy SL/TP prices are risk evidence, **not broker-native protective orders**, and that Paper auto-trade requires supervision. The screenshot also showed `Paper auto-trade` **unchecked** and another cTrader row retaining its normal controls. The operator was instructed to select **Cancel**, not Save, because the temporary NAS100 label is a cTrader index rather than a valid Alpaca US equity symbol.
- No broker orders, risk-gate changes, cTrader transport changes, or Alpaca Live support were introduced in this disclosure-only item. Broker-native order protection remains **not implemented** and requires a separate roadmap PR.

**Scope boundary**
This item changes only operator-facing disclosure and roadmap decisions. It adds no broker mutation, no order-type changes, and no claim of broker-native SL/TP enforcement. Paper experiments remain supervised and cTrader behavior unchanged.

### 10.14 Alpaca Paper protected-entry prerequisite (fail-closed foundation)
**Priority:** P0
**Status:** ✅

The first coherent safety gate following the Phase 10.13 assessment: **stop creating new automatically managed, unprotected Alpaca Paper positions**, while preparing a strictly validated native US-equity bracket request for later end-to-end durable execution. A bracket payload is **not protection** until its parent fill and stop/target leg truth are broker-confirmed. Activation and automatic bracket-aware closing require a separate item, and crypto cannot use equity brackets.

**Target behavior**
- [x] Reject new trusted-runtime Alpaca Paper entries (US equity or crypto) after shared risk checks **before** creating a durable order intent or calling the existing simple market-order adapter. Record an explicit audit reason.
- [x] Keep existing Paper positions eligible for trusted signal-based close/hold, preserving the risk-reducing exit path; preserve existing Phase 10.9 explicit operator-only Paper market order/close APIs.
- [x] Implement a **pure, non-submitting** request builder for Alpaca US-equity `order_class=bracket` with actual `take_profit.limit_price` and `stop_loss.stop_price`, GTC TIF, mandatory durable client order ID, positive whole-share quantity, strictly ordered protective prices, and Alpaca-compatible tick precision.
- [x] Fail closed for crypto pair symbols, fractional/notional-size equivalents, non-finite numbers, unrounded invalid price increments, and price orientation mistakes; never convert a rejected bracket into an unprotected simple market order.
- [x] Expose the temporary automatic entry pause accurately in Trade setup and README without altering cTrader routing, execution permissions, or Live-arm controls.

**Acceptance**
- [x] Focused bracket request-builder and runtime fail-closed/close-preservation tests pass locally.
- [x] Phase 10.9 Alpaca operator-order reconciliation and Phase 10.11 venue/market-data, cTrader execution/safety regressions remain green.
- [x] Focused frontend warning tests plus frontend production build pass.
- [x] Full canonical `python scripts\validate.py` and clean branch/whitespace checks pass locally.
- [x] GitHub PR CI passes on the exact implementation head.

**Verification**
- 2026-10-18 operator Windows PowerShell on implementation head `e78bc84a8ea5b7dc25624450204c2e05decc7eef`: **27/27** focused bracket request-builder and trusted Alpaca runtime tests passed; **49/49** Phase 10.9 Paper execution, cTrader Demo execution, and common safety regressions passed; **2/2** frontend Alpaca protection disclosure tests passed.
- The exact-head canonical `python scripts\\validate.py` reported **all backend tests green** and the frontend TypeScript/Vite production build passed (**707 modules**). Clean `git status --short` and `git diff --check origin/main...HEAD` were recorded.
- GitHub Actions **#521 successful** on the exact implementation SHA `e78bc84`; no unresolved PR review threads observed.
- **Boundary:** all validation was local/mock or CI: the new US-equity bracket request builder is **pure and non-submitting**. There was **no real Alpaca Paper protective order** placed or independently verified; all automatic new Alpaca Paper entries are paused while trusted holds and risk-reducing closes remain eligible. Phase 10.9 operator-only Paper APIs and cTrader execution semantics are unchanged.

**Next governed implementation**
- Wire the equity bracket order into the **durable Paper order-intent adapter** only after exact parent+stop+take-profit broker identity, active leg truth, restart reconciliation, and bracket-safe close/cleanup are tested. Treat ambiguous submission and any missing leg as a **protection incident**, not a successful protected entry.
- Handle crypto separately: Alpaca crypto supports simple orders but not the equity bracket class. Remain fail-closed for automated crypto entries until a separately reviewed, realistically safe stop/exit design is approved; a crypto stop-limit does **not** guarantee a stop fill.
- Do not enable Alpaca Live or generated Strategy Studio source in this item. No autonomous Alpaca entry is claimed to be broker-protected by this PR.

**Scope boundary**
This PR is deliberately a **fail-closed prerequisite**, not production bracket execution. The validated broker-native request body is never automatically submitted; no new broker mutations, live trading, or cTrader behavior changes are introduced.

### 10.15 Alpaca Paper equity bracket lifecycle — read-only parent/leg broker-truth groundwork
**Priority:** P0
**Status:** ✅

The first coherent slice of the Phase 10.15 native-protection lifecycle. Before wiring broker-side bracket submission, retain and verify the **real nested broker order identities**: one filled parent, two active and unfilled protective legs, and an independently matching open position. This item is read-only; protected automatic entry remains blocked.

**Target behavior**
- [x] Preserve Alpaca order class, group/group-role identity, stop/limit prices, replacement lineage, and single-level nested legs rather than dropping them during order response normalization.
- [x] Add opt-in `nested=true` to exact order-ID and exact client-order-ID reads; legacy simple-order lookup defaults remain unchanged.
- [x] Fail closed on malformed nested responses and expose a pure, conservative protection-truth assessment requiring exact parent client ID, fully filled equity entry, matching broker position, and two unique correctly oriented, priced, unfilled active stop/target orders.
- [x] Keep ambiguous, missing, held, canceled/pending-cancel, replaced, partially filled, duplicate, mismatched-group, or otherwise unsupported bracket states **unverified**. Broker `group_id` / `group_role` are optional in older payloads; require equality when present, never infer protection from group metadata alone.
- [x] Preserve Phase 10.14's automatic Alpaca Paper entry block, manual Paper APIs, trusted risk-reducing closes, and every cTrader safety gate. No new broker mutation is introduced.

**Acceptance**
- [x] Focused nested-order normalization, opt-in broker read, protection-truth fail-closed and legacy lookup regression tests pass locally.
- [x] Alpaca Paper execution/reconciliation, Phase 10.14 automatic entry block, and cTrader execution/safety regression tests pass locally.
- [x] Full canonical backend/frontend validation passes, working tree is clean, and branch diff has no whitespace errors.
- [x] Exact implementation-head GitHub CI passes; read-only bracket protection remains isolated from runtime execution.

**Provider evidence**
- Alpaca Trading API `GET /v2/orders/{order_id}` supports `nested=true` for bracket parent legs.
- Alpaca nested bracket legs activate only after the entry is **completely filled**. A filled parent alone does not prove that both broker-side exits are live.
- Optional Alpaca `group_id` and `group_role` fields were introduced on 2026-10-08; never depend exclusively on their presence.
- References: https://docs.alpaca.markets/us/reference/getorderbyorderid-1 ; https://docs.alpaca.markets/us/docs/orders-at-alpaca ; https://docs.alpaca.markets/us/changelog/2026-10-08-order-group-db02af7

**Verification**
- 2026-10-18 operator local PowerShell on PR #121 exact implementation head `94b9fcc0b77a1c1f4a75a24887b478be1f6e483d`: **52/52** focused read-only bracket-truth and Phase 10.14 protected-entry prerequisite tests passed, **57/57** Alpaca Paper execution/runtime and cTrader Demo/safety regression tests passed.
- `python scripts\\validate.py` passed the complete backend suite and TypeScript/Vite production build (**707 modules**); `git status --short` was clean and `git diff --check origin/main...HEAD` reported no errors.
- GitHub Actions PR #121 CI **#524 completed successfully** on `94b9fcc`, with zero unresolved PR review threads at the evidence check.
- **Qualification:** tests exercise mock broker responses and a pure validator; there was **no real Alpaca Paper nested-bracket broker-truth field test** and **no actual bracket submission, cancellation, or protective-order verification**. This checkpoint preserves read-only order identity and fail-closed checking only. New Alpaca automatic entries remain blocked; Alpaca Live and cTrader execution remain unchanged.

**Next governed slice**
- Implement durable protected-order **parent/stop/target** intent/reservation and verified nested broker-truth reconciliation before permitting any bracket entry. Handle ambiguous POST, nonterminal legs, broker-side cancellation/replacement, restart recovery and flattening safely; never mark a parent `filled` as an automatically protected entry without verified active exits.
- Crypto Paper auto entry remains fail-closed; no bracket class is available for crypto. Alpaca Live and generated Strategy Studio runtime are not part of this item.

**Scope boundary**
This item neither submits nor cancels broker orders. It does **not** claim completed native broker protection or unattended trading readiness.

### 10.16 Alpaca Paper durable bracket protection observations (read-only)
**Priority:** P0
**Status:** ✅

After Phase 10.15's exact nested broker-truth validator, persist **append-only evidence** of independently observed US-equity bracket parent/stop/target and open-position truth against an explicitly reserved Alpaca Paper bracket intent. Historical evidence can never be treated as current protection or permission to trade; **automatic Alpaca entries remain blocked**.

**Target behavior**
- [x] Add a SQLite `alpaca_bracket_observations` table with append-only, indexed intent-scoped snapshots, exact broker parent/stop/target IDs only on proven observations, and explicit observation timestamp / reason.
- [x] Add a narrowly scoped read-only service for intents with `broker_provider=alpaca`, `broker_environment=paper`, `protection_mode=equity_bracket`, `asset_class=us_equity`, and a pre-reserved client order ID. Reject cross-venue, crypto, manual simple-order, or unreserved intents before broker reads.
- [x] Request exact nested client-order truth and separate position truth, reuse Phase 10.15's strict proof and append observation + audit evidence. A missing/ambiguous broker lookup or lost protection is unverified, **never assumed absent or retried as an order**.
- [x] Keep already recorded verified evidence **historical only**: reading a snapshot explicitly returns `current_protection_verified=False`; repeat observations append new records, and failed observations never inherit old exit IDs.
- [x] Preserve all existing Alpaca/cTrader order mutation semantics, Phase 10.14's automatic entry lockout, and Alpaca Live prohibition. No bracket submission/close/cancel or automatic calls into this service.

**Acceptance**
- [x] Focused durable observer + prior Phase 10.15/10.14 protections tests pass locally.
- [x] Alpaca Paper execution/reconciliation and cTrader safety regression remain green.
- [x] Full canonical backend/frontend validation, clean worktree and whitespace checks pass locally.
- [x] Exact PR implementation-head GitHub CI passes; no broker mutation is needed to test this item.

**Verification**
- 2026-10-18 operator Windows PowerShell on implementation SHA `9f0c52e3a3b1bea088e4feefb0707e355a704133`: **66/66** focused durable-observation, nested bracket-truth, and Phase 10.14 prerequisite tests passed; **57/57** Alpaca Paper execution/runtime and cTrader Demo/safety regression tests passed (the broker regression was also repeated successfully).
- `python scripts/validate.py` passed the complete backend suite and TypeScript/Vite production build (**707 modules**; canonical validation also ran successfully twice). `git status --short` clean and `git diff --check origin/main...HEAD` clean.
- GitHub Actions **#527** completed successfully on exact implementation head `9f0c52e`; zero unresolved PR review threads at verification.
- **Qualification:** No live or Paper orders were submitted. The observations use mocked broker reads in isolated test databases and record **historical** bracket evidence; they do not prove currently active protection, place/cancel stop orders, or re-enable automatic Alpaca entries.

**Next governed slice**
- Integrate broker-native bracket POST only behind durable reserved parent identity with explicit submission-ambiguity safeguards, actual fill+child-leg broker reconciliation, and safe exit cancellation/flatten/restart recovery. An old successful observation must never imply current protection or authorize a new trade.
- Alpaca Paper crypto automatic entries remain fail-closed, and Alpaca Live / generated Strategy Studio execution remain excluded.

**Scope boundary**
This item only appends auditable broker-observation evidence. It does **not** submit protective orders, alter live broker positions, or claim unattended trading readiness.

### 10.17 Alpaca Paper durable bracket reservation and single-use dispatch claim
**Priority:** P0
**Status:** ✅

The next smallest coherent part of the **equity bracket order-submission lifecycle** is safely reserving exact broker parent identity **before any POST**. This PR adds the durable, single-use identity/claim protocol with no broker mutation. Existing intent reconciliation and automatic Alpaca entries remain unchanged and fail-closed; an unclaimed reservation is **not an order**.

**Target behavior**
- [x] Prevalidate a US-equity whole-share bracket request with Phase 10.14's strict stop/target builder, generating one globally unique, Alpaca-length-compliant client order ID and storing the full proposed payload.
- [x] Require ACTIVE, unblocked Alpaca **Paper** account plus read-only open broker position/order checks; reject same-symbol open broker positions/orders, shorts without account permission, crypto, invalid sizing/SL/TP, and broker-unavailable states.
- [x] Reserve under one immediate SQLite transaction with a same-symbol outstanding Alpaca Paper intent check, append its initial status transition and audit atomically, without any broker mutation.
- [x] Provide a separate, **single-use, durable transactionally claimed** dispatch token. Claims record a distinct nonterminal/unknown state; duplicate claims, wrong-provenance intents, and restart replays fail closed and cannot cause a second claim. There is **no sender** attached yet.
- [x] Preserve Phase 10.14's autonomous-entry lockout, cTrader/Live gates, and Phase 10.16's read-only historical bracket observations.
- [x] Exclude accepted bracket reservations from legacy simple-order reconciliation, so engine startup/cycles cannot misclassify an unsent reservation or a filled parent as an executed/protected order.

**Acceptance**
- [x] Focused reservation/claim and simple-reconciler exclusion tests, Phase 10.14–10.16 protective-order truth regressions pass locally.
- [x] Alpaca Paper execution/reconciliation and cTrader safety regressions remain green.
- [x] Full backend tests and frontend build pass; git worktree clean and diff whitespace valid.
- [x] GitHub CI passes on exact implementation head before roadmap verification and merge.

**Verification**
- 2026-10-18 operator Windows PowerShell on exact PR #123 implementation SHA `a1e6f34267ab4e7c81ba6b04571fcaa57b49944d`: **84/84** focused bracket reservation/one-shot dispatch, legacy simple-order reconciler exclusion, Phase 10.14–10.16 bracket truth and durable observations tests passed; **57/57** Alpaca Paper execution/runtime and cTrader Demo/common safety tests passed.
- Canonical `python scripts/validate.py` passed all backend tests and the TypeScript/Vite frontend production build (**707 modules**); `git status --short` empty and `git diff --check origin/main...HEAD` empty.
- GitHub Actions PR #123 **#530 success** on the exact implementation SHA `a1e6f34`. No unresolved review threads.
- **Safety qualification:** these are mock-broker and isolated persistence tests; they submit **zero** live/Paper orders. A reserved or claimed bracket is a *prospective* order only; there is no connected sender, no verified broker-native SL/TP activation and no permission to unblock automatic Alpaca Paper entries.

**Safety boundary**
The reservation records a **proposal**, not a broker order or verified protective stop. The single-use claim records an intent to dispatch **but never transmits an order**. No HTTP POST, live/Paper order mutation or automatic engine routing is introduced. A future separately governed PR must gate actual bracket broker POST behind this durable claim, recover ambiguous POST outcomes by exact ID **without repeating submission**, validate live protective legs/position and handle cancellation/flattening before enabling unattended execution. Crypto Paper auto entries remain disabled; Alpaca Live and generated Studio source runtime are out of scope.

### 10.18 Alpaca Paper supervised one-shot bracket POST and fail-closed acknowledgement
**Priority:** P0
**Status:** ✅

Consume Phase 10.17's durable reservation exactly once to send a **supervised-only** broker-native US-equity bracket parent. A POST acknowledgement is not protective-order activation. Every filled/pending/ambiguous/negative response remains unresolved until independent broker position and both SL/TP leg truth are verified. Automatic entry stays disabled.

**Target behavior**
- [x] Provide a strictly scoped native Alpaca **Paper HTTPS** US-equity bracket mutation adapter that independently reconstructs and checks stop/TP payload and rejects malformed/mismatched broker acknowledgement as ambiguous.
- [x] Add a private supervised dispatcher requiring exact operator confirmation, matching reserved client order ID, operator reason, kill switch OFF, ACTIVE Paper account, short permission as appropriate, current position/open-order preflight, and immutable proposed payload before consuming one durable claim.
- [x] Preserve exact reserved bracket payload across SQLite numeric serialization (`99` versus `99.0`) while independently validating quantity/stop/target numeric equality to the stored intent; reject altered payload keys, price, sizing, client identity or order structure before any claim/POST.
- [x] AFTER the single-use durable claim commits, perform exact nested client-ID lookup, then send at most one `POST /v2/orders` if no existing order appears; never retry POST on any outcome, including lookup error, 404 after ambiguous POST, process restart, or explicit 4xx rejection.
- [x] Persist bracket outcome/audit as accepted and reconciliation-required with `broker_native_protection_verified=False` even if the parent fills. Acknowledged parent triggers an independent read-only historical bracket/position observation; any apparent protection remains historical, not a runtime authorization.
- [x] No API/dashboard/engine/scheduler route to new dispatcher. Phase 10.14 Alpaca Paper auto-entry remains blocked; cTrader, Alpaca Live and legacy operator simple-order APIs are unchanged.

**Local validation blocker (2026-10-21, implementation head `9ceb0ab`):** The operator's first Phase 10.18 tests exposed 10 failures due to comparing reserved integer-form price/qty strings directly with SQLite float-form strings (e.g. `99` versus `99.0`). GitHub CI #533 also failed. Corrected on the implementation branch; focused, canonical and exact new-head CI must be repeated before verification. The existing 57 broker/cTrader safety regression tests passed. No order mutations occurred during testing.

**Acceptance**
- [x] Focused native Paper bracket payload, one-shot supervised dispatch, ambiguous/dropped-ack/restart, Paper-only/kill-switch and prior protection regressions pass locally.
- [x] Existing Alpaca/cTrader broker safety tests remain green with no actual broker mutations.
- [x] Canonical full backend/frontend tests and clean-worktree/whitespace validation pass.
- [x] Exact implementation-head CI is green before marking verified and merging.

**Verification (2026-10-21)**
- User ran Windows PowerShell tests on corrected PR #124 exact implementation SHA `08c9c73084107a54a3ac63fc1e6a0143aefee904`: **109/109** focused supervised bracket, durable reservation, observation, broker-truth and safety prerequisite tests passed; **57/57** Alpaca Paper execution/runtime and cTrader Demo/safety regressions passed.
- `python scripts/validate.py` passed the complete backend test suite and TypeScript/Vite frontend production build (**707 modules**); `git status --short` and `git diff --check origin/main...HEAD` were clean.
- GitHub Actions **#534** succeeded on exact corrected implementation commit `08c9c73`, with zero unresolved PR review threads.
- The initial numeric-string mismatch caused 10 failures on `9ceb0ab` (CI #533 failed); the corrected code preserved the exact reserved request and validated numerical equivalence without weakening identity/safety checks. Independent local and CI tests confirmed the repair.
- **Safety qualification:** broker POSTs and Paper account responses were mocked in tests. The new supervised dispatcher is internal-only and capable of a real **Paper** POST only when deliberately called; it has **no** UI, API, engine or scheduler connection. A broker parent acknowledgement never establishes live protective legs. Alpaca Paper autonomous entries remain blocked and Alpaca Live is still disabled.

**Scope boundary**
This phase introduces a **callable internal supervised Paper POST**, not a UI or automated trading feature. It does not guarantee live stop-loss protection, synchronize active legs continuously, automatically close positions, or cancel orphaned orders. Remaining supervised lifecycle work must reconcile full fills/active stop/TP legs and handle restarts, cancellation, OCO expiry, partial fills and safe flattening before automatic entries may be considered. Crypto Paper auto entries and Alpaca Live remain disabled.

### 10.19 Alpaca Paper dispatched-bracket read-only lifecycle reconciliation and ID continuity
**Priority:** P0
**Status:** ✅

Following Phase 10.18's explicitly supervised one-shot Paper bracket POST, independently re-read the **exact dispatched US-equity bracket parent and nested stop/target legs plus separate broker position** on each operator-triggered reconciliation. Store a new historical observation, classify incomplete/partial/terminal states fail-closed, and reject unexplained parent or exit-leg identity drift after a previous verified observation. This is not an automatic trading risk gate.

**Target behavior**
- [x] Require an accepted, **already claimed/dispatched** Alpaca **Paper US-equity** bracket intent with exact client order ID; never interpret `bracket_reserved_not_submitted` or an unrelated intent as broker exposure. Reject wrong provider, environment, asset, protection mode, or unknown outcome states before broker reads.
- [x] Pin new reconciliation reads to the official HTTPS Paper endpoint, never Live or a different configured host.
- [x] Fetch fresh nested parent/leg and independently fetched position truth via the Phase 10.16 observer and strict Phase 10.15 proof, storing each observation and audit. Report `complete_bracket_verified_at_observation_only` only for a fully filled parent with two correctly sized active unfired exits and matching actual position.
- [x] Maintain the first verified **historical broker parent/stop/target identities** as a continuity baseline; if a later broker snapshot changes any ID, record the new observation as **unverified** (no accepted IDs) until a separately supervised replacement lifecycle exists. Changed IDs cannot silently become an accepted new baseline after restart.
- [x] Classify unavailable/missing parent, partial fill, filled parent with unavailable/mismatched exits or position, rejected/terminal parent, and pending/unknown parent as unresolved; never convert accepted intents into executed or assert `current_protection_verified=True`.
- [x] Preserve historical-only proof, durable single-use POST lockout, `automatic_retry=False`, no backend/UI/engine auto routing, Alpaca Live/crypto automatic entry prohibitions, and cTrader safety. No broker POST/cancel/flatten is introduced.

**Acceptance**
- [x] Focused dispatched-bracket reconciliation, continuity/restart, partial/unknown states, prior reservation/POST and broker-truth tests pass on Windows.
- [x] Alpaca Paper runtime and cTrader broker safety regressions pass locally with zero actual broker mutations.
- [x] Full canonical backend suite and frontend build, clean worktree, git diff whitespace checks pass.
- [x] Exact implementation-head GitHub CI succeeds before verification/merge.

**Verification (2026-10-21)**
- Operator Windows PowerShell on PR #125 exact implementation SHA `a947cd24e470291709ce1c1406859cead377ba06`: **135/135** focused bracket read-only reconciliation, durable reservation, supervised POST, broker observations, and protective prerequisite tests passed **twice**; **57/57** Alpaca Paper runtime/execution and cTrader Demo/safety regression tests passed.
- `python scripts/validate.py` passed the complete backend test suite and TypeScript/Vite production frontend build (**707 modules**); `git status --short` empty and `git diff --check origin/main...HEAD` clean.
- GitHub Actions **#537** completed successfully on exact implementation head `a947cd2`; zero unresolved PR review threads.
- **Safety qualification:** tests use mocked broker reads and isolated databases, with no actual broker mutation. Complete parent/SL/TP/position identity is **verified only at observation**, not continuous protection. Old observation IDs cannot authorize autonomous trading; Paper auto entries stay blocked.

**Safety boundary**
Even a successful proof is only *verified at observation*, not a continuous position-protection guarantee or an order-entry enablement signal. The implemented reconciler is a private, explicit read-only function. **Remaining lifecycle work:** authenticated broker-side exit/cancel and OCO reconciliation, actual partial-fill sizing management, safe flatten/orphan cleanup and restart monitoring before considering autonomous Alpaca Paper entries. Crypto Paper auto entry, Alpaca Live, generated Studio source execution and Phase 2.11 remain deferred.

---

### 10.20 Alpaca Paper supervised cancel/exit recovery and partial-fill accounting
**Priority:** P0
**Status:** ✅ Supervised-only implementation locally/CI validated and merge-approved; **NOT broker field-verified or automatic-trading ready**

Phase 10.19 is merged in PR #125 (`b29151c`); local `main` was fetched and confirmed synchronized on 2026-10-21. Its completed read-only reconciliation is retained.

**Implemented for local validation**
- Pure cumulative entry/stop/target/close fill accounting against independently read signed broker position quantities. Partial entries remain unprotected; partial take-profit protection is recognized only when both remaining exit quantities actually match. Replaced/missing/unknown orders, overfills and unexpected external position changes fail closed.
- Private, explicitly confirmed cancel-and-flatten steps for exact dispatched Paper equity brackets. Each call performs at most one mutation, commits a durable claim first, and requires fresh broker reads on the next call. Cancellation acknowledgement is never terminal-order proof.
- Native group cancellation and orphan cleanup use exact owned order IDs. A separate quantity-limited market exit is eligible only after the parent and both legs are terminal, inventory is complete, and position quantity matches cumulative fills. It uses its own durable client ID for recovery; no blind POST retries.
- SQLite exit sessions pin account, parent/SL/TP identities and request values. Close IDs are pinned on observation. Crashed/ambiguous claims remain consumed across restart, and partial closes remain unresolved until exact order/position truth agrees.
- Supervised entry dispatch enforces configured position capacity, same-symbol exclusion, kill switch and mandatory bracket stops. Pending claims consume capacity under the same SQLite transaction as dispatch. The legacy duplicate guard no longer loses old unresolved intents behind a 200-row display limit.
- Runtime audit includes a non-overridable readiness report. No UI, API, scheduler or engine route invokes the new exit mutation service. Paper automatic entries, crypto automatic entries and Alpaca Live remain disabled.

**Supervised-only implementation acceptance (mock validation; broker field evidence separately outstanding)**
- [x] Final focused mock lifecycle/risk/restart/concurrency tests and existing broker regressions.
- [x] Full canonical backend regression and frontend production build on final implementation.
- [x] CI passed on exact corrected implementation head **#541** (`a68f044`) and documentation head **#543** (`be880c9`); supervised-only operator merge approval given 2026-10-23. Final roadmap-docs head must pass local checks and CI before merging.
- [ ] **Deferred external provider validation, not a prerequisite for merging private supervised-only implementation:** separately authorized Paper broker field evidence. No Paper/Live orders were placed in these tests; this evidence is mandatory before unattended/automatic trading or declaring broker lifecycle field verified.

**Local and CI checkpoint (2026-10-22; not an authorization to merge or trade):**
- Exact branch commit `a68f0440c3008b45b8b52dab93f6f767bfa05d7c`, Windows `tradeagent-v2`: **188/188** focused bracket lifecycle, supervised dispatch, cancellation/close, restart/concurrency/reconciliation/protection tests passed; **57/57** Alpaca and cTrader broker safety regressions passed.
- `python scripts/validate.py`: full backend suite passed; TypeScript/Vite frontend production build successful (**707 modules**). `git status --short` blank and `git diff --check origin/main...HEAD` clean.
- CI **#540** on initial handoff SHA `0f8ce39` failed two old supervised tests because the new full-position preflight wasn't mocked. CI **#541** on corrected `a68f044` passed **both backend and frontend jobs**; the fix was a test-isolation-only change.
- Reviewed cancellation-to-market-close vulnerability: cancelling protective exits can create an **unprotected exposure window**; the exit POST is **not reduce-only**. Durable claims prevent blind resubmission but are **not** unattended-safe recovery. No actual broker orders were placed during the local tests.
- **Approval boundary (2026-10-23):** operator said "ok let contine" in response to a request for permission to merge this **internal supervised-only capability** with automatic Paper and Live trading disabled. This is **not** broker-order authorization, field-test authorization, account exclusivity assurance, or automatic-entry activation. Those require separate explicit approvals. Broker field evidence, monitoring/escalation, orphan and consumed-claim recovery, and completion accounting remain pending.

**Final exact-head checkpoint (2026-10-23):**
- Windows `tradeagent-v2` at documentation head `be880c9c2c117773bc04a1ee1b994e26d970640c`: **188/188** focused tests passed, full backend regression passed, TypeScript/Vite build **707 modules**, clean worktree and whitespace diff. Previously **57/57** broker safety regressions passed on the implementation head; no subsequent implementation code edits were made.
- GitHub Actions **#543** completed successfully for exact `be880c9` head. No unresolved PR review threads. Supervised-only merge approved by operator; no authorization to execute actual Paper/Live orders or enable automation.
- **Final documentation-only review/head must also pass local validation and GitHub CI prior to merge.** No Phase 10.20 claims of real broker field verification or continuously protected positions are made.

**Remaining dependencies before automatic readiness**
- [ ] Continuous observation/restart monitoring with bounded response and operator escalation when protection disappears. The current callable inspector does not run in the background.
- [ ] A separately governed recovery procedure for missing/replaced legs, rejected closes, or consumed claims whose broker outcome remains unknown. Do not synthesize replacement orders or reset claims automatically.
- [ ] Validate native partial-fill/SL resizing and OCO/cancel timing with authorized Paper observations. Local tests do not prove actual provider behavior.
- [ ] Establish exclusive account control and an approved response to failure during cancellation-to-close. Cancellation can leave a position unprotected; the new workflow does not promise atomic flattening or uninterrupted protection. Equity exit POSTs are not broker-enforced reduce-only orders.
- [ ] Journal realized-fill accounting and explicit lifecycle completion policy before releasing unresolved entry reservations for reuse. Snapshot-flat evidence deliberately does not mark an opening intent executed/resolved.
- [ ] Explicit user approval of a separately reviewed activation change, after all prerequisites pass. No configuration flag or historical snapshot can activate this implementation.

**Provider basis:** [Alpaca order lifecycle documentation](https://docs.alpaca.markets/us/docs/orders-at-alpaca), consulted 2026-10-21. Bracket exits activate only after complete entry fill; group cancellation and OCO cancellation are asynchronous; both exits can fill during a fast-market race; native take-profit partial fills adjust the stop quantity. These behaviors are checked conservatively, not assumed successful.

**Other existing roadmap items remain untouched:** Phase 2.2 calibration evidence; Phase 2.6 natural-position chart field observation; Phase 2.11 account-scoped Journal history; Phase 4.9/4.10 generated-strategy runtime; Phase 5.3 evidence-dependent threshold research; Phase 7 protected-position disconnect field observation; the overall protection acceptance criterion.


### 10.21 Alpaca Paper protection monitoring and operator incident escalation — opt-in read-only foundation
**Priority:** P0
**Status:** ✅ Internal read-only monitoring foundation mock-verified at implementation head; **NOT provider field-verified, unattended, or activated**

After Phase 10.20's supervised-only merge (PR #126; `11f37f5`), introduce the **smallest independent monitoring slice** without creating another path to submit, cancel or close orders.

**Implemented for validation**
- [x] Operator-started only: explicit one-shot/interval poller, with separate acknowledgement of read-only Paper field queries. Import, engine boot, UI and scheduler do not automatically start monitoring.
- [x] Scope accepted Alpaca Paper **US-equity bracket** intents without a 200-record blind spot; skip never-dispatched reservations, escalate unexpected outcome states and fail closed when more than the configured maximum intents require inspection.
- [x] Reuse fresh Phase 10.20 exact-account/parent/stop/target/position inspection. Classify missing/changed/partial/unprotected exposure, failed or slow reads as unresolved; historical protected/flat snapshots never become continuous protection or an order-entry gate.
- [x] Durably deduplicate unsafe-status incidents, retain previous incident records when a later snapshot improves, and store last completed poll to identify startup/restart observation gaps at the next sweep.
- [x] Prevent all broker mutations, retries, automatic recovery, automatic Paper/crypto entry and Alpaca Live routing; preserve cTrader behavior.

**Internal mock-validation acceptance (broker field and unattended operation separately blocked)**
- [x] Windows focused mock monitor coverage (restart, missing SL, failure, partial/flat, false-clear, unknown state, scope cap, CLI permissions) passed; previous broker safety regression **57/57** passed.
- [x] Full canonical backend regression and frontend production build (**707 Vite modules**), clean worktree and whitespace diff checks passed locally.
- [x] GitHub CI **#550** succeeded on exact corrected implementation head `a4dff2359aae657a0e0e384bbfec768865bb071d` (backend and frontend jobs), after first CI #548 and Windows focused tests exposed invalid incident level `critical`; mapping corrected to model-valid `error` with original severity preserved in incident details. Final roadmap-only head must also pass local validation and exact-head CI before merge.

**Local/CI evidence — 2026-10-23:** Operator fetched corrected head `a4dff23` with no local changes; focused bracket monitor + exit/lifecycle/reconcile/supervised tests all passed; Alpaca/cTrader broker-safety suite passed **57/57**; `python scripts/validate.py` passed full backend plus `tsc -b && vite build` (**707 transformed modules**). `git status --short` and `git diff --check origin/main...HEAD` were clean. GitHub Actions #550 backend and frontend both passed on the same implementation commit. No broker field reads or mutations were conducted.

**Remaining operational safety gates — explicitly NOT complete**
- [ ] No unattended liveness guarantee: process must be started manually; a stopped/crashed monitor cannot raise new incidents until restarted. A missed heartbeat is detected only when another sweep runs. No external watchdog or push alerts.
- [ ] No account-wide orphan position survey, broker-specific network hard deadline, or proof of response/escalation latency under real provider load. A slow aggregate sweep raises a local incident only after the read returns.
- [ ] Paper broker field observations need separate explicit authorization; tests use mocks, no actual order submissions, cancels or closes.
- [ ] Phase 10.20's cancellation-to-close unprotected interval, broker-native partial/OCO field verification, failed-mutation recovery, journal realization and completion accounting all remain unresolved before automatic trading can even be proposed.

This is an **operator-owned monitoring foundation**, not continuously guaranteed protection. Never switch on automatic Paper or Live entries based on these snapshots.

---


### 10.22 Independent local Paper bracket monitor watchdog — no broker access
**Priority:** P0
**Status:** ✅ Mock-verified **offline, opt-in watchdog foundation**, PR #129 merged as `c41109b` and local `main` synced 2026-10-24; **NOT unattended or externally alerting**

Phase 10.21 is merged in PR #128 (`c456982`) and local main was synchronized with a clean worktree on 2026-10-24. Its opt-in read-only broker snapshot monitor and durable incident log are retained without activation.

**Smallest coherent next slice for local validation**
- [x] A separate **explicitly operator-started** local SQLite-only watchdog evaluates the timestamp and outcome of completed Phase 10.21 sweeps. It never opens Alpaca connections, modifies orders, or starts a monitor/engine/service automatically.
- [x] Missing, stale, future, corrupt or unsafe monitor heartbeat yields critical operator attention. A recent safe-status heartbeat remains **historical completed-sweep evidence only** and never proves broker protection.
- [x] Durable, transactional incident state deduplicates unchanged critical conditions across restarts; later apparent recovery adds a review-required warning without acknowledging the previous incident.
- [x] A one-shot CLI emits JSON + actionable local console error, with exit **2** on alert and **3** on failed local DB check. Separate opt-in looping mode can re-check intervals. No push/email/webhook or OS job is installed.

**Internal mock-verification acceptance — all passed (final docs-head CI/local gate still pending)**
- [x] Windows focused mocked watchdog and Phase 10.21 monitor + bracket lifecycle tests passed, including restart, invalid/future timestamps, unsafe heartbeat, alert rearming, CLI codes and no broker calls.
- [x] Alpaca/cTrader broker safety regression **57/57** passed; `python scripts/validate.py` full backend suite and TypeScript/Vite production build (**707 modules**) passed; local worktree and whitespace diff clean.
- [x] GitHub Actions **#553** passed backend and frontend jobs on exact implementation head `ee8ea0988e1dbaa687d92640da5ba7a435e53946`; local evidence reviewed. **Final roadmap-only head `eccd45f` also passed local focused/full validation and GitHub CI #554 (backend/frontend); PR #129 merged as `c41109b`, local main synced cleanly.**

**Local/CI verification — 2026-10-24:** Operator switched to `phase-10/alpaca-monitor-watchdog` at `ee8ea09` with clean worktree; all focused watchdog/monitor/bracket tests passed; broker safety **57/57** passed. `python scripts/validate.py` passed full backend regression and `tsc -b && vite build` (**707 modules**). `git status --short` and `git diff --check origin/main...HEAD` were clean. GitHub CI **#553** completed successfully with backend and frontend jobs. Entire validation was local/mocked; no Alpaca broker field calls or trading orders.

**Not delivered by this slice**
- [ ] Actual independent **unattended** liveness: neither a manually started watchdog nor a stopped monitor can generate timely incidents while the relevant processes are down; no OS-managed service or external notifications.
- [ ] Account-wide orphan position discovery, broker response deadlines, multi-account supervision, field validation or delivery acknowledgment/escalation SLA.
- [ ] Resolving the Phase 10.20 cancellation-to-close protection gap, non-reduce-only close, OCO timing/recovery, journal accounting, or permitting Alpaca automatic Paper/crypto or Live trading.

The watchdog's purpose is **local detection when explicitly run**, not an unattended trading safety system.

---

### Alpaca integration closeout — fixed end states and finite safety gates (review PR)

**Priority:** P0 decision and scope control
**Status:** ✅ Scope review verified and merged as PR #130 (`85ebd76`) on 2026-10-24. Local `main` synchronized cleanly; **no broker activation or field test**.

**Canonical review:** [Alpaca completion review](operations/alpaca-integration-closeout.md). It reconciles roadmap Phases 10.9–10.22 without rewriting their historical acceptance evidence.

- [x] Distinguish **already delivered research** (read-only data and existing trusted-strategy evaluation), **existing supervised simple Paper experiments**, **mock-only protected equity bracket foundations**, and **not-yet-available automatic protected Paper/crypto/Live**.
- [x] Freeze the **US-equity Paper autonomous** requirements at five finite packages: **B1 account-wide truth/ownership**, **B2 broker failure/protected-close recovery**, **B3 separately authorized real Paper equity bracket field evidence**, **B4 realized-fill ledger and reservation completion**, **B5 independent liveness/escalation plus final protected Paper acceptance**.
- [x] Require an explicit product-path decision: **A: stop infrastructure expansion and use research/supervised analysis** (no extra deployment), or **B: begin B1 under separate governance** (no automatic entries until B1–B5 and a new authorization/activation PR pass). Crypto and Live remain separate, disabled.
- [x] Local validation on `56fa702`: clean working tree, docs-only diff (`docs/TRADEAGENT_ROADMAP.md` and `docs/operations/alpaca-integration-closeout.md`), clean `git diff --check origin/main...HEAD`, full `python scripts/validate.py` backend suite and frontend TypeScript/Vite build (707 modules). Exact-head GitHub CI **#556** completed successfully (backend and frontend). Final evidence head `cbaecb6` passed Windows branch/diff checks and exact-head CI **#557** (backend/frontend); PR #130 merged as `85ebd76`, and local `main` matched `origin/main` with an empty working tree.

**Non-negotiable:** Existing Phase 10.20–10.22 mock evidence is not continuous broker protection. No Alpaca orders, Paper field reads, activation, or Windows services are performed by this review.

---

### Option A — initial Alpaca SPY/QQQ strategy-research baseline (2026-10-25)

**Status:** ✅ Read-only SPY/QQQ research script mock-verified and **merged as PR #131** (`88a38d6`) with CI #559/#560/#561 green and operator-local `main` clean. The first **Alpaca historical-data field run was observed and reviewed** on 2026-10-25; the operator-local and GitHub CI acceptance checks for PR #132 passed on evidence head `fdc7ade` (**#566**, backend/frontend). The report-review item is ✅ **verified as research evidence**, and PR #132 was merged as `74887065eb922099a9bc2c7f0d47db5a4fd38f27` after Windows exact-head clean diff and GitHub CI #567 (backend/frontend) passed on `24abb3b`. Operator locally fast-forwarded `main` to the identical `origin/main` commit with an empty worktree. **No strategy profitability or execution realism verified.**

**Operator decision:** Choose **Option A (daily research and explicitly supervised Paper experiments)** after the merged PR #130 closeout. Do **not** start optional autonomous Paper acceptance gates B1–B5 without a separate decision. Automatic Alpaca Paper/crypto entry and Live remain disabled.

**First narrow research item:** Provide a repeatable, manually invoked, **read-only** comparison of the three existing trusted runtime strategies (`sma_cross`, `rsi_reversal`, `breakout`) on Alpaca **SPY/QQQ D1** historical stock bars. Reuse Phase 5.1's existing trusted runtime validation/accounting, 70/30 chronological split, next-bar-open fills, cost assumptions, regime and development-only sensitivity reporting; do not duplicate or modify the trade engine. This only provides a research baseline; no new strategy, optimization sweep, Strategy Studio runtime bridge, portfolio permissions, or broker mutations.

- [x] Windows mocked focused suite **16/16** on `6edb3dc`: SPY/QQQ-only scope, 250–1000 requested daily bars, Alpaca read-only market-data calls, incomplete/current-day bar exclusion, correct strategy matrix, fail-closed no-data handling and explicit JSON output.
- [x] Windows `python scripts/validate.py`: full backend regression passed and frontend TypeScript/Vite production build passed (**707 modules**); clean working tree and `git diff --check origin/main...HEAD` passed at `6edb3dc`.
- [x] GitHub Actions **#559** successfully completed both Python backend tests and Node frontend production build at the exact implementation head `6edb3dc6b5121b42abed6009a6c7c52923367393`.
- [x] Windows final evidence-only head `01473e9` fast-forwarded and checked: documentation-only commit (`docs/TRADEAGENT_ROADMAP.md`), `git diff --check origin/main...HEAD` passed and worktree empty; GitHub Actions **#560** completed successfully (Python backend and Node frontend) on exact `01473e93ede78f2fb59a00e950dc4fe7ec1f62b4`.
- [x] Final verified-status docs-only head `9b3d11e`: Windows clean branch/diff and exact-head CI **#561** (backend/frontend) passed; PR #131 squash-merged as `88a38d6b095e9ff7b939cf7d534f0cc4eef6a51b`. Operator locally fast-forwarded `main` to identical `origin/main` with empty worktree.
- [x] **Historical field study and review verified (no trading claim):** Alpaca IEX/raw SPY/QQQ D1 research report observed 2026-10-25, 500 completed bars per symbol, 350 development/150 OOS, with SHA-256 and methodology limitations recorded in [observed study report](research/alpaca-spy-qqq-baseline-2026-10-25.md). Operator locally passed focused **16/16**, complete backend regression and frontend **707-module** build at initial docs head `bae2362`. Three initial Markdown trailing-whitespace errors were fixed at `767dc04`; corrected `ddffd97` passed Windows diff/worktree and GitHub CI **#565** backend/frontend. **Final field-evidence head `fdc7ade792be72f639a00340f4407c0748cb61fa` passed Windows exact SHA, docs-only changed paths, `git diff --check`, and clean worktree, plus exact-head GitHub CI #566 (backend/frontend success)**. The report remains *unverified as profitable/executable strategy evidence*.
- [x] **Field-study documentation release gate:** Final roadmap-only head `24abb3b19d8fab60ced3bd511f883310fb63f35d` passed Windows docs diff, clean worktree and exact-head GitHub CI #567 (backend/frontend). PR #132 squash-merged to `main` as `74887065eb922099a9bc2c7f0d47db5a4fd38f27`; operator's Windows local `main` equals `origin/main` at this SHA and worktree clean. No strategies or broker orders approved.

**Initial assumptions/limitations:** fee 1 bps per side, slippage 1 bps per side and quoted spread 2 bps are **illustrative**, not provider-verified. The existing normalized percent-return/short-capable auditor is **not** a $500 fractional-share, borrow, split/dividend, order-fill or live-account simulation. Provider stock feed is recorded (default IEX, not consolidated SIP). No holdout-based tuning or strategy promotion.

**Research invocation only after local validation:** `python -m scripts.research_alpaca_strategy_baseline --bars 500 --output "$env:TEMP\alpaca-spy-qqq-baseline.json"` (requires configured Alpaca market-data access; performs read-only historical bars queries only).

---


### Option A — observed-session daily performance statistics (2026-10-25)

**Status:** ✅ Implementation verified at code/docs head `a7e2bc6c5c18c17dc736bd25868dd032f16bf3fd`: operator's Windows focused suite **25/25**, full backend regression and 707-module frontend production build passed; `git diff --check origin/main...HEAD` and worktree clean. Exact-head GitHub Actions **#569** backend/frontend both passed. **Final roadmap-status head `10aa119a376213f5dcdac26e69415a216851539b` also passed operator Windows exact-SHA and clean docs-only diff/tree checks and GitHub Actions #570 (both jobs green)**. Final release head `be1e13c2a05c9cab71e591a76f09187cf2f6bac3` passed operator Windows SHA/docs-only diff/worktree and exact-head GitHub CI #571 (backend/frontend). PR #134 squash-merged as `6e2965c3f1c0fc1e4adddcffa990f9a519800c9e` and operator fast-forwarded local `main` to identical `origin/main` with an empty worktree. Historical Alpaca IEX SPY/QQQ study surfaced repeated `FutureWarning` in `backend/services/studio_backtests.py::_daily_metrics` when pandas implicitly pads missing weekend/holiday equity dates before `pct_change()`.

**Smallest change:** In the shared `_daily_metrics` helper used by Strategy Studio and the trusted runtime auditor, **discard unobserved UTC calendar dates after daily resampling** and call `pct_change(fill_method=None)` explicitly. Keep the initial daily return against normalized starting equity 1.0, existing `sqrt(252)` annualization, and current JSON reporting keys untouched. No OHLC protective-exit model, portfolio accounting, broker API, signal algorithm, or execution paths changed.

- [x] Windows focused `backend/tests/test_backtest_realism.py` and `backend/tests/test_runtime_strategy_validation.py` **25/25 passed** at `a7e2bc6`, including Fri→Mon/holiday-gap, same-UTC-session intraday marks, missing/single-session and no-FutureWarning regression cases.
- [x] Windows full `python scripts/validate.py` **passed** backend regression and frontend TypeScript/Vite production build (**707 modules**); `git diff --check origin/main...HEAD` passed and worktree clean at `a7e2bc6`.
- [x] Exact implementation-head GitHub Actions CI **#569**, backend tests (Python 3.12) and frontend build (Node 22), completed successfully on `a7e2bc6c5c18c17dc736bd25868dd032f16bf3fd`.
- [x] **Final status-head verification:** Windows operator fast-forwarded to `10aa119a376213f5dcdac26e69415a216851539b`, confirmed exact local/remote SHA and that the commit changed only `docs/TRADEAGENT_ROADMAP.md`, with clean `git diff --check origin/main...HEAD` and worktree. Exact-head GitHub Actions **#570** completed successfully (backend/frontend). Final release head `be1e13c` passed Windows clean diff/worktree and GitHub CI #571; PR #134 merged as `6e2965c`; Windows local `main` was synchronized to identical `origin/main` with a clean tree.
- [x] **Item boundary:** The distinct OHLC intrabar SL/TP and gap-through fill-model audit was **not** bundled with the session-statistics fix. It is the next separate item below.

**Interpretation:** The 2026-10-25 baseline JSON is historical evidence of the *previous* score calculation. Its Sharpe/average-daily-return columns must be regenerated before relying on revised statistics; this PR does not re-run Alpaca bars, alter the held-out strategy decision or claim profitability.

---

### Option A — trusted runtime protective exits on observed OHLC bars (2026-10-25)

**Status:** ✅ Research-auditor implementation **locally verified** on Windows at code head `c6d7e1a8da6b6245b474d5cd0c2d58fb564a7d8c`: 28/28 focused runtime/Alpaca tests, complete backend regression, frontend TypeScript/Vite 707-module build, diff check and clean worktree. Exact-head GitHub Actions **#573 passed both backend and frontend**. Final documentation-only head `ae949bb79b52521eb0d63a1a140f759f4de27721` passed Windows exact-head verification/clean diff and GitHub CI **#574** (backend/frontend); PR #135 squash-merged as `ce3524e5b69f3e9a1de9df7ce75db4d5fe4617d6`, followed by the operator's clean synchronized local `main`. After PR #134 merged/synchronized, inspect the trusted StrategyV2 research auditor in `backend/services/runtime_strategy_validation.py`: the old protective-exit helper only checked price at the next open (under a non-zero pending signal) or at bar close, **missing intrabar high/low stop or target touches and open gaps under `no_trade`**, and sometimes filling stop gaps at an unattainable stop level.

**Smallest scoped research fix:** Check **standing protection at every observed bar open**, before next-open signal processing, even under `no_trade`; fill an adverse gap through stop at the **observed open**, favorable gap through target **at the target price**, and suppress ambiguous same-open re-entry. After eligible next-open signal execution, check the bar's **OHLC range**, with conservative **stop-first** precedence if both levels were touched intrabar and their chronological order is unknown. Costs and portfolio accounting remain unchanged. Record explicit protective fill assumptions in the result payload; intrabar exit times are only estimated at candle completion.

- [x] Operator Windows `python -m pytest backend/tests/test_runtime_strategy_validation.py backend/tests/test_alpaca_research_baseline.py -q` passed **28/28**, covering long/short intrabar stop/target, stop-first ambiguity, adverse stop gaps, favorable target gaps, `no_trade` protection and no same-bar duplicate re-entry on `c6d7e1a`.
- [x] Operator Windows full `python scripts/validate.py` **passed** backend regression and frontend TypeScript/Vite production build (**707 modules**); exact branch SHA `c6d7e1a8da6b6245b474d5cd0c2d58fb564a7d8c`, `git diff --check origin/main...HEAD` and clean worktree verified.
- [x] GitHub Actions **#573** on exact code/docs head `c6d7e1a8da6b6245b474d5cd0c2d58fb564a7d8c` completed **success**, backend Python 3.12 tests and frontend Node 22 production build.
- [x] **Final release gate:** Windows verified documentation-only head `ae949bb79b52521eb0d63a1a140f759f4de27721`, branch/origin equality, `git diff --check` and clean worktree. Exact-head CI **#574** passed backend/frontend; PR #135 merged as `ce3524e5b69f3e9a1de9df7ce75db4d5fe4617d6`, and operator's Windows local `main` fast-forwarded to identical origin commit with empty worktree.
- [x] **Separate follow-on boundary:** OHLC price-bar integrity was not included in PR #135; it is now the next isolated research-validity item below. Synthetic intrabar timestamps, broker-specific fills, spread/slippage calibration and rerunning Alpaca SPY/QQQ remain **deferred**. No automatic Paper B1–B5, crypto or Live enablement.

**Limits:** This is deliberately a **historical research-accounting** change in the trusted runtime auditor, not a change to live broker stop placement or Strategy Studio generated-code backtests. OHLC does not reveal intrabar event order, gaps can have worse real fills than an observed open, and conservative stop-first does not prove execution realism. Previously recorded 2026-10-25 study statistics do not reflect this new model.

---

### Option A — historical OHLC data-integrity gate for research (2026-10-26)

**Status:** ✅ Implementation verified on operator Windows at exact code/docs head `bcf8aeb5b7a2bfb93481af9b9ff02dd9010259f5`: focused **49/49**, full backend regression and frontend production build (**707 modules**), clean diff and working tree. Exact-head GitHub Actions **#576** passed both Python backend and Node frontend. **Final evidence head `8d424836120b125393aac2dc7d6ca2dcef47694d` passed operator Windows exact-SHA/docs-only diff/clean tree and GitHub CI #577 backend/frontend; PR #136 was squash-merged as `9384ab1567ea105008f0848d067a8a2afc698015`, with operator's Windows local `main == origin/main` and an empty worktree.** PR #135's historical protection now uses observed OHLC extremes; malformed historical candles can falsely trigger or suppress stops/targets. The shared research preparation function (`backend/services/studio_backtests.py::_prepare_market_frame`) checked numeric/positive OHLC values and timestamp ordering, but **not** whether highs contain both open/close and lows stay below them. This item proceeds only after the verified PR #135 merge and clean operator `main` sync.

**Smallest change:** Reuse `backend.services.market_bar_validation.assess_market_bar_snapshot` (already used for live market-data integrity) on **every** observed research bar, with `check_extreme_range=False` to preserve legitimately volatile historical observations. Reject malformed high/low ordering or open/close outside range with an HTTP 400 identifying the offending zero-based bar position **before** Strategy Studio or trusted runtime auditor computes signals/fills; never silently repair synthetic extremes.

- [x] Operator Windows focused `backend/tests/test_backtest_realism.py`, `backend/tests/test_runtime_strategy_validation.py` and `backend/tests/test_alpaca_research_baseline.py` **49/49 passed** at `bcf8aeb5`, covering malformed first/middle/last historical candles, rejection before strategy evaluation and valid wide-range bars.
- [x] Operator Windows `python scripts/validate.py` **passed** complete backend regression and frontend TypeScript/Vite production build (**707 modules**). Confirmed exact branch SHA `bcf8aeb5b7a2bfb93481af9b9ff02dd9010259f5`, `git diff --check origin/main...HEAD` and clean worktree.
- [x] Exact implementation-head GitHub Actions **#576** on `bcf8aeb5b7a2bfb93481af9b9ff02dd9010259f5` completed **success**, both backend Python 3.12 tests and frontend Node 22 production build.
- [x] **Final release gate:** Operator Windows verified final docs-only head `8d424836120b125393aac2dc7d6ca2dcef47694d`, exact local/remote equality, single-file roadmap diff and clean worktree. Exact-head GitHub CI **#577** passed backend/frontend; PR #136 merged as `9384ab1567ea105008f0848d067a8a2afc698015`, and operator's local `main` fast-forwarded to identical `origin/main` with empty worktree.
- [x] **Next-item boundary:** Historical research timestamp overlap checks were not bundled with the OHLC price-integrity fix; they are the next distinct, narrow item below. Broker-specific fills, slippage/spread assumptions, and read-only Alpaca SPY/QQQ rerun remain deferred. No autonomous order permission changes.

**Limits:** This is input validation for offline research, not a claim that Alpaca/cTrader bars are comprehensive or provider-verified; no trading execution, API, signal strategy or profitability approval is changed. The existing 2026-10-25 study predates this check.

---

### Option A — reject overlapping intraday historical bar timestamps (2026-10-26)

**Status:** ✅ Released and operator-clean-synchronized. Windows focused **58/58**, NumPy-specific warning check, full backend/frontend **707 modules** and exact implementation CI **#584** on `2d6d24a` passed. Final evidence-only head `c7ab4c21211081ba7bdcf0dac00686bcb470c365` was verified on Windows and exact-head CI **#586** (backend/frontend) passed; PR #137 merged as `a573cea3c81f143a99a66555e5beeef17dad60dc`, and operator local `main` matched `origin/main` with clean worktree. PR #136's OHLC consistency gate passed Windows tests and GitHub CI and was merged and cleanly synchronized before starting this item. The shared `studio_backtests._prepare_market_frame` normalized and sorted timestamped historical bars and rejected exact duplicates, but **allowed two different M5/H1 bar starts to be closer than one candle duration**, creating overlapping observed candles. This undermines the completed-bar / next-open timing premise of Strategy Studio and trusted runtime backtests.

**Smallest scoped change:** Check strictly positive UTC start intervals against the **declared timeframe width** for M1, M5, M15, M30 and H1. Reject any two sequential starts less than one bar apart with HTTP 400 and their sorted positional indexes **before strategy signals or protective-exit research**. Preserve allowed longer weekend/holiday/missing-bar gaps; never forward-fill or invent observations. **Do not impose this guard on H4/D1:** market sessions, time zones and DST can shift these bar starts and require separate exchange-calendared evidence before stricter rules.

- [x] Operator Windows focused 58/58 tests passed on `2d6d24a` with the new NumPy timedelta deprecation treated as an error. Covers all five intraday intervals, pre-analysis rejection, legitimate gaps and H4/D1 exemptions. The separate third-party Protobuf deprecation remains outside this PR.
- [x] Operator Windows full `python scripts/validate.py` passed backend regression and frontend 707-module build on `2d6d24a`; local/tracking SHA matched; `git diff --check origin/main...HEAD` and worktree clean.
- [x] Exact implementation-head GitHub Actions #584 at `2d6d24ab62ddfb19d6427d9f2261f83c43383e15` passed backend Python 3.12 and frontend Node 22.
- [x] Final evidence-only docs head `c7ab4c21211081ba7bdcf0dac00686bcb470c365` passed Windows exact-SHA, docs-only diff and clean-worktree checks; GitHub CI **#586** passed backend/frontend; PR #137 merged at `a573cea3c81f143a99a66555e5beeef17dad60dc`; operator local `main` fast-forwarded to same remote SHA and worktree clean.
- [x] Separate research scope identified below: Alpaca **D1 New York daily-bar session-start labels** are the next focused item, without touching H4 calendars, exact intrabar exit time, broker execution or future read-only SPY/QQQ rerun.

**Scope:** Historical offline research input validation only. No mutation of cTrader/Alpaca broker order paths, StrategyV2 signal algorithms, risk permissions, price bars or prior research reports. This guard does not establish the source-feed trading calendar, precise intrabar fill time or profitability.

---

### Option A — Alpaca D1 New York session-label integrity (2026-10-26)

**Status:** ✅ Released and operator-main-synchronized. Windows implementation focused **61/61**, full backend regression and **707-module** frontend build passed at `46dfb9d`. Final docs-only head `7607dac958df49d391ee79d3be16344c1f421cb7` passed operator Windows and exact-head GitHub Actions **#590** (Python/Node green). PR #138 squash-merged as `cca795d75ddb4ac1c9cf2feb01330d8770e4ce1e`; operator's local `main == origin/main`, worktree clean. The previous PR #137 historical intraday timestamp guard was merged and the operator's Windows local `main` was synchronized cleanly at `a573cea3c81f143a99a66555e5beeef17dad60dc`. This separate item follows the roadmap's remaining *D1/H4 exchange calendars and provider timestamp semantics* boundary, starting with **only the existing read-only Alpaca SPY/QQQ D1 baseline** in `scripts/research_alpaca_strategy_baseline.py`.

**Observed issue:** The existing shared research frame validator checks timestamp ordering and intraday overlaps, but intentionally exempts D1/H4. The Alpaca baseline accepted **daily bars labeled at arbitrary UTC hours or on weekends** even though Alpaca historical US-stock daily aggregates are labeled by the **New York local trading date**, at **00:00 America/New_York** (04:00 or 05:00 UTC depending on DST). Such mislabeled bars can corrupt chronological split, eligibility and elapsed hold-time interpretation. No blanket 24-hour UTC separation is valid across daylight-saving changes.

**Smallest research fix:** On D1 SPY/QQQ bars **retained after the existing conservative current-UTC-day exclusion**, require each returned bar start to convert to **local midnight America/New_York on a weekday**. Reject weekend or non-midnight session labels before calling the trusted runtime auditor, without rewriting timestamps, inventing calendar sessions or placing trades. Preserve legitimate 04:00/05:00 UTC alternation across DST. Record the label convention and explicitly report that **NYSE exchange holidays, early closes, real daily close time, broker fills and corporate-action adjustments remain unvalidated**. Existing date cutoff remains conservative; do not promote partial daily bars.

- [x] Operator Windows focused `backend/tests/test_alpaca_research_baseline.py`, `backend/tests/test_backtest_realism.py`, `backend/tests/test_runtime_strategy_validation.py` passed **61/61** on `46dfb9d`, covering New York label DST, weekend, UTC-offset and pre-audit rejection.
- [x] Operator Windows full `python scripts/validate.py` passed backend regression and frontend TypeScript/Vite production build (**707 modules**); local `HEAD == origin/fix/alpaca-d1-ny-session-stamps == 46dfb9dfb0b6995feacfb17be82d35af04e3e660`, `git diff --check origin/main...HEAD` passed and worktree clean.
- [x] Exact implementation-head GitHub Actions **#588** on `46dfb9dfb0b6995feacfb17be82d35af04e3e660` completed **success**, backend Python 3.12 and frontend Node 22 both green.
- [x] Final documentation-only head `7607dac958df49d391ee79d3be16344c1f421cb7` Windows SHA/changed-path/diff/worktree verified and GitHub Actions **#590** backend/frontend passed; PR #138 merged `cca795d75ddb4ac1c9cf2feb01330d8770e4ce1e`; operator local `main` fast-forwarded to matching `origin/main` cleanly.
- [x] Exchange trading-day / holiday calendar and early-close truth scoped as the **next isolated read-only item** below. H4 provider timestamps, actual daily event-time assumptions, broker fills/slippage and read-only Alpaca SPY/QQQ experiment rerun remain later work.

**Scope:** No live/Paper order placement, no strategy modifications, no calendar API/remote provider requests beyond existing read-only historical bars, no automatic strategy approval. The D1 label validation is **not** a full NYSE calendar validation.

---

### Option A — Alpaca D1 read-only exchange-session calendar cross-check (2026-10-27)

**Status:** ✅ Released and operator-main-synchronized. Implementation SHA `b49be6e079434c3080690b8e77f0e67632ec27d9` passed Windows **73/73** focused, full backend regression, **707-module** frontend build and GitHub CI **#594**. Final docs-only head `0c8218e447b3901ae8da03a51b49333787323701` passed Windows exact-SHA/docs-only diff/worktree and CI **#595**. PR #139 squash-merged as `a2efd26e47608b1aa503e7a524e94f3ec750e2fc` and operator Windows local `main` matched `origin/main` cleanly. PR #138 NY-local D1 session labels was merged as `cca795d75ddb4ac1c9cf2feb01330d8770e4ce1e` and the operator confirmed clean, matching Windows local `main` / `origin/main`. The previous step validated only local-midnight and weekdays; a **weekday market holiday can still pass** without independent exchange-calendar evidence.

**Smallest scoped fix:** For the read-only Alpaca SPY/QQQ D1 baseline only, request Alpaca's **Paper Trading API** `GET /v2/calendar` bounded by first/last observed `America/New_York` daily-bar dates. This endpoint reports actual exchange **trading dates** (missing holiday closures) and regular/early `open` / `close` hours. Validate the response shape, in-range unique dates and clock ordering; **reject any observed bar dated outside the returned exchange sessions before auditor evaluation**, rather than silently dropping or relabeling it. Record per-symbol observed-session count, early-close observations and unobserved exchange sessions as data provenance; do not invent missing candles or claim IEX/SIP completeness. Fail closed if the calendar API is unavailable or malformed. Use existing scoped Alpaca credential retrieval and **GET only** via the Paper API host; do not import order paths, add persistence or issue any account/order/position requests.

- [x] Operator Windows **73/73** focused tests passed on `b49be6e` across `backend/tests/test_alpaca_market_data.py`, `backend/tests/test_alpaca_research_baseline.py`, `backend/tests/test_backtest_realism.py` and `backend/tests/test_runtime_strategy_validation.py`: mocked GET-only calendar, exchange-holiday rejection, early-close metadata, no fabricated bars.
- [x] Operator Windows full `python scripts/validate.py` passed backend tests and TypeScript/Vite frontend **707-module** production build. Exact local/tracked branch SHA `b49be6e079434c3080690b8e77f0e67632ec27d9`, clean `git diff --check origin/main...HEAD`, and clean worktree were verified. A redundant second `git switch --track -c` failed because the local branch already existed; it did **not** invalidate the first successful run or either set of tests.
- [x] Exact implementation-head GitHub Actions **#594** at `b49be6e079434c3080690b8e77f0e67632ec27d9` completed **success** (backend Python 3.12 and frontend Node 22).
- [x] Final documentation-only head `0c8218e447b3901ae8da03a51b49333787323701` passed Windows exact SHA, docs-only changed path, diff and clean worktree, plus GitHub CI **#595** backend/frontend. PR #139 merged `a2efd26e47608b1aa503e7a524e94f3ec750e2fc`; operator `main == origin/main`, worktree clean.
- [x] Separate follow-on **missing expected exchange-session gate** scoped below; H4 provider stamps, precise intrabar event/exit-time, broker-specific fills/slippage and read-only SPY/QQQ rerun remain separate.

**Limits:** Alpaca calendar evidence is authoritative for the API response at research time, but it does **not** establish data-feed completeness, real execution prices, end-of-day bar timestamps or true strategy profitability. No broker order routing, cTrader behavior, autonomous Paper/crypto/Live trading, strategy selection or risk permissions changed. The API documents core session early-close times but they are **reported, not used as fills**.

**Reference:** Alpaca documented trading calendar `GET https://paper-api.alpaca.markets/v2/calendar`, bounded `start/end` with `date_type=TRADING` and per-day `date/open/close` (including early closes).

---

### Option A — reject missing scheduled D1 trading sessions before Alpaca research (2026-10-28)

**Status:** ✅ Released and clean operator-main synchronized. Implementation SHA `20c876dce612efe4242b5255b0bb79e2cc945a37` passed operator Windows **76/76** focused, full backend regression/707-module frontend, clean diff/worktree and exact-head GitHub CI **#597**. Final docs-only head `a30557336d84c270c06a724daf7308da39b0183a` passed Windows SHA/docs-only changed-file/diff/worktree verification and GitHub CI **#598** (Python backend and Node frontend). PR #140 squash-merged as `d0b53a905aa358517b516a74a99882324e0e2650`; operator Windows local `main` equals `origin/main` at this SHA, clean. PR #139's exchange-calendar observed-bar validation was merged as `a2efd26e47608b1aa503e7a524e94f3ec750e2fc`, and the operator confirmed a clean synchronized Windows `main`. PR #139 deliberately reported **unobserved expected exchange trading days** without synthetic prices. A missing scheduled weekday bar could still enter strategy scoring, so this next separate item closes that research-integrity gap.

**Smallest research-only fix:** Reuse the previously fetched bounded Alpaca Paper `GET /v2/calendar` response for the observed `America/New_York` D1 date range. After verifying that **all observed bars are on calendar trading dates**, reject any **in-range scheduled trading date with no observed SPY/QQQ candle** before StrategyV2 auditing. Report symbol, missing count and at most three sorted ISO dates (plus ellipsis if needed); never invent/forward-fill candles, silently repair a series, or write a JSON report on CLI failure. Holidays, early closes and DST produce **no false missing dates** because the existing exchange calendar is the expected-date source. Only the period **bounded by first and last observed D1 bar** is checked; there is no claim about periods outside these bounds. A success documents that trading-session coverage was checked, **not** that IEX/SIP price provenance, corporate actions, true fills or profits are independently verified.

- [x] Operator Windows focused **76/76** passed on implementation head `20c876d` across `backend/tests/test_alpaca_research_baseline.py`, `backend/tests/test_alpaca_market_data.py`, `backend/tests/test_backtest_realism.py`, and `backend/tests/test_runtime_strategy_validation.py`, including one/four missing exchange dates, bounded diagnostics, early-close success, pre-audit rejection, no synthetic candles or failed-run JSON.
- [x] Operator Windows full `python scripts/validate.py` passed backend regression and TypeScript/Vite frontend (**707 modules**); exact SHA `20c876dce612efe4242b5255b0bb79e2cc945a37` matched the GitHub tracking feature branch; `git diff --check origin/main...HEAD` and worktree clean. A pasted PowerShell `else` token initially failed to switch branches and accidentally advanced local `main`; the operator then repaired it safely, confirming local `main == origin/main` at `a2efd26` and checked-out feature branch == remote `20c876d`, with clean diff/worktree. No regression rerun was needed after the no-code branch repair.
- [x] Exact implementation-head GitHub Actions **#597** at `20c876dce612efe4242b5255b0bb79e2cc945a37` completed **success** (backend Python 3.12 and frontend Node 22).
- [x] Final docs-only head `a30557336d84c270c06a724daf7308da39b0183a` operator Windows exact SHA, only-roadmap changes, diff and clean worktree passed; GitHub Actions **#598** backend/frontend succeeded; PR #140 squash-merged as `d0b53a905aa358517b516a74a99882324e0e2650`, and operator Windows local `main == origin/main`, clean.
- [x] Identify **count-level requested/returned/retained D1 sample-depth provenance** as the next small independent work item below. Genuine external market-data completeness evidence, H4 provider timestamps, intrabar event-time, broker fills/slippage and read-only SPY/QQQ rerun remain later separate tasks; no strategy promotion.

**Scope:** Research-only SPY/QQQ historical D1 data integrity. No additional API calls, broker orders, account actions, engine configuration, live/Paper order rights or automatic trading. Exchange calendar coverage is **not** strategy profitability evidence.

---

### Option A — Alpaca D1 requested-vs-retained sample-depth provenance (2026-11-01)

**Status:** ✅ Released and clean operator-main synchronized. On code head `ff7bf1e52f3a1106436b9959e62db5b3278c31db`, Windows **77/77** focused tests, full backend regression, frontend **707-module** build, clean branch/diff/worktree and exact GitHub CI **#600** passed. Final documentation-only head `84b72b7639b60d9c78841f9d24d526f95437e0b1` passed Windows SHA/changed-path/diff/worktree verification and exact GitHub CI **#601** (backend/frontend). PR #141 squash-merged as `defb14e4f16f3f53d098672814229b13cd78334d`; operator Windows clean-fast-forwarded `main == origin/main` to this SHA. PR #140 missing-calendar-session fail-closed validation was merged as `d0b53a905aa358517b516a74a99882324e0e2650` after Windows focused **76/76**, full backend/frontend build, implementation CI #597 and final docs-only CI #598; operator Windows clean-synchronized `main` to that SHA. The read-only SPY/QQQ report currently prints `requested_bars_per_symbol` (e.g. 500) without making separately visible how many D1 bars the provider actually returned and how many remained after conservative removal of potentially incomplete current-UTC-day bars. A requested 500 with only 260 retained can still pass the pre-existing **minimum 250** guard; readers must **not** mistake the requested sample length for observed history.

**Smallest scoped fix:** For each already authorized, read-only SPY/QQQ Alpaca `get_bars` call, record **requested**, **provider-returned**, **retained completed** and **conservatively excluded current-UTC-day** bar counts. Separately disclose provider request shortfall and retained-sample shortfall and whether the requested completed count was met. All accounting must use the **same returned source frame** and existing filtering rules; no extra provider requests, data fabrication, calendar changes, altered minimum sample gate, strategy scoring/selection modifications, broker/account writes or trade commands. Explicitly mark that even full numeric sample depth **does not independently verify IEX/SIP feed completeness, corporate-action treatment, timestamp authenticity, fills or a profitable strategy**.

- [x] Operator Windows **77/77** focused tests passed at `ff7bf1e52f3a1106436b9959e62db5b3278c31db` across `backend/tests/test_alpaca_research_baseline.py`, `backend/tests/test_alpaca_market_data.py`, `backend/tests/test_backtest_realism.py` and `backend/tests/test_runtime_strategy_validation.py`: provider/retained shortfall, fulfilled request count, and conservative current UTC day exclusion.
- [x] Operator Windows full `python scripts/validate.py` passed backend regression and frontend TypeScript/Vite **707-module** production build at `ff7bf1e`; local `HEAD == origin/research/alpaca-d1-sample-depth-provenance`, `git diff --check origin/main...HEAD` passed, and worktree clean. Local `main` and `origin/main` confirmed at prior merged PR #140 SHA `d0b53a905aa358517b516a74a99882324e0e2650`.
- [x] Exact implementation-head GitHub Actions **#600** at `ff7bf1e52f3a1106436b9959e62db5b3278c31db` completed **success** (backend Python 3.12 and frontend Node 22).
- [x] Final docs-only head `84b72b7639b60d9c78841f9d24d526f95437e0b1` passed Windows exact SHA, only-roadmap diff, clean PR diff/worktree and GitHub CI **#601** backend/frontend; PR #141 merged as `defb14e4f16f3f53d098672814229b13cd78334d`, operator local `main == origin/main` clean.
- [x] Next distinct item is **a manually initiated, read-only SPY/QQQ D1 research revalidation** on the now-merged research-integrity gates (protocol below); any independently verified external feed/source completeness, H4 bar-start semantics, intrabar event timing and broker execution/cost realism remain separate. No automatic trading or strategy promotion.

**Limit:** Counts are **provider/processing provenance**, not an exchange-signed audit. Numeric sample completeness is not proof of adjusted or actionable historical market data. A count shortfall remains visible without inventing a new cutoff policy in this item.

---

### Option A — supervised read-only SPY/QQQ D1 field revalidation (2026-11-01)

**Status:** ✅ **Read-only study verification released, PR #142 merged and operator local `main` synchronized cleanly.** On exact PR head `33165685fc7af0d8ef2d9d00dbf7aff0389390f0` the Windows focused **77/77**, full backend regression and **707-module** frontend build passed; GitHub CI **#603** backend/frontend completed success. The operator's read-only SPY/QQQ study returned exit code 0, SHA-256 verified JSON and no Git changes or order requests. Full report was independently parsed and its six strategy rows reviewed in `docs/research/alpaca-spy-qqq-d1-revalidation-protocol.md`; **no strategy approved**. The original historical field report from 2026-10-25 predates separately merged corrections to daily-return statistics (#134), protective OHLC fill logic (#135), candle validity (#136), intraday timestamp overlaps (#137), Alpaca New York D1 labels (#138), dated exchange sessions (#139), missing expected daily sessions (#140), and historical sample-depth transparency (#141). PR #141 merged as `defb14e4f16f3f53d098672814229b13cd78334d` and the operator confirmed a clean synchronized Windows `main`. That read-only field observation is complete, checksum-matched and reviewed; the subsequent separate issue is the modeled breakout stop-exit chronology trace below, not another unverified feed or trading change.

**Single item:** Prepare a bounded, reviewable and **GET-only** field rerun protocol at [`docs/research/alpaca-spy-qqq-d1-revalidation-protocol.md`](research/alpaca-spy-qqq-d1-revalidation-protocol.md). Invoke the **unchanged** `python -m scripts.research_alpaca_strategy_baseline --bars 500 --output <outside-repository file>` on an operator-controlled Windows environment only after clean branch/diff and relevant test validation. Disclose the UTC observation time, exact code SHA, report SHA-256, SPY/QQQ D1 sample counts/calendar-check provenance, costs and the six strategy research rows; **do not claim the old holdout remains independent, compare outcomes as causal improvements, promote a winner, or call order/account/position mutation tools**. A missing-session/credential/provider failure is an acceptable **fail-closed diagnostic outcome** and must be reviewed without bypassing guards or inventing bars. The original 2026-10-25 report remains immutable historical evidence.

- [x] Windows exact branch `33165685fc7af0d8ef2d9d00dbf7aff0389390f0` matched tracked GitHub feature SHA; diff only two intended research/roadmap docs, `git diff --check origin/main...HEAD` passed, worktree clean; **77/77** focused Alpaca/research/runtime tests and full `python scripts/validate.py` backend regression/707-module frontend build passed.
- [x] Operator's **2026-11-01 read-only field attempt** at UTC `2026-11-01T17:28:11.364126+00:00` returned **exit code 0**, `research_only=true` semantics, **0 broker order requests**, and an outside-repository 96,138-byte JSON with verified SHA-256 `5D722D667F9AAB412DBB1D6E5F0B261E0B8C01BBFB868ACC161F37A5BF9C67E7`. SPY/QQQ each: 500 requested/returned/retained D1 candles, 0 missing scheduled exchange days in observed range, 5 early-close observations, 0 shortfall. **Six model-output strategy rows have been reviewed**, including large old/new diagnostic divergence. No IEX/SIP feed completeness, adjusted-price/real fill validation or profitable edge claimed. See research protocol's observed-result section.
- [x] GitHub Actions **#603** exact original PR head `33165685fc7af0d8ef2d9d00dbf7aff0389390f0` passed Python backend and Node frontend. Operator's uploaded JSON parsed and SHA-256 checked; research interpretation and limitations recorded in this section and separate study protocol. **Five of six full-window net returns were negative**, the only positive full result was QQQ RSI reversal (+6.941%) with negative reused OOS (-6.5688%), and OOS breakout positive SPY/QQQ (+5.6937%/+10.1691%) occurred on 9/11 trades and with 0 target exits; no winner promoted.
- [x] Final documentation-only SHA `67d638e59c7d886108a4e4b4e0f12626c12ced39` Windows exact-SHA, changed-path, clean PR diff/worktree verification and GitHub CI **#605** Python backend/Node frontend passed. PR #142 squash-merged at `b7056ddb8db4c8d015a73453e10105eb38103fd0`. Operator Windows local `main == origin/main` at that SHA, clean worktree; exit status `## main...origin/main`.
- [x] Next isolated research question is the **opt-in OOS breakout modeled stop/target-update and exit trace**, scoped below. Independent feed coverage, corporate actions, H4 timestamps, intrabar event-time truth, broker fill/cost realism and strategy promotion remain **later separate work**; no autonomous Paper/crypto/Live activation.

**Scope:** GET-only market data and paper exchange calendar from existing scripts, local output only. This item neither changes production code nor authorizes trading, and its report by itself cannot establish profitability or live fill/borrow realism.

---

### Option A — breakout OOS simulated stop-update and exit-trace provenance (2026-11-01)

**Status:** ✅ **Released.** PR #143 passed operator Windows focused/full and CI #609; final documentation SHA `47daa5e59f4d741d51940f02d2dd899e109658df` passed operator Windows and CI #610; squash-merged as `03d48a0d0d11a34fc1ae14572588cbfb27deb974` and operator local `main` synchronized cleanly. PR #142's 2026-11-01 read-only study is now merged as `b7056ddb8db4c8d015a73453e10105eb38103fd0`, and operator Windows `main == origin/main` at that SHA with clean worktree. The saved IEX raw D1 report (500 bars per SPY/QQQ) showed **positive reused OOS modeled returns** for breakout (SPY +5.6937% on 9 trades; QQQ +10.1691% on 11 trades), although **every one of those OOS exits was labeled `stop_loss`**, with no `take_profit` exits. Aggregate statistics cannot explain whether modeled profitable stop exits came from same-direction strategy protection updates; they do not prove exchange fills.

**One small research-integrity change:** Preserve the trusted runtime's present decision/fill arithmetic and all aggregate metrics. Add an **opt-in, default-off** `_runtime_accounting(include_trade_trace=True)` diagnostic for an OOS slice, propagated by `_audit_on_frame(include_holdout_trade_trace=True)` and invoked only for the **SPY/QQQ breakout OOS** part of the existing manually run, read-only Alpaca report. Record one row per **modeled trade**: entry/exit bar and assumed time, direction, entry/exit modeled price, original/current stop and target, ordered same-direction stop/target update events applied at next opens, exit classification, modeled fill phase, marked-at-window-end status and net modeled trade return. Distinguish prior-position gap-open stop priority (before any same-bar signal/update), same-bar OHLC intrabar modeled exits, and non-executed final marks. The trace **is not** an independent broker fill/time/adjustment audit and must never be described as realized P&L. Keep ordinary Studio/runtime audit output unchanged unless opted in.

- [x] Operator Windows focused `backend/tests/test_runtime_strategy_validation.py`, `backend/tests/test_alpaca_research_baseline.py`, `backend/tests/test_backtest_realism.py` and `backend/tests/test_alpaca_market_data.py`: **80/80 passed** at `0ed163d7f26cb2cf305199365157ede0801d029d`, covering deterministic profitable **stop-loss** after a same-direction next-open stop update, adverse open-gap stopping **before** update/re-entry, optional trace off by default, breakout-only research opt-in and existing no-order/test stability.
- [x] Operator Windows full `python scripts/validate.py` **passed** complete backend regression and frontend TypeScript/Vite build (**707 modules**) at exact local/tracked feature SHA `0ed163d7f26cb2cf305199365157ede0801d029d`; `git diff --check origin/main...HEAD` passed and worktree remained clean. Exact code-head GitHub Actions **#609** succeeded for Python 3.12 backend tests and Node 22 frontend production build. No trading or provider field rerun was needed for deterministic trace arithmetic.
- [x] Final documentation-only head `47daa5e59f4d741d51940f02d2dd899e109658df` passed operator Windows exact SHA/diff/worktree and GitHub CI #610 (Python and Node). PR #143 squash-merged as `03d48a0d0d11a34fc1ae14572588cbfb27deb974`; operator local `main == origin/main` clean. Next work redirected to real application acceptance.
- [ ] **Later separate item** only: manually rerun read-only SPY/QQQ field research with new trace, review all 9+11 OOS simulated exits against their update chronology and checksum, and decide whether any code fault merits its **own PR**. Independent IEX/SIP feed accuracy, corporate actions, H4 bar time, true intrabar order and broker-specific borrowing/fill/costs remain separately unverified; **no strategy promotion**.

**Scope:** Opt-in modeled research diagnostics only. No change to trading rules, P&L calculations, engine execution, endpoint permissions, account state, provider requests, autonomous paper/crypto/live trading, or strategy selection. The OOS window is already observed/consumed and **not a fresh holdout**.

---

### Deferred cross-project track — private ChatGPT trading assistant migration (planning only, 2026-10-25)

> **Superseded planning note (2026-11-17):** The original old-SMC-assistant-first interpretation below is retained only as the 2026-10-25 historical record. The operator has explicitly clarified that the **private ChatGPT plugin must work as an interface to TradeAgent / GenAI-MultiAgent-TradingSystem itself**, not a standalone SMC service. Use the current operative section **21** and updated issue #133 for sequencing. Do not implement the superseded milestones as current work.

**Status:** 📋 **Deferred, not started.** [GitHub issue #133](https://github.com/maghdam/GenAI-MultiAgent-TradingSystem/issues/133) records the corrected user-approved architecture and future acceptance gates. **TradeAgent draft PR #127 stays on hold, unmerged.** This work is **not** the current TradeAgent roadmap item.

**Authoritative clarified decision:** The user supplied the full relevant ChatGPT-plugin planning discussion as an attached project-chat transcript. **First preserve and migrate the existing “SMC Swing Trading CTrader New version” Custom GPT to a PRIVATE plugin, working primarily in the existing `maghdam/chatgpt-trading-strategy-assistant` repository and its cTrader/SMC Render backend.** Keep `maghdam/GenAI-MultiAgent-TradingSystem` as a separate platform; its APIs are **optional later** extensions, *not* a dependency for the initial GPT migration. An optional public, account-free **research-only** edition comes last. The prior roadmap wording incorrectly made the TradeAgent MCP bridge the first required plugin dependency; this entry corrects that interpretation.

**Future plugin-specific sequential milestones (distinct PRs in the owning repository after current TradeAgent tasks):**
- **Plugin 1 — Existing GPT migration (old repository + ChatGPT UI):** Back up published GPT instructions, knowledge and Actions; verify the live configuration and migrate to a private plugin; disable/de-scope legacy `/place-order` and all mutating Actions in the initial research-only experience.
- **Plugin 2 — Existing Render/cTrader backend:** Add an authenticated, TLS-protected, server-authorized **read-only** MCP interface for SMC `/analyze`, candles, data provenance and freshness. Research tools only; no open reverse proxy/tunnel, credential exposure, order execution or automatic startup.
- **Plugin 3 — Private daily market research:** Macro/economic news, TradingView-supported chart context, SMC multi-timeframe analysis, EMA context, session rules, and explicit **NO TRADE** / discipline constraints (preapproved sizing, no duplicates, SL/TP proposed before hypothetical entries, no widened stops or recovery trades).
- **Plugin 4 — Strategy research & plugin interfaces (old repository):** Add EMA 9/20/50/200, pullbacks and other experimentally validated methods while preserving SMC; synchronize machine-readable schema, backend and GPT instructions; distinguish analysis from orders.
- **Plugin 5 — Alpaca ChatGPT Paper connector:** Test the **separate** Alpaca plugin for read-only US-stock/ETF research alongside cTrader for forex/gold/indices. No shared credentials/state assumptions or trading authorization.
- **Plugin 6 — Optional future TradeAgent connection:** Only if needed, add narrowly scoped, separately validated private read-only backtesting/Strategy Studio analytics with strong cross-service authentication. **Draft PR #127** is a TradeAgent-local cTrader-candles MCP PoC, **not** the first migration step; revisit or close it *at this milestone*, not now.
- **Plugin 7 — Optional public light edition:** Publish only after private-pilot validation, feed licensing, data privacy/security review and current ChatGPT plugin/app publication-policy review; **no accounts, personal journal, order/close/cancel tools or unattended execution.**

**Safety/governance:** The two repos remain independent with separately tested PR/CI and clean local `main` sync. The connected ChatGPT Alpaca Paper plugin and TradeAgent Alpaca credentials are different systems; no automatic Paper B1–B5, crypto, Live or personal-account mutation is authorized. Issue #133 tracks the plugin effort; the **active** TradeAgent work is product-first Strategy Studio acceptance; SPY/QQQ stop trace was released with PR #143 and its optional read-only field rerun remains deferred. The earlier `pct_change(fill_method=None)` / observed-session metric fix was already verified and merged in PR #134.

---

## 15. Next item — product-first acceptance and broker-tracker truth

**User-approved direction (2026-11-02):** Prioritize a usable, stable TradeAgent application over additional standalone SPY/QQQ strategy experiments. Run the actual Trade, Build & Test, and System workspaces; fix only confirmed workflow blockers, one scoped PR at a time. Preserve already-verified functionality and all trading/broker safety gates. Do not activate autonomous Alpaca Paper/crypto/Live or generated-strategy execution without their outstanding acceptance/authorization.

**Verified baseline:** PR #143 merged to `main` at `03d48a0d0d11a34fc1ae14572588cbfb27deb974`; operator Windows `main == origin/main`, clean. Exact documentation-head GitHub CI #610 passed Python/Node.

**First concrete product issue — released in PR #144 (`d304f544b678222601df0b475d08410d5c6ebb25`), operator main clean:** During the 2026-11-02 application smoke test, FastAPI and Vite both returned HTTP 200; selected cTrader Demo was connected, authorized, verified and execution-ready with 6466 symbols. Engine was intentionally disabled, cTrader auto-trade off and kill switch on (readiness 7/9 reflects those two intentional gates). The System workspace was eventually connected; its initial disconnected/0-of-0 screenshot was during loading. In the Trade workspace local tracker #177 for XAUUSD, cTrader broker position #58437535, remained flagged `open` with no broker Entry/SL/TP, `broker_sync_status=id_not_found`, and broker `GET /api/positions` showed no matching XAUUSD broker position. System nevertheless reported 0 active incidents and the UI displayed a positive locally tracked unrealized P&L. This is **not evidence of an open unprotected broker trade**, nor proof the tracked broker trade is safely closed: broker closed-deal history/account provenance must be checked independently.

**Scoped remediation in draft PR:** (1) For verified broker snapshots, expose local broker-backed tracker `id_not_found`/`id_mismatch` as active operator incident; never claim missing when a broker read failed. (2) Show broker-backed P&L as unverified when broker ID is not matched, while retaining the local record for audit. (3) When cTrader auto-trade is off or the tracked row no longer has an enabled cTrader trading assignment, `reconcile_open_positions` must **skip** broker-backed trackers rather than applying pure-paper marking/stop exits. Do not automatically close, adopt, clear, reassign, or amend any broker position; no broker writes.

**Acceptance evidence — completed 2026-11-05 on implementation head `657ef5a05dffbf5f0040869cd3a03c9f0b74e31f`:**
- [x] Operator Windows branch matches remote at exact SHA, clean working tree, `git diff --check origin/main...HEAD` clean; 79 extended focused regression tests passed, including existing broker-resilience callers of the backward-compatible incident helper.
- [x] Full `python scripts/validate.py` backend regression and TypeScript/Vite production build (707 modules) passed on Windows; exact implementation-head GitHub CI **#613** completed **success** for Python backend and Node frontend.
- [x] Read-only operator cTrader Demo field evidence: after securely renewing the local access token and reauthorizing Demo account `44089601`, account verified and execution-ready, **6472 symbols** loaded, engine disabled, cTrader auto-trade off, kill switch active. An authorized `GET /api/positions` found no matching open XAUUSD/position `58437535`; repeated `GET /api/status` yielded local tracker **#177** `broker_sync_status=id_not_found`, broker protection unavailable, and active `ctrader_tracked_position_unmatched` warning.
- [x] Operator **Trade** browser screenshot shows `P&L unverified` and `Local tracker only · broker position not verified` on XAUUSD tracker #177 (instead of locally calculated unrealized profit). Operator **System** browser screenshot shows **Incidents 1** and the actionable `CTrader Tracked Position Unmatched` warning with the exact local/broker position identity. Readiness **7/9** reflects intentionally disabled engine and active kill switch, not broker degradation.
- [x] No broker orders, closures, amendments, account changes, or local ledger corrections performed by this acceptance task.

**Final release — completed 2026-11-05:**
- [x] Operator verified final docs-only SHA `4c617ff0bdf6fdf7baeff3cd2997826e376bcfc6` with focused 24/24 tests, full `python scripts/validate.py` backend and 707-module frontend build, clean `git diff --check` and worktree; exact-docs GitHub CI **#614** Python and frontend passed.
- [x] PR #144 squash-merged to GitHub `main` at `d304f544b678222601df0b475d08410d5c6ebb25`; operator fetched/switch/pulled and verified local `main == origin/main` and clean worktree.

**Unresolved broker history:** Broker absence in the current authorized open-position snapshot is **not** a broker closed-deal confirmation, exit price, or realized-P&L verification. Preserve tracker #177 and investigate the exact closed-deal history under a separately approved supervised item before any ledger mutation. After release, continue with a hands-on Strategy Studio draft/save/backtest smoke test, and assess Phase 4.9/4.10 only when the usability need is reproduced.

**Deferred, not discarded:** The manual GET-only SPY/QQQ OOS stop trace field rerun from PR #143 is research follow-up, not a blocker for daily application use. Plugin issue #133/PR #127 and Alpaca autonomous B1–B5 remain on hold.

---

## 16. Completed — Strategy Studio EMA crossover draft fallback (product acceptance, 2026-11-05)

**Observed on clean `main` `d304f544b678222601df0b475d08410d5c6ebb25`:** The operator used Build & Test → Strategy Assistant with a research-only request for an **XAUUSD M5 EMA 20 / EMA 50 crossover**, with +1 on confirmed upward cross, -1 on confirmed downward cross, close-only signals, and no broker execution. The selected local model did not return code before timeout, and the Studio silently populated the editable draft with the generic **SMA 50 / SMA 200** default. That template returns one-bar difference pulses, whereas Studio's historical backtester consumes persistent `{-1,0,+1}` *target positions*. The assistant did disclose that fallback was used, but the resulting runnable code did **not** implement the requested strategy. **Do not save or backtest that old draft as EMA 20/50.**

**Scoped fix — released via PR #145:** In `backend/programmer_agent.py`, when a code-generation timeout triggers deterministic fallback for an explicitly specified two-period EMA crossover, construct **EMA fast/slow** from the two user periods, emit one confirmed-cross target (hold the resulting exposure until the opposite cross), use completed candle data only, and rely on the existing next-bar-open backtesting execution contract. If a requested EMA crossover omits/ambiguously supplies the two periods, fail closed with an actionable error instead of substituting an unrelated SMA strategy. Preserve the existing SMC/RSI/MACD/fallback paths and broker/execution safeguards. Add backend tests for exact parameters, both direction reversals, target persistence, history-prefix invariance, and an incomplete-period fail-closed case. No changes to trade/market/account state, lifecycle promotion, model selection, backtest accounting, or cTrader/Alpaca orders.

**GitHub source-path investigation (2026-11-05):** This was **not** a fixed Strategy Assistant prompt or a model locked to SMA. `frontend/src/pages/StrategyStudio/index.tsx` sends the actual user goal to `POST /api/studio/tasks` and retains an editable draft in browser localStorage. `backend/services/studio_tasks.py` dynamically builds the LLM prompt from that goal/current draft and attempts `studio_llm.generate_text`. If generation fails, its broad exception path invokes `backend/programmer_agent.py`. The latter previously ended with **unconditional hard-coded SMA 50/200**, regardless of what strategy was requested, while `strategy_policy.validate_strategy_source` checks structural/sandbox safety rather than semantic fidelity to the request. The model failure cause was discarded and every template success said the model had timed out, even if its output was rejected for other reasons.

The initial EMA-target fallback fix on PR #145 at `1df125b` passed 40 focused tests, the full backend/frontend validation and GitHub CI #617. The operator's subsequent browser screenshot still showed **exact old hard-coded SMA 50/200**. The branch code on GitHub cannot generate that output for the repeated plain EMA 20/50 prompt. `start-local.cmd` intentionally skips launching a backend when port 4000 already serves `/docs`; a stale process or unreplaced browser draft is therefore the leading **unconfirmed** explanation. Do not claim branch code loaded merely because Git checkout/tests passed or `start-local.cmd` reported ready. Verify exact local Python source and port-4000 process provenance before next UI acceptance.

**Follow-up within this same PR:** Remove the unconditional unrelated SMA fallback entirely: when the selected model fails and there is no supported deterministic match for the user request, return an actionable error without creating a deceptive runnable draft. Return safe `fallback_reason` metadata (`timeout`, `invalid_code`, `model_error`) and a more accurate assistant message when a supported template is used; do not expose credential-bearing raw exceptions. Add regression tests for unsupported prompts failing closed and for distinct model-timeout vs invalid-output reports. No change to actual model selection, sandbox rules, backtest accounting, broker routing, or deployment.

**Implementation and application acceptance passed (2026-11-05):** Operator Windows exact branch SHA `2aa0c6fd0f1f73e1f72564f2c6d3cba80a317c4c`, clean worktree, 42/42 focused Studio/sandbox tests and full backend/707-module frontend build passed; GitHub exact-head CI #621 backend/frontend passed. The direct API probe previously demonstrated a stale running backend that returned obsolete SMA50/200 code; after correcting the runtime, the operator's newly supplied generated code matches the requested XAUUSD M5 **EMA 20/50**: `.ewm(span=fast/slow)` with parameters 20 and 50, confirmed crossover checks against the prior bar, and persistent +1/-1 position targets with flat initial state. No old SMA default or broker actions appear in the generated code. This is a code-correctness check, not evidence of trading profitability.

**Released 2026-11-05:** Final documentation-only PR SHA `2c3ab535e9bf64ca1fb8088d2969c000f4579c6c` passed operator Windows focused **42/42**, full backend suite and **707-module** frontend build; exact-head GitHub **CI #622** Python/Node passed. PR #145 squash-merged to `main` at `2f4b58b93cc9c057185c0d91b6a4b06c7bf64bea`; operator fetched, switched and pulled local `main == origin/main`, clean tree.

**Product research workflow acceptance (2026-11-05):** Operator created and saved `ema20_50_xauusd_m5_research` as lifecycle v1 **draft** without deploying to runtime, wrote measurable hypothesis and ran two research-only XAUUSD M5 development backtests with costs. Requesting 1,500 bars fetched 1,368; 957 development bars, 11 trades, +5.461% return, −1.53% max drawdown; lifecycle failed the 30-trade gate. Requesting 5,000 fetched 4,089; 2,862 development bars, 59 trades, **−6.8671%** return, −7.76% max drawdown; lifecycle failed the positive-return gate. The windows differ; neither result validates profitability, and holdout must remain reserved. The research strategy remains a draft. **Confirmed UX defect:** The "Latest result" header uses *current editable symbol/timeframe/requested bar controls* rather than the immutable last-run metadata and actual fetched/selected bars. Editing requested 1,500 to 5,000 changed the heading before a new run was executed. On "Open results", the UI also overwrites stored metadata with current controls, potentially mislabeling old reports. Preserve the honest lifecycle outcome and fix this presentation/provenance bug as the next small item. Historical broker tracker #177 remains unresolved separately.

---

## 17. Verified — Build & Test completed-result identity and data-depth truth (2026-11-06)

**Scope:** Fix the confirmed Strategy Studio *presentation/provenance* bug, not the strategy, broker data, cost model, lifecycle gates or runtime execution. On the main Build & Test page and separate Results page, show the **completed run's** strategy/symbol/timeframe and independently label bars **requested, fetched and tested**, when actually available. Never silently treat 5,000 requested as 5,000 returned. Editing current controls or opening a result must **not rewrite** metadata associated with an earlier completed run. Preserve compatible display for historical reports missing depth fields. Add focused Node tests of the label, then full frontend build and canonical regression. Draft PR must pass operator Windows exact-head validation and GitHub CI before verified/merge; return local main clean afterward.

**Windows validation observation (2026-11-06):** Operator checked out exact PR head `7241ea0` and the focused frontend Studio suite passed **5/5**, `python scripts/validate.py` passed backend and 707-module frontend build, `git diff --check` passed; however `git status --porcelain` identified a **new untracked local Strategy Studio research export** at `backend/strategies_generated/ema20_50_xauusd_m5_research.py`, so the clean-tree gate legitimately failed. That local strategy was generated and saved through the approved research workflow, **not a code regression or file to delete**. `.gitignore` had no exception for local Strategy Studio exports. This same PR now ignores newly generated `backend/strategies_generated/*.py` files while preserving existing Git-tracked examples, so routine research saves do not dirty developer checkouts. **Operator rerun verified:** Exact final implementation HEAD `fc15fa68422445c974375914b9c0ac7c10665b41`, equal to origin branch; research source still exists locally and `git check-ignore -v` matches `.gitignore:18:backend/strategies_generated/*.py`. Focused `npm --prefix frontend run test:studio-ui` passed 5/5; `python scripts/validate.py` passed complete backend regression and 707-module production frontend build; `git diff --check` clean, and `git status --porcelain` empty. GitHub exact-head **CI #626** completed success on Python/Node. No broker/ledger changes.

**Final acceptance verified (2026-11-06):** Operator fetched exact final release-check HEAD `92604a3f1a846597491b1fc27397ef6fe3a16b09` equal to the remote branch, reran Studio UI **5/5**, full `python scripts/validate.py` backend suite and **707-module** frontend production build, verified clean `git diff --check` and clean working tree; GitHub exact-head **CI #627** completed success (backend and frontend). The saved research source remains preserved and ignored. No trade orders, ledger changes, broker settings, lifecycle promotion or live-money execution were performed. **Verified code-level release criterion is met; manual browser after-merge smoke remains separate operational acceptance.** Record verified status, then squash-merge PR #146 after its final documentation-only head passes GitHub CI, and synchronize operator local `main` clean before continuing.

**Near-term release objective:** Start and use the existing **localhost-only** application routinely once this UI honesty fix and product checks pass; collect real operator issues as separate smallest scoped PRs. **Do not conflate launching a usable local app with public deployment or enabling actual broker money execution.** Engine off, cTrader autotrade off, kill switch on remain the default safeguards; live-money, autonomous Alpaca, or publicly exposed access require separate explicitly authorized security, broker safety, and operations acceptance. Avoid feature expansion while stabilizing.

---

## 18. Verified implementation — Strategy Studio long-form ORB creation intent and honest fallback (2026-11-15)

**Operator-observed blocker:** In the running Strategy Studio (Ollama, US500 M15), the user requested creation of a new New York Opening-Range Breakout (ORB) research draft with 09:30–10:00 New York range and 10:00–12:00 entries. The assistant instead returned `Saved strategy 'draft' not found.` The UI correctly sent `task_type=chat` with `strategy_name=draft`, but `_normalize_task_type` treated an incidental phrase `do not simulate ... unless the available backtesting interface ...` as an actionable `do ... backtesting` request and prematurely routed to a saved-strategy backtest without generated code. No strategy was generated, saved, or deployed by that failed request.

**Bounded fix:** Explicit chat requests beginning with create/build/generate/write/draft retain creation intent despite incidental backtest terminology elsewhere in the request. Preserve natural-language commands that explicitly start a backtest, and keep all generation/backtesting/lifecycle safety boundaries unchanged. Additionally fail closed if the selected LLM fails on an explicit ORB/opening-range request: the generic rolling-high breakout template does **not** implement New York session opening-range or daylight-saving-time rules. Do not silently substitute it. Add focused backend tests for the exact operator failure mode, the unsupported-template safeguard, and retain existing natural-language backtest routing tests.

**First Windows validation attempt (2026-11-15):** Operator checkout was clean and branch tracked origin. Focused and full backend validation **failed**: `_normalize_task_type` referenced `re.match` before a redundant inner `import re`, causing Python to treat `re` as an uninitialized local variable (`UnboundLocalError`); the failure propagated across Strategy Studio chat/backtest tests. GitHub CI on initial SHA `e216841eca5108144d21dd6861307bf7ab5e0ddb` also failed. Operator output subsequently printed `PR #147 LOCAL VALIDATION PASSED` after a PowerShell `throw`, but this was only the later clean-worktree check and **does not constitute test success**. Fixed the specific scoping error by removing the inner import and using the module-level `re` import (`edccfe5154d5595b5a94a2768bf30ab44c73dc46`). All acceptance gates remain pending a fresh exact-head rerun and CI. No verification or merge yet.

**Implementation validation PASSED (2026-11-15):** Operator updated clean Windows checkout to exact branch HEAD `0335279ac3f912121eb754886ff2574d98a554e9` equal to `origin/fix/studio-orb-draft-intent`. Focused `backend/tests/test_studio_tasks_v2.py` plus `backend/tests/test_studio_llm_workflow_acceptance.py` **26/26** passed; `python scripts/validate.py` passed full backend regression and 707-module Vite frontend build; `git diff --check origin/main...HEAD` passed and working tree was clean. GitHub PR #147 exact-head workflow run #43735066588 completed **success**. Earlier failed `UnboundLocalError` run remains recorded above. This confirms the routing/fallback implementation, **not** the accuracy or profitability of any generated ORB strategy.

**Final release gate:** This documentation-only evidence update needs exact final-head Windows validation and GitHub CI before marking the item fully verified, merging PR #147 or returning local `main` to a clean synchronized state. After release, retry ORB draft in the running Studio and manually inspect the generated code, including New York DST, bar timestamps, one-entry-per-day state and strategy research/execution separation. Any generated strategy remains **research-only** until a separately validated runtime-equivalent backtest and Demo execution route exist. No broker orders or risk-gate changes in this PR. Only then retry the ORB draft in Studio and manually review its generated code, including New York DST, bar timestamps, one-entry-per-day state and strategy research/execution separation. Any strategy remains **research-only** until a separately validated runtime-equivalent backtest and Demo execution route exist. No broker orders or risk-gate changes in this PR.

---

## 19. Released — Research-only US500 NY opening-range breakout v1 reference source (2026-11-15)

**Reason for this research item:** After the verified Studio request-routing fix in PR #147, two operator attempts to generate an M15 New York Opening-Range Breakout draft correctly failed closed; the local models did not produce valid code. A direct read-only Python diagnostic confirmed Ollama tried installed `muse-glimmer:latest` and `phi3:mini`, and the last error was a **180-second timeout** (not evidence of semantic validation failure). A separate Ollama-only short response from `phi3:mini` succeeded in **10.74 seconds** with **8.61-second load**, 3 output tokens and about **13.26 tokens/s** on **100% CPU**, using **31.6 GB** host RAM. That short sample is not a reliable sustained long-generation benchmark, but CPU-only generation makes a large ORB prompt/time budget impractical to rely on. No provider change or trading risk change is approved.

**Smallest scoped alternative:** Add an explicit **research-only**, editable `backend/strategies_generated/us500_ny_orb_m15_v1.py` reference file loadable through existing Strategy Studio saved-source UI. The file conforms to the isolated `signals(df)` contract and does not join the trusted runtime registry. Use UTC-indexed *completed* M15 bars labelled at **bar open**, convert to America/New_York including DST, build the range only from observed 09:30 and 09:45 bars, confirm a close beyond the range on 10:00–11:45 start-labelled bars, maximum one entry per NY day, hold +1/-1 until a 15:15 NY bar produces a 0 target for next-open exit at 15:30. No broker orders, H1 filter, ATR stops, targets, or production deployment. Add focused isolated-sandbox tests on winter/summer NY sessions, absence of either opening-range candle, both trade directions, no entries after cutoff, one-entry-per-day state, and prefix invariance (no future data).

**Limitations / explicit non-claims:** A source that parses and passes sandbox tests is **not** a profitable or execution-ready strategy. Studio's next-open OHLC simulator still needs instrument-appropriate trading costs, sufficient genuine broker M15 bars, and clean session coverage. The v1 reference does **not** model NYSE holidays, half-days/early closes, missing 15:15/15:30 exit bars, market-calendar-aware forced liquidation, real broker volume constraints, stop/target fills, or the H1 filter; such histories may leave positions marked open or carried forward. Do not treat their results as complete close-trade evidence. We must validate actual US500 historical depth and these calendar/execution semantics before making profitability or Demo authorization claims. The strategy stays an **editable research draft**, not a trusted runtime strategy.

**Implementation validation PASSED (2026-11-15):** Operator fetched the exact research PR #148 implementation SHA `ce4a02b347cfcb1375716fd0a2b6ddd1668c71d4`, cleanly switched to the branch, and confirmed it tracked `origin/research/us500-ny-orb-m15-v1`. Focused `backend/tests/test_us500_ny_orb_research.py` and `backend/tests/test_strategy_sandbox.py` **25/25** passed; `python scripts/validate.py` passed the complete backend suite and **707-module frontend production build**; `git diff --check origin/main...HEAD` passed, and local worktree stayed clean. Exact-head GitHub CI run **#43750000214** completed successfully. This verifies the isolated research implementation and tests, **not** end-to-end real US500 history, exchange calendars, fills, profitability or runtime trading readiness.

**Release closure (2026-11-15):** PR #148's final head `3d1015450cc10249513a17f1573a4afeae5eccc0` passed GitHub Actions CI #637 (run `43760331699`, backend/frontend successful), and the PR was squash-merged into `main` at `6bd53898bbb37f10b2a99f4953abe1541d22ef4a`. The operator previously reported the post-merge local main synchronization. This closes **the tested research-file implementation and release only**; it does not verify actual US500 history, exchange-session coverage, strategy performance, or broker execution. The separate next action is the field observation in section 20.

---

## 20. Next item — read-only US500 M15 New York session / exit-bar field observation (2026-11-17)

**Status:** ✅ Read-only US500 M15 field observation and Strategy Studio saved-source load verified; evidence scope only. No strategy profitability, broker execution, or deployment approval.

**Exact starting point:** On clean synchronized `main` at or beyond PR #148, confirm the already-tracked `backend/strategies_generated/us500_ny_orb_m15_v1.py` appears under **Build & Test → Saved strategies** and loads as editable research source. Obtain real **read-only** US500 M15 candles through the existing local `GET /api/market/candles?symbol=US500&timeframe=M15&num_bars=1500` endpoint. Verify the API is served by the current checkout, not a stale backend process. Do not save, promote, deploy, or transmit any broker order.

**Evidence to collect:** returned-vs-requested bar count, first/last observed UTC timestamps and chronological/15-minute spacing; actual cTrader symbol availability/alias; for each observed America/New_York session, whether 09:30 and 09:45 opening-range bars, at least one eligible 10:00–11:45 signal bar, the 15:15 flat-signal bar and the 15:30 next-open execution bar are present. Record incomplete sessions, weekdays/market holidays, early closes and the timezone/DST interpretation as observations, **not** silently filled synthetic data. An HTTP failure or insufficient data is a legitimate fail-closed research outcome.

**Decision gate:** Inspect the read-only evidence before any ORB backtest or performance conclusion. If there is a demonstrable data/session/strategy-model gap, scope **one** minimal code/test/docs PR for that issue; otherwise record the evidence in a documentation-only PR after the operator's report. Do not claim 15:30 liquidation, credible performance, or Demo/Live readiness from the synthetic sandbox tests alone. Preserve engine disabled, automatic trading off and kill switch active; do not touch cTrader/Alpaca account or order mutations.


**Operator field observation (2026-11-17; read-only, no backtest):** On local `main == origin/main` at `cec938a15427ef698cdbb1c06f5ae28aed1eb14c` with a clean worktree, the operator's GET-only PowerShell probe found the TradeAgent backend listening at port 4000 under the `tradeagent-v2` Python environment (process start reported 11:12:51 local). The authorized broker symbol directory returned **6,472 symbols** including exact `US500` and distinct `US500-F`/`US500-PERP` variants. `GET /api/market/candles?symbol=US500&timeframe=M15&num_bars=1500&live=1` returned **1,168 of 1,500 requested candles** (do not equate requested and observed sample depth), from **2026-10-29 16:00 UTC** through **2026-11-17 09:45 UTC**. The converted New York time series showed **zero duplicate timestamps**, **zero non-increasing adjacent timestamps** and **13 >15-minute gaps**; gap causes were not individually classified, and the endpoint did not separately attest feed/cache provenance, completeness of the latest candle or execution fills.

**Session-coverage summary:** Among **17 NY-local observed calendar dates**, **12** contained both opening-range start timestamps (09:30/09:45), all **eight** candidate 10:00–11:45 M15 entry-start timestamps, and both 15:15 signal and 15:30 next-open reference timestamps. The 12 were **2026-10-30, 2026-11-02 through 2026-11-06, 2026-11-09 through 2026-11-13, and 2026-11-16**. Five dates did not meet the timestamp-coverage condition: **2026-10-29** (historical partial first date), **2026-11-01/08/15** (Sunday evening-only NY-local dates), and **2026-11-17** (latest observed bar 04:45 NY, ahead of the NY cash open). These are coverage observations, not proof that the market executed fills at the intended timestamps, that the underlying bar labels are definitively verified as completed bar-open labels, or that all intermediate observed gaps are harmless. The observation spans the US DST switch on 2026-11-01 but does not establish exchange calendar/early-close handling.

**Operator browser smoke:** In **Build & Test → Saved strategies**, the operator selected `us500_ny_orb_m15_v1` and clicked **Load**; the assistant confirmed it had loaded the saved strategy into the editable draft. The source begins `Research-only US500 M15 NY opening-range breakout (not a trusted runtime strategy)`, displays the UTC bar-open / next-observed-open assumptions and the 15:15 → 15:30 exit intent, and exposes the `signals(df)` definition. The lifecycle banner says the strategy is **not registered**. No save, backtest, lifecycle promotion, broker order or account setting mutation was requested in this observation.

**Interpretation and next gate:** The source-load workflow and relevant observed timestamp coverage are supported by real local UI/API evidence, not a profitability test. The limited **1,168 M15 bars / 12 covered sessions** are insufficient for a credible performance claim or deployment. Keep this item research-only and do not run/promote a results-based strategy evaluation as if fill chronology, timezone provenance, missing exit bars, half-days, costs and actual broker executions were settled. No specific code defect was isolated in this field observation; this is therefore a documentation-only acceptance record, not a reason to modify the backtester. Operator local Windows verification on evidence implementation head `76b88989a71e0dd870586df0adb23ef5467341ab` passed **25/25** focused US500 ORB/sandbox tests, complete `python scripts/validate.py` backend regression and **707-module frontend build**, exact branch/remote SHA, docs-only file scope, clean `git diff --check origin/main...HEAD`, and clean worktree. Exact-head GitHub Actions **CI #641** (run `44064113423`) passed both Python backend and Node frontend jobs. This evidence acceptance is verified, but a final documentation-status update still requires operator exact-final-head validation and CI before PR #150 merge and synchronized local `main`. No new code defect or trading permission was established; choose the next independently scoped roadmap item only after this release gate.

**Next architectural item:** PR #150's field-evidence scope is verified and merged into `main` as `ab5a8cfef4485fc48e400d6692b2e2950a3a8fe0`; the operator reported a clean local `main == origin/main`. On 2026-11-17 the operator explicitly changed the plugin target: the private ChatGPT plugin must be an interface to the **TradeAgent platform**, not the old standalone SMC application. Issue #133 now records that operative decision; draft TradeAgent MCP PR #127 remains unmerged, pending technical review. Continue with section 21.

---

## 21. Active next item — TradeAgent-first private ChatGPT / Work / Codex research integration (2026-11-17)

**Status:** ✅ TradeAgent-first architecture released in PR #151, squash-merged as `5017172d3b131dbb682ae623a065c5537c463442` after operator final-head Windows tests and GitHub CI #645 (backend/frontend successful). Local `main == origin/main` was confirmed clean. This verifies architecture only, not MCP connectivity or plugin installation.

**Direct operator correction:** The plugin must support the **existing multi-agent TradeAgent trading system**, not only the original standalone SMC strategy. The `chatgpt-trading-strategy-assistant` repo is reference material for optional validated SMC methods, **not** the backend of the new plugin. The earlier 2026-10-25 plan under “Deferred cross-project track” and issue #133 is superseded for current ordering. The old-repo contract PR #5 passed its limited Windows 4 focused / 14 full unit tests and GitHub CI #1 but was **closed unmerged** because it targets the wrong system; tests cannot validate product fit. Do not restart finished PRs #148–#150.

**Target architecture:** `Private ChatGPT Plugin (research skill and approved MCP app) → Authenticated least-privilege research interface → existing TradeAgent FastAPI services and research storage → existing cTrader/Alpaca market-data adapters, Strategy Studio, lifecycle/validation and journal.` ChatGPT Work may orchestrate accessible approved research tools; Codex implements reviewed code changes through GitHub branches/PRs and separate validation. TradeAgent—not a second SMC bot—owns trading/risk/account state. Its documented multi-agent organization includes shared services; do not imply separately deployed workers.

**First concrete implementation item after this docs-only correction:** Review existing **draft PR #127** on `feat/chatgpt-readonly-mcp-local`, a 2026-10-22 one-tool localhost-only cTrader candle gateway. It is **unmerged** and previously mock-tested without field integration. Verify current MCP SDK compatibility, endpoint/transport registration, input types, returned candle/source/timestamp semantics and strict *GET-only* tool allowlisting; repair only confirmed gaps on an independently scoped PR/branch. Existing localhost TradeAgent API at `127.0.0.1:4000` must stay private; an opt-in local research adapter may be used from ChatGPT Desktop only after compatible connection verification. A private/local plugin is not automatically reachable from ChatGPT web or Work cloud. No public tunnel, open `0.0.0.0` bind, account credentials in tools or remote use without separately approved authentication, TLS and fine-grained authorization.

**Tool progression (separate validation gates, not a single large PR):** (A) Read-only current/historical candles plus explicit venue, UTC time, observed sample depth/freshness and fail-closed unavailability; (B) strictly bounded saved Strategy Studio metadata/source and **existing completed** research outputs; (C) private daily disciplined research skill focused on US30/Dow, XAUUSD and optional US500 confirmation, with a genuine **NO TRADE** outcome and evidence; (D) optional validated SMC strategy adaptation *within TradeAgent*; (E) later independent controls for triggering tests or creating drafts (writes), Work/cloud access and plugin distribution. No direct broker order, close/cancel, account switching, lifecycle promotion, kill-switch override, unattended Alpaca Paper/crypto or Live trading via ChatGPT tools.

**Implementation-head validation (2026-11-17):** The operator verified exact local and remote branch HEAD `1cfeb7f4cf7f56784ded2464ce8d2641dc1125a2`, only `docs/TRADEAGENT_ROADMAP.md` changed, focused Studio/US500 ORB tests **12/12** passed, the canonical `python scripts/validate.py` completed the full backend suite and frontend Vite production build (**707 modules**), and `git diff --check origin/main...HEAD` plus clean working tree checks passed. GitHub Actions **CI #644** (run `44078782646`) on that head completed **success** for both backend Python 3.12 and frontend Node 22 jobs. The old SMC repository main was restored to its original upstream `809c30e92bb1b8e835a0c45ca673c80379b0b9a5` before these tests. This verifies the architecture-only change, not MCP connectivity, live GPT integration or any trading approval.

**Architecture release closure (2026-11-17):** The final documentation head `6953fcd250ece71d502c36bdf6650acbca6ff08d` was validated on Windows (12/12 focused tests, full backend regression, 707-module frontend production build, docs-only diff and clean worktree); exact-head GitHub CI #645 succeeded. PR #151 merged into `main` as `5017172d3b131dbb682ae623a065c5537c463442`; operator synchronized local `main` cleanly. Existing draft MCP PR #127 was subsequently reviewed and closed **unmerged** because it diverged 24 commits behind current main and used an incorrect MCP SDK v2 import path. Its intent is reused in current-main-based replacement draft PR #152. Read-only MCP acceptance belongs to section 22, not to this completed architecture item.

---

## 22. Active item — current-main local read-only TradeAgent MCP v2 gateway (2026-11-17)

**Status:** ✅ Local read-only gateway implementation released as PR #152, squash-merged `1b3a82964299ae0dce72d801e2754e642359cb34`, after operator final-head Windows tests and GitHub CI #650; operator reported local `main == origin/main` clean. This is not a deployed/connected ChatGPT plugin and is not remotely accessible. A separate local MCP protocol/client smoke was then observed and is tracked in §23.

**PR #127 review/decision:** Historical `feat/chatgpt-readonly-mcp-local` was **24 commits behind** main. The gateway's `from mcp.server import MCPServer` could not import the official Python MCP SDK v2 `MCPServer` implementation (now `mcp.server.mcpserver`), and its tests did not exercise real SDK tool registration. Preserve the original one-tool GET-only research idea, but **close PR #127 unmerged** to avoid an obsolete merge base; review/reimplement from the verified current main `5017172d3b131dbb682ae623a065c5537c463442`. The private plugin backend is **TradeAgent**, not the older standalone SMC/Render application. See issue #133.

**Smallest current implementation:** Add optional standalone `backend/chatgpt_mcp_readonly.py` with one MCP v2 tool `get_ctrader_candles`. It forwards only `GET /api/market/candles` against hardcoded `127.0.0.1:4000`, requests `live=true` but states cache-vs-broker provenance is **not attested**, validates broker-symbol syntax and actual adapter M1/M5/M15/M30/H1/H4/D1 timeframes, bounds 2–500 bars and fails closed for empty/malformed/nonnumeric/non-monotonic OHLC observations. Return actual depth, UTC limits, timestamp limitations and original observations, **not signals or fills**. The opt-in server runs separately on `127.0.0.1:8765` only, with no TradeAgent startup change. Tests mock the HTTP transport and exercise actual MCP SDK v2 tool registration; CI must install optional `mcp>=2.3,<3` extra.

**Security boundaries:** No network exposure, TLS bypass, HTTP proxy, tunnel, public reverse proxy or `0.0.0.0` binding. No broker order/close/cancel, account selection, Paper/Live activation, kill-switch override, journal writes, saved strategy writes or backtest initiation. No claims of true bar-completion semantics, broker fill quality, actual research strategy edge or compatibility of desktop plugin clients until directly tested. A local loopback interface is **not authenticated**, so do not publish or connect it to remote ChatGPT/Work. ChatGPT plugin packaging, selected read-only Strategy Studio results and Work/Codex integration are **later separate items**.

**Operator acceptance evidence (2026-11-18):** The first Windows run at `9a2fb89c756fe96b51a971bfbd35cfe57ca0c799` failed exactly one focused test before full regression: HTTPX's JSON mock encoder rejected the deliberately non-finite `NaN` in the fixture *before* the gateway's existing fail-closed validator ran. GitHub CI #648 independently reproduced that test-only failure (backend failed, frontend passed). A minimal follow-up commit `916fb2039192e3290f2938b7bb335ba72d16fec6` changed only the fixture to send raw malformed JSON, preserving the production gateway. The operator confirmed local branch == origin branch at that exact commit, the expected **six files** (gateway, tests, docs, roadmap, CI, package extra), MCP SDK **2.3.0**, focused **31/31** tests, complete backend regression and **707-module frontend Vite production build**, clean `git diff --check origin/main...HEAD` and clean worktree. Exact-head GitHub Actions **CI #649** (run `44276423709`) completed successfully for both Python backend and Node frontend. This validates a unit-tested, opt-in local MCP read-only facade and SDK registration; it does **not** establish actual running-backend MCP client interoperation, plugin connectivity, authenticated remote access or trading safety beyond this tool scope.

**Release closure (2026-11-18):** Final documentation head `0cf47321f8b96a8589aa998d7d3914b28fbbbd19` passed Windows exact-SHA and six-file scope checks, MCP 2.3.0, focused **31/31**, complete backend regression, **707-module** frontend build, clean diff/worktree; exact-head GitHub CI **#650** passed Python backend and Node frontend. PR #152 was squash-merged as `1b3a82964299ae0dce72d801e2754e642359cb34` and the operator synchronized local `main` cleanly. This completed the implementation gate only. The next independent roadmap item is the read-only MCP-to-running-TradeAgent client smoke in §23; no trading account, orders or remote connections are authorized.

---

## 23. Active next item — local MCP-to-running-TradeAgent read-only field smoke (2026-11-18)

**Status:** ✅ Field evidence released: PR #153 final head `809995cb42b129bfb0439690bb3a82aefe23537f` passed Windows focused **31/31**, full backend/frontend build (**707 modules**) and exact-head CI **#653** backend/frontend. PR #153 squash-merged as `a548f7c23021cc71fa8e49dda27086cf0a8b88cd`; operator confirmed local `main == origin/main` clean. No gateway or broker code changed. Operator then requested local start/stop launcher support as a new one-item integration priority (§24).

**Starting gate:** On the operator's clean synchronized local `main == origin/main` at `1b3a82964299ae0dce72d801e2754e642359cb34`, TradeAgent's existing FastAPI listener was observed at **127.0.0.1:4000** (Windows listener PID **47340**). The operator issued **one GET-only** `/api/market/candles?symbol=US500&timeframe=M15&num_bars=20&live=1` and observed **20 returned bars**, with sample last-three OHLC rows; the exact provider-vs-cache provenance, bar-completion convention, active cTrader account identity, Demo designation and whether the server process was started from the verified checkout were **not independently attested** by this output. It is a successful local endpoint response, not an execution or feed-quality audit.

**Gateway and protocol observation:** In another Windows terminal, the operator started opt-in `python -m backend.chatgpt_mcp_readonly` (Uvicorn process PID **43696**); log showed **127.0.0.1:8765** and normal MCP HTTP initialization/POST requests. A separate Python **MCP SDK v2 `ClientSession` over `streamable_http_client`** at `http://127.0.0.1:8765/mcp` initialized successfully. `list_tools()` returned **exactly one** registered tool: `get_ctrader_candles`. The read-only `call_tool` request for `symbol=US500, timeframe=M15, num_bars=20` completed without an MCP tool error. Gateway logs showed a successful upstream **HTTP 200 GET** to TradeAgent's hardcoded loopback candle route; the MCP response had `provider_route=ctrader_via_local_tradeagent`, **requested_bars=20, observed_bars=20** and matching returned candle-array count.

**Observed UTC boundaries:** `first_bar_utc=2026-11-18T11:00:00+00:00`, `last_bar_utc=2026-11-18T15:45:00+00:00`, and gateway `retrieved_at_utc=2026-11-18T16:07:06.210337+00:00`. Time-span boundaries alone do **not** independently validate each 15-minute spacing, historical completeness, exchange calendar, freshness or whether the latest bar was completed. The gateway explicitly reports cached-versus-broker provenance and bar-open label as unverified; no strategy P&L, fill, directional forecast or recommendation was produced. These outputs support local protocol interoperability of the **one research tool**, not remote ChatGPT/Work connectivity or trading-system agent orchestration.

**Risk and lifecycle boundaries:** No order/close/cancel, account switch, autotrade activation, trading-engine arming, strategy save/promotion or journal write was requested in the recorded probes. The MCP process was intentionally started separately and bound to loopback. Its shutdown after the test is **not shown**, so the operator should terminate the gateway via Ctrl+C if still running. Neither `127.0.0.1:4000` nor `127.0.0.1:8765` is an authenticated remote ChatGPT connector; do not add a reverse proxy/tunnel or public bind. Broker account selection and disabled trading controls must remain unchanged.

**Validated evidence gate (2026-11-18):** On docs-only PR #153 implementation head `2c3a9c448ec77025ada30f29497d83bac750a5c1`, the operator fetched and verified matching local and remote SHA, sole changed `docs/TRADEAGENT_ROADMAP.md`, focused MCP tests **31/31**, full `python scripts/validate.py` backend regression, **707-module** frontend Vite build, clean `git diff --check origin/main...HEAD` and clean worktree. GitHub Actions **CI #652** (run `44344133353`) completed **success** on that exact head, with Python backend and Node frontend jobs both green. This validates the docs-only recording of the read-only field smoke; it does not establish broker-provenance, remote plugin connectivity or agentic research orchestration.

**Release closure (2026-11-18):** The final docs-only implementation head `809995cb42b129bfb0439690bb3a82aefe23537f` was verified on Windows with focused MCP 31/31, full backend regression and 707-module frontend production build, matching local/remote SHA, sole roadmap file scope and clean worktree/diff. Exact-head GitHub CI #653 (run `44348974553`) passed both backend and frontend. PR #153 merged as `a548f7c23021cc71fa8e49dda27086cf0a8b88cd`; operator clean-synchronized local `main`. This closes the documentation gate only. The operator explicitly requested integrating the already-tested local MCP gateway into existing local start/stop launchers before proceeding to Strategy Studio contract review; continue with §24. Local startup must not imply remote plugin availability or trading authorization.

---

## 24. Active item — integrate local MCP research gateway with Windows start/stop scripts (2026-11-18)

**Status:** ✅ Released. Corrected implementation head `53e9daa08272220921289a478e2023b5ca1bc2aa` passed Windows focused **35/35**, full backend regression, **707-module** frontend build, safe corrected repeated shutdown (exit code **0**) and exact-head CI **#658**. Final release head `e423a74ff9096e00114749c823e698b099eb19be` repeated Windows exact-SHA/eight-file/35-focused/full-regression/707-module build/clean-tree checks and matching CI **#659** (both jobs successful). PR #154 was squash-merged as `b23e3d723a1ca62b2c5af29f5b9e54face70cc15`; operator confirmed local `main == origin/main` and clean worktree on 2026-11-19. Gateway remains local read-only, not a connected ChatGPT plugin. Proceed with separate §25 audit.

**Reason and scope:** The operator explicitly requested that the newly tested MCP gateway be controlled by the existing one-command local startup/shutdown rather than manually opening a second Python terminal every day. Work one launcher-lifecycle item before Strategy Studio MCP expansion. Change only existing `start-local.cmd`, `stop-local.cmd`, a narrow PowerShell ownership-check lifecycle helper `scripts/local-mcp-lifecycle.ps1`, cross-platform launcher-contract tests, and relevant startup/MCP/README documentation. Do not edit the MCP tool, FastAPI routes, broker adapters, trade engine, account selection or frontend.

**Intended startup:** Invoking the existing **manual Windows** `start-local.cmd` starts the MCP server **after confirming backend readiness**, using the same `tradeagent-v2` Python interpreter as the backend launcher, bound to `127.0.0.1:8765` with the existing fixed `/mcp` path. Default is MCP enabled when launching this script; set `TRADEAGENT_START_MCP=0` in the launcher's environment to skip MCP for that run. Directly starting `backend.app` does not start MCP. Existing dashboard launch is retained. Gateway logs are confined to ignored `.codex-run/mcp.log` and `mcp-error.log`. Missing SDK, backend unready or a foreign/unsafe listener on port 8765 must surface an explicit warning/nonzero script exit, without falsely reporting that the MCP service started.

**Intended shutdown:** `stop-local.cmd` first attempts to stop only the expected `backend.chatgpt_mcp_readonly` process launched with the known Python interpreter, **after checking the actual PID owner** of the 8765 loopback listener. It refuses to kill a different process that has claimed the same port. Then existing backend/frontend cleanup proceeds. Restart when already running should be idempotent; stop when not running should be idempotent. A 0.0.0.0/public listener is never accepted as our local gateway. No modification to previously accepted backend/frontend shutdown behavior in this item.

**Security clarification:** This is an operator-invoked **localhost development launcher** and explicitly changes the one-command startup experience: the gateway starts with `start-local.cmd` by default, but is never spawned implicitly by the TradeAgent backend/engine itself. Its local HTTP interface is unauthenticated and must not be routed/tunneled to any remote machine or connected to ChatGPT Work/cloud. Do not switch broker accounts, arm autotrade, enable trading or add mutation tools as part of startup or tests. User may stop the manually running MCP from the terminal or by the new ownership-checked stop script.

**Acceptance gate:** Confirm exact feature branch HEAD, only expected launcher/lifecycle/tests/docs/roadmap files changed, `git diff --check origin/main...HEAD`, focused MCP and launcher-contract tests, full `python scripts/validate.py`, and backend/frontend GitHub CI. In **Windows** on a safe already authorized local data setup, independently observe: startup with MCP enabled yields only a 127.0.0.1:8765 listener owned by the correct Python MCP module; repeated startup reuses it; stop removes that listener; repeated stop is harmless; `TRADEAGENT_START_MCP=0` skips MCP. Do not deliberately hijack a port or manipulate broker state just to test a negative case. Do not mark verified or merge until operator field evidence and exact-head CI are accepted; then clean-sync local `main`. Strategy Studio saved-source and completed-results read-only auditing follows as a **separate** item.

**Windows full-shutdown acceptance finding (2026-11-18):** The operator confirmed the trading engine/positions were safe to stop (`STOP-SAFE`), observed existing backend/frontend and MCP listeners on ports **4000/5173/8765**, and ran full `stop-local.cmd`. It stopped verified MCP PID **46488** and killed backend PID **51832** and frontend PID **56236**, printing `System stopped successfully.` The surrounding PowerShell script then raised `System shutdown failed.` because the `.cmd` process returned a nonzero exit status. The script's final unconditional `taskkill /f /im uvicorn.exe` reports nonzero if that **optional** executable isn't present, and the final `echo` does not reliably clear `%ERRORLEVEL%`. This is a **success-exit-code defect, not evidence the gateway failed to stop**. Targeted fix: after the existing `MCP_STOP_FAILED` nonzero safety branch, end the successful path with `exit /b 0`, and assert the exit contract in the static launcher tests. The operator's full stopped-ports assertions were not reached in that first attempt; recheck ports before any further shutdown testing. Avoid restarts, account changes, foreign-port simulations or additional destructive full-shutdown cycles without explicit safety checks. **Corrected-head acceptance (2026-11-18):** The operator fetched exact local and remote `53e9daa08272220921289a478e2023b5ca1bc2aa`, confirmed only the expected **eight files** changed, ran focused **35/35** and the complete backend regression with **707-module** frontend production build; `git diff --check origin/main...HEAD` and clean worktree passed. The safe shutdown recheck independently observed ports **4000, 5173 and 8765 free** and no `node.exe`/`uvicorn.exe` processes, then ran the updated `stop-local.cmd`: it printed `System stopped successfully.` and returned **exit code 0**. Exact-head GitHub CI **#658** (`44393200104`) completed successfully for Python backend and Node frontend. The initial full shutdown had previously stopped the identified processes, and the corrected test verifies the exit-code defect without repeating a potentially disruptive runtime cycle. **Remaining release gate:** Update the roadmap/work log to verified (this commit), run exact-final-head Windows focused/full tests and GitHub CI, then merge PR #154 and clean-sync local `main`. No trading-system execution, account switching, remote MCP publication or client authorization is implied.

**Release closure (2026-11-19):** The final roadmap-release commit `e423a74ff9096e00114749c823e698b099eb19be` passed operator-local Windows exact-head and eight-file scope checks, focused **35/35** MCP/launcher tests, complete backend regression, **707-module** frontend production build, clean diff/worktree; matching GitHub CI **#659** (run `44402606438`) finished **success** for both backend and frontend. PR #154 was marked ready and squash-merged as `b23e3d723a1ca62b2c5af29f5b9e54face70cc15`. Operator then fast-forwarded local `main`, checked exact local and remote SHA and a clean worktree. No independent cloud/ChatGPT client connection or broker execution entitlement was created. This closes §24; continue only with the separate Strategy Studio read-contract audit in §25.

---

## 25. Active item — Strategy Studio read-only MCP contract audit (2026-11-19)

**Status:** ✅ Released. Audit implementation head `ecc8fb50da2bdc5f219d823c117f8cffb4f794f2` passed operator Windows focused Studio/lifecycle/MCP **68/68**, full backend/707-module frontend regression and exact-head CI **#661**. Final evidence-status head `459bbe0bfbf362953b3d392c6794885508800ba6` repeated Windows exact-head/docs-only two-file/68-focused/full-regression/707-module frontend/clean-tree checks; matching CI **#662** (`44520768019`) passed backend/frontend. PR #155 squash-merged as `03cd51f4372d0595e3b784f1a426bef338b2271e`; operator synchronized local `main == origin/main` cleanly. The audit approved only a separate bounded names-only MCP catalog implementation in §26, not new execution privileges.

**Audit artifact:** [`docs/CHATGPT_STUDIO_READ_CONTRACT_AUDIT.md`](CHATGPT_STUDIO_READ_CONTRACT_AUDIT.md). This is a contract and safety review of existing Strategy Studio endpoints, not implementation or permission for remote use.

**Key findings from current source:**
- `GET /api/studio/strategy-files` calls `list_saved_strategy_files()` and returns `*.py` filenames **plus absolute `cwd`**. It can support a first names-only MCP catalog after strict JSON/name validation, sorting, output count/size cap and path stripping; the upstream files are not intrinsically lifecycle-verified.
- `GET /api/studio/strategy-file/{strategy}` validates names and reads raw Python source, but has no source-length or content-redaction contract for AI exposure. **Defer** source MCP access pending explicit operator approval and bounded/redacted design. Source text is untrusted data, never executable as AI instructions.
- `GET /api/studio/lifecycles` and `GET /api/studio/lifecycle/{strategy}` read lifecycle data and **stored evidence** from SQLite. The response includes large open-ended nested metrics/context, hypothesis and transition operator/reason fields. Internal service can query by hash but the current single-lookup API exposes only the latest version. No raw payload passthrough; future evidence tool must select safe fields and apply per-strategy limits.
- `GET /api/studio/backtest` is **NOT a read-only operation despite GET**: it fetches data, executes backtest code, and the normal path calls `record_backtest()` to insert lifecycle evidence. `GET /api/studio/runtime-strategy-audit` is on-demand computation, not a stored result. Neither is allowed through an initial read-only MCP gateway. `POST /api/studio/tasks`, lifecycle PUT/POST and all trading/account actions remain prohibited.
- Durable `strategy_lifecycle_evidence` rows store metrics/context/summary/timestamps, **not necessarily a complete retrievable backtest report or all original timeseries**. A future MCP read may summarize existing evidence honestly but cannot claim full historical reports. API GET telemetry middleware may write operational latency records; domain-read is distinct from a zero-disk-write guarantee.

**Proposed follow-up order (not implemented):** After audit acceptance/merge/main synchronization, take exactly one small independent PR for a names-only, capped `list_studio_saved_strategies` MCP tool over the existing fixed localhost `GET /api/studio/strategy-files`; unit-test strict tool allowlisting, no leaked `cwd`, deterministic ordering, validation and fail-closed errors. Only later consider separately scoped lifecycle evidence summaries and raw saved-code access after redaction review. Continue private US30/XAUUSD disciplined research workflow once suitable trusted read contracts exist. Cloud ChatGPT Work, plugin packaging and Codex access are still separate future approval gates.

**Verified implementation audit (2026-11-19):** The operator fetched audit head `ecc8fb50da2bdc5f219d823c117f8cffb4f794f2`, verified local and remote SHAs and exactly `docs/CHATGPT_STUDIO_READ_CONTRACT_AUDIT.md` plus `docs/TRADEAGENT_ROADMAP.md` changed. Focused `test_studio_v2.py`, `test_studio_tasks_v2.py`, `test_studio_llm_workflow_acceptance.py`, `test_strategy_lifecycle.py` and `test_chatgpt_mcp_readonly.py` all passed (**68/68**). Full `python scripts/validate.py` backend regression and frontend production build (**707 modules**) succeeded. `git diff --check origin/main...HEAD` and the working tree were clean. On this exact SHA, GitHub CI **#661** (run `44507327971`) completed successfully with Python backend and Node frontend jobs both green. No real broker connection, stateful backtest, mutation or additional MCP client tool was invoked.

**Release closure (2026-11-19):** The final audit status head `459bbe0bfbf362953b3d392c6794885508800ba6` passed operator Windows exact local/remote SHA, docs-only two-file scope, focused Studio/lifecycle/MCP **68/68**, full backend regression and 707-module frontend Vite build, clean diff/worktree; exact-head GitHub CI **#662** (`44520768019`) completed successfully on both jobs. PR #155 was marked ready and squash-merged as `03cd51f4372d0595e3b784f1a426bef338b2271e`, which the operator fast-forwarded to local `main` cleanly. This closes §25 and authorizes implementing only the **safe Strategy Studio names catalog** under a new PR (§26); no remote plugin, saved-source, lifecycle mutation or broker access is implied.

---

## 26. Active item — one bounded Strategy Studio saved-strategy catalog MCP tool (2026-11-19)

**Status:** ✅ Released. Implementation head `8e53e7184783529af679c728849c5a32e87ef454` passed operator Windows focused MCP/Studio **69/69**, complete backend/707-module frontend regression and matching CI **#664**; real local MCP client discovered both approved tools, called the catalog successfully, compared **12 filenames / 12 returned unique strategy names** with the backend API, and safely stopped the gateway. Final evidence head `c4446c2b93c6354b2179c073414fb57ff04b2c57` passed repeat Windows exact-SHA/four-file/69-focused/full-regression/707-module build/diff/clean-tree checks, matching GitHub CI **#665** (`44592634944`). PR #156 squash-merged as `5c58e54cedada215d95df5473b08574703d50cb2`; operator clean-synchronized local `main == origin/main` at this SHA on 2026-11-20. No broker mutation, remote access or ChatGPT plugin connection.

**Item only:** Extend the existing `backend/chatgpt_mcp_readonly.py` local gateway with **one** additional `list_studio_saved_strategies()` research tool. Reuse only TradeAgent's `GET http://127.0.0.1:4000/api/studio/strategy-files` route and leave the original `get_ctrader_candles` tool intact. Do not modify broker adapters, backtest engines, saved Python strategies, persistent lifecycle state, account selection, trading permissions or frontend code.

**Allowlist / representation:** The tool takes **no caller arguments**. Use a hardcoded loopback URL, GET-only `httpx.Client` with `trust_env=False`, `follow_redirects=False` and 10-second timeout. Reject upstream non-2xx responses/redirects, invalid JSON or envelopes, bodies exceeding **64,000 bytes**, over **512 observed filename entries**, nonstrings, and any basename not matching `[a-z0-9_-]{1,64}\.py`. Do not construct arbitrary filesystem paths or read files locally. Deduplicate and sort accepted lower-case names, return at most **50**. Return only `source_route`, `strategies`, `observed_count` (upstream entries including duplicates), `returned_count`, `truncated` (unique valid names beyond 50), and a fixed provenance/risk warning; discard upstream `cwd`, raw source, paths, arbitrary payload fields, account data, lifecycle evidence and identifiers. Empty file lists are valid.

**Safety:** This is an unauthenticated **localhost-only** research endpoint; never expose through ngrok/tunnel/public bind/remote HTTP or cloud ChatGPT Work. Filename presence does not prove stored lifecycle eligibility, valid research evidence, backtest profitability or trading authorization. MCP tool allowlist must be exactly `get_ctrader_candles` and `list_studio_saved_strategies`. Neither `GET /api/studio/backtest` (side effects), `GET /api/studio/runtime-strategy-audit`, raw saved-source GET, Studio tasks POST, lifecycle writes nor broker order/account requests are allowed. The upstream API may record latency telemetry; “read-only” refers to no intentional domain/strategy/trading mutation, not literally zero disk writes.

**Verification required:** Exact branch SHA and the expected small scope (gateway source, focused MCP tests, MCP usage docs and roadmap), operator Windows focused `python -m pytest backend/tests/test_chatgpt_mcp_readonly.py -q` including the real SDK **two-tool** registration, complete `python scripts/validate.py`, clean `git diff --check origin/main...HEAD` and worktree, matching exact-head GitHub CI backend/frontend. After code tests, launch or restart **only** local MCP (do not modify broker accounts or start the engine), connect using a local MCP v2 SDK `ClientSession` to `http://127.0.0.1:8765/mcp`, `list_tools()` = exactly two names and call the Studio catalog; verify actual response excludes `cwd`, source, paths, account state and mutating tool actions. If TradeAgent backend isn't already healthy on 4000, report the local field smoke blocked rather than switch brokers or fabricate data. If fields differ from the contract, fix on the **same PR**.

**Release discipline:** Wait for user Windows field smoke and exact-head CI, then update roadmap/work log with evidence, obtain operator exact-final-status-head tests and CI when the roadmap changes, merge and return local main to clean synchronized state. Only after §26 release, consider a **separately scoped** bounded lifecycle-evidence read tool, then eventual private ChatGPT plugin/Work/Codex connection with independent authorization review.

**Windows test and real MCP field evidence (2026-11-19):** On implementation head `8e53e7184783529af679c728849c5a32e87ef454`, the operator verified local and remote Git SHAs and only four expected files; `python -m pytest backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_studio_v2.py -q` succeeded (**69/69**), full `python scripts/validate.py` backend regression plus frontend Vite (**707 modules**) passed, and `git diff --check origin/main...HEAD` and the worktree were clean. Exact-head GitHub Actions **CI #664** (run `44547046375`) passed Python backend and Node frontend jobs. A real MCP v2 `ClientSession` connected to the verified loopback gateway at `127.0.0.1:8765/mcp` while the existing backend listened locally on port 4000, initialized successfully, listed exactly `get_ctrader_candles` and `list_studio_saved_strategies`, and called the catalog read-only. It returned **12 observed filenames**, **12 unique names**, `truncated=False`; the client verified the exact six-field output schema and checked the strategy names/counts against the actual `GET /api/studio/strategy-files` response **without printing upstream cwd**. The test restarted only the process-identity-checked MCP gateway, did not change trading state and safely stopped verified MCP PID **31976** on exit. An earlier local *test harness* raised `AttributeError` because it used `CallToolResult.isError` instead of installed MCP SDK v2's `is_error` property; this was corrected in the standalone PowerShell/Python test invocation, and the second field test passed. No gateway code change was necessary.

**Release closure (2026-11-20):** The final roadmap evidence head `c4446c2b93c6354b2179c073414fb57ff04b2c57` passed operator Windows exact local/remote SHA, four-file scope, focused MCP/Studio **69/69**, full backend regression, **707-module** frontend production build, clean diff/worktree. Exact-head CI **#665** (`44592634944`) passed backend and frontend. PR #156 was marked ready and squash-merged as `5c58e54cedada215d95df5473b08574703d50cb2`. The operator fast-forwarded local `main` and confirmed exact equality with remote plus clean worktree. This closes §26; begin separately scoped §27 without expanding broker or ChatGPT cloud access.

---

## 27. Active item — bounded read-only latest-version recorded Strategy Studio evidence (2026-11-20)

**Status:** ✅ **Implementation, real MCP field smoke, and previous exact-head Windows/CI gates passed.** Implementation head `8d4d1d4121f6306826de22a2d5efa5de87d0dff2` passed operator Windows exact local/remote SHA, four-file scope, focused MCP/Studio/lifecycle **131/131**, complete backend regression, frontend **707-module** build, clean diff/worktree and exact-head GitHub CI **#667** (`44707369177`). Real MCP SDK v2 on localhost verified exactly three tools and retrieved **2 existing / 2 returned** stored evidence entries for `ema20_50_xauusd_m5_research`, with sanitized schema/values matched to direct lifecycle GET, **12** saved strategy names and safe MCP PID **42040** shutdown. The evidence-update head `2abe64fe3e3ca7f8654887325fa1ee8e1a265641` then passed **operator Windows exact local/remote SHA, four-file scope, focused 131/131, full backend and 707-module frontend, clean diff/worktree**, and matching GitHub Actions **CI #668** (`44786576339`), with both backend and frontend jobs green. **Release marker is now verified; this final status-only documentation commit must still pass exact-head operator Windows/CI before merging PR #157**. No broker operations, new backtests, strategy modifications or cloud connectivity.

**Scope:** Register exactly one new local MCP tool `get_studio_recorded_evidence(strategy: str, limit: int = 5)`, retaining existing `get_ctrader_candles` and `list_studio_saved_strategies` unmodified and enforcing an exact **three-tool** SDK allowlist. Read only existing `GET http://127.0.0.1:4000/api/studio/lifecycle/{strategy}` from the TradeAgent FastAPI read service (latest saved lifecycle version). **Do not invoke** `GET /api/studio/backtest` (executes code/writes evidence), `GET /api/studio/runtime-strategy-audit` (computes new results), Studio task POST or lifecycle PUT/POST. Never call orders, broker account switching, run or promote strategy code.

**Safety and validation:** Name must be strict lower-case `[a-z0-9_-]{1,64}` (no URL/path injection); `limit` must be integer 1–5, excluding booleans. URL is hardcoded loopback, request is GET-only with 10s timeout, `trust_env=False`, redirects forbidden. Fail closed on non-2xx/redirect, malformed JSON, response over **256 KB**, evidence list over **200**, invalid lifecycle strategy/version/64-char lowercase SHA-256 hash/stage/current-source type or invalid selected evidence fields. Return only fixed schema containing static source-route identifier, exact strategy/version/hash/stage/current-source match, `latest_version_only=True`, observed/returned evidence counts, truncation, up to five newest-first pre-existing evidence items and fixed warning. Each item permits only type (development/holdout/regime/paper), boolean pass/fail, normalized UTC record timestamp, and seven named finite bounded numerical metrics (Number of Trades, Total Return [%], Max Drawdown [%], Fees [bps], Slippage [bps], Spread [bps], Win Rate [%]) when present. Never forward arbitrary metrics/context, free-text summaries, hypotheses, transition operator identity/reasons, backend paths, source code or account metadata. Return empty observed list accurately if lifecycle exists but has no recorded evidence. Missing lifecycle must remain an error, not fabricated performance.

**Semantics:** Existing evidence is not the full stored backtest report/equity curve, cannot attest broker execution or profit, and lifecycle `stage`/`current_source` do **not** confer permissions to trade or execute. The backend may write API request telemetry even for domain-read GET; do not misrepresent as zero-disk-write.

**Acceptance gate:** Confirm exact PR branch SHA; only `backend/chatgpt_mcp_readonly.py`, `backend/tests/test_chatgpt_mcp_readonly.py`, `docs/CHATGPT_READONLY_MCP.md`, and this roadmap changed; strict mocked upstream/SDK three-tool allowlist tests; `python -m pytest backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_studio_v2.py backend/tests/test_strategy_lifecycle.py -q`; complete `python scripts/validate.py` backend regression/frontend build; clean `git diff --check origin/main...HEAD` and worktree; matching exact-head GitHub CI backend and frontend.

**Local field test:** On already-running, loopback-only backend 4000 (no broker/account state changes), restart **only** the process-identity-verified MCP gateway when safe and use actual MCP SDK v2 `ClientSession` at `http://127.0.0.1:8765/mcp` to list exactly **three** tools. Call `list_studio_saved_strategies` to choose a saved name; `get_studio_recorded_evidence` succeeds if its lifecycle is registered, and must return only the fixed output fields. If the chosen strategy is not registered, an explicit error is acceptable field evidence of missing persisted lifecycle; the presence of the file alone does not prove a lifecycle record. Never create/backtest/promote a strategy merely to populate a test. Use the SDK's `CallToolResult.is_error` rather than camelCase `isError`, and do not print raw upstream lifecycle JSON with user/operator-sensitive context. Verify the gateway safely stops after tests.

**Release discipline:** Wait for exact-head local field evidence and CI before marking verified in roadmap/work log, then complete final roadmap-only release-commit validation and CI, merge and clean-sync local main before choosing the next item. Do **not** tunnel this unauthenticated local gateway to Work, ChatGPT cloud, Codex or a public plugin without a separately authorized HTTPS/authentication/allowlist review.

**Verified implementation and real field test (2026-11-20):** Operator Windows checked that local and remote PR branch were both exactly `8d4d1d4121f6306826de22a2d5efa5de87d0dff2`, with only the expected gateway, MCP tests, MCP guide, and roadmap modified. Focused `python -m pytest backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_studio_v2.py backend/tests/test_strategy_lifecycle.py -q` succeeded (**131/131**); `python scripts/validate.py` passed full backend regression plus frontend Vite production build (**707 modules**), and diff/worktree were clean. GitHub Actions **CI #667** (run `44707369177`) completed successfully on this exact commit with both Python 3.12 backend and Node 22 frontend jobs green. A real local MCP SDK v2 client connected to `127.0.0.1:8765/mcp` while the research-only TradeAgent API ran on loopback port 4000, discovered exactly `get_ctrader_candles`, `list_studio_saved_strategies`, and `get_studio_recorded_evidence`; the catalog returned **12** saved strategies. It found an existing registered lifecycle for `ema20_50_xauusd_m5_research` and called `get_studio_recorded_evidence` read-only. The tool returned **2 observed / 2 selected** existing evidence entries. The live client confirmed the exact projected schema and values—including version, hash, stage, source-match, evidence counts, evidence types, pass/fail, UTC timestamps and whitelisted numeric metrics—against the actual backend lifecycle read, without logging raw free-form lifecycle content. The process-owner-verified MCP gateway stopped cleanly (PID **42040**); no new backtest, broker operation, lifecycle mutation or remote exposure occurred.

**Final release evidence accepted (2026-11-20):** On the roadmap-evidence commit `2abe64fe3e3ca7f8654887325fa1ee8e1a265641`, operator Windows exact-local/remote SHA and four-file scope passed, focused MCP/Studio/lifecycle **131/131**, full backend and **707-module** frontend, clean `git diff --check` and worktree. Exact-head GitHub CI **#668** (run `44786576339`) completed successfully on Python backend and Node frontend jobs. The prior live SDK field test also passed on implementation head. This verifies the functionality of §27; **before PR #157 merge**, the final status-only roadmap commit requires new exact-HEAD local/CI release verification. After merge, operator fast-forward-syncs clean local `main`; no next item before that checkpoint. The gateway remains unauthenticated loopback-only; historical research metrics and lifecycle stage do not authorize trading or provide cloud ChatGPT/Work/Codex access.

---

## 28. Field-verified item — private local desktop plugin package with disciplined daily research skill (2026-11-21; release pending)

**Status:** ✅ Implementation and genuine Windows desktop plugin-host MCP attachment **field-verified** on PR #158 implementation head `a50d6b4b8f495dee481c29e70ac1fc3008e8dfc7`; publication/merge **pending final documentation-commit Windows and GitHub CI gate**. Work began from clean main `0daad454eb11d19d898efc2fd9af6c5eba0a93bc` following PR #157 and merge CI #670. This validates a **private locally executing desktop plugin only**, not cloud Work, live market availability, a remote connector or trading permission.

**Order justification:** Roadmap §21 tool progression (A) market candles, (B) bounded saved strategy catalog and existing completed research evidence are released. The next item is §21(C): a **private disciplined daily US30/Dow-first research skill** (XAUUSD second; optional US500 confirmation) with a genuine **NO TRADE** outcome, packaged with the previously vetted read-only local TradeAgent MCP tools. Do not expand to further APIs, historical SMC code, simulation writes or cloud tunnel here.

**One coherent deliverable:** Add a portable local plugin under `plugins/tradeagent-research` with `plugin.json`, `mcp.json`, and `skills/daily-desk/SKILL.md`, plus a repo-local marketplace `.agents/plugins/marketplace.json`, offline package/SDK contract tests, and a clear Windows local desktop test guide. The MCP client URL is **only** `http://127.0.0.1:8765/mcp`. The already shipped gateway stays the sole server and must still list exactly `get_ctrader_candles`, `list_studio_saved_strategies`, `get_studio_recorded_evidence`. The plugin may not self-start brokers, the trading engine or lifecycle jobs. No new Python gateway tool or FastAPI route in this PR.

**Skill contract:** One minimal, repeatable research brief with as-of/source freshness and missing-data fields, previous-session H1/M15 structure, confirmed event/risk context (otherwise `unverified`), US30 primary conditional plan and invalidation, XAUUSD secondary, optional US500 confirmation, explicit `NO TRADE` on stale/missing/contradictory data and a manual operator checkpoint. MCP does not supply a news calendar, Dow-component fundamentals or tick 5 data; do not invent them. Hypotheses and stored evidence are historical research, not broker readiness. Do not send secrets to a model, expose local services, trigger execution or promise profit.

**Security:** Desktop-only explicit operator installation/permission; manifest has `Read` capability, local executor requirement and one local Streamable HTTP upstream limited to loopback, with no auth metadata or credential headers (the local host rejects server-level `extensions`). Local processes can still reach it; no public bind, tunnel, OAuth simulation, credential collection, auto-start or remote-cloud Work access. Any future Secure MCP Tunnel/HTTPS must be separately authorized and reviewed (authentication, least privilege, rate limits, data scope, user visibility). The repo plugin source is not the same as the old `chatgpt-trading-strategy-assistant` project or a second SMC engine.

**Acceptance:** Exact branch SHA and expected file scope, `python -m pytest backend/tests/test_tradeagent_desktop_plugin_package.py backend/tests/test_chatgpt_mcp_readonly.py -q` (SDK v2 allowlist and package contracts), full `python scripts/validate.py` backend regression/frontend production build, `git diff --check origin/main...HEAD` and clean tree, matching exact-head GitHub CI. Then **real operator-host ChatGPT Desktop/Codex local marketplace discovery and plugin skill invocation** on existing loopback research backend; prefer registered Studio catalog/evidence with no broker boot, and require honest `NO LIVE DATA / NO TRADE` if fresh market candles cannot be verified. If the plugin cannot be discovered or host features are unavailable, log a clear block rather than substitute the Python SDK test as proof of full installation. Never expose a tunnel just to make acceptance pass.

**Release discipline:** One draft PR at a time. Review the operator's Windows tests and actual local plugin host output before marking this section verified, then update this roadmap/work log, run exact-final-status SHA Windows tests and CI, merge and clean-sync main. Cloud ChatGPT Work connector, secure tunnel and public plugin distribution must remain **separate future items**, not side effects of this PR. See `docs/TRADEAGENT_PRIVATE_DESKTOP_PLUGIN.md`.

**Verified Windows implementation/host field evidence and work log (2026-11-21):** On `a50d6b4b8f495dee481c29e70ac1fc3008e8dfc7`, operator Windows focused plugin/MCP contract tests passed and `python scripts/validate.py` passed the complete backend suite plus TypeScript/Vite frontend production build (**707 modules**); `git diff --check` passed and git working tree was clean after commit/push. Matching exact-implementation-head GitHub Actions **CI #672** (run `44934254438`) completed successfully for Python 3.12 backend and Node 22 frontend. The Codex host log had identified a concrete MCP attachment parser error, `unknown field 'extensions', expected 'url' or 'headers'`. Removing *only* server-level `extensions.com.openai.auth` from `plugins/tradeagent-research/mcp.json` preserved the existing `streamable-http` transport and loopback `127.0.0.1:8765/mcp` URL; plugin-level manifest extension and read-only permissions were unchanged.

The operator used the supported desktop uninstall/reinstall process. The installed `~/.codex/plugins/cache/tradeagent-local/tradeagent-research/0.1.0/mcp.json` then **matched repository SHA256 exactly** (`36B79D1DF6D2CE7DD0494F74DE2B2FE1385E4BA9F746F1710541A064A6755E7E`), exposing only `type,url` keys instead of stale `extensions,type,url`. **Crucially, in a fresh local desktop plugin task, the operator reported a genuine call through the plugin's *attached native MCP tool*** (not a standalone Python SDK or HTTP fallback): exactly `get_ctrader_candles`, `get_studio_recorded_evidence`, `list_studio_saved_strategies` were available, and `list_studio_saved_strategies` returned **12** names without truncation (`daily_close_trend`, `daily_close_trend_safe`, `dctn`, `ema20_50_xauusd_m5_research`, `meme_coin_short`, `rsi`, `sma`, `sma20_200_pullback`, `sma20_200_pullback_daily_bias`, `smc`, `smc_new`, `us500_ny_orb_m15_v1`). No broker connection, backtest, strategy changes or trades occurred. **The native plugin-host attachment acceptance is now met.** Earlier successful SDK-only probes are separate evidence and were never counted as host attachment.

**Final release gate still open:** this status/work-log documentation commit must pass exact-new-HEAD Windows focused tests and `python scripts/validate.py`, clean tree, expected doc-only scope, `git diff --check origin/main...HEAD`, and matching GitHub CI backend/frontend before PR #158 leaves draft/merges. After merge, clean fast-forward local main; only then consider the next roadmap item. This acceptance does **not** add live market-data guarantees, broker permission, a public tunnel, cloud ChatGPT Work access or a separately published plugin.

---

## 29. Released — bounded, redacted saved-strategy source inspection over private MCP (2026-11-22)

**Status:** ✅ **Released and operator clean-synchronized.** Native Windows plugin field acceptance passed on implementation head `381c5ed56923383549d7627c178bb88b3cf237c6`. Final release head `b6b49c976b0c796adf78232f2b06fee43ecc6c60` passed exact-head operator Windows focused and full regression (frontend **707 modules**, clean tree/expected docs-only release delta) plus GitHub CI **#684** (both jobs green). PR #159 was squash-merged as `69ed806e4338743a9de23bd7135560bd64926b62`, and the operator confirmed local `main == origin/main` at this exact commit with a clean worktree; post-merge GitHub main **CI #685** also succeeded. The four-tool local plugin remains **read-only**, with no strategy writes, backtests, cloud Work access or broker actions.

**Exact objective and implementation scope:** Add **one** read-only MCP tool `inspect_studio_saved_strategy(strategy: str)` to the established `backend/chatgpt_mcp_readonly.py` gateway, reusing only the existing `GET http://127.0.0.1:4000/api/studio/strategy-file/{strategy}` route. Retain the other three tools unchanged. Update strict isolated MCP tests, the local desktop plugin contract/skill and version (`0.1.1`), and operator documentation. No new backend API route, account/broker/runtime modification, frontend changes, saved strategy edits, source execution or Studio task/backtest call.

**Explicit §25 audit closure / privacy decision:** The old Strategy Studio endpoint exposes **unbounded raw source**, so this MCP implementation must never forward raw response fields. Accept only exact lower-case saved strategy names `[a-z0-9_-]{1,64}` (fail before network), hard-code loopback GET, `trust_env=False`, `follow_redirects=False`, 10-second timeout, reject HTTP errors/redirects/JSON mismatches and responses over **48 KB**. Require response `strategy` and `filename` to match the exact requested name, UTF-8 source at most **16 KiB / 400 lines**, reject invalid/control-character or unparsable input. `ast.parse`/`ast.unparse` may only transform source, **never execute** it: remove comments and original formatting, mask *all* string/bytes literals, mask numeric literals with absolute value over 1000, cap the reconstructed preview to **24 KB**, and return only fixed fields (source-route label, validated strategy and filename, SHA256 of raw source, byte/line counts, presence of top-level `signals`, redaction mode, bounded structural preview and warning). Return no upstream `cwd`, path, auth/account metadata, user notes or error body. **Not a complete secret scanner**: identifiers/structure and small numeric literals can still be sensitive; operator must explicitly request inspection and treat code as untrusted instructions. For full code, use trusted local Strategy Studio/Codex, not an MCP raw-source export.

**Security and acceptance:** MCP remains unauthenticated **localhost only** `127.0.0.1:8765/mcp`, never public Work/cloud or exposed via tunnel. Existing strategy/hypothesis/lifecycle state cannot be mutated via this tool; no `GET /api/studio/backtest` (stateful despite GET), Studio tasks POST, lifecycle changes, orders, broker selection, or automatic engine startup. Require exact-four-tool SDK allowlist; focused mocked network/malformed input/size/redaction/secret non-disclosure tests; package contract; exact branch/remote SHA and **expected eight-file PR scope** (gateway, both focused test files, plugin.json, daily-desk skill, MCP guide, private plugin runbook, roadmap); operator Windows `python -m pytest backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_tradeagent_desktop_plugin_package.py -q`, then full `python scripts/validate.py` backend/frontend regression and `git diff --check origin/main...HEAD` with clean tree; matching exact-HEAD GitHub CI. After these tests, only the operator may verify actual native desktop MCP attachment after a supported plugin refresh/reinstall and a safely owner-verified gateway restart if needed. Field smoke must request a saved source preview and verify it does not include raw literals/comments, execution or secrets; a blocked local host is **not** a pass. No automatic trading/broker connection to make tests pass.

**Release order:** Keep the PR draft until Windows tests, host smoke and implementation CI pass. Then append real field evidence/work-log verification on the same branch; run final docs-status-head Windows focused/full tests and exact-head CI before merging. After merge, cleanly synchronize local main. Only after this item is fully closed should the roadmap consider supervised draft creation (a **write** capability with separate explicit opt-in), backtesting, results or readiness assessment; do not combine them in this PR.

**Windows implementation and native desktop host field acceptance (2026-11-22):** The operator validated exact local/remote PR implementation SHA `381c5ed56923383549d7627c178bb88b3cf237c6` and all **eight expected files** with a clean tree. Focused `test_chatgpt_mcp_readonly.py`, `test_tradeagent_desktop_plugin_package.py` and `test_studio_v2.py` passed 100%; `python scripts/validate.py` passed the complete backend suite and frontend TypeScript/Vite build (**707 modules**); `git diff --check origin/main...HEAD` passed. GitHub Actions exact-head **CI #682** (run `44945941684`) completed **success** on both Python 3.12 backend and Node 22 frontend jobs. The operator's pasted terminal transcript additionally contained a separate accidental partial re-paste causing independent PowerShell parsing errors **after** the successful complete block; it did not alter the clean committed branch or the successful validation.

**Real plugin-host field test (2026-11-22):** Operator used the supported desktop plugin installation/refresh. Windows verified cached **`0.1.1`** `plugin.json` SHA256 equals repository source. The already-running research backend had an existing loopback port-4000 listener; the process-owner-verifying `scripts/local-mcp-lifecycle.ps1` safely stopped only owned gateway PID **22856** and restarted the local read-only gateway on `127.0.0.1:8765/mcp`, reporting new PID **12360**. In a **genuine native plugin-attached MCP invocation**, not a fallback Python SDK or direct HTTP client, the desktop task discovered exactly four tools: `get_ctrader_candles`, `get_studio_recorded_evidence`, `inspect_studio_saved_strategy`, and `list_studio_saved_strategies`. Native `inspect_studio_saved_strategy(strategy="us500_ny_orb_m15_v1")` **succeeded** (`isError: false`) and returned reported `source_sha256=77f6b978e19754e92c0ece72576f04a0ff38e1b5a7db7c1b0dffcf5afb70b633`, **2,320 source bytes**, **63 lines**, a detected top-level `signals` entry point, `preview_mode=python_ast_without_comments_or_string_literals`, and a successfully returned bounded sanitized preview. The operator did not paste the actual source or full preview. No strategy execution, backtest, save, modification, broker connection, account action or trade was initiated. This verifies **native attached plugin functionality**, not full secret-scanning effectiveness, runtime eligibility or the availability of future strategy-write/backtest tools.

**Remaining exact-final-head release gate:** This status/work-log documentation change must undergo the same **exact new commit** local/remote SHA check, focused MCP/Studio/plugin tests, full backend/707-module frontend regression, clean eight-file PR scope and `git diff --check origin/main...HEAD` / clean tree checks, plus **matching exact-new-HEAD GitHub CI backend/frontend success**. Only then mark PR #159 ready, merge, fast-forward-sync a clean local `main` and proceed to the next roadmap item. Retain localhost-only/Read capability and independently authorize all future writes, broker connections or research backtests.

---

## 30. Released — conversational Strategy Studio draft-creation write-contract audit (2026-11-22)

**Status:** ✅ **Released, merged and locally synchronized** as PR #160, squash-merge `8828496d7e3aa12a67fe16edd9f9d5f8cc9cc5f2`. Operator final Windows validation on documentation release head `113cf3b0d4a6efbd5154782224eb7d147614f7ed` passed exact local/remote SHA, expected roadmap-only release change, focused tests, complete backend and **707-module** frontend build, clean diff/tree. Exact-final-head GitHub CI **#687** passed both jobs; PR merged, operator fast-forwarded clean local `main == origin/main`, and post-merge main **CI #688** completed successfully. **This was a documentation-only safety audit; no new MCP tool, strategy-save endpoint, lifecycle mutation or plugin permission was implemented.**

**Why this intermediate item is necessary:** The user wants ChatGPT/Codex to create new TradeAgent research strategies conversationally, but the existing v0.1.1 private desktop plugin has only four read-only MCP tools and declares `Read` permission. Current `POST /api/studio/tasks` includes broad chat/generate, save, backtest and optimize task routing; `_save_strategy_code` normalizes names and performs unconditional `write_text`, silently **overwriting existing saved files**, then calls `ensure_lifecycle` (persistent SQLite mutation). The local MCP gateway is **unauthenticated loopback**, not permission to add arbitrary client-accessible writes. Neither a model-supplied `approved=true` nor the existing Read manifest is adequate authorization for a save.

**One deliverable:** Read and document the live implementation of `backend/api/router.py`, `backend/services/studio_tasks.py`, `backend/services/strategy_policy.py`, `backend/services/strategy_lifecycle.py`, the current MCP gateway/plugin and the existing Studio read audit. Publish `docs/CHATGPT_STUDIO_DRAFT_WRITE_CONTRACT_AUDIT.md` with a narrowly scoped, explicitly operator-reviewed **non-mutating draft-preflight** plan first, and **separate future** create-exclusive, hash-bound one-time local authorization, race-safe overwrite protection, lifecycle/DB consistency, error-handling, permissions and validation gates. Do not change or enable any runtime/backend/MCP/plugin capability in this PR. Correct the historical §29 release-pending status to the confirmed merged and locally synchronized state.

**Proposed next ordering, only after this audit is tested/released:** (1) independently scoped deterministic no-write source/name policy preflight with bounded metadata and no LLM fallback, file save or broker access; (2) separate opt-in **create-only** draft write with true operator authorization bound to name/source fingerprint, no overwrite and no automatic execution; (3) independently gated research backtesting and results/review; (4) future optional supervised Demo eligibility, never automatic trading. All code scopes must receive their own PR, operator Windows local tests, exact-head CI, field acceptance and clean main synchronization.

**Audit acceptance:** Verify exact PR branch and only **two expected documentation files** (`docs/CHATGPT_STUDIO_DRAFT_WRITE_CONTRACT_AUDIT.md`, this roadmap) have changed. Operator Windows focused `python -m pytest backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_tradeagent_desktop_plugin_package.py backend/tests/test_studio_tasks_v2.py -q`; full `python scripts/validate.py` backend regression/frontend production build; clean `git diff --check origin/main...HEAD` and worktree; matching GitHub CI on exact PR head. Since this item changes no code, do **not** restart the running MCP gateway, request plugin reinstall, create a strategy or connect to broker for field validation. Review operator output and CI before final evidence update; then repeat exact-final-status-head Windows/CI gates, merge and clean-sync main before any code implementation of the preflight.

**Operator Windows implementation validation and work-log evidence (2026-11-22):** The operator fetched new branch `docs/studio-mcp-draft-write-contract-audit`, verified exact local/remote head `3e301c7fdce9a722f1551fbe23fd47f90f7b8e31` and the expected **two documentation files only**, from main baseline `69ed806e4338743a9de23bd7135560bd64926b62`. With broker/Ollama/event-intelligence/legacy startup disabled for tests, focused `test_chatgpt_mcp_readonly.py`, `test_tradeagent_desktop_plugin_package.py` and `test_studio_tasks_v2.py` tests **all passed (100%)**. `python scripts/validate.py` passed the full backend regression and frontend `tsc -b && vite build` (**707 modules**). `git diff --check origin/main...HEAD` passed, and the operator confirmed a clean worktree and exact tracked branch. GitHub Actions **CI #686** (run `45023733293`) on the **same exact SHA** completed **success** with Python 3.12 backend tests and Node 22 frontend build both green. This verifies the **accuracy and delivery of the audit/documented contract**, not the safety of an unimplemented write gateway or any strategy creation capability.

**Final release gate pending:** This roadmap evidence update is a new documentation-only commit. Require operator exact-new-head fetch/switch/pull, confirm `docs/TRADEAGENT_ROADMAP.md` is the **only** change since validated `3e301c7fdce9a722f1551fbe23fd47f90f7b8e31`, repeat focused tests, full regression/frontend build, clean diff and worktree, and matching exact-head GitHub CI backend/frontend success. Only then ready PR #160, squash-merge, and operator clean-sync local main. Do **not** implement or expose the preflight/write tool on this audit PR; it is the next independently scoped roadmap item.


---

## 31. Released — operator-reviewed, non-mutating Strategy Studio draft preflight (2026-11-22)

**Status:** ✅ **Released, merged and locally synchronized** as PR #161, squash-merge `62f831aaf7e20567b1bee9b302496fec929ea567`. Exact-final-status HEAD `92bf03126224a98816aa809787ee68e64704c644` passed focused MCP/plugin/Studio tests, complete backend regression, 707-module frontend build, clean eight-file PR scope/tree and exact-head GitHub CI **#691** (both jobs success). Operator fast-forwarded clean local `main == origin/main` to merge commit `62f831aaf7e20567b1bee9b302496fec929ea567`; post-merge main **CI #692** completed success. Native desktop discovery and non-mutating synthetic-source preflight were field accepted as detailed below. The plugin remains **Read-only** with no strategy saving, execution or trading permission. Baseline is the operator-confirmed, clean-synchronized `main == origin/main` at `8828496d7e3aa12a67fe16edd9f9d5f8cc9cc5f2`, following §30 PR #160 and green post-merge CI #688. There were zero open PRs at the start of this item. This is the **single, smallest scoped follow-up** expressly proposed by the released §30 audit in `docs/CHATGPT_STUDIO_DRAFT_WRITE_CONTRACT_AUDIT.md`. The user wants eventual conversational strategy creation and backtesting, but this item only validates a candidate **without saving, executing or trading**.

**One coherent deliverable:** Register one local-only, **read-only** MCP tool `validate_studio_strategy_draft(strategy: str, source: str)` alongside the existing four approved research tools in `backend/chatgpt_mcp_readonly.py`. It accepts **only explicitly operator-reviewed proposed Python code and a new saved name**. Enforce strict **lower-case** `[a-z0-9_-]{1,64}` naming without rewriting identifiers, UTF-8 source at most **16,384 bytes / 400 lines**, and fail closed on invalid input/control characters. Reuse existing `backend.services.strategy_policy.validate_strategy_source` deterministically with `ast` parsing; **never evaluate/import/execute source**, infer performance, invoke a code-generator/LLM fallback, create files/directories, or register a lifecycle.

**Existence checks and fail-closed output:** To avoid false name-availability claims, check only the already-vetted, fixed-loopback GET saved-file catalog (`list_studio_saved_strategies`) and an exact-name `GET /api/studio/lifecycle/{strategy}` **status** check (200 means existing; 404 means absent; other/redirect/oversized results block). Fail closed on unsafe/oversized/truncated catalog, missing backend or existing saved file/lifecycle. Return only a fixed small envelope: requested validated name, `ready_for_operator_review`, SHA256 of **canonical policy-normalized source bytes** (trimmed surrounding whitespace + one final LF, compatible with current lifecycle `source_hash` convention), canonical byte/line counts, per-source status flags, blocker codes and fixed risk warning. Never echo raw source, filesystem paths, lifecycle responses, credentials, internal error bodies or sensitive exceptions. A checked-free name is **only a timestamped snapshot, not a reservation**; subsequent creation must recheck atomically.

**Private plugin and security:** Bump only private desktop `plugins/tradeagent-research/plugin.json` to v**0.1.2** and update its Daily Research Desk skill, offline contract tests, read-only MCP docs and desktop field-smoke runbook. Keep `mcp.json` loopback-only, plugin manifest `capabilities=["Read"]`, five approved non-mutating MCP tools and original broker/Strategy Studio routes unchanged. No public tunnel, cloud Work exposure, HTTP POST, file save, lifecycle write, broker start, account switch, backtest, strategy promotion or trade. User-provided code can still appear in cloud model/chat context; do **not** submit secrets or proprietary code for field tests.

**Operator acceptance gates:** Exact branch/remote SHA and expected **eight-file scope** (`backend/chatgpt_mcp_readonly.py`, `backend/tests/test_chatgpt_mcp_readonly.py`, `backend/tests/test_tradeagent_desktop_plugin_package.py`, `plugins/tradeagent-research/plugin.json`, `plugins/tradeagent-research/skills/daily-desk/SKILL.md`, `docs/CHATGPT_READONLY_MCP.md`, `docs/TRADEAGENT_PRIVATE_DESKTOP_PLUGIN.md`, this roadmap). Focused `python -m pytest backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_tradeagent_desktop_plugin_package.py backend/tests/test_studio_tasks_v2.py backend/tests/test_studio_v2.py -q`, complete `python scripts/validate.py` backend/TypeScript frontend regression, `git diff --check origin/main...HEAD`, clean worktree and **matching exact-head GitHub CI**. Verify invalid name/code/policy/no network, name and lifecycle collisions, incomplete/unsafe catalog, 2xx/404/redirect/unavailable lifecycle status, no echoed source/secrets, hash normalization equivalence and **exact five-tool SDK registration**. Do not falsely claim standalone test code proves desktop host attachment.

**Real desktop field acceptance only after Windows/CI checks:** Operator refreshes plugin v0.1.2 through supported desktop UI (no manual cache edits), validates installed manifest SHA256, and safely restarts **only the owned local MCP listener** if needed; no normal broker-starting app launcher. In fresh local desktop task, discover exactly **five native attached tools** and call preflight with a *synthetic public sample* and a demonstrably unused name. A valid response has the checks passed, a canonical source hash and **no source echoed**; no file/lifecycle created. A blocked result is an honest block, **not** a successful validation. Record real operator Windows/field evidence and matching CI, then update roadmap/work log in the same draft PR; repeat exact-final-doc-status-head Windows and CI before ready/merge and clean local-main synchronization. The next separately authorized item will be create-exclusive, explicitly operator-approved draft saving—not part of §31.

**Windows + exact-head CI implementation evidence (2026-11-22):** Operator checked out `feat/studio-mcp-draft-preflight` from baseline `8828496d7e3aa12a67fe16edd9f9d5f8cc9cc5f2`. An initial focused run on `4c1fbe048fb3e1a5b36f527a014d298d1aff877f` failed **seven** cases because a test falsely treated the word `sensitive` in the tool's *fixed safety warning* as leaked backend data. On the **same PR** `0d9698385d514da4cf620fb689d3d155a4806d7c` changed **only two test assertions** to check full private fixture phrases. Operator fast-forwarded to this exact remote/local head and verified the one-file corrective delta; focused MCP/plugin/Studio tests **100% passed**, `python scripts/validate.py` complete backend tests **100% passed**, frontend TypeScript/Vite build **707 modules**, clean diff and worktree. Matching GitHub Actions **CI #690** (run `45035643962`) passed Python 3.12 backend and Node 22 frontend jobs; eight expected PR files unchanged.

**Actual native desktop / local MCP field acceptance (2026-11-22):** Fresh desktop task initially exposed only **four** tools. Read-only Windows diagnosis verified **installed v0.1.2 plugin** and all three source/cache file SHA256 matches, process-owner-verified local MCP gateway `127.0.0.1:8765` PID **9804** (`tradeagent-v2` Python module) and correct branch. A separate non-mutating MCP SDK handshake verified **exactly five tools** both in local `create_server().list_tools()` and on the already-running Streamable HTTP gateway, isolating the initial missing tool to desktop attachment/discovery state. After a fresh desktop host session the operator reported all **five native attached tools** and one native `validate_studio_strategy_draft` invocation for synthetic `mcp_preflight_us30_demo_20261122`, initially **blocked** with `source_policy_rejected`; no catalog/lifecycle lookup was performed on that attempt. The repository's deterministic source-policy check then **passed** on the intended minimal pandas `signals(df)` source, confirming **78 canonical UTF-8 bytes, 4 lines, SHA256 `2eb2abe42068712dc216dc7ec45d3780f6f07a8bc739edc12462e4c039057d0c`** (local offline code validation, **not the first blocked native response**). After re-supplying source with the exact intended newlines, the operator **reported a successful native preflight**: `ready_for_operator_review=true`, **no blockers**, saved-file catalog and lifecycle checks both passed. The final user-reported summary did **not include** the native tool's SHA256/count fields, so those remain **unverified as native response fields**, despite the independently computed offline canonical hash. Operator reported no save, source execution, backtest, broker connection or trade. Do not imply that code acceptance proves economic correctness or that checked-free names are reserved.

**Final exact-release-head gate:** This evidence/work-log change is **documentation only**, but creates a new PR HEAD. Operator must fetch/switch/pull the **exact new commit**, confirm the only change relative to implementation-validated `0d9698385d514da4cf620fb689d3d155a4806d7c` is `docs/TRADEAGENT_ROADMAP.md`, run the same focused MCP/plugin/Studio tests and full `python scripts/validate.py` backend/frontend regression, verify clean eight-file PR diff, `git diff --check` and worktree, and match new-HEAD GitHub CI backend/frontend success. If the native host's final response metadata can be retrieved without invoking another test, record its fingerprint/count and absence of source echo; do **not** invent those fields. Only after final-head gates should PR #161 be marked ready, squash-merged and local `main` clean-synchronized. The next item is independently authorized create-exclusive saving, **not enabled by this read-only preflight**.

---

## 32. Active next item — independently operator-approved, create-only Strategy Studio draft save (2026-11-22)

**Status:** ✅ **Roadmap §32 implementation VERIFIED after operator Windows validation and matching GitHub CI #697; release/merge pending final status-head gate.** This remains strictly a separate local-console, create-only capability, **not exposed as MCP/HTTP**, and no real strategy save was authorized or performed for acceptance. §31 PR #161 is fully merged and operator confirmed clean synchronized local `main == origin/main` at `62f831aaf7e20567b1bee9b302496fec929ea567`; exact main post-merge CI #692 passed and there were zero open PRs before this item. This is the first independently scoped part of the draft-creation write contract from §30. Only one authority model is introduced here: **manual, local-console, create-exclusive save**; the existing five-tool private plugin remains entirely Read-only.

**Rationale for narrow operator-owned CLI before any writable agent:** The local MCP gateway `127.0.0.1:8765/mcp` has **no authentication** and cannot safely accept a generic `save_strategy` tool, an AI-provided `approved=true` flag or a bearer token presented by an untrusted agent. Existing `POST /api/studio/tasks` can silently overwrite saved strategies through `_save_strategy_code`, and its chat route can trigger generation/backtesting. Do **not** expose it. An independently launched terminal owned by the operator can require the human to inspect exact source and type the full name + SHA256 before a new draft is saved; **that terminal is not an MCP tool, server-side approval service or an arbitrary-local-code security boundary**. Later, if desired, a separately evaluated authenticated/hash-bound one-time authorization service and explicitly permissioned desktop write plugin can be built; this PR must not claim that conversational write access already exists.

**One deliverable:** Add `backend/services/studio_draft_create.py` plus a deliberately interactive CLI `python -m scripts.approve_studio_draft --name <new_name> --source-file <reviewed.py>`. No `--yes` flag, redirected STDIN/STDOUT, remote HTTP/MCP endpoint, LLM fallback, broker or automated invocation. Enforce exactly the §31 lower-case naming and 16 KiB/400-line deterministic AST source policy, canonicalized LF source and SHA256; require a human in the terminal to type **exact name + full canonical SHA256 within 120 seconds**, once, before any file/database mutation. Refuse unreviewed, invalid or oversized source without including raw Python in output.

**Exclusive file/database contract:** Before file creation, start SQLite `BEGIN IMMEDIATE` and refuse an existing `strategy_lifecycles` name (even if its file was deleted). Only the fixed existing `backend/strategies_generated` directory may be used; reject symlink directory and invalid names. Use OS `O_CREAT | O_EXCL` exclusively on `<name>.py` so parallel calls cannot overwrite existing files or symlinks. Write precisely the approved canonical source bytes and `fsync`, then insert only a **single version 1, stage `draft`** lifecycle record with matching hash/default gates and commit. If write/insert fails before COMMIT, rollback the DB and remove **only the just-created inode**; if COMMIT started or its outcome is ambiguous, fail closed with `manual_reconciliation_required` and **never delete blindly or retry**. A sudden process crash between file save and DB commit is not fully atomic across SQLite/filesystem; it may require manual reconciliation. No current saved strategies or historical lifecycles may be overwritten, re-versioned, executed or backtested.

**Security and acceptance:** Scope just new local draft service/CLI, isolated regression tests, `docs/CHATGPT_STUDIO_LOCAL_DRAFT_APPROVAL.md` and this roadmap. Unit tests must use **temporary** strategy directories plus isolated pytest SQLite DB, cover no-console/incorrect/expired approval, exact hash, policy/line/byte/control limits, file and DB name collisions, parallel create race, insert/write failure compensation, uncertain commit, and unchanged five-tool native plugin allowlist. Neither a synthetic nor real strategy should be written to the operator's live saved strategies to pass this PR. Focused Windows `python -m pytest backend/tests/test_studio_draft_create.py backend/tests/test_strategy_lifecycle.py backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_tradeagent_desktop_plugin_package.py -q`; then full `python scripts/validate.py` backend regression/TypeScript frontend build, expected five-file PR scope, `git diff --check origin/main...HEAD`, exact local/remote SHA and clean worktree, and matching exact-head GitHub CI. Record operator validation and CI in this roadmap/work log, then repeat final documentation-head local/CI gates before any merge. No plugin upgrade or MCP restart required: **this PR intentionally adds no new registered research or write tool**.

**Release and future sequencing:** After final local + CI success, ready/merge the PR, operator fast-forward clean local main and check post-merge CI. The separately reviewed subsequent item may propose **proper server-side one-time operator approval plus a distinct Write-capable integration** with no authority granted to the current unauthenticated Read-only plugin; do not skip approval, privilege isolation or race safety to deliver a seemingly convenient one-click save. This CLI is an opt-in, human-owned stepping stone, not the final conversational write gateway.

**Operator Windows implementation validation and GitHub CI evidence (2026-11-26):** On the dedicated PR #162 branch `feat/studio-operator-only-draft-create` from verified clean `main` baseline `62f831aaf7e20567b1bee9b302496fec929ea567`, the initial Windows focused Strategy Studio/lifecycle/MCP/plugin tests passed **100%**, `python scripts/validate.py` passed the full backend regression **100%**, and frontend `tsc -b && vite build` built **707 modules**. The first `git diff --check` revealed one trailing blank line in this roadmap, so validation stopped without a false success claim. Commit `079abf12ba01df434c6c5ba4142a69f940c703eb` corrected **only that trailing blank line** relative to `117480776706ded0d436e0be0e3bd005019602c7` (GitHub compared one file, zero additions/one deletion). On that exact corrected commit, the operator fast-forwarded the branch, confirmed the single-file correction and **all five expected PR files**, reran focused tests **100% passed**, the full backend regression **100% passed**, and the frontend production build (**707 modules**, Vite 7.3.1) passed; `git diff --check origin/main...HEAD` passed, the final worktree was clean, and `HEAD == origin/feat/studio-operator-only-draft-create == 079abf12ba01df434c6c5ba4142a69f940c703eb`. Independent GitHub Actions **CI #696** (run `45079408775`) completed **success** on this exact commit; Python 3.12 backend tests and Node 22 frontend build **both passed**. Tests use isolated temporary strategy paths/SQLite; the operator did **not** run the manual CLI against real saved strategies. This evidence verifies the CLI implementation/tests, **not** a native ChatGPT write integration or a real operator-approved save.

**Verified final evidence on documentation head (2026-11-27):** Operator fast-forwarded the tracked PR branch from `079abf12ba01df434c6c5ba4142a69f940c703eb` to **`46db457f8ee58d3a53d4378eaeac739759dae301`**, confirmed `docs/TRADEAGENT_ROADMAP.md` was the **only subsequent change**, and verified the complete **five-file** PR scope. Operator reran focused Strategy Studio draft/lifecycle/MCP/plugin/Studio-task tests **100% passed**, complete `python scripts/validate.py` backend tests **100% passed**, frontend TypeScript/Vite production build **707 modules**, `git diff --check origin/main...HEAD` **passed**, and exact clean local `HEAD == origin/feat/studio-operator-only-draft-create == 46db457f8ee58d3a53d4378eaeac739759dae301`. Independent GitHub Actions **CI #697** (run `45912154415`) on the **same exact commit** completed **success** with backend Python 3.12 and frontend Node 22 jobs both passed. No real saved strategies or broker/trading state were modified. The human-console write boundary was verified via isolated tests, not a live operator save or native MCP write capability.

**Final release-status commit gate:** This status/work-log update itself creates a **new documentation-only GitHub commit**. Before ready/merge, operator must fetch/switch/pull its exact SHA, verify the only change since validated `46db457f8ee58d3a53d4378eaeac739759dae301` is `docs/TRADEAGENT_ROADMAP.md`, repeat focused and full regression/backend/frontend checks, verify five-file scope, clean diff and worktree, and obtain matching exact-head GitHub CI. Once all pass: mark PR #162 ready, squash-merge, operator fast-forward clean local `main`, confirm post-merge CI, and then proceed to the next separately approved roadmap item. No live strategy creation, plugin change, broker action, backtest or trade is required.

---

## 33. Active next item — local one-time operator approval ledger (2026-11-27)

**Status:** ✅ **§33 implementation verified on Windows and exact-head GitHub CI #701; final documentation-head release gate PENDING.** Independent draft PR #163 remains **unmerged**, and no MCP/HTTP write interface is enabled. Authoritative initial state: PR #162 merged as `9a26a3dcc106cfcc6de48ce5a861133c7afc965a`; operator Windows `main == origin/main` clean and exact; GitHub post-merge CI #699 succeeded for both backend and frontend, and there were **zero open PRs**. §32 human-console create-exclusive saved-draft workflow is fully closed. This is the next **smallest separate prerequisite** for the user's desired conversational Strategy Studio, **not a direct ChatGPT write integration**.

**One coherent deliverable:** Add a private **non-network** state machine `backend/services/studio_draft_approval.py` backed by a small SQLite `studio_draft_approval_requests` metadata-only table. A *proposal* validates name and source using the released §32 `prepare_candidate` and records exactly name, SHA256, unguessable 128-bit request **correlation** ID, creation/expiry times and pending/approved/consumed status — **never raw source, secrets or strategy lifecycle writes**. Cap 16 outstanding requests and 600-second pending lifetime. Request ID is **not a bearer authorization**. Explicit separate trusted-console review of a locally inspected source file requires non-redirected stdin/stdout and typing the exact name plus 64-hex source SHA256 within 120 seconds, to move pending→approved for at most 120 seconds. The test-only `consume_approved_once` primitive verifies current state, TTL and name/hash under SQLite `BEGIN IMMEDIATE`, atomically moves approved→consumed and cannot replay. **No code saving, execution or broker/backtest calls.**

**Trust boundary and non-claims:** This state machine does **not** confer human authorization on a future arbitrary model-controlled endpoint. Console `isatty` is not a defense against an adversary with arbitrary local Python execution. The existing read-only local MCP gateway remains completely unchanged at **five** tools and no Write permission, localhost itself is **not authentication**, and the new approval primitives must **never be directly exposed** on an unauthenticated loopback route. This PR includes no pending-request API, MCP plugin installation, secure OS-side approval transport, client authentication, strategy-save commit integration or user-facing write tool. These require independently reviewed next steps, including commit-time source/name revalidation, atomic/consistent approval consumption and create-exclusive file/lifecycle transaction, and denial of a model-supplied `approved=true` flag. A preflight or pending/approved request reserves no name and authorizes no backtest/trade.

**Files and tests:** Six-file scope: new `backend/services/studio_draft_approval.py`, new `backend/tests/test_studio_draft_approval.py`, new `scripts/review_studio_draft_request.py`, small `backend/storage/db.py` approval-table initialization, new `docs/CHATGPT_STUDIO_APPROVAL_LEDGER.md` and this roadmap. Isolated pytest tests exercise invalid source/name/IDs, no source persisted, outstanding cap, wrong/expired/replayed approval, noninteractive refusal, exact matching source hash, race/single winner and unchanged five read-only MCP tool allowlist. All tests use temporary source paths and isolated SQLite; no actual saved strategy or operator state may be modified for field acceptance.

**Release gates:** Operator verifies exact branch/local/remote SHA and six-file scope, runs focused `python -m pytest backend/tests/test_studio_draft_approval.py backend/tests/test_studio_draft_create.py backend/tests/test_strategy_lifecycle.py backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_tradeagent_desktop_plugin_package.py -q`, complete `python scripts/validate.py` backend tests and TypeScript/frontend build, `git diff --check origin/main...HEAD`, clean worktree, and matching GitHub exact-head CI. Record real Windows/CI evidence on the *same* draft PR, then retest exact final documentation-status HEAD before ready/merge and clean local main sync. **No operator CLI invocation on live DB, no MCP restart, no broker connection, backtest, trade or strategy save required.**

**Operator Windows and exact-head CI evidence for §33 (2026-11-27):** Initial operator validation on branch `feat/studio-local-approval-ledger` at `77b40ad6825b08f20aaf65ebf2ad35fb7e063dbf` confirmed correct clean repository/main baseline and exact six-file scope; focused pytest run stopped with **two setup/teardown errors for one test case** because pytest constructed a `PYTEST_CURRENT_TEST` environment variable exceeding the **Windows 32,767-character limit** from the 400× oversized source fixture. This was not a demonstrated approval-logic failure; the full regression properly did not run. The single-file test-only correction `3afb3ff7a99bb3b93782b802512bac3b8915aa7a` assigned seven short explicit case IDs without changing any input or assertion. Operator fast-forwarded the tracked branch to this exact SHA, confirmed **only `backend/tests/test_studio_draft_approval.py`** changed since the initial tested SHA and the entire PR remained the six expected files, and reran focused approval/draft/lifecycle/MCP/plugin tests **100% passed**, complete `python scripts/validate.py` backend regression **100% passed**, frontend TypeScript/Vite build **707 modules**, `git diff --check origin/main...HEAD` **passed**, and clean worktree with exact matching local/remote head. Independently verified GitHub Actions **CI #701**, run `46075536835`, at **the same SHA** completed **success** for both Python 3.12 backend and Node 22 frontend jobs. No actual operator approval request was created, no real strategy saved, and no broker/backtest/trading action was performed during acceptance. This verifies the local offline state machine and isolated tests, **not** an authenticated ChatGPT Desktop write capability.

**§33 final documentation-head release gate:** This roadmap verification/work-log update creates another **documentation-only commit** on the same draft PR. Operator must fetch/fast-forward the exact new head, verify its sole delta from `3afb3ff7a99bb3b93782b802512bac3b8915aa7a` is `docs/TRADEAGENT_ROADMAP.md`, verify the six-file PR scope, rerun focused tests and full `python scripts/validate.py` backend/frontend, pass `git diff --check` and clean worktree, and compare against new-head GitHub CI. Only when these final exact-head gates pass may PR #163 be marked ready, squash-merged, operator clean-sync main, and post-merge CI checked. No manual approval CLI, broker connection, strategy save or trade is required.

---

## 34. Active next item — offline approval-bound create-only research draft commit (2026-11-28)

**Status:** ✅ **§34 implementation verified on Windows at exact GitHub CI #704 head; final documentation-head release validation PENDING.** Draft PR #164 remains **unmerged**. No new MCP/HTTP write endpoint or trading authority is enabled. Starting authoritative state: operator clean-synchronized local `main == origin/main == 757eb1cb8d3473e0a22b9b2d17900d6f7037a97c`, GitHub PR #163 merged, post-merge CI #703 passed backend Python 3.12 and frontend Node 22, and there were **zero open PRs**. §33 offline approval ledger is complete and closed. The **next unfinished constraint** is to combine the human approval record with the §32 exclusive draft saver without a replay or race between approval consumption and lifecycle registration.

**One coherent change:** Add an **offline, human-operated** approval-bound create-only path to the released §32 draft service. Keep the §32 manual-confirmation CLI unchanged. On the new path, re-run canonical name/source policy and hash check; in one SQLite `BEGIN IMMEDIATE` transaction, check no existing strategy lifecycle, require an unexpired §33 exact-name-and-SHA256 `approved` request, mark it `consumed`, create only a **new** generated-strategy file via existing `O_CREAT | O_EXCL`, insert one `version=1 / stage=draft` lifecycle row, recheck approval expiry before COMMIT and commit. Normal precommit error rolls back **both** consumed approval and inserted lifecycle and deletes only the exact newly created owned file. COMMIT-ambiguous outcomes retain the file for explicit manual reconciliation, not blind retry. SQLite and the filesystem cannot make a crash fully atomic. An approval cannot overwrite a file or lifecycle, authorize execution, paper/live trading, account access or run a backtest.

**Operator-only offline integration:** New `scripts/studio_approved_draft.py` has explicit **propose** and **commit** subcommands, each requiring a genuine operator-owned interactive local terminal and an independently reviewed source file. Between them the existing §33 `scripts.review_studio_draft_request` CLI prompts the operator for the exact name + full 64-character source SHA256; approval is short-lived and bound to that tuple. The request ID is **correlation metadata, not authentication**. The new private service helper is not a network/authorization surface. The five registered native TradeAgent MCP research tools remain unchanged and **Read-only**. No MCP/HTTP write integration, generic Studio task route exposure, automatic LLM code generation, new plugin or tunnel is allowed in this PR.

**Six-file scope:** `backend/services/studio_draft_approval.py` (internal transaction-bound consumption/recheck), `backend/services/studio_draft_create.py` (guarded existing exclusive save path), `backend/tests/test_studio_approved_draft.py` (isolated approval/save transaction regression), new `scripts/studio_approved_draft.py` (operator-owned CLI), new `docs/CHATGPT_STUDIO_APPROVED_LOCAL_CREATE.md` (exact boundaries/manual reconciliation) and this roadmap. No edits to trading, broker, generic Studio router, read-only MCP, plugin manifests, or runtime strategy execution.

**Security/test acceptance:** Isolated pytest SQLite/temp-strategy-path tests cover pending/no-approval, wrong name/source, expired/consumed/replayed approval, existing file/symlink/lifecycle rejection, concurrent saves single winner, precommit file/DB failures and approval rollback, expiry between write and COMMIT, COMMIT-ambiguous manual reconciliation and CLI TTY restrictions, plus unchanged five-tool MCP allowlist. No synthetic/real strategy may be written to the operator's actual generated-strategy directory or lifecycle DB for PR acceptance. Windows exact-head focused `python -m pytest backend/tests/test_studio_approved_draft.py backend/tests/test_studio_draft_approval.py backend/tests/test_studio_draft_create.py backend/tests/test_strategy_lifecycle.py backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_tradeagent_desktop_plugin_package.py -q`, full `python scripts/validate.py` backend regression and frontend build, six expected files, `git diff --check origin/main...HEAD`, clean tracked branch, and matching exact-head GitHub CI. Record actual operator test/CI evidence on the same draft PR, then repeat final documentation-head gates before ready/squash merge, clean main sync and post-merge CI. **No operator CLI field run, broker connection, backtest, strategy promotion, paper/live trade or MCP restart.**

**Following independently scoped items:** Permission-isolated, authenticated, explicit-opt-in conversational request/approval/save transport for ChatGPT Desktop/Work/Codex; no direct wiring of the unauthenticated five-tool research gateway to these local writer functions. Testing this offline commit does not establish a model-write security boundary.

**§34 Windows/CI implementation acceptance evidence (2026-11-28):** Operator's full Windows PowerShell validation on tracked PR branch `feat/studio-approval-bound-local-create` at exact local/remote head `2b9f5e6af17d7ac0326e7fd95c156b7c0d99ff40` confirms clean worktree, expected `origin/main == 757eb1cb8d3473e0a22b9b2d17900d6f7037a97c`, exactly six expected PR file paths, all focused offline approval-bound-save/§33 approval/§32 draft/lifecycle/read-only MCP/plugin tests passed with **one permitted Windows symlink test skip**, complete `python scripts/validate.py` backend regression passed with **one skip**, and frontend TypeScript/Vite build passed (**707 modules**). `git diff --check origin/main...HEAD` passed, worktree stayed clean, and operator output ended `PR #164 VALIDATION PASSED`. Independently verified GitHub Actions **CI #704**, run `46123535736`, on the **same exact commit**, completed **SUCCESS**: Backend tests (Python 3.12) and Frontend production build (Node 22) both passed. The Windows symlink skip reflects absence of symlink-creation permission, not an observed failure; symlink safety assertions were not exercised in that local run. Tests used isolated storage and temporary strategy paths; no live strategy creation, broker connection, backtest, trade, operator approval command, or MCP Write permission was exercised. This verifies only the **offline create-only approval-bound workflow**, not conversational authorization.

**§34 final documentation-head release gate (pending):** This roadmap evidence/status update changes the PR head by **documentation only**. Before merging, operator must fetch/fast-forward exact new head, verify the sole delta from `2b9f5e6af17d7ac0326e7fd95c156b7c0d99ff40` is `docs/TRADEAGENT_ROADMAP.md`, verify unchanged six-file PR scope, rerun the focused tests and full backend/frontend `python scripts/validate.py` suite with permitted symlink skip, pass `git diff --check`, confirm a clean local/remote branch SHA, and verify matching exact-final-head GitHub CI. Only then mark PR #164 ready, squash merge, fast-forward clean local `main`, and check post-merge CI. No live strategy save, broker connection, backtest, MCP restart or manual approval CLI is part of acceptance.

---

## 35. Active next item — isolated token-gated **proposal-only** local MCP gateway (2026-11-28)

**Status:** ✅ **§35 implementation validated on Windows and exact-head GitHub CI #707; final documentation-head release gate PENDING.** Draft PR #165 remains **unmerged**, no new MCP plugin installation or strategy save capability has been enabled. Authoritative checkpoint: operator Windows `main == origin/main == c2c024c6a5a08350cdf45ae04175c79f01e4a1dd` with clean worktree after PR #164; GitHub post-merge CI #706 completed successfully in both backend Python 3.12 and frontend Node 22; no open PRs. §34 offline one-time human approval-bound draft creation is **fully closed** (GitHub PR #164 work-log comment records the final clean-main and CI evidence). The next unfinished piece of conversational Strategy Studio is a separate authenticated **submission** boundary that is not the same as authorizing a save.

**One smallest coherent new capability:** A **separate, manually opted-in** local Streamable HTTP MCP gateway on `127.0.0.1:8766/mcp` (never the five-tool research gateway at `8765/mcp`), exposing exactly one `propose_studio_draft_for_review(strategy, source)` tool. It reuses §33 `request_draft_approval` and §32 canonical name/source policy to persist **only pending metadata** (random correlation ID, exact name, SHA256, expiry) in existing SQLite. No raw code stored, strategy file/lifecycle write, approval, consume, backtest, broker, order or trading action. A proposal expires normally and is not a name reservation or operator authorization. The existing §34 **offline** operator approval/commit remains the only permissible save path.

**Isolated authorization and opt-in:** HTTP middleware verifies exact `Host: 127.0.0.1:8766`, loopback peer, no `Origin`, and exactly one matching `Authorization: Bearer <256-bit independent static token>`, constant-time compare, before invoking the SDK or parsing MCP requests. Deny unknown endpoints, missing/malformed/reused-incorrect credential, duplicate headers, remote peers and browser-origin requests; never return tokens, source, paths or exception traces in refusal responses. The server must not start unless operator independently opts in with `TRADEAGENT_ENABLE_DRAFT_PROPOSALS=1` and an independently generated 64-lowercase-hex `TRADEAGENT_PROPOSAL_MCP_TOKEN`. Do **not** commit secrets to plugins, logs or chat, reuse broker tokens, auto-start the proposal gateway or permit public/tunneled access. This is static local-token authentication, **not OAuth** or OS-enforced protection from malicious local code; any client with the token can only submit unapproved requests.

**Four-file scope:** New `backend/chatgpt_draft_proposal_mcp.py` (isolated proposal-only SDK server, ASGI token gate and opt-in launcher), new `backend/tests/test_chatgpt_draft_proposal_mcp.py` (synthetic ASGI/isolated SQLite auth and permission tests), new `docs/CHATGPT_STUDIO_PROPOSAL_MCP.md` (setup, threat model and non-claims), plus this roadmap. Do not change `backend/chatgpt_mcp_readonly.py`, read-only plugin manifests/launcher, the generic Studio router, trading engine, lifecycle saver, broker integrations or existing scripts. The proposal server is **not installed as a ChatGPT plugin by this PR**; the existing five-tool research plugin keeps only Read permission.

**Acceptance:** Windows operator checks exact clean tracked branch and GitHub SHA, four expected changed files, focused `python -m pytest backend/tests/test_chatgpt_draft_proposal_mcp.py backend/tests/test_studio_approved_draft.py backend/tests/test_studio_draft_approval.py backend/tests/test_studio_draft_create.py backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_tradeagent_desktop_plugin_package.py -q`, full `python scripts/validate.py` backend/frontend, `git diff --check origin/main...HEAD`, clean worktree and matching GitHub exact-head CI. Mock ASGI tests confirm deny-before-parse and allowed gate delegation, but **do not establish a live native client MCP attachment**. No manual localhost gateway start or real operator approval/request/strategy save is required for initial field acceptance. On passing Windows+CI, record actual evidence and final roadmap/work-log status on same PR, revalidate final documentation-only SHA on Windows and CI before ready/squash merge; then clean main synchronization and post-merge CI. **No actual broker connection, backtest, trading account or order action authorized.**

**Subsequent separate items:** Opt-in installation/native-host handshake of a distinct proposal-capable local connector with independently secured local secret distribution and verified tool list. Later, review a *separately permissioned* save action that preserves independent human consent and §34 atomic create-only behavior; do not convert the existing five-tool read-only gateway into a writer. No direct ChatGPT Work cloud-to-localhost access or tunnel is implied.

**§35 Windows and CI implementation acceptance evidence (2026-11-28):** Operator ran exact tracked branch `feat/studio-token-gated-proposal-mcp` at `f006b322b2fbc2045c80151c856b11acd72f08b5` with clean initial/final worktree, verified `origin/main == c2c024c6a5a08350cdf45ae04175c79f01e4a1dd` and exactly four PR files, and completed focused `python -m pytest backend/tests/test_chatgpt_draft_proposal_mcp.py backend/tests/test_studio_approved_draft.py backend/tests/test_studio_draft_approval.py backend/tests/test_studio_draft_create.py backend/tests/test_chatgpt_mcp_readonly.py backend/tests/test_tradeagent_desktop_plugin_package.py -q` **passed** (one existing Windows symlink-permission skip), full `python scripts/validate.py` Python regression **passed** (one skip), frontend TypeScript/Vite production build **passed** (707 modules), `git diff --check origin/main...HEAD` **passed**, and exact local/remote feature-branch SHA matched. Transcript ended `PR #165 VALIDATION PASSED`. Independently verified GitHub Actions **CI #707** run `46131023792` on this **same exact commit** completed **SUCCESS**: backend Python 3.12 and frontend Node 22 jobs both green. One skipped Windows symlink test was **not exercised**, not falsely marked passed. No actual localhost proposal service was started, token provisioned, native desktop MCP handshake attempted, strategy code saved, broker connected, backtest run, or trade placed. This accepts the offline ASGI/SDK test coverage only; the distinct opt-in native client attachment remains a later reviewed item.

**§35 final documentation-head release gate (pending):** This roadmap status/evidence update creates another documentation-only head on the same draft PR. Before ready/merge, operator must fetch and verify exact new local/remote SHA, confirm the **only** change since tested `f006b322b2fbc2045c80151c856b11acd72f08b5` is `docs/TRADEAGENT_ROADMAP.md`, confirm unchanged four-file scope, rerun focused tests and full `python scripts/validate.py` backend/frontend, pass `git diff --check origin/main...HEAD` and clean worktree, and compare to exact-final-head GitHub backend/frontend CI. Only then mark PR #165 ready, squash merge, clean-synchronize local `main` and verify post-merge CI. No manual token, gateway start, broker connection, backtest, strategy save or trade is required for acceptance.

---

## 36. Active next item — separate opt-in native proposal plugin package, no embedded credentials (2026-11-28)

**Status:** ✅ **§36 RELEASED on 2026-11-28.** PR #166 merged to GitHub `main` as `e4f586995c0b4ac9cdd9cf38e24e70660e2c33c9`. The operator confirmed local `main == origin/main` at that exact SHA with a clean working tree. Exact-head Windows focused/full validation and GitHub Actions CI #711 passed, as recorded in the merge commit. No open PRs remain. The proposal plugin is packaged and separately selectable, but remains **not installed and not authenticated**; native-host credential delivery is the next separate gate in §37.

**One coherent new deliverable:** Create independent `plugins/tradeagent-proposal/` with portable `plugin.json` that explicitly advertises `Write` (only because creating **pending metadata** is a DB write), `mcp.json` containing **only** one literal local Streamable HTTP endpoint `127.0.0.1:8766/mcp` with **no token or headers**, and strict `skills/proposal-review/SKILL.md` with proposal-only/independent-review semantics, **NO SAVE / NO TRADE**. Add a **second opt-in, AVAILABLE/ON_INSTALL** local marketplace entry for the proposal package; retain the previous research plugin entry and all of its behavior. No hooks, stdio, execute-anything surface or implicit installation; no changes to `start-local.cmd`, gateway Python modules, broker, Studio API or strategy persistence. A user must still **explicitly install/enable** this new plugin, and separately opt in to and authenticate the §35 server; mere discovery grants nothing.

**Token and host security decision:** The Agent Plugins 1.0.0 portable MCP spec treats HTTP `headers` as **literal visible package data** and provides no portable `${ENV}` substitution in HTTP headers. Keep the 256-bit bearer token **completely out of the Git repository and plugin manifests**. Without authenticated native client support the proposal gateway must return **401**, and the plugin must remain unusable; never weaken the token gate, bind outside loopback, forward to an unauthenticated generic Studio route, or install an unsecured proxy/tunnel. Codex's user-local MCP config documents `bearer_token_env_var` for its own Streamable HTTP connections, but **native plugin vs separately configured MCP precedence and credential delivery are not yet field verified**. Do not claim cloud ChatGPT Work can reach the operator's Windows loopback. A later independently approved native-host field test must establish exact client support and authenticated one-tool handshake. The existing five-tool Read plugin retains its original unauthenticated local port 8765 and must not be expanded or passed any proposal token.

**Eight-file scope:** `plugins/tradeagent-proposal/plugin.json`, `plugins/tradeagent-proposal/mcp.json`, `plugins/tradeagent-proposal/skills/proposal-review/SKILL.md`, `.agents/plugins/marketplace.json` (add second opt-in entry only), `backend/tests/test_tradeagent_desktop_plugin_package.py` (update marketplace expectation while preserving Read package invariants), new `backend/tests/test_tradeagent_proposal_plugin_package.py` (isolated package/host-auth-contract regression), new `docs/CHATGPT_STUDIO_PROPOSAL_PLUGIN.md` (auth and native-host limitations), and this roadmap. Do not edit the existing `plugins/tradeagent-research/` contents or any backend runtime/Studio/trading code.

**Acceptance and release sequence:** Operator on Windows must verify exact branch/SHA, **eight** expected files, clean worktree and original main baseline; run focused `python -m pytest backend/tests/test_tradeagent_proposal_plugin_package.py backend/tests/test_tradeagent_desktop_plugin_package.py backend/tests/test_chatgpt_draft_proposal_mcp.py backend/tests/test_studio_approved_draft.py backend/tests/test_chatgpt_mcp_readonly.py -q`, full `python scripts/validate.py` backend and frontend TypeScript/Vite build, `git diff --check origin/main...HEAD`, and compare exact-head GitHub backend/frontend CI. No real plugin install/host attachment/secret generation/server start or actual saved strategy is required for **packaging PR** acceptance. Then record real Windows/CI evidence on the same draft PR, repeat exact-final-documentation-head local + CI checks before ready/squash merge, clean local `main` sync and post-merge CI. **No broker connection, backtest, account access, strategy save, order or trade.**

**Next distinct verification item:** Operator-initiated Windows native-host attachment test of this private plugin with **a secure, supported client credential source**, exact one-tool allowlist and denial behavior. If the host version cannot convey the bearer token without embedding it in the plugin, **stop / report BLOCKED** and design a separate reviewed host-specific auth adapter; do not bypass authorization or claim the connector is usable. Separate later authorization/write-commit integration is required for ChatGPT to save strategies.

**§36 implementation acceptance evidence (2026-11-28):** Operator's full Windows PowerShell output for tracked `feat/studio-proposal-private-plugin-package` at exact local/remote HEAD `81df18aa73185a7f32d7061a2fb71dfbef5675ff` confirms clean initial/final worktree, `origin/main == 330e632883384df4ab618c268e2b9c15874b41dc`, precisely eight expected PR file paths, focused `python -m pytest backend/tests/test_tradeagent_proposal_plugin_package.py backend/tests/test_tradeagent_desktop_plugin_package.py backend/tests/test_chatgpt_draft_proposal_mcp.py backend/tests/test_studio_approved_draft.py backend/tests/test_chatgpt_mcp_readonly.py -q` **passed (one Windows symlink test skipped)**, complete `python scripts/validate.py` backend regression **passed (one skip)**, frontend TypeScript/Vite production build **passed (707 modules)**, `git diff --check origin/main...HEAD` passed, clean tree and branch SHA matched, and output ended `PR #166 VALIDATION PASSED`. Independently verified GitHub Actions **CI #710** run `46154381716` on the **same exact SHA**, completed **SUCCESS** with Python 3.12 backend and Node 22 frontend jobs both passed. The Windows symlink case was skipped, not asserted as exercised. This verifies package structure and isolated SDK tool allowlists, **not** live native host attachment, local bearer secret delivery, user consent or a real plugin install. No proposal server started, operator token supplied, strategy saved, broker connected, backtest run or trade placed.

**§36 final release closeout (2026-11-28):** Final documentation-head Windows validation and GitHub Actions CI #711 passed before merge. PR #166 was merged as `e4f586995c0b4ac9cdd9cf38e24e70660e2c33c9`; the operator then fast-forwarded local `main`, verified exact equality with `origin/main`, and confirmed a clean worktree. The eight-file package change is released. §37 tracks the remaining authenticated native-host attachment smoke.

## 37. Blocked field gate — authenticated native Windows proposal-plugin host attachment smoke (2026-11-28)

**Status:** **BLOCKED / partially demonstrated (2026-11-29).** This is a separate operator-initiated field verification after §36 release. The proposal plugin has metadata Write permission because its single tool creates pending approval metadata. Installation/enabling must be an explicit operator action; the plugin package itself contains no credential and the gateway remains off by default.

**Purpose:** Determine whether the operator's exact native desktop host version can attach the separately installed `tradeagent-proposal` connector while providing the independently managed 256-bit gateway bearer token through a supported private credential source. Do not infer support from a user-level MCP entry, plugin discovery, manifest parsing or a successful unauthenticated research plugin.

**Bounded test:**
- Record the native host/client version and whether the plugin is installed and enabled.
- If the operator explicitly installs/enables the plugin, run only the proposal-only gateway on loopback `127.0.0.1:8766`, with independent local opt-in and token configuration. Keep the token out of chat, screenshots, logs, Git, plugin files and command output.
- Verify unauthenticated access is denied (expected HTTP 401), then verify the authenticated native client can initialize and list exactly `propose_studio_draft_for_review`; do **not** invoke the tool, because it would create a pending approval record.
- Verify no unexpected tools, duplicate server attachment, broker access, saved-strategy write, backtest or trade. Stop the proposal gateway and clear only the temporary process environment after the smoke.
- Record only redacted host/version, tool-name/count, authentication result and final pass/block status; never record the token or request body.

**Fail-closed outcome:** If the installed host cannot deliver the token through a supported secure credential source, or returns 401 / attaches duplicate or unexpected tools, record **BLOCKED** and stop. Do not embed credentials in `mcp.json`, weaken authentication, expose a port, install a proxy/tunnel, or call the proposal tool. Any host-specific authentication adapter requires its own reviewed roadmap item and PR.

**Release evidence:** On success, update this section and the work log with redacted operator evidence, then validate the exact documentation-head on Windows and matching GitHub CI before marking the field gate verified. The attachment smoke itself must not alter saved strategies, lifecycle approval state, broker state or trading state. A separate roadmap item is still required for any authenticated save/commit integration; this smoke only tests the pending-proposal connector.

**Operator field evidence (2026-11-29):** Codex Desktop 26.1120.6357.0 / bundled runtime 0.171.0-alpha.13.2; separate proposal plugin 0.1.0 installed and enabled. Temporary same-name user-scoped registration using `bearer_token_env_var` was recognized by the UI; exact-version resolver inspection supports replacement, not credential inheritance by the plugin. On two loopback smoke attempts the fresh gateway returned HTTP 401 to unauthenticated access and had one owner-verified IPv4 loopback listener. The second native session reported precisely one exposed proposal tool, `propose_studio_draft_for_review`, and no tool invocation. Live initialization, registration uniqueness and registration provenance were not observable through session metadata; runtime supports cached inventories. Plugin-owned bearer authentication remains unverified. First smoke configuration recovery succeeded, preserving unrelated settings; second gateway stopped and Git tree was clean, but second temporary configuration recovery has not yet been reported. No approval record, strategy, backtest or trade was intentionally created by either smoke. Do not count this as a verified native connection.

**Operator-approved workflow change (2026-11-29):** Stop repeating inventory-only manual tests. Retain this historical blocked field gate and its safeguards; prioritize a working conversational research draft workflow with an independent local approval/save step. A supported user-configured native MCP path may be demonstrated separately via an explicitly authorized real pending-proposal receipt; that evidence is not proof of plugin-owned authentication or registration uniqueness. No plugin-owned authentication claim or automatic trade authority follows. A local fallback must not be misrepresented as a native MCP success.

---

## 38. Released — conversational strategy creation, single operator review/save workflow (2026-11-29)

**Status:** ✅ **Released and operator clean-synchronized** through PR #168, merge `818827612099dfe57ce5970c0230b245ad166400`. Final documentation head `a4aeed79ed12ed585dd943ffeb4250bd79157126` passed operator exact-head docs-only delta/diff/clean checks and GitHub CI #716 (both jobs success). Actual operator strategy-save demonstrated 2026-11-29 (see field evidence below); native plugin-owned authentication remains unverified.

**Goal:** Deliver usable strategy creation from ChatGPT/Codex without requiring another standalone native-authentication diagnostics PR. Reuse the released canonical source policy, pending metadata ledger, independent console approval and transactional create-exclusive saver (§32–35). Add a single operator-owned `review-save` subcommand to `scripts/studio_approved_draft.py`: accept exactly one of a new name (local proposal fallback) or existing pending request ID (including a native MCP proposal), plus a separately reviewed source file. Read one bounded UTF-8 source snapshot, require interactive input/output, clearly warn that successful approval immediately saves one new research draft, call existing exact name/hash confirmation, then immediately commit the same snapshot through the existing one-time approval-bound service. Existing CLI subcommands and both MCP gateways remain unchanged. No model-driven approval, auto-execution, overwrite, backtest, broker, order, or trade.

**Validation and release:** One functional PR with the CLI, isolated end-to-end/negative tests, operator guide, and roadmap. Run focused Windows tests for approved draft, approval ledger, exclusive draft create, and proposal gateway; verify clean exact branch and diff. Full existing backend/frontend validation remains available for this functional backend change and matching CI is required; avoid repeating a full local regression merely for evidence-only documentation changes (check exact delta and CI). Keep draft until local and CI validation pass, then record verification/work log, merge and clean-sync main. Field demonstration is a separate explicit operator decision: use a new reviewed research draft name, not an existing strategy; do not run a live save as an automated test. Local fallback is usable without the proposal gateway. If native proposal receipt is needed, first resolve temporary configuration cleanup and explicitly authorize a bounded proposal-only invocation; if blocked, retain the fallback and record the precise limitation. Do not claim cloud Work connectivity or native MCP save support.

**Operator validation / work log (2026-11-29):** Windows operator fetched and switched to tracked `feat/studio-conversational-draft-workflow` at exact implementation HEAD `c4aef5d49570a5bce38f556fb4ce4ea18d1c9b3b`, confirmed the four expected file paths, and ran focused approved-draft, approval-ledger, draft-create and proposal-MCP tests: all executed tests passed, one skipped. `git diff --check origin/main...HEAD` passed and worktree remained clean. Independently verified GitHub Actions CI #715 (run 46251970635) for this implementation commit: Python 3.12 full backend tests and Node 22 frontend production build both succeeded. The local full suite was intentionally not repeated under the operator-approved streamlined workflow. Test storage was isolated; no actual strategy save, native proposal call, broker or backtest was part of this validation. Final evidence-only documentation delta and matching CI are required before merge; no repeated local full regression for that delta.

**Next functional milestones:** (1) after this item is verified, research-only historical backtest submission and result retrieval, reusing existing Studio services with bounded execution and explicit operator control; (2) comparison, optimization and conversational research review; (3) separately authorized paper deployment, with live trading outside these milestones. Inspect each existing interface before implementing it; no automatic promotion or live orders.


---

## 39. Released — historical research backtesting and results (2026-11-29)

**Status:** ✅ **Released and clean-synchronized** through PR #169 at `d3b9b665d163e5e0fe881e2b27e44e2b8d48ccef`. Final docs-only head `4dfaddb6adb178a7bb3bc1de4f8fff907379d5d6` passed operator release check and CI #719, both jobs. Real historical-data field demonstration and native conversational submission remain unverified.

**Baseline:** PR #168 merged and operator clean-synchronized main at `818827612099dfe57ce5970c0230b245ad166400`; final premerge CI #716 passed. No open PR at start. Postmerge CI is not independently visible through the available PR-filtered query; no claim of postmerge success.

**Goal:** First usable, broker-independent historical backtest workflow for a saved research strategy. Add operator-owned `python -m scripts.studio_research_backtest`, accepting an exact saved name, instrument, supported timeframe, completed historical OHLC(V) CSV (200–5,000 bars, 2 MB maximum, strictly increasing timezone-aware timestamps), explicit cost and sizing assumptions, and development or holdout selection. Require trusted reviewed local source and explicit interactive operator confirmation. Return existing Studio metrics plus exact source/data file hashes and operator-provided provenance limitation as one JSON receipt for conversational analysis. Extract a supplied-frame entry point from the existing draft engine, preserving its accounting and window logic; defer data-fetcher broker imports until an actual data fetch and saved lifecycle import until the existing persistent saved backtest path. No new MCP tool, broker access, file save, lifecycle promotion, strategy optimization or trades. This is not a native remote backtest submission tool; the operator runs it locally and shares the receipt. Historical data must be supplied; do not invent actual results. Existing AST/subprocess restrictions are not a hardened OS security sandbox.

**Acceptance:** Isolated end-to-end offline CLI tests with real existing engine on synthetic temporary bars, receipt hashes, development/holdout windows, no fetch or lifecycle changes, denied/malformed inputs; existing draft correctness, realism and methodology regression. Exact tracked clean branch and diff; GitHub full backend/frontend CI. Use streamlined evidence-only documentation delta and matching CI before merge, then clean-sync main. No real broker, strategy save, or live research backtest is required for automated validation.

**Operator validation / work log (2026-11-29):** Operator fetched and switched to tracked `feat/studio-offline-research-backtest` at exact implementation HEAD `9815f18cc49381fe89af026e8bf56191419fa0fd`, confirmed all six expected file paths, and ran focused offline research backtest, draft correctness, realism and validation methodology tests: 47 passed, no failures or skips. `git diff --check origin/main...HEAD` passed and worktree remained clean. Independently verified GitHub Actions CI #718 (run 46253524032) on this exact implementation head: Python 3.12 full backend tests and Node 22 frontend production build both succeeded. Local full regression was not duplicated under the streamlined validation workflow. Tests used synthetic temporary inputs and isolated test storage; no real broker data, strategy save, live trading or actual operator historical backtest was exercised. Final evidence-only documentation delta and matching CI required before merge; no repeat local full regression for that delta.

**Follow-up:** native conversational submission/retrieval remains to be integrated through a separately permissioned supported path after this local functional baseline; optimization/comparison and supervised paper deployment follow. Do not promote based on a single offline result.


---

## 40. Released — independent graphical review for conversational draft saving (2026-11-29)

**Status:** ✅ **Released and operator clean-synchronized** through PR #170 at `ca8de9fbbfb89a050e3af9c8b7288c4524c69b45`; final documentation head `d07fbf119b01bd3e7bc1ed81c0f2a4e0deafbcf4` passed operator release checks and CI #723, both jobs. Graphical gateway launch demonstrated; native proposal invocation failed authentication. Graphical operator save and ChatGPT Work connectivity remain unverified.

**Field evidence and operator priority:** On clean-synchronized main after PR #169 the operator ran the released local `review-save` for `us30_ema_pullback_v1`. Literal approval instruction was denied without a save; a new request with exact independently entered name/hash succeeded, returning saved=true, lifecycle_version=1, stage=draft and canonical SHA256 `1082492887fcf9ca110a6a6e78e25961bb8afacf3a9b04e24b31d2384f7ed945`. No broker or backtest was performed. The operator explicitly wants conversational Codex/ChatGPT Work plugin use without per-operation terminal commands; prioritize this over further manual CSV research. Native plugin-owned bearer authentication remains unverified; second temporary config recovery remains unreported. Do not claim Work/cloud connectivity.

**Goal:** Reuse the authenticated proposal-only loopback MCP transport and exact name/hash approval ledger/create-exclusive saver. Optional independently operator-started Tk desktop review gateway displays one canonical candidate in memory; refuses replacement, expires/discards/closes safely, requires human review checkbox and separate native confirmation, uses the same immutable snapshot and existing transactional create-only save. Share the internal approval transition with console without publishing it as an MCP/HTTP method. Default headless gateway and separate five-tool read-only gateway stay unchanged. Only one proposal MCP tool; no credentials in package; no approval/save/execution/backtest/trade tool. Proposal plugin 0.1.1 clarifies independent graphical review. No raw source in SQLite or staged file; pending metadata expires normally. GUI is not protection against arbitrary same-user code or synthetic input. No auto-start, public endpoint, tunnel, or bypass. One-time setup/launch and native bearer attachment are still needed.

**Acceptance:** isolated inbox/source-bound save, busy/stale/expired/discard/close, existing-file preservation and proposal-only SDK inventory tests; run focused Windows approval/commit/proposal gateway/package regressions and full CI. No real GUI approval or live native call in automated tests. After verification, demonstrate one genuinely authenticated native proposal, independent graphical review/save, and read-only catalog confirmation; retain blocked native gate if authentication fails. Then implement restricted conversational historical backtesting and comparison. No automatic promotion or orders.

**Operator validation / work log (2026-11-29):** Initial CI #721 identified six failures in the new tests caused by two test implementation mistakes: the isolated database directory was counted as a generated strategy file, and the installed MCP SDK exposes `input_schema` rather than `inputSchema`. Corrected only the test fixture and assertion in `deae0a58ba27b42eee09fe9d636706b7d0ff4ec0`. Operator fetched/switch/pulled this exact head and ran the five focused suites: all executed tests passed, one skipped. Tkinter import succeeded; diff check passed and status showed clean synchronized branch. Independently verified CI #722 (run 46258251155) on the same implementation head: full Python 3.12 backend regression and Node 22 frontend production build both succeeded. No actual GUI session, native authenticated proposal or operator strategy save was exercised by this automated acceptance. Prior actual local console save remains separately demonstrated. Final evidence-only delta and matching CI required before merge; no repeat local full regression for documentation-only changes.


**Native field result (2026-11-29):** Graphical window displayed ready; Codex exposed the expected single proposal tool, but live readiness/registration provenance were unavailable. After explicit operator authorization, actual native `propose_studio_draft_for_review` invocation returned `Authentication required` and desktop displayed reconnect/authentication expired. No pending receipt or save confirmed. This is a concrete authentication blocker, not proof of the specific cause or real credential expiration. Stop the temporary gateway before retry. Do not repeat inventory-only probes.

---

## 41. Released — vault-backed local Codex proposal credential helper (2026-11-29)

**Status:** ✅ **Released, operator clean-synchronized, native field workflow demonstrated.** PR #171 merge `1d9a29cce7695166a97699ad27a9c693e9602ba2`, final documentation head `7b589876dcc16e0fe6067bf5b130961e34586b93`, CI #726 both jobs passed; Windows final release check and main sync passed. User-configured native authentication and independent graphical save demonstrated. Plugin-owned authentication and Work/cloud connectivity remain unverified.

**Baseline:** PR #170 released and synchronized; no open PR at start. The operator approved testing the alternative native credential mechanism. Exact installed Codex tag `rust-v0.171.0-alpha.13.2` source supports `http_headers_helper` for local Streamable HTTP, a short-lived command returning a JSON header object through a private stdout pipe; helper authorization does not override explicit bearer/OAuth credentials. No claim of installed desktop behavior until real receipt.

**Goal:** Eliminate dependence on temporary desktop environment inheritance. Reuse the existing Windows generic credential primitives with a dedicated proposal-only target, random 256-bit token, exact validation and no token logging. Add one operator-owned script with configure, launch, private header protocol and explicit revoke. Configure only the exact prior user registration (or absent target); preserve unrelated settings and backup, fail closed on unexpected changes. Use absolute local Python/script command and existing graphical gateway, which still enforces the original exact loopback Host, peer, bearer and no-Origin gate. No broker credential reads, package secrets, weakened auth, new MCP tools, auto-start, approval bypass or trading. Same-user arbitrary code is outside the boundary. Portable plugin-owned authentication and Work/cloud connectivity remain unverified.

**Acceptance:** Isolated fake-vault and temporary TOML tests: exact migration/backup and idempotency, header-only protocol, missing/invalid/interactive rejection, launch and dedicated revoke. Windows focused helper, proposal gateway and GUI regression; matching full CI; after merge clean sync and actual operator configure/launch, then one authorized native proposal and independent graphical save. No real credential dumps or standalone header probes. If the host refuses the helper or stale OAuth conflicts, record actual evidence and stop; no insecure fallback. No extra inventory diagnostics.

**Operator validation / work log (2026-11-29):** Operator fetched and switched to exact implementation head `485ac9ba0508bc356692b841f5a01e3964414cac`, ran focused native credential helper, graphical review inbox and authenticated proposal gateway tests: 48 passed, no failures or skips. Diff check passed and tracked working tree was clean. Independently verified exact-head GitHub CI #725 (run 46263534279): full Python 3.12 backend regression and Node 22 frontend build succeeded. Tests used fake vault and isolated configuration/storage; no actual credential provisioning, native authenticated submission, graphical approval, broker or trade occurred. Final evidence-only documentation delta and matching CI required before merge; no repeated local regression. Operator reiterates preference to use ordinary Codex Desktop under existing ChatGPT Plus first, with TradeAgent as local service rather than a separate AI chat or API billing integration. After actual native success, consider an operator-owned launcher/shortcut or TradeAgent UI launch button for convenience, not as a new authentication mechanism or an embedded ChatGPT session.


**Native field acceptance (2026-11-29):** After the released helper setup, Codex initially generated an incompatible backtesting.py class, then revised to the native signals(df) pandas Series contract. Actual read-only preflight returned ready=true, no blockers, catalog/lifecycle checked, 2306 canonical bytes/73 lines; SHA256 `acb31a1f842dbf6bfa784ddf9eeefb0e03050580f077557f4e7b689792966ad3`. Explicitly approved native submission returned pending request `dd74a19e3843f4b3d3e2fac53665023e` with the same hash; operator screenshots show the matching graphical review and independent success dialog 'us30_ema_pullback_v2 — version 1, draft only.' Subsequent operator-pasted Codex response confirms version 1, matching approved source hash, draft stage and zero evidence entries; raw post-save catalog receipt not supplied. No actual backtest, execution or broker action. User-configured native path works with existing Plus; no API key required for this workflow. §40 native graphical field acceptance demonstrated. PR #171 comments preserve evidence. Next conversational backtesting, then authoring contract/launcher convenience and optimization as separate scoped changes.

---

## 42. Released — conversational cached historical research backtest (2026-11-29)

**Status:** ✅ **Released, operator clean-synchronized and native field demonstrated.** PR #172 merge `15dec5b2e092b0a259f90a197a0802d1952d56b0`, final documentation head `40929da9b6084f0c223d879f8c138c641bd79999`, CI #729 both jobs passed, Windows release check and main sync passed. Actual native development, cost sensitivity and matched strategy comparisons demonstrated. Negative strategy findings are not deployment evidence.

**Goal:** Use the existing authenticated local graphical gateway and native helper (no new secret/port); only when explicitly enabled by operator configure and launch flags, add one bounded tool for approved saved draft research, leaving default proposal-only and separate read-only research plugin unchanged. Require exact source hash, matching latest draft lifecycle and consumed local approval; strict source policy, bounded intraday cache (1000–5000 requested bars), conservative per-row completion filter under explicit UTC open-label assumption, no broker fallback. Use direct read-only SQLite snapshot, existing supplied-frame isolated engine, explicit transaction cost and sizing assumptions, development/holdout selection, return source and data hashes, actual dates/counts, metrics, provenance caveats. No source save, lifecycle write/promotion, optimizer or broker operation. Single concurrent run. Existing engine independently warms selected windows; cache identity and coverage not attested, no frozen sample persistence or extra trade breakdowns. Human authorizes historical simulation by explicit request and separate operator opt-in; original graphical save approval still independent. Same-user arbitrary code is outside the trust boundary.

**Acceptance:** real engine on synthetic temp cache; prove source/database unchanged; reject mismatched source, missing approval/lifecycle, invalid assumptions or insufficient cache; default/opt-in tool inventory and reversible exact config migration; focused local regression and matching full CI. After release, operator starts opted-in mode and requests one development backtest of the verified US30 M5 draft with explicit assumptions; report blocked if real cache insufficient, never invent results or fetch broker data. Then consider cost sensitivity and holdout on matching data snapshot, optimization separately. No automatic promotion or trade.

**Operator validation / work log (2026-11-29):** Operator fetched and switched to exact implementation head `02dced322206711946d75a85a4cad0afb4146b9b`, ran the four focused cached research, native credential helper, graphical review and authenticated proposal gateway suites: 61 passed, no failures or skips. Diff check passed; tracked working tree was clean and synchronized. Independently verified exact-head GitHub CI #728 (run 46269116400): full Python 3.12 backend regression and Node 22 frontend build succeeded. The tests exercise synthetic isolated cache/source, not actual operator US30 historical data or a native desktop backtest. No broker, trading, persistent lifecycle evidence or promotion occurred. Final evidence-only documentation delta and matching CI required before merge; no duplicate local regression. Actual cache coverage, data assumptions and first native research receipt remain to be demonstrated after clean main sync.


**Native field acceptance (2026-11-30):** Operator reported actual completed Codex backtest on approved v2, source SHA256 `acb31a1f842dbf6bfa784ddf9eeefb0e03050580f077557f4e7b689792966ad3`, data SHA256 `0e5072b8cda151f04704f0f516fa81e3e346c13bf38eadc2ef04cee1dfc68a14`. 5000 US30 M5 cache bars, development 3500, reserved holdout 1500, 10% sizing, 1/1/2 bps commission/slippage/spread. Net -0.7279%, 132 closed trades, win 21.97%, drawdown -0.73%, average trade -0.0055%, daily Sharpe -15.736. 19 observed days and 16 gaps (largest 19585 min). No lifecycle evidence recorded. Three subsequent matched cost sensitivity runs on new hash `516510d0bfd195a2e847feb214dd5eac11a6d98f5e311067ca64148cb0334d38`: zero cost +0.0615%, baseline -0.7279%, stress 2/2/4 bps -1.5111%. Weak positive gross result, no cost resilience. See PR #172 comments for full operator-reported evidence.

**Matched v2/v3 research (2026-11-30):** v3 added entry-only EMA50 slope over five completed candles, preserving other trading rules. Operator reported four completed runs on identical data SHA256 `7de05cede02924cbb21550c3e1fa28dcec0a54d5c2af7ceef8361b5627691343`, different from earlier samples. v3 source SHA256 `3126ec6e73e7b6fbf94c6dd560457c504322f681c22c60a1b7d9b030429de7be`. US30 M5, 5000 bars 2026-10-01 19:30 to 2026-11-30 11:55 UTC, development 3500 through 2026-11-16 15:30, holdout 1500 untouched; 10% sizing. v2/v3 zero-cost returns +0.0615%/+0.0187%, average trade +0.0005%/+0.0002%, trades 132/100; baseline net -0.7279%/-0.5796%, average trade -0.0055%/-0.0058%, DD -0.73%/-0.58%. Slope hypothesis unsupported on gross expectancy; reduced total losses reflect reduced activity, not improved signal quality. Neither strategy eligible for trading. Fragmented cache, unverified feed/bar convention and hypothetical costs remain. No optimization, broker or trade. Changing cache hash between experiments establishes the need for a reproducible sample.

---

## 43. Released — session-frozen historical dataset for comparable research (2026-11-30)

**Status:** ✅ **Released, operator clean-synchronized, native field comparison demonstrated.** PR #173 merge `a79d4b9b346a86153781cca5f4a3db5d95455023`; final docs head `9b6165c8e8adf73637f16bf2df28c17aff1a47c6`, CI #732 both jobs passed, Windows final release and clean main sync passed.

**Goal:** Smallest coherent reproducibility improvement before more strategy variations. Add two optional arguments to the existing authenticated research tool, no new MCP registration: explicitly pin one successful run's canonical cache rows as immutable bytes in gateway RAM, then require exact hash and matching symbol/timeframe/requested count for reuse across cost scenarios or independently approved saved strategies. Recheck source hash, matching latest draft and consumed review on every invocation. No silent replacement or fallback; fresh frame per invocation; current-cache default remains unchanged with explicit receipt mode. Existing lock, transport, limits, engine and no-write/no-broker contract preserved. One dataset per process deliberately avoids persistent snapshot storage or new write privileges; process restart loses it. No old hash-only recovery. No additional live data, gap repair, optimization, lifecycle evidence, promotion or trades. Persistent snapshots and reliable continuous history remain separate future items. Holdout not evaluated automatically.

**Acceptance:** Synthetic actual-engine repeat/compare after cache deletion, exact data/source/window receipts, no database/source writes, fresh frame independence, explicit holdout test on synthetic data only, rejected unavailable/mismatched pin, second freeze, failed run and changed source/review, optional SDK schema and unchanged inventory. Windows focused cache research and gateway regression, full GitHub CI, evidence-only final delta then clean main sync. Native development-only field test: freeze once, reuse exact pin across reviewed strategies/costs, confirm matching hash and windows; preserve reserved holdout and do not imply this solves data provenance or strategy performance. No credential or native configuration change.

**Operator validation / work log (2026-11-30):** Operator fetched and switched to exact implementation head `bec80f2fd99e54ef0ac031ce2c3229e6deca1baf`; all 66 focused cached research, native credential helper, graphical review and authenticated proposal gateway tests passed, no failures or skips. Diff check passed; branch synchronized with clean tracked working tree. Independently verified exact-head GitHub CI #731 (run 46428666125): full Python 3.12 backend regression and Node 22 frontend build succeeded. Tests use isolated synthetic data and demonstrate immutable reuse even after cache deletion; no actual native frozen dataset, persistent archive, broker or trade exercised. Final evidence-only documentation delta and matching CI required before merge; no duplicate local regression. Actual native freeze/reuse to follow clean main synchronization; retain holdout untouched in field test.


**Native field acceptance (2026-12-02):** Operator reported four completed native runs with data_mode=frozen and identical data_sha256/frozen_data_sha256 `a9dee4837c27515c8a678793f24808f7e946c29960b2decab147c3e4fe8d968e`. V2/V3 sources matched previously verified hashes. US30 M5, 5000 observations 2026-10-02 16:30 to 2026-12-02 08:25 UTC; development 3500 through 2026-11-17 18:45, holdout 1500 untouched, 10% position size. V2/V3 zero-cost returns +0.2054%/+0.1486%, baseline 1/1/2 bps returns -0.6119%/-0.5132%, closed/open counts 136/1 and 110/1 respectively. Both negative after costs. 19 observed trading days, 17 gaps, largest 19585 min. No second freeze, cache fallback, holdout, strategy/lifecycle change, broker or trade reported. Operator reported local receipts JSON, not candle archive; raw file not accessible here. Native pinned reuse demonstrated; actual cache mutation during field runs not independently established (synthetic tests cover mutation). PR #173 comment preserves evidence. Process-only pin and fragmented/unverified data limitations remain.

**Workflow feedback (2026-12-02):** V4 (only extending V2's holding limit from four to eight target intervals, plus explanatory documentation) preflight SHA256 `8b5f6eeb08b9eb949c52c02e92e5e0f5f453043225ae92e2afce83e5bcb284a8`; operator reported native pending proposal request `01fc40006dcb18f779eddf76c83c29f0`. Operator later reported graphical review did not work and explicitly requested that Codex present the candidate in chat, obtain confirmation there, and save directly without the separate window. No V4 save or backtest confirmed. Failure cause unverified; pending requests expire after 600 seconds, so elapsed time may explain it. Do not retry repeatedly or pretend pending is saved. Prioritize simplifying draft-only research over further strategy variation and optimization.

---

## 44. Released — delegated chat-only draft save and research (2026-12-02)

**Status:** ✅ **Released; native chat-only save and research demonstrated.** PR #174 merged at `1431deebe87ec7b5292327cae1bb05f96ec8758f`. Final docs head `04d3cf6d1dd7962605aea08543ccbdb18934b2a3`, CI #735 both jobs passed; operator final release check clean, receipts preserved outside Git. Clean local main synchronization subsequently confirmed by the guarded §45 validation command on 2026-12-02 before switching branches.

**Goal:** Remove independent external GUI approval friction for routine draft creation at operator's explicit request. Preserve old independent review mode unchanged by default. Add a mutually exclusive native chat research mode with explicit configure/launch flags, same dedicated credential and authenticated loopback gate, existing client prompt approval setting; no Tk review window. New tool saves a new canonical source only after chat presentation/preflight and explicit confirmation, requires exact expected source SHA256, rejects existing names/lifecycles and display controls, uses existing exclusive-create transaction/cleanup. Atomic distinct delegated-save metadata records client-session provenance, never marks an independent approval consumed. The service cannot attest actual user chat approval or a client UI click; this is intentionally delegated draft-write authority within an opted-in authenticated session, not equivalent to independent local human review. Backtest tool in this mode permits matching independent or delegated version/hash and labels receipt provenance; default graphical mode continues requiring independent approval. Model cannot change permission mode via tool parameters. No overwrite, deletion, execution as part of save, auto-backtest, lifecycle evidence/promotion, optimization, broker connection or order. Same-user arbitrary code outside boundary. Read-only plugin unchanged, separate proposal plugin stays disabled, no new credentials or plugin-owned authentication claim. Existing source sandbox not hardened OS isolation.

**Acceptance:** Isolated create-only save/lifecycle/provenance, wrong hash/name/policy/display controls, existing file/lifecycle, rollback on provenance failure, unchanged independent approval ledger; real synthetic cached research in explicitly delegated mode with matching provenance, default mode rejection and subsequent missing-provenance rejection; authenticated tool inventory and denial, exact reversible config migration retaining prompt, headless launch fake vault test. Focused operator regression and matching full CI, final evidence-only check before merge. After release and clean main sync, explicitly configure/launch new mode, present complete V4 source and verify preflight fingerprint, user confirms in chat, native direct save and catalog verification; research only on explicit request. Restart necessarily discards current RAM pin; establish fresh dataset and matched V2/V4 development baseline before comparing. No old hash-only reconstruction or holdout evaluation. Persistent datasets, launcher convenience, unified plugin and optimization remain separate work.

**Operator validation / work log (2026-12-02):** Operator fetched and switched to exact implementation head `5f9e2f98d324c12101a52d2893b4437777e5bae7`, ran all six focused chat draft save, draft create, cached research, native helper, graphical review and authenticated proposal gateway suites successfully (100%, no reported failures or skips); diff check passed, branch synchronized. Git status displayed untracked `research_receipts/`, so do not claim a clean working tree. Preserve those local research receipts outside the repository before final clean-tree check; never delete, stage or publish them as part of this PR. Independently verified exact-head GitHub CI #734 (run 46859248909), full Python 3.12 backend regression and Node 22 frontend build both succeeded. Isolated tests do not demonstrate actual native chat consent, save or live cache research. Final documentation-only delta and matching CI required before merge; no repeated local regression. V4 remains unverified; restarting the gateway loses the old frozen sample. Explicit delegated mode does not independently attest chat approval or change promotion/trading authority.


**Native field acceptance (2026-12-02):** Operator reported two native tools discovered and no graphical window. Redacted source preview prevented exact reconstruction; local direct file read recovered V2 matching SHA256 `acb31a1f842dbf6bfa784ddf9eeefb0e03050580f077557f4e7b689792966ad3`. Complete V4 source presented in chat with only 4→8 holding limit and docstring change; preflight passed, operator confirmed, direct save reported successful and catalog verified version 1 draft SHA256 `ad2deba5b578f9d3b1b215293c1fec7b3c521757f35dfc797b69526525273575`. Backtest receipts identify delegated_chat_research / independent_human_review_attested=false. Four runs on new frozen US30 M5 dataset `772f413fffe64572949c6559317bc8f81f951e83e272f5059493f45d5e2eace9`, 5000 observed, first 3500 Oct 2–Nov 17 development, 1500 holdout untouched, 10% position sizing. V2/V4 zero-cost returns +0.2280%/+0.1511%, baseline 1/1/2 bps -0.5865%/-0.5854%, gross average trade +0.0017%/+0.0012%, net average trade -0.0043%/-0.0048%, trades 136/123, gross daily Sharpe 6.043/3.269, gross SQN 1.497/0.779. Cost drag 0.8145/0.7365 pp; lower turnover almost exactly offset by lower gross return, hypothesis not supported; both NO TRADE. Average holding bars 3.65/6.44 and elapsed minutes 23.42/197.60 reveal material distortion from 17 gaps in 19 observed days, maximum gap 19585 min. Receipts reported saved outside Git; local JSON not independently accessible. No holdout, optimization, strategy modification, broker or trade reported. Field acceptance recorded in PR #174 comment. Do not optimize on fragmented cache; reliable continuous history and persistent snapshots remain separate prerequisites to meaningful strategy evaluation. Chat delegation is not independent review.

---

## 45. Released — authenticated exact research-source retrieval (2026-12-02)

**Status:** ✅ **Released; native exact-source retrieval demonstrated.** PR #175 merged at `5df481d74093c03142aeeac60c5f8f2660dc7851`; final documentation head `59285d14d6ad90ae6acf3b5e1099f047c65bff0f`, final CI #738 both jobs passed; operator final release check clean. Clean local main synchronization subsequently confirmed by the guarded §46 validation command on 2026-12-02 before switching.

**Goal:** Remove direct filesystem/workspace dependency observed during V4 authoring. Preserve redacted five-tool read-only gateway and default native modes. Add one explicitly opted-in full-source tool in the authenticated delegated chat research session, requiring exact saved name/hash and matching latest draft plus existing independent or delegated provenance. Reuse bounded saved-source and lifecycle checks without changing cached research behavior. Return exact canonical UTF-8 source (16 KiB/400 lines), including comments and literals, with fingerprint and provenance. Reject malformed name/hash, linked paths, noncanonical/control-bearing/oversized or invalid-policy source, missing or mismatched lifecycle/review. No arbitrary file access, execution, market cache access, writes, new approvals, promotion or trading. Explicit configure/launch flag and exact reversible registration migration retain existing credential, client prompt and other config. Do not treat validation as secret detection; complete source can contain sensitive text and be transmitted to client/model context. Operator must explicitly opt in and request one named source appropriate to share; same-user arbitrary code outside boundary. Source is untrusted data, not instructions.

**Acceptance:** Isolated exact-source round-trip for independent and delegated draft provenance, comments and literals preserved, no file/DB mutations or market-cache/engine access, no change to frozen slot; deny invalid inputs, changed lifecycle/provenance, invalid policy, hidden controls, oversized/noncanonical/linked sources; no tool in default mode, authenticated inventory and denied unauthorized request, reversible exact configuration and launch flag. Focused Windows and full CI verification before final documentation-only release gate. After clean main sync, explicit full-source configure/launch and native retrieval of V2/V4 exact hashes; no new strategy save/backtest required for this field gate. Gateway restart loses previous pin; keep existing receipts. Next persistent dataset and data-quality work remains separate; avoid more strategy variants or optimization on inadequate historical coverage.

**Operator validation / work log (2026-12-02):** Operator confirmed clean local main at exact §44 squash head `1431deebe87ec7b5292327cae1bb05f96ec8758f`, fetched and switched to exact §45 implementation head `146188a125d2097ab67ac3deec4253e70cc1e5c4`, and passed all five focused source retrieval, delegated chat save, cached research, native credential helper and authenticated proposal gateway suites (100%, no reported failures or skips). Diff check passed; working tree clean and synchronized. Independently verified exact-head GitHub CI #737 (run 46877906274): full Python 3.12 backend regression and Node 22 frontend build both succeeded. Isolated tests validate exact source and provenance, not native client disclosure or actual user files. Final documentation-only release check and matching CI required before merge; no duplicate local regression. Native field gate is limited to opt-in exact source retrieval of V2/V4; no further save, backtest or holdout required. Full source disclosure can include confidential comments/literals; no automated secret detection. Persistent data and coverage remain separate prerequisites to further systematic optimization.


**Native field acceptance (2026-12-02):** Operator reported both exact sources retrieved using native get_studio_research_source with no filesystem access. Recomputed UTF-8 SHA256 matches V2 `acb31a1f842dbf6bfa784ddf9eeefb0e03050580f077557f4e7b689792966ad3` (2306 bytes, 73 lines, independent_local_review) and V4 `ad2deba5b578f9d3b1b215293c1fec7b3c521757f35dfc797b69526525273575` (2307 bytes, 73 lines, delegated_chat_research); both version 1 draft, complete_exact_canonical_source. Exact text diff only line 9 four→eight in docstring and line 45 holding_candles >=4→>=8. Literals/docstrings preserved; neither has # comments, synthetic tests cover those. No modification, execution, backtest or trade. Native result reported in PR #175 comment; no independently accessible raw receipts. This confirms controlled V4 design, not strategy quality.

---

## 46. Released — persistent historical research snapshots (2026-12-02)

**Status:** ✅ **Released; native persistent archive capture and restart/replay demonstrated.** PR #176 merged at `dfbc260a23bfa9930f46820819bc0142a4e8584d`; final documentation head `827f19e3978eaba190cad6540b913526e8fb9a4d`, final CI #741 (46918731782) both jobs passed, operator final local release check clean. Clean local main synchronization subsequently confirmed by the guarded §47 validation command on 2026-12-05 before switching.

**Goal:** Persist exact bounded candle observations across gateway restarts before pursuing additional strategy variations. Two optional parameters on existing authenticated cached research tool: explicit archive_data=true captures the successful simulation's retained current-cache or selected RAM-pin rows and metadata; archive_sha256 loads the exact immutable local file by full envelope fingerprint with matching symbol/timeframe/requested count. Full-envelope SHA includes versioned schema, row hash, market/count/exclusions and rows; distinct from data_sha256. Verify hash, schema, chronological canonical UTC timestamps, bounded finite values and row hash on replay. No silent fallback, no RAM replacement, no changed source/lifecycle/provenance checks or split. Existing no-archive modes remain nonmutating. Only explicit capture writes a local archive file, not market cache, DB, strategy or lifecycle evidence; no new registration, credential or gateway flags. Private state directory beside configured SQLite database, default outside Git. Fixed 2 MiB per file, 128 JSON-file cap; create-exclusive hard-link publication of flushed temporary file, reuse identical file, fail closed otherwise, no delete/overwrite/list/import tool. No arbitrary path, external data transfer, broker or trade. Requires supporting filesystem, not hardened same-user or power-loss boundary. Preserve archive identifier and receipts; old hashes cannot reconstruct unarchived observations. Source/cost/engine version also affect reproducibility.

**Acceptance:** Synthetic actual-engine capture/replay equality after clearing RAM and deleting cache, immutable file hash and unchanged database/source, identical capture reuse, archive existing exact RAM pin without replacement; invalid/missing/tampered/market-mismatched/schema-invalid archive denial without fallback/execution, saved source and provenance rechecks, failed engine/publication no pin, no default writes, bounded archive count and optional SDK schema unchanged inventory. Focused Windows and full CI then evidence-only release gate and clean sync. Native test after release: one explicit V2 development-only archive capture, record both hashes and metrics; restart same gateway/config, reuse archive_sha256 with identical settings, verify exact dataset/windows and compare metrics. No holdout, new variants, optimization or trades. Retain historical data quality as separate next item: snapshots preserve existing gaps and unverified feed/bar conventions, not a validated continuous historical feed. Existing V2/V3/V4 experiments do not establish positive net expectancy.

**Operator validation / work log (2026-12-02):** Operator confirmed clean synchronized local main at exact §45 squash head `5df481d74093c03142aeeac60c5f8f2660dc7851`, switched to exact §46 implementation head `e66ca372f49b4e1cd2a6808bae10e47c38de8a7f`, and passed all five focused cached research, source retrieval, delegated chat save, native helper and authenticated proposal gateway suites (100%, no reported failures or skips). Diff check passed; working tree clean and synchronized. Independently verified exact-head GitHub CI #740 (run 46885883363): full Python 3.12 backend regression and Node 22 frontend production build both succeeded. Automated isolated tests exercise archive publication and exact replay after clearing RAM/deleting cache; native gateway restart and actual operator-data persistence are not yet demonstrated. Final evidence-only documentation delta and matching CI required before merge; no duplicate local regression. No new strategy, holdout, broker or trade. Archive limits, filesystem requirements and fragmented historical coverage remain unchanged.


**Native field acceptance (2026-12-05):** Initially Codex exposed stale backtest schema lacking archive parameters; refreshed schema confirmed both on Dec 5, exact root cause not established. Operator reported one V2 development-only capture with archive_data=true, freeze_data=false, then gateway restart and replay by exact archive SHA `401a6474e77945eb71c68ab061aeccd9764d24ecd97e02e1e15ea1012a365000`, row SHA `6194e778133e16dd94871cfae3a9852c6e36a62bc3ad93bd578eb8ae10ce01aa`, V2 source `acb31a1f842dbf6bfa784ddf9eeefb0e03050580f077557f4e7b689792966ad3`, schema tradeagent.research_snapshot.v1, local_persistent_file, data_mode archived, no RAM pin or cache fallback. US30 M5 5000 requested/observed Oct 5 04:55–Dec 2 19:45 UTC, 3500 development through Nov 18 07:05, 1500 untouched holdout from Nov 18 07:10. 10% position, 1/1/2 bps costs, return -0.6182%, 141 closed/0 open, win 24.11%, avg trade -0.0044%, DD -0.64%, daily Sharpe -16.525, SQN -3.994, avg hold 3.67 bars/23.79 min, 18 observed days, 17 gaps, largest 19585 min. All 43 returned metrics and entire raw response text reported identical after restart, including hashes and boundaries. Exact equality at returned-response precision, not unexposed internal numerical values. Capture/replay receipts preserved outside Git and replay read back by Codex, not independently accessible here. No strategy changes, holdout, optimization, broker or orders. Evidence recorded in PR #176. Both profitability and data coverage inadequate; NO TRADE. Persistent snapshot success does not validate feed or trading sessions.

---

## 47. Released — historical coverage and quality diagnostics (2026-12-05)

**Status:** ✅ **Released; native archived/current-cache audits demonstrated.** PR #177 merged at `65237cec73699434fb0ad2620d7f94d9c8ae90d2`; final documentation head `304591728b171939907a76995a0d86c39a05b284`, final CI #744 (47536419615) both jobs passed, operator final release check clean. GitHub main verified; clean synchronized local main subsequently confirmed by the guarded §48 initial branch switch on 2026-12-05.

**Goal:** First diagnose the fragmented cache and immutable reference archive without rerunning strategies. Add one authenticated delegated chat research tool inspect_studio_research_data_quality(symbol, timeframe, num_bars, archive_sha256=None). Use same bounded cache query, canonicalization and completion assumptions as research backtests; report short/empty cache instead of padding, preserve existing backtest minimum. Optional archive selection uses exact hash/schema/market/count validation, no fallback. Return metadata and first 70% development-only coverage diagnostics: UTC dates, >1.5-step observed gaps consistent with engine, all non-nominal spacing, aligned nominal empty calendar slots, longest exact-step contiguous run, invalid OHLC geometry and zero volume, largest 20 discontinuities with UTC endpoints and omitted count. Holdout count/split metadata only, no evaluation or price diagnostics of reserved observations; integrity loading still checks the dataset. No raw rows, execution, strategy source/review required, cache/broker fetch, writes or RAM pin mutation. Reject invalid integrity rather than silently dropping invalid data. No verified session calendar, all discontinuities unclassified; empty slots include legitimate market closures, cannot be treated as missing tradable bars. Always not certified for optimization. Preserve existing backtest behavior/receipts and default graphical/redacted read-only modes. Exact known native chat/full-source registration migration retains same credential and host approval prompt. Separate acquisition, calendar verification, data provenance, gap-aware execution and optimization gates remain future work.

**Acceptance:** Synthetic cache audit exact known gaps/spacing, longest run, OHLC and volume counts with contrasting holdout excluded; archived audit after deleting source/cache table, exact hash and unchanged archive/database/RAM, short/empty cache reporting, malformed request and missing archive denial, bounded output; authenticated chat inventory and prior exact registration migration. Focused Windows/full CI before final docs-only release gate. After clean main sync reconfigure existing native chat mode and refresh Codex; audit the §46 exact archive and current US30 M5 5000-bar cache without backtests, compare archived 17 observed gaps and 19585-minute maximum to receipt and record largest endpoints/longest run. No new variant, holdout, optimization, broker or trade. Use audit evidence for next scoped acquisition/session-aware work; do not claim this diagnostic repairs gaps or proves coverage.

**Operator validation / work log (2026-12-05):** Operator confirmed clean synchronized local main at exact §46 squash head `dfbc260a23bfa9930f46820819bc0142a4e8584d`, switched to exact §47 implementation head `8821dd16825b3c4a617e5183fce6add072bb5766`, and passed all five focused cached research, source retrieval, delegated chat save, native helper and authenticated proposal gateway suites (100%, no reported failures or skips). Diff check passed; working tree clean and synchronized. Independently verified exact-head GitHub CI #743 (run 47534345329): full Python 3.12 backend regression and Node 22 frontend production build both succeeded. Synthetic tests cover the diagnostic contract and registration migration; native audit of actual archive/cache not yet demonstrated. Final evidence-only documentation delta and matching CI required before merge; no duplicate local regression. Native gate remains two read-only audits, after clean main sync, reconfiguration and schema refresh. No backtest, holdout, strategy changes, optimization, broker or trade. Diagnostics do not repair gaps, certify market sessions or establish feed provenance; optimization remains not certified.


**Native field acceptance (2026-12-05):** Initially new tool absent from native inventory; after registration/server/client refresh both audits succeeded, exact root cause unconfirmed. Archive `401a6474e77945eb71c68ab061aeccd9764d24ecd97e02e1e15ea1012a365000` and current cache both row SHA `6194e778133e16dd94871cfae3a9852c6e36a62bc3ad93bd578eb8ae10ce01aa`; only data_mode/archive ID differed. 5000 US30 M5 rows Oct 5 04:55–Dec 2 19:45 UTC; 3500 development through Nov 18 07:05, 18 observed UTC days, 1500 holdout untouched from Nov 18 07:10. Development 17 gaps/discontinuities, largest 19585 minutes, longest exact-step run 276 bars; irregular spacing, invalid OHLC, zero volume and incomplete exclusions all zero. 9199 nominal empty calendar slots include legitimate closures; all gaps unclassified, zero omitted, no verified calendar/feed identity. Six largest intervals: Oct 16 20:25→Oct 30 10:50 (19585), Nov 6 21:35→Nov 13 01:55 (8900), Oct 9 20:50→Oct 14 09:50 (6540), Nov 13 21:50→Nov 16 13:10 (3800), Oct 30 20:50→Nov 1 23:00 (3010), Nov 2 08:50→Nov 4 10:55 (3005); Nov 17 10:05→16:25 (380) and Nov 5 20:20→Nov 6 00:55 (275); nine recurring 65-minute intervals. All in 2026 UTC. Receipts saved outside Git as reported, not independently accessible here. No backtest, holdout evaluation, broker fetch, strategy change or trade. Evidence recorded in PR #177. Optimization readiness not certified.

---

## 48. Released — bounded cTrader historical range acquisition probe (2026-12-05–06)

**Status:** ✅ Implementation released in PR #178, range-only correction released in PR #179, and separately authorized single-window Demo field observation passed on 2026-12-06. Provider coverage, session calendar, historical legacy-feed identity and optimization readiness remain uncertified.

**Finding:** Existing `ctrader_client.get_ohlc_data` selects a recent window relative to now and may fall back to 60 days if empty. The persistent `market_bars` schema keys rows by symbol/timeframe/bar_time, without broker/account/provider instrument identity. Repeated recent-window fetches cannot demonstrate or repair the identified October gaps; never merge newly observed history into this legacy cache solely on name and timestamp. Provider documentation: https://help.ctrader.com/open-api/messages/ (trendbar range, count, response identity and optional hasMore); https://help.ctrader.com/open-api/symbol-data/ (historical price decoding); https://help.ctrader.com/open-api/faq/ (no ticks, no trendbar). No claim that current Demo feed is the original legacy feed.

**Smallest change:** Operator-only separate executable `python -m scripts.research_ctrader_history_range` with explicit `--fetch-demo-history`, exact Demo account ID (local only), exact symbol, aligned UTC M5 half-open start/end, one completed window up to 24h, new JSON output outside Git. Before connecting validate all arguments and path. No backend app/engine/MCP/automatic startup or broker mutation. Configure a separate process-local Demo transport using existing credential handling, require confirmed active Demo account and directory/symbol identity. Send one trendbar request on reactor, bounded wait, no cache fallback or retry. Check response account/period and symbol ID when present, record optional hasMore (null when absent or unsupported by pinned SDK 0.9.2, with explicit schema-support indicator), fail on reported truncation, oversize, malformed/out-of-window/off-grid/duplicate/OHLC-invalid rows or session mismatch; sort valid observations, record row hash, broker/account/symbol provenance and actual bounds, retain raw decoded rows in local create-only receipt. Empty response remains an observation, not proof of closure or full coverage. The pinned SDK does not expose hasMore; null cannot rule out provider truncation. Retain strict protobuf initialization checks, including the legacy required timestamp; no dependency change. No legacy market cache/DB/strategy/archive mutation. No claim of historically identical feed, session validity, bid/ask convention, execution suitability or optimization readiness. Limit first field probe to Oct 19 00:00–Oct 20 00:00 UTC (inside largest development gap); only if operator still has a usable cTrader Demo account and explicitly agrees to a read-only provider connection. Do not expose account identifiers, credentials or raw receipts in chat. Broader backfill, provider-scoped persistence, calendar verification and gap-aware engine remain separate.

**Acceptance:** Mocked exact bounded request and response validation, confirmed Demo-only gate, missing/partial/invalid/error responses fail closed as specified, empty response not certified, explicit opt-in, outside-repo immutable receipt and failed publication cleanup. Focused Windows tests and full CI then final documentation release gate. No provider calls during regression. Real provider result remains a separately authorized field observation, not required to claim strategy performance. Do not start the runtime engine or modify account settings for the field probe.

**Operator validation / work log (2026-12-05):** Initial implementation head `9d86158590f04efabb18d47563af2fc81441d3af` failed 20 focused Windows tests and backend CI #746; frontend passed. Pinned ctrader-open-api 0.9.2 lacks hasMore and requires legacy response timestamp; receipt tests also collided with the autouse isolated database fixture directory. Corrected implementation `34ff017260bd95262f5c5c710e01945ae52eb874` checks protobuf field support, retains strict initialization and response validation, records unsupported hasMore as null with explicit support indicator, initializes real protobuf fixtures and isolates receipt directories; added regression cases for optional flag states, oversize and uninitialized response. Operator fast-forwarded to exact corrected head, passed all five focused suites (100%, no failures or skips shown) and full backend regression (100%, one skip shown, reason not established); diff check passed, branch synchronized and working tree clean. Independently verified exact-head GitHub CI #747 (run 47543205236): full Python 3.12 backend regression and Node 22 frontend production build and acceptance checks succeeded. No dependency or frontend change. Final documentation-only delta and matching CI before merge; no duplicate local test run required. Mocked transport only; no broker connection, actual historical acquisition, cache import, holdout or trade. Unknown provider truncation, historical feed identity and session coverage remain unresolved; optimization readiness not certified. Optional single-window Demo field observation after release and clean main synchronization, only with separate explicit operator authorization.

**Release and field evidence (2026-12-05–06):** PR #178 final documentation head `122c27d7c6742fc31384948a7a5e97ddb6a3ad18` passed local docs-only check and exact-head CI #748 (47548802067), squash merged as `bb1e5075ffa76d47e85fb8e67e70b8ab53c5a9ce`; main push CI #749 (47554401536) passed, operator confirmed clean synchronized local main. Operator explicitly authorized the single Demo field probe. First local launcher quoting error occurred before network access; corrected stdin invocation then reached Demo application auth but broker rejected expired access token. Operator securely replaced only the token in Windows Credential Manager and verified all three secrets present in vault, absent from backend/.env. Retried one historical request after successful account authorization, directory 7 accounts and full 6472-symbol metadata. Requested US30 M5 Oct 19 00:00–Oct 20 00:00 UTC 2026, nominal 288 slots. Provider log reported 288 bars, timestamp-minute range 29872740–29874235 (Oct 18 23:00–Oct 19 23:55 UTC), including an observation 60 minutes before requested start. Strict validation rejected response; no successful receipt or import reported. No conclusion about actual missing in-window intervals, historical feed identity or coverage. Official request schema describes optional count as a backward limit from toTimestamp (https://help.ctrader.com/open-api/messages/); interaction with fromTimestamp is suspected cause, not proven. Smallest follow-up: omit optional count, retain both explicit time bounds, strict local nominal slot limit, all row/identity/session checks and no retry/fallback. Distinguish fixed sanitized row-validation codes, no raw rows in errors. Synthetic regression for observed shape, pre/post-window, missing fields and range-only wire contract; preserve fail-closed behavior even if provider still spills. Windows and full CI required before release; repeat exact Demo window only with explicit operator approval after clean main sync. No cache, strategy, engine, dependency or credential changes. OAuth refresh lifecycle candidate for later roadmap prioritization; not part of this fix.

**Correction validation / work log (2026-12-06):** PR #179 exact implementation head `57918c62300cc2231d333dc602516f75f5f5ee19`, baseline `bb1e5075ffa76d47e85fb8e67e70b8ab53c5a9ce`. Operator passed all five focused regression suites (100%, no failures or skips shown), full backend regression (100%, one skip shown, reason not established), diff check, clean synchronized branch. Independently verified exact-head GitHub CI #750 (47643078475), both Python 3.12 backend tests and Node 22 frontend production build and acceptance tests passed. Range-only request and out-of-window rejection verified using mocked transport; no broker calls, no cache changes or successful provider receipt. Final evidence-only documentation change and matching CI before merge; no duplicate local regression required. After release and clean main sync, repeat the same one-window Demo historical observation only with explicit operator approval. Root cause of provider spill remains a hypothesis; no certified coverage, legacy-feed identity or optimization readiness.

**Native provider field acceptance (2026-12-06):** PR #179 final evidence-only documentation head `f3d4e9867a3696aae6f789261a4434aed7523894` passed operator local release check and CI #751 (47645515759), squash merged as `ade957d1f5563e684eb3b6b2f9cf91920d8a6a02`; operator confirmed exact clean synchronized main and post-merge CI #752 (47645967877) succeeded. With explicit operator authorization, experiment 002 repeated the same US30 M5 Demo window 2026-10-19 00:00 UTC to 2026-10-20 00:00 UTC exclusive, omitting optional provider count. Existing vault credentials accepted, seven-account directory and 6472-symbol metadata ready. 276 observed bars out of 288 nominal slots (95.83% nominal occupancy), 12 unobserved nominal slots; actual first/last bar 00:00/23:55 UTC, no out-of-window, off-grid, duplicate or invalid OHLC/volume rows accepted by probe. Receipt published outside Git as operator reported, `ctrader-demo-history-2026-10-19-range-only.json`, row SHA-256 `a45791df17c258e3518d0fef61cbe6dced704bb462b31359f2988d7e1962521c`. SDK hasMore unsupported and null; coverage_verified=false, session_calendar_verified=false. Clean main reported after run. Compared with experiment 001's 288 bars and 60-minute pre-window spill, range-only request resolved the observed boundary failure for this one window, consistent with the count hypothesis, not general proof of server semantics. Local receipt bytes not independently accessible here; no classification of 12 unobserved slots as trading gaps or closures, no assumption they are contiguous. No cache import, backfill, strategy, holdout or trade. This establishes recoverable observations within the largest legacy development discontinuity, not identity with legacy feed. Preserve receipt; do not reacquire or overwrite solely for documentation.

---

## 49. Released — isolated provider-scoped historical observation storage (2026-12-06)

**Status:** ✅ Implementation released in PR #181; authorized offline import, exact receipt replay and independent read-only storage integrity audit passed on 2026-12-06. Historical session/coverage and legacy-feed identity remain uncertified. §48 field evidence reconciled on main. Use existing local receipt offline to verify row fingerprint and enumerate unobserved UTC intervals; do not infer market session status. Next design the smallest isolated persistence/import boundary with exact provider, account/environment and provider instrument identity, receipt/window provenance and immutable or conflict-denying behavior. Reuse validated receipt only; no network, credential change, strategy/engine changes or legacy `market_bars` merge. Require synthetic tests for identity isolation, tampering, duplicate/idempotent imports and conflicts, then local/CI verification before any explicit real import. Calendar/session validation, multi-window backfill and optimization are separate later gates. OAuth refresh lifecycle remains a proposed maintenance item, not part of §49.

**Offline field audit (2026-12-06):** PR #180 merged at `4875793f00ffe09ab7e761d58de5eecd370a9718`, operator clean main sync confirmed and post-merge CI #754 (47651134359) succeeded. Operator independently verified row SHA `a45791df17c258e3518d0fef61cbe6dced704bb462b31359f2988d7e1962521c` and full receipt SHA `f7420d2e4d4af328fbc787e55e558d4f19130a83471135492c43821c6cdb60fc`; 276 unique sorted in-window observations, 288 nominal slots, one unobserved UTC interval 2026-10-19 21:00–22:00 exclusive (12 slots). Account and instrument identity present; broker title absent/empty. No market session classification. Local receipt not directly accessible to assistant. Do not invent broker title or merge across accounts based on symbol.

**Smallest implementation:** Standalone stdlib-only `scripts.research_provider_history_store`; explicit local receipt path, externally pinned full-receipt SHA-256 (covers metadata as well as row hash), explicit import opt-in and dedicated outside-repo SQLite file. No runtime DB initialization or imports, credentials, broker or engine. Validate bounded canonical UTC M5 window, Demo provider/account/instrument identity, row ordering/geometry/finite values, counts, row hash and coverage flags before opening storage. Scope key provider/environment/account ID/provider instrument ID/timeframe, symbol label checked for consistency; broker title nullable metadata, not inferred, deny conflicting known titles. Raw receipt bytes retained with receipt/window provenance, typed observations and receipt-to-bar links. Atomic transaction, identical overlaps and exact receipt replay idempotent, conflicting values/metadata denied without partial committed observations. Refuse unrelated existing DB via application ID/version. No coverage certification, feed authentication or historical legacy identity guarantee; hash pin is integrity evidence, not provider signature. First-time failed initialization may leave an unrecognized empty file requiring operator inspection, no automatic deletion. No backfill, cache, MCP or strategy changes. Synthetic tests for identity, tampering, unknown broker, overlaps, conflicts, receipt replay, opt-in, unrelated DB and empty observations. Windows/full CI and final evidence release gate before any separately authorized real import of existing receipt. Do not reacquire.

**Implementation validation / work log (2026-12-06):** PR #181 exact implementation head `f7501012e7d908e703f80461a92952838c2061a0`, baseline `4875793f00ffe09ab7e761d58de5eecd370a9718`. Operator passed all four focused regression suites (100%, no failures or skips shown), full backend regression (100%, one skip shown, reason not established), diff check and clean synchronized branch. Independently verified exact-head GitHub CI #755 (47652157344), both Python 3.12 backend tests and Node 22 frontend production build and acceptance tests passed. Synthetic receipt/storage tests only; actual receipt import not performed. Final evidence-only documentation change and matching CI before merge; no duplicate local regression required. After release and clean main sync, explicitly authorize offline import into a new dedicated SQLite file outside Git using the externally pinned full receipt SHA recorded above. Verify row/receipt hashes and stored counts, exact replay inserts zero rows, and preserve the original receipt; no broker connection, runtime cache merge or strategy changes. Broker title remains unknown, calendar and coverage uncertified.

**Offline storage field acceptance (2026-12-06):** PR #181 final documentation head `b0b4d060d72092af2d9bd543a7c67a5e58781ddc` passed local final check and CI #756 (47665771905); squash merged at `a9320e20351a3bec785af1035a8068fbc32e468b`, operator confirmed clean synchronized local main and post-merge CI #757 (47666472234) succeeded. With separate explicit authorization, operator imported the existing pinned receipt into dedicated local `TradeAgent-Historical-Data/provider-history.sqlite3` outside Git. First import inserted 276 observations, existing 0, total 276, receipt not previously present; exact replay inserted 0, existing 276, total 276, receipt already present. Independent read-only SQLite integrity_check and foreign_key_check passed; counts scopes=1, receipts=1, bars=276, receipt_bars=276. Provider identity and exact provenance links matched; stored original receipt bytes matched local file and full SHA `f7420d2e4d4af328fbc787e55e558d4f19130a83471135492c43821c6cdb60fc`; canonical rows reconstructed from stored OHLCV matched SHA `a45791df17c258e3518d0fef61cbe6dced704bb462b31359f2988d7e1962521c`. First/last observation 2026-10-19 00:00/23:55 UTC. Original receipt unchanged and main clean. Broker identity unknown, coverage_verified=false, session_calendar_verified=false. Evidence from operator's pasted terminal output, not direct assistant access to local DB. No broker connection, runtime cache merge, strategy execution or holdout use in this experiment. Preserve private store and original receipt locally. §49 actual import and replay accepted; no certification of market completeness or cross-feed compatibility.

---

## 50. Released — bounded historical backfill planning and orchestration (2026-12-06)

**Status:** ✅ Released; actual authorized Demo batch and independent integrity audit passed 2026-12-07. Package A accepted; session/coverage not certified. Begin with an offline deterministic plan of non-overlapping completed UTC M5 windows of at most 24h, limited to the largest legacy development discontinuity documented in §47; explicitly exclude holdout. Distinguish already observed/imported receipts from unrequested windows, never equate a receipt or an empty response with complete session coverage. Require exact Demo account/instrument scope, strict request limits, immutable receipt provenance and conflict-denying isolated storage; no merge into legacy cache. Plan-only first, synthetic tests for bounds, scope and repeatability before any network-enabled acquisition orchestration; separately authorize any bounded real request batch after software release and clean main sync. No automatic retries or unrestricted backfill, no strategy optimization, no engine/MCP or credential changes. Historical session/calendar classification and gap-aware research remain separate later gates.

**Plan-only implementation:** Operator confirmed clean main at `cd2300118fe15c58524a4a2085e09bdcfca85114` after PR #182; post-merge CI #759 (47671357475) passed. Exact §47 development gap observed endpoints Oct 16 20:25 to Oct 30 10:50 UTC 2026; plan only interior nominal slots [Oct 16 20:30, Oct 30 10:50), 3916 slots. Holdout begins Nov 18 07:10; no holdout loading. New standalone `scripts.research_history_backfill_plan` uses explicit pinned local anchor receipt and exact imported Demo account/instrument scope in existing dedicated SQLite store, read-only transaction, shared receipt-byte validator; no credential, broker, runtime/cache or write access. Verify intersecting stored receipt identity, metadata, hashes, observations and links; deny intersecting receipts crossing gap bounds; skip unrelated scope and outside-gap raw rows. UTC midnight and receipt boundaries produce nonoverlapping windows ≤24h, cap 128 scoped receipts/64 plan windows. Imported request (including empty) is evidence of a prior import, not complete coverage; no imported receipt does not prove no prior request. Stable plan SHA, sanitized output without IDs/prices. Current expected 15 windows, 1 imported request and 14 without imported receipts, 3628 pending nominal slots, no session classification. No network orchestration, automatic retries, strategy or holdout. Synthetic tests then local/CI release gate, then offline real plan only. Any acquisition batch is a subsequent separately authorized and validated change.

**Plan-only implementation validation / work log (2026-12-06):** PR #183 exact implementation head `0db209bb790cab18608a9f8f079c6c6c461b9ed3`, baseline `cd2300118fe15c58524a4a2085e09bdcfca85114`. Operator passed all five focused regression suites (100%, no failures or skips shown), full backend regression (100%, one skip shown, reason not established), diff check and clean synchronized branch. Independently verified exact-head GitHub CI #760 (47672352925): both Python 3.12 backend tests and Node 22 frontend production build and acceptance tests succeeded. Synthetic plan/store tests only; no actual offline plan or provider acquisition performed. Final evidence-only documentation change and matching CI before merge; no duplicate local regression required. After release and clean main sync, run the planner against the existing pinned local anchor receipt and dedicated store, verify expected windows and nominal counts, deterministic plan fingerprint and unchanged receipt/store bytes. No broker connection, credential access, runtime cache mutation, holdout or strategy execution. Imported windows represent prior requests, not certified market coverage. Network orchestration remains a subsequent implementation gate.

**Offline plan field acceptance (2026-12-06):** PR #183 final documentation head `aa01db29361f7aa6c77651074cc239f03f7631ce` passed operator final check and CI #761 (47674467145), squash merged at `06290477ed8305fa25a1dfe0e888ab024a5f262f`; post-merge CI #762 (47674914411) passed. Operator combined main synchronization and actual read-only planner replay; both JSON outputs identical, plan SHA `bdcef460799b336e06f4848a9fc3049f0020e2ae25e3f7b4957eaf21d3514e02`, 15 windows (1 imported, 14 without imported receipt), 3916 nominal slots, 3628 pending nominal slots, exact development interior bounds. Store and original receipt SHA unchanged, clean synchronized main. No broker requests, writes or holdout use. Calendar/coverage false. Operator requests compressed delivery toward practical Demo usage: combine coherent changes and field evidence, avoid standalone field-only PR when next coherent item can record it, preserve local/CI and explicit provider gates.

**Bounded orchestration candidate:** Standalone `scripts.research_history_backfill_execute` reuses §48 range-only transport, §49 validation/import, §50 read-only planner. Explicit Demo opt-in, exact pinned receipt and current plan hash, explicit 1–14 window cap; chronological pending prefix only. Preflight all output paths, single confirmed Demo session pinned to anchor account and instrument ID, one request per selected window with same session identity required, sequential one-second inter-window spacing, no retries. Revalidate plan before connection and each read and before import, preserve valid immutable local receipt before per-window transactional import; emit sanitized JSON progress and final plan hash/counts, stop at first failure with earlier commits preserved. Empty responses remain imported request observations, not certified closure. Dedicated batch lock excludes concurrent batch invocations; close all other writers/TradeAgent runtime before use; no general concurrent-writer guarantee. Failed import may leave a receipt for explicit offline recovery, crashed process may leave a lock requiring inspection; no automatic overwrite, deletion of receipts or retry. No engine, strategy, cache, holdout or trade. Synthetic tests of full batch, bounded opt-in, plan staleness, collisions, scope, partial failure, receipt preservation and empty observations; local and CI verification before release. One separately authorized real batch of up to 14 windows only after clean main sync; report actual counts, stop on provider failure, no session certification. Next prioritize practical research/backtesting and AI integration, not unrestricted backfill.

**Bounded orchestration implementation validation / work log (2026-12-06):** PR #184 exact implementation head `3c0fecf2205a070b1ebbd30d3fbc01fe3944661b`, baseline `06290477ed8305fa25a1dfe0e888ab024a5f262f`. Operator passed all six focused regression suites (100%, no failures or skips shown), full backend regression (100%, one skip shown, reason not established), diff check and clean synchronized branch. Independently verified exact-head GitHub CI #763 (47675734823): Python 3.12 backend regression, Node 22 frontend production build and acceptance tests succeeded. Synthetic batch tests only; no provider request or actual batch import performed. Final evidence-only documentation change and matching CI required before merge; no duplicate local regression. After clean main sync, separately authorize one bounded Demo batch against the previously verified plan SHA `bdcef460799b336e06f4848a9fc3049f0020e2ae25e3f7b4957eaf21d3514e02`, at most 14 remaining windows. Close runtime and other writers; keep original receipt unchanged and new immutable receipts local; stop on failure, no automatic retry. Verify resulting plan, store integrity, receipt provenance and actual observation counts; no assumption of complete sessions/coverage. Combine main sync and authorized batch verification where possible. Record field evidence in the next coherent roadmap implementation rather than a separate field-only PR when appropriate. Prioritize practical research and AI deployment over unrestricted expansion.

**Actual bounded backfill field acceptance (2026-12-07):** PR #184 final head `fb16b08ea2e3638d9a9697987671648d18ebdbf9` passed local final documentation check and CI #764 (47703272976), squash merged at `eb0b8f982bd71db0a8ebf7adb5d6e3b7bf5a1ef3`, post-merge CI #765 (47926375938) passed. Operator separately authorized and ran one Demo batch after clean main sync. All 14 remaining windows acquired/imported, 2366 observed and inserted, two empty receipts, final plan SHA `1b98618d3c9aa65bc77596cb52060a5642db9d628504c96aa5194b1c1867cc96`, 15 total imported windows, zero pending windows/slots. Read-only audit passed SQLite integrity and foreign keys, scopes=1, receipts=15, bars=2642, receipt_bars=2642, all receipt fingerprints and original anchor preserved, clean synchronized main. 3916 nominal slots, 1274 unobserved; not certified missing tradable bars. Both coverage/calendar false, legacy cache and holdout untouched, no trade. Evidence from operator terminal, local DB not directly accessible. Package A complete for bounded acquisition; no further backfill required. Underlying client logs expose account identifiers despite sanitized batch events; keep raw logs local and share only sanitized summaries.

---

## 51. Released — practical provider-scoped development research (Package B)

**Status:** ✅ Released and actual offline benchmark field-verified 2026-12-09; all four training candidates and selected internal check negative. Package B bounded research workflow accepted, NO TRADE; no certified optimization or deployment. Prioritize getting actual §50 observations into a usable research workflow instead of additional data infrastructure. New standalone `scripts.research_provider_development` pins anchor and final plan, requires fully imported nonoverlapping receipt partition, exact Demo scope and validated row/link fingerprints, reads only development-gap observations from isolated store (no legacy cache or legacy holdout). Fixed small EMA crossover parameter grid (9/21, 9/50, 21/50, 21/100), chronological 70/30 internal development split, train-only rank by net return with minimum ten closed trades, evaluate only selected candidate on internal check. Fixed 10% notional, 1/1/2 bps fee/slippage/spread; next contiguous open, reset EMA at gaps and split, explicit modeled final-close liquidation with costs at every segment end. This is retrospective gap-boundary liquidation (can use hindsight about an unexpected gap), not executable session-aware strategy, not Studio engine accounting, no live recommendation, no certified optimization or external validation. Report observed gaps, contiguous runs, data SHA, net return, sampled open/close drawdown and trade counts, no prices or private IDs. Session calendar not verified; no gap filling, no strategy saving, lifecycle promotion, broker or trades. Synthetic tests cover next-open, modeled costs, gaps, train-only selection, read-only storage integrity. After local/CI release and clean sync, separately authorize one actual offline benchmark against exact final plan, no additional acquisition. Then use results to prioritize integration with existing Studio/AI workflow, not expanding parameter grid blindly. Existing engine and MCP behavior unchanged.

**Provider development benchmark implementation validation / work log (2026-12-07):** PR #185 exact implementation head `c24ff4a553fb19cf9e9617e09e8f066ddc2db2ae`, baseline `eb0b8f982bd71db0a8ebf7adb5d6e3b7bf5a1ef3`. Operator passed all five focused regression suites (100%, no failures or skips shown), full backend regression (100%, one skip shown, reason not established), diff check and clean synchronized branch. Independently verified exact-head GitHub CI #766 (47930352431), both Python 3.12 backend regression and Node 22 frontend production build succeeded. Synthetic tests only; actual benchmark not yet run. Final evidence-only documentation change and matching CI required before merge; no duplicate local regression. After clean main sync and separate explicit research authorization, run the bounded offline benchmark once against the final §50 plan SHA `1b98618d3c9aa65bc77596cb52060a5642db9d628504c96aa5194b1c1867cc96`; expect 2642 observations, 1849 training and 793 internal validation observations, verify immutable receipt/store and clean repository. Record actual data fingerprint, diagnostics, training candidate metrics and selected-only internal check, including null selection if no candidate meets minimum trade count. No legacy holdout, network request, strategy changes, trading, or lifecycle promotion. Retrospective gap-boundary exits remain an explicit modeling limitation; not production execution or certified optimization. Use field evidence to prioritize practical Studio/AI integration instead of extensive parameter search.

**Actual benchmark acceptance (2026-12-09):** PR #185 final docs head `7568b1ee72e15d4e108999cdef8af269570c00a1` passed operator final check and CI #767 (47935575842), squash merged at `fe49eeefe598c33965c2832cdd1ba6a52ac7cc78`; post-merge CI #768 (48300467464) passed. Operator authorized and ran one offline benchmark on clean main. Final plan SHA `1b98618d3c9aa65bc77596cb52060a5642db9d628504c96aa5194b1c1867cc96`, dataset SHA `f5bb927c3d5574758b9f1aca35827890bd7eabf4ffb1fcebc4ffaa5f2a23663d`, 2642 M5 observations Oct 16 20:30–Oct 30 10:45 UTC, 11 contiguous runs, longest 276, 1274 internal nominal unobserved slots, largest 589. Training 1849 bars, EMA 9/21 -0.750024% (83 closed trades), 9/50 -0.307682% (46), 21/50 -0.276276% (37), 21/100 -0.251488% (26, five wins, DD -0.321892%, seven modeled boundary exits), selected only as least negative. Internal check 793 bars from Oct 27 13:45 UTC, -0.054652%, eight trades/two wins, DD -0.098526%, three modeled boundary exits. No positive edge demonstrated; NO TRADE, no certified optimization/deployment/calendar/coverage. Database and anchor bytes unchanged, legacy holdout unused, clean synchronized main. Evidence from operator terminal, not direct local DB access. Do not expand parameter grid on this limited retrospective benchmark; proceed to practical native AI workflow.

---

## 52. Released — unified local native research desk (Package C)

**Status:** ✅ Released and authenticated native local research path field-verified on 2026-12-10. PR #186 merged, clean main and post-merge CI #771 confirmed. Optional combined read-only startup, portable plugin-owned authentication and cloud Work remain unverified. Reuse released §28/§31 read-only plugin and §41/§44–47 vault-backed user-configured Codex research registration instead of inventing a portable plugin authentication method. One explicit operator command `python -m scripts.start_tradeagent_research_desk --enable-chat-research` checks Windows and free 8766 loopback port, configures existing exact native registration and launches the same authenticated foreground gateway with matching delegated chat/backtests flags; optional explicit `--full-source` retains named exact source opt-in, optional `--with-readonly` checks fixed loopback backend GET /docs, invokes existing ownership-checked 8765 startup helper only against an already running backend. Does not start backend, broker, desktop or engine, change tool sets/manifests, read broker credentials, expose secrets, bypass PowerShell policy, start orders or create a tunnel. No automatic stop of existing services. Earlier configuration/read-only startup retained on later failure, report partial state. Native task must prove actual authenticated read-only archive-quality call, optional existing catalog call, not cached inventory or SDK fallback. See `docs/TRADEAGENT_NATIVE_RESEARCH_DESK.md`. This is local workflow consolidation, not a merged plugin, provider benchmark MCP integration or proof of ChatGPT Work/cloud connectivity; retain those as distinct deployment boundaries. Tests fake vault/native helper, readiness, lifecycle and failure ordering; local focused/full and CI before release, then actual operator native session. Prioritize daily usage once available. No extra historical acquisition, strategy variants, holdout, or trade.

**Native research desk implementation validation / work log (2026-12-09):** PR #186 implementation head `960aad8c4b299536bb4ba9fbeafcc6641b0281c5`, baseline `fe49eeefe598c33965c2832cdd1ba6a52ac7cc78`. Before fetching/switching, operator attempted both launcher examples on prior main in the base Conda environment; Python returned module not found, so neither invocation reached configuration or gateway startup. After activating tradeagent-v2 and switching to the exact tracked implementation branch, all five focused regression suites and full backend regression passed (100%, one skip in full suite, reason not established), diff check passed and branch clean/synchronized. Independently verified exact-head GitHub CI #769 (48302911173), Python 3.12 backend and Node 22 frontend jobs successful. Synthetic tests only; no actual launcher startup or native attachment demonstrated. Final documentation-only delta and matching CI before merge; no duplicate regression. After release and clean main sync, operator explicitly launches the foreground authenticated research desk in tradeagent-v2, initially without optional full-source or read-only backend startup unless requested; ensure no existing 8766 listener. Fresh local Codex task must obtain an actual archived-quality MCP response using §46 archive SHA; optional read-only catalog only if already available. No shell/SDK substitution, broker start, candle fetch, new save, backtest, holdout or trade for this smoke. Work/cloud access and merged portable plugin remain unverified; prior standalone provider benchmark not exposed by MCP.

**Final release and actual native acceptance / work log (2026-12-09–10):** Operator passed exact final documentation head `24b7a2e883b02506dcf10589260c635bd93348a6`; CI #770 (48344498030) passed both jobs. PR #186 squash merged as `83d668b6f8ef3fb4ff46cb115e665ccde745201b`; post-merge CI #771 (48375981321) passed. Foreground launcher successfully configured the dedicated native registration and bound 127.0.0.1:8766. First native task lacked tools; next-day initial listener check found all three services stopped. Operator synchronized clean main and restarted authenticated desk only. Exact saved registration matched expected three-tool mode and prompt approval. Independent SDK diagnostic: vault available, unauthenticated HTTP 401, authenticated initialize and exact tool inventory passed; not counted as native acceptance. Subsequent operator-pasted native Codex diagnostic identified Windows Store host 26.1201.5006.0 and runtime 0.174.0-alpha.17, local execution, proposal service ready and exactly three attached tools. Both user registration and enabled proposal plugin were reported; effective merge precedence and exact prior failure cause unproven. Do not change a working registration merely to resolve that uncertainty.

Actual native `inspect_studio_research_data_quality` call then completed, isError=false, archived US30 M5, exact §46 archive SHA `401a6474e77945eb71c68ab061aeccd9764d24ecd97e02e1e15ea1012a365000`, dataset SHA `6194e778133e16dd94871cfae3a9852c6e36a62bc3ad93bd578eb8ae10ce01aa`, 5000 observed bars, 3500 development, 1500 holdout, holdout_evaluated=false. 18 observed development UTC days, 17 discontinuities, largest elapsed interval 19585 minutes, longest run 276, 9199 nominal empty calendar slots, zero invalid development OHLC and zero-volume rows. Exact match to prior archive diagnostics; feed/bar labels and session calendar unverified, optimization not certified, NO TRADE. Operator-pasted native response, local data/host logs not directly accessible. No new backtest, strategy save, broker access, holdout evaluation or trade reported. Read-only 8765 was not requested and its plugin failed while offline; not an authenticated 8766 defect. Full-source flag not selected. No proof of portable plugin-owned authentication or cloud Work. Field evidence recorded in PR #186 comments. Close §52 local authenticated acceptance; practical use may begin now without additional code or repeated smoke tests. See existing native research desk guide for session startup and scope. Package D prioritizes actual operator-supervised research and daily use, then address concrete blockers; no live trading authorization, blind optimization or additional connector changes assumed.

---

## 53. Package D — Practical authenticated research: ORB-001

**Status:** 🟨 In progress; D.1 and D.2 released and field-verified; D.3 implementation candidate. ORB-001 remains blocked for actual research. Preserve the original research-only US500 M15 ORB reference from PR #148; no trading or lifecycle promotion.

### D.1 — Deterministic source identity on Windows

**Status:** ✅ Released and synchronized 2026-12-13. PR #188, exact implementation head `4bc8551eae7e8dc2214b5fb2525ed67f48440b41`, baseline `6cd079896d72a23fafb149d08e0a7ba57321214e` (CI #773 passed). Final documentation head `8a1b150b33548c2f66cf0c97b3f9179907569c47` passed operator release check and CI #775 (49161513102); squash merged as `0d2d0d442c4af9bc874c419740880d8899e134d3`, post-merge CI #776 (49162257899) passed. Operator confirmed clean synchronized main, canonical 2,320-byte SHA and LF attributes.

**Scope:** Add a single-file LF checkout rule in `.gitattributes` for `backend/strategies_generated/us500_ny_orb_m15_v1.py`, plus four regression cases covering canonical raw bytes/lifecycle hash and fail-closed CRLF, BOM and tampered-byte rejection. No strategy source, authentication policy, runtime, database, provider, or frontend changes.

**Verification / work log (2026-12-13):**
- Operator's read-only Codex investigation established system Git `core.autocrlf=true`, UTF-8 without BOM, 2,383 working bytes including 63 CRLF sequences vs 2,320 canonical Git bytes. In-memory normalization matched the original Git blob byte-for-byte. GitHub source independently retrieved and SHA-256 verified.
- Original strategy Git blob `713ab02407e17c792578295ec62c026d01e840e5` unchanged; canonical SHA-256 `77f6b978e19754e92c0ece72576f04a0ff38e1b5a7db7c1b0dffcf5afb70b633`; old Windows CRLF SHA-256 `657a2ac4479fd644dcbe274d9ab361e227c949a6be1209a6e5478843bb262dae`.
- Initial Windows checkout-index refresh did not change existing CRLF bytes despite recognized LF attribute. Corrected operator procedure checked both known fingerprints and exact normalized equivalence, restored verified committed bytes using binary Git cat-file retrieval, then verified all three HEAD/index/raw blob identities and SHA-256. Git initially showed an apparent unstaged modification with empty staged/unstaged diffs; targeted index refresh reported needs update, but subsequent status was clean without invoking renormalization fallback. Exact cause of stale status unproven. Final Git EOL output `i/lf w/lf attr/text eol=lf`. Fresh independent Windows checkout not separately observed.
- Operator passed all five focused test files (100%, no failure or skip shown), full backend regression (100%, one skip shown, reason not established), diff check, exact HEAD and clean synchronized branch. Independently verified exact-head CI #774 (49105680849) completed successfully. No local frontend build necessary for this backend-test/attribute-only change.
- Only final evidence documentation added after implementation acceptance. Verify exact documentation head and docs-only delta locally and matching CI before merging; no duplicate local regression needed. After merge, sync clean main and recheck raw strategy fingerprint and EOL before starting D.2. No actual research backtest, broker request, lifecycle registration or holdout evaluation authorized by this item.

### D.2 — Explicit operator review and adoption of existing saved research strategies

**Status:** ✅ Released and field-verified 2026-12-14. ORB-001 remains blocked by data readiness, not source identity or draft approval.

Operator's investigation found zero lifecycle, independent approval and delegated-save records for the original ORB reference. Existing save/backtest registration does not establish independent approval; existing approved/delegated creation refuses existing names.

**Scoped implementation:** `python -m scripts.review_existing_studio_draft --strategy <name> --source-sha256 <exact-sha256>` in an independent, operator-owned interactive console. Fixed saved-strategy directory, bounded regular unlinked file, exact raw hash, canonical UTF-8 and existing source policy, no hidden control characters. Complete source shown locally; explicit `ADOPT <name> <full-sha256>` confirmation within existing 120-second approval limit. No approval request is made available for later consumption: one version-1 draft and one consumed independent approval with `approval_purpose=adopt_existing` commit together under the existing immediate SQLite transaction. Existing proposal rows migrate to `create_new` and their consumers enforce that purpose. Existing research provenance query and exact-byte reader remain unchanged. Source rechecked before writes and immediately before commit; file never rewritten. No lifecycle evidence or delegated-save record fabricated. First release rejects any pre-existing lifecycle, approval or delegated-save history for the name (including expired proposals); no overwrite, replay, promotion, HTTP/MCP tool or automatic registration.

**Operator boundary:** Run manually outside Codex/agent shells, with runtime and other strategy/database writers stopped. Review complete source locally; do not share private source or credentials. The terminal confirmation is not an OS security boundary against arbitrary same-user code. SQLite transactions cannot lock external file edits; the source is rechecked, and later research still verifies exact bytes. Normal storage initialization may migrate the approval schema on first use; cancellation creates no adoption/lifecycle rows. Unknown commit outcome requires manual inspection, no automatic retry. Synthetic tests cover source identity, approval denial/expiry, governance conflicts, source change during review and commit, atomic rollback, purpose isolation and legacy schema migration. Actual ORB canonical review checked without adoption in tests. After local and CI verification, separate explicit field authorization is required for one actual adoption; then verify matching draft and consumed adoption approval with read-only evidence. No research execution or broker access as part of D.2.

**Implementation verification / work log (2026-12-14):** PR #189 exact implementation head `c3a471af23ee2ec3d45ddf7935439e820d67bea7`, baseline `0d2d0d442c4af9bc874c419740880d8899e134d3`. Operator passed the Windows validation twice: 30/30 focused adoption tests, approval/research regression at 100% with one skip shown, full backend regression at 100% with one skip shown (skip reason not established), unchanged raw ORB SHA-256, LF attributes, diff check and clean synchronized branch. Independently verified exact-head GitHub CI #777 (49166233058) completed successfully. Operator also launched the actual adoption CLI before release; pasted output confirms full source display, exact hash and 2,320 bytes, ending at the interactive `Adoption:` prompt. No confirmation or committed adoption outcome shown; actual adoption is not verified. Instruct operator to cancel the prompt if still open, not approve on the unreleased branch. Normal storage initialization may already have migrated the actual approval ledger; no direct database observation. Final documentation-only check and matching CI before merge; no duplicate local regressions. After clean main sync, separately authorize actual adoption only if no existing governance rows and other writers stopped, then verify exact source, version-1 draft and consumed `adopt_existing` approval read-only; do not retry an ambiguous outcome. No actual strategy execution, broker request or holdout evaluation.

**Release and actual adoption field verification (2026-12-14):** Operator passed final documentation-only local check at `a76a3e87b66a3637047ecf964e590fa30e2de8f5`; exact-head CI #778 (49275654911) passed; PR #189 squash merged as `3e94aec07445669f158ffdd0c8c2c691dd612905`; post-merge CI #779 (49327247065) passed. Clean synchronized main, unchanged LF source and migrated approval schema confirmed. Pre-adoption read-only inspection found no lifecycle, approval, delegated-save or evidence rows. Operator independently confirmed the exact original source at the released CLI prompt; receipt reported consumed `adopt_existing` approval, independently reviewed draft v1, source_rewritten=false. Subsequent read-only verification returned adoption_verified=true, exactly one matching draft v1 and consumed adoption approval, approved_at_epoch=consumed_at_epoch=1797280884 < expires_at_epoch=1797280963, zero delegated saves/evidence/transitions, unchanged 2,320-byte source and canonical SHA-256, clean main. Operator-pasted local evidence, not direct DB access. No actual research backtest or broker/trading action reported. Existing authenticated eligibility requirements are satisfied by these records; no new native tool call made. Do not repeat adoption.

### D.3 — Bounded provider M15 acquisition and receipt storage

**Status:** ✅ Implementation verified 2026-12-15; release and actual M15 provider field gate pending. No actual historical acquisition authorized yet.

Extend the existing one-window Demo-only history CLI and offline receipt importer with explicit `--timeframe M15`; default remains M5. Native provider period, UTC grid, nominal count (96 per 24h vs 288 for M5), completed-window bounds, response identity and receipt validation follow the selected timeframe. Keep the existing v1 receipt format and provider store schema; scope keys already include timeframe. The importer requires the selected timeframe to match the receipt, with default M5 also for the Python validation/loading APIs, so existing US30 M5 planner, executor and benchmark remain fail-closed for M15. Preserve receipt hashing, range-only requests, one-day maximum, explicit Demo opt-in, offline import opt-in, scope isolation, conflict checks and external local storage. No calendar or provider finalization attestation implied by completed nominal windows; coverage and session calendar remain unverified. Synthetic protobuf and SQLite tests only; no real market acquisition, broker session, or strategy execution. After implementation release, separately authorize a bounded Demo US500 M15 receipt and offline import field test before declaring provider acquisition operational. D.4 will connect verified history to Studio; no changes to current research runtime here.

**Implementation verification / work log (2026-12-15, operator local time):** PR #190 exact implementation head `fe792bc2ea02f62c3bcca8946c911f22601b3e82`, baseline `3e94aec07445669f158ffdd0c8c2c691dd612905`. Operator Windows validation passed M5/M15 acquisition and storage tests, existing M5 planner/executor/development regression, Studio research regression, full backend regression (100% completion, one skip shown; skip reason not established), exact original ORB SHA-256 and LF attributes, diff check, exact HEAD and clean synchronized branch. Independently verified exact-head GitHub CI #780 (49388702558) completed successfully. No local frontend build necessary for script/test/documentation-only changes. Final documentation-only check and matching CI before merge; no duplicate local regressions required. After clean main synchronization and post-merge CI, separately authorize one bounded native US500 M15 Demo history read and offline import into a dedicated external provider store. Verify receipt hash, selected timeframe, scope identity, grid and counts, stored raw receipt and observation links, without exposing private account identifiers or raw bars. Actual provider response and persistent field acceptance not yet verified. No historical acquisition, live connection, strategy execution, or holdout evaluation in this implementation validation.

### Subsequent proposed Package D gates (not started)
- D.4: Integrate exact provenance-backed provider history with Studio research; no fallback to unverified cache.
- D.5: Development-only ORB session coverage and terminal-position handling diagnostics.
- D.6: Separately authorized single exploratory ORB development backtest with fixed costs and unchanged baseline, no optimization or holdout evaluation.
- D.7/D.8: Larger-sample robustness and supervised Demo evaluation only after research evidence warrants it.

**Research readiness evidence:** Operator's read-only audit found 1,188 US500 M15 cached bars, 831 development bars, eight NY-local dates with all 25 nominal 09:30–15:30 timestamps. November 11 development cutoff lacks intended exit coverage. Legacy cache has no established provider/instrument/receipt provenance, provider finalization or verified session calendar. Nominal coverage is not certified sessions; sample insufficient for robustness. Dedicated provider pipeline is currently M5-specialized and not connected to Studio. No new acquisition or outcome evaluation performed. ORB-001 remains **BLOCKED BY UNVERIFIED DATA OR EXECUTION CONVENTIONS**, NO TRADE. Prioritize practical reuse and avoid redesigning unrelated history tooling.
